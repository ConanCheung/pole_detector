#!/usr/bin/env python3
"""
pole_detector_node.py

Detect a known-diameter (76 mm) vertical lighting column from a RealSense D435i
depth stream and publish its pose.

Per depth frame:
  1. Reconstruct a camera-frame point cloud from depth + CameraInfo.
  2. Crop by depth range, subsample, and cap the point count.
  3. Estimate surface normals via k-NN covariance PCA.
  4. Fit a KNOWN-radius cylinder with RANSAC -> pole axis + a point on the axis.
  5. Refit the axis (normal PCA) and center (least-squares circle) on inliers.
  6. Publish geometry_msgs/PoseStamped on /pole/pose and an RViz Marker on
     /pole/marker.

Target platform: Jetson Xavier NX, ROS 1 Noetic, Python 3.

Subscriptions (defaults, override with <remap> in launch):
  /camera/depth/image_rect_raw   (sensor_msgs/Image, 16-bit depth in mm)
  /camera/depth/camera_info      (sensor_msgs/CameraInfo)

Publications:
  /pole/pose                     (geometry_msgs/PoseStamped)
  /pole/marker                   (visualization_msgs/Marker)
  /pole/cloud                    (sensor_msgs/PointCloud2, optional debug)
"""

import numpy as np
import rospy

from sensor_msgs.msg import Image, CameraInfo, PointCloud2, Imu
from sensor_msgs import point_cloud2
from geometry_msgs.msg import PoseStamped, PointStamped
from visualization_msgs.msg import Marker
from std_msgs.msg import Header

from pole_geometry import (
    quaternion_aligning_z_to,
    canonical_axis,
    fit_cylinder,
    body_to_camera_matrix,
    rotate_vector,
)


# --------------------------------------------------------------------------- #
# ROS node
# --------------------------------------------------------------------------- #

class PoleDetectorNode:
    def __init__(self):
        # --- parameters ---
        self.radius = float(rospy.get_param("~radius", 0.038))
        self.depth_min = float(rospy.get_param("~depth_min", 0.5))
        self.depth_max = float(rospy.get_param("~depth_max", 3.5))
        self.depth_scale = float(rospy.get_param("~depth_scale", 0.001))
        self.stride = int(rospy.get_param("~subsample_stride", 2))
        self.max_points = int(rospy.get_param("~max_points", 50000))
        self.axis_prior = np.asarray(rospy.get_param("~axis_prior", [0.0, 1.0, 0.0]),
                                     dtype=float)
        self.axis_prior = self.axis_prior / np.linalg.norm(self.axis_prior)
        # FC IMU attitude -> rotate the vertical prior to track the drone's tilt.
        self.imu_enabled = bool(rospy.get_param("~imu_enabled", True))
        self.imu_topic = rospy.get_param("~imu_topic", "/mavros/imu/data")
        self.camera_pitch_deg = float(rospy.get_param("~camera_pitch_deg", 0.0))
        self._R_body_to_camera = body_to_camera_matrix(self.camera_pitch_deg)
        self._imu_axis = None  # axis from the IMU (None until the first message)
        self.iterations = int(rospy.get_param("~ransac_iterations", 200))
        self.tolerance = float(rospy.get_param("~inlier_tolerance", 0.005))
        self.min_inliers = int(rospy.get_param("~min_inliers", 200))
        self.min_extent = float(rospy.get_param("~min_extent", 0.3))
        self.pole_height = float(rospy.get_param("~pole_height", 1.0))
        self.publish_cloud = bool(rospy.get_param("~publish_cloud", False))

        self.fx = self.fy = self.cx = self.cy = None
        self.frame_id = None
        self._rng = np.random.default_rng()

        # --- subscribers ---
        # camera_info is latched by realsense2_camera, so it arrives once and we
        # cache the model; depth drives the processing loop. Topic names are
        # absolute defaults (override with <remap> in launch if the realsense
        # node runs under a different namespace).
        rospy.Subscriber("/camera/depth/camera_info", CameraInfo, self.on_camera_info)
        rospy.Subscriber("/camera/depth/image_rect_raw", Image, self.on_depth,
                         queue_size=1)
        if self.imu_enabled:
            rospy.Subscriber(self.imu_topic, Imu, self.on_imu)

        # --- publishers ---
        self.pose_pub = rospy.Publisher("/pole/pose", PoseStamped, queue_size=5)
        self.align_pub = rospy.Publisher("/pole/alignment", PointStamped, queue_size=5)
        self.marker_pub = rospy.Publisher("/pole/marker", Marker, queue_size=5)
        self.cloud_pub = (rospy.Publisher("/pole/cloud", PointCloud2, queue_size=1)
                          if self.publish_cloud else None)

        rospy.loginfo("pole_detector started (radius=%.3f m, depth %.1f-%.1f m)",
                      self.radius, self.depth_min, self.depth_max)

    # -- callbacks ---------------------------------------------------------- #

    def on_camera_info(self, msg):
        # Read intrinsics directly from CameraInfo (rectified projection P if
        # available, else raw K). Avoids the image_geometry/OpenCV dependency.
        if len(msg.P) == 12 and not all(v == 0 for v in msg.P):
            self.fx, self.fy = msg.P[0], msg.P[5]
            self.cx, self.cy = msg.P[2], msg.P[6]
        else:
            self.fx, self.fy = msg.K[0], msg.K[4]
            self.cx, self.cy = msg.K[2], msg.K[5]
        self.frame_id = msg.header.frame_id

    def on_imu(self, msg):
        # Rotate world "down" (ENU: [0, 0, -1]) into the camera optical frame using
        # the FC attitude + the fixed body->camera mount. The sign is irrelevant to
        # the cylinder fit; only the axis line matters.
        q = msg.orientation
        # Apply the inverse body->world quaternion (its conjugate) to world-down:
        #   down_body = R_body_to_world^-1 . down_world
        down_world = np.array([0.0, 0.0, -1.0])
        down_body = rotate_vector([-q.x, -q.y, -q.z, q.w], down_world)
        down_camera = self._R_body_to_camera @ down_body
        self._imu_axis = down_camera / np.linalg.norm(down_camera)

    def on_depth(self, msg):
        if self.frame_id is None:
            rospy.logwarn_throttle(5.0, "No camera_info received yet; skipping frame")
            return

        depth = self._depth_to_array(msg)
        if depth is None:
            return

        points = self._depth_to_points(depth)
        if points.shape[0] < self.min_inliers:
            rospy.logwarn_throttle(5.0, "Too few points after filtering (%d)",
                                   points.shape[0])
            self._publish_marker(action=Marker.DELETE)
            return

        points = self._cap_points(points)

        axis = self._imu_axis if self._imu_axis is not None else self.axis_prior
        center, n_inliers, extent = fit_cylinder(
            points, axis, self.radius, self.tolerance, self.iterations, self._rng)

        if (center is None or n_inliers < self.min_inliers
                or extent < self.min_extent):
            rospy.logwarn_throttle(5.0, "No pole detected (inliers=%d, extent=%.2f m)",
                                   n_inliers, extent)
            self._publish_marker(action=Marker.DELETE)
            return

        self._publish(msg.header.stamp, axis, center)

        if self.cloud_pub is not None:
            self._publish_cloud(msg.header.stamp, points)

    # -- pipeline helpers --------------------------------------------------- #

    def _depth_to_array(self, msg):
        # Convert a 16-bit mono depth image directly to numpy, no cv_bridge.
        if msg.encoding in ("mono16", "16UC1"):
            dtype, bpp = np.uint16, 2
        elif msg.encoding in ("32FC1",):
            dtype, bpp = np.float32, 4
        else:
            rospy.logerr_throttle(5.0, "Unsupported depth encoding: %s", msg.encoding)
            return None
        step = msg.step if msg.step else msg.width * bpp
        arr = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, step // bpp)[:, :msg.width]
        arr = arr.astype(np.float32)
        arr[arr == 0] = np.nan  # 0 mm = invalid depth
        return arr * self.depth_scale

    def _depth_to_points(self, depth):
        h, w = depth.shape
        fx, fy = self.fx, self.fy
        cx, cy = self.cx, self.cy

        v, u = np.mgrid[0:h:self.stride, 0:w:self.stride]
        z = depth[v, u]
        valid = np.isfinite(z) & (z >= self.depth_min) & (z <= self.depth_max)
        u, v, z = u[valid], v[valid], z[valid]

        x = (u - cx) / fx * z
        y = (v - cy) / fy * z
        return np.stack([x, y, z], axis=-1)

    def _cap_points(self, points):
        if points.shape[0] > self.max_points:
            idx = self._rng.choice(points.shape[0], self.max_points, replace=False)
            points = points[idx]
        return points

    # -- publishers ---------------------------------------------------------- #

    def _publish(self, stamp, axis, center):
        axis = canonical_axis(axis)
        # Closest point on the axis to the camera origin.
        pos = center - np.dot(center, axis) * axis
        q = quaternion_aligning_z_to(axis)

        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = self.frame_id
        pose.pose.position.x = pos[0]
        pose.pose.position.y = pos[1]
        pose.pose.position.z = pos[2]
        pose.pose.orientation.x = q[0]
        pose.pose.orientation.y = q[1]
        pose.pose.orientation.z = q[2]
        pose.pose.orientation.w = q[3]
        self.pose_pub.publish(pose)
        self._publish_alignment(stamp, pos)

        marker = Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = self.frame_id
        marker.ns = "pole"
        marker.id = 0
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD
        marker.pose = pose.pose
        marker.scale.x = 2.0 * self.radius
        marker.scale.y = 2.0 * self.radius
        marker.scale.z = self.pole_height
        marker.color.a = 1.0
        marker.color.r = 1.0
        marker.color.g = 0.6
        marker.color.b = 0.0
        self.marker_pub.publish(marker)

    def _publish_alignment(self, stamp, pos):
        # Normalised image-plane bearing of the pole centre + range, for visual
        # servoing: (x, y) == (0, 0) when the pole is centred in the frame.
        z = float(pos[2])
        align = PointStamped()
        align.header.stamp = stamp
        align.header.frame_id = self.frame_id
        align.point.x = float(pos[0]) / z if abs(z) > 1e-6 else 0.0
        align.point.y = float(pos[1]) / z if abs(z) > 1e-6 else 0.0
        align.point.z = z
        self.align_pub.publish(align)

    def _publish_marker(self, action=Marker.DELETE):
        marker = Marker()
        marker.header.stamp = rospy.Time.now()
        marker.header.frame_id = self.frame_id or ""
        marker.ns = "pole"
        marker.id = 0
        marker.action = action
        self.marker_pub.publish(marker)

    def _publish_cloud(self, stamp, points):
        cloud = point_cloud2.create_cloud_xyz32(
            Header(frame_id=self.frame_id, stamp=stamp), points.tolist())
        self.cloud_pub.publish(cloud)


def main():
    rospy.init_node("pole_detector")
    PoleDetectorNode()
    rospy.spin()


if __name__ == "__main__":
    main()
