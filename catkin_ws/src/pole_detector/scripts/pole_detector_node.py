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

from sensor_msgs.msg import Image, CameraInfo, PointCloud2
from sensor_msgs import point_cloud2
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker
from std_msgs.msg import Header
from cv_bridge import CvBridge
from image_geometry import PinholeCameraModel
from scipy.spatial import cKDTree
from scipy.optimize import least_squares


# --------------------------------------------------------------------------- #
# Pure geometry helpers (kept module-level so they are easy to unit-test)
# --------------------------------------------------------------------------- #

def quaternion_aligning_z_to(v):
    """Return (x, y, z, w) quaternion rotating the +Z unit vector onto unit `v`."""
    z = np.array([0.0, 0.0, 1.0])
    v = v / np.linalg.norm(v)
    dot = float(np.dot(z, v))
    if dot > 0.999999:
        return np.array([0.0, 0.0, 0.0, 1.0])
    if dot < -0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0])  # 180 deg about X
    axis = np.cross(z, v)
    q = np.array([axis[0], axis[1], axis[2], 1.0 + dot])
    return q / np.linalg.norm(q)


def canonical_axis(axis):
    """Flip `axis` to a deterministic orientation (first nonzero component > 0)."""
    for i in range(3):
        if abs(axis[i]) > 1e-6:
            if axis[i] < 0:
                axis = -axis
            break
    return axis


def perp_basis(axis):
    """Return an orthonormal (e1, e2) basis for the plane perpendicular to `axis`."""
    axis = axis / np.linalg.norm(axis)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(axis, ref)) > 0.9:
        ref = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(axis, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    return e1, e2


def circle_center_candidates(q1, q2, axis, radius):
    """
    Given two points q1, q2 lying in the plane perpendicular to `axis`, return the
    (up to two) points in that plane at distance `radius` from both. These are the
    candidate axis positions for a known-radius cylinder.
    """
    d = np.linalg.norm(q2 - q1)
    if d < 1e-9 or d > 2.0 * radius + 1e-6:
        return []
    mid = (q1 + q2) / 2.0
    h = np.sqrt(max(radius * radius - (d / 2.0) ** 2, 0.0))
    v = (q2 - q1) / d
    w = np.cross(axis, v)  # in-plane, perpendicular to the q1->q2 chord
    return [mid + h * w, mid - h * w]


def radial_distances(points, axis, center):
    """Perpendicular distance of each point to the axis line (center, axis)."""
    return np.linalg.norm(np.cross(points - center, axis), axis=1)


def fit_center_on_inliers(points, axis, radius):
    """Least-squares circle-center fit (known radius) in the plane perp to `axis`."""
    e1, e2 = perp_basis(axis)
    q = np.stack([points @ e1, points @ e2], axis=-1)  # (n, 2)

    def residual(c2):
        return np.linalg.norm(q - c2, axis=1) - radius

    c0 = q.mean(axis=0)
    res = least_squares(residual, c0, method="lm")
    c2 = res.x
    return c2[0] * e1 + c2[1] * e2


def fit_known_radius_cylinder(points, normals, radius, tolerance, iterations, rng):
    """
    RANSAC a cylinder of KNOWN radius. Returns (axis, center, n_inliers) or
    (None, None, 0). `axis` is a unit direction vector; `center` is a point on
    the axis (in the plane through the origin perpendicular to `axis`).
    """
    n = points.shape[0]
    if n < 4:
        return None, None, 0

    best_axis = None
    best_center = None
    best_count = 0

    for _ in range(iterations):
        i, j = rng.integers(0, n, size=2)
        if i == j:
            continue
        # A cylinder axis is orthogonal to every surface normal, so two normals
        # determine the axis direction (cross product).
        axis = np.cross(normals[i], normals[j])
        na = np.linalg.norm(axis)
        if na < 1e-6:
            continue  # (near-)parallel normals carry no axis information
        axis = axis / na

        p1, p2 = points[i], points[j]
        # Project the two surface points onto the plane through the origin
        # perpendicular to the axis.
        q1 = p1 - np.dot(p1, axis) * axis
        q2 = p2 - np.dot(p2, axis) * axis

        for center in circle_center_candidates(q1, q2, axis, radius):
            count = int(np.sum(np.abs(radial_distances(points, axis, center)
                                      - radius) <= tolerance))
            if count > best_count:
                best_count = count
                best_axis = axis
                best_center = center

    if best_axis is None:
        return None, None, 0

    # ---- Refit on inliers for a low-noise final estimate ----
    d = radial_distances(points, best_axis, best_center)
    inl = np.abs(d - radius) <= tolerance
    if inl.sum() >= 4:
        inlier_points = points[inl]
        inlier_normals = normals[inl]

        # Axis = direction of least normal variance (smallest eigenvector of
        # the normal covariance matrix).
        cov = inlier_normals.T @ inlier_normals / inlier_normals.shape[0]
        _, eigvecs = np.linalg.eigh(cov)
        axis = eigvecs[:, 0]
        axis = axis / np.linalg.norm(axis)

        center = fit_center_on_inliers(inlier_points, axis, radius)

        count = int(np.sum(np.abs(radial_distances(points, axis, center)
                                  - radius) <= tolerance))

    return axis, center, count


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
        self.normal_k = int(rospy.get_param("~normal_k", 20))
        self.iterations = int(rospy.get_param("~ransac_iterations", 200))
        self.tolerance = float(rospy.get_param("~inlier_tolerance", 0.005))
        self.min_inliers = int(rospy.get_param("~min_inliers", 200))
        self.pole_height = float(rospy.get_param("~pole_height", 1.0))
        self.publish_cloud = bool(rospy.get_param("~publish_cloud", False))

        self.bridge = CvBridge()
        self.camera_model = PinholeCameraModel()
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

        # --- publishers ---
        self.pose_pub = rospy.Publisher("/pole/pose", PoseStamped, queue_size=5)
        self.marker_pub = rospy.Publisher("/pole/marker", Marker, queue_size=5)
        self.cloud_pub = (rospy.Publisher("/pole/cloud", PointCloud2, queue_size=1)
                          if self.publish_cloud else None)

        rospy.loginfo("pole_detector started (radius=%.3f m, depth %.1f-%.1f m)",
                      self.radius, self.depth_min, self.depth_max)

    # -- callbacks ---------------------------------------------------------- #

    def on_camera_info(self, msg):
        self.camera_model.fromCameraInfo(msg)
        self.frame_id = msg.header.frame_id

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
        normals = self._estimate_normals(points)

        axis, center, n_inliers = fit_known_radius_cylinder(
            points, normals, self.radius, self.tolerance, self.iterations, self._rng)

        if axis is None or n_inliers < self.min_inliers:
            rospy.logwarn_throttle(5.0, "No pole detected (inliers=%d)",
                                   n_inliers if axis is not None else 0)
            self._publish_marker(action=Marker.DELETE)
            return

        self._publish(msg.header.stamp, axis, center)

        if self.cloud_pub is not None:
            self._publish_cloud(msg.header.stamp, points)

    # -- pipeline helpers --------------------------------------------------- #

    def _depth_to_array(self, msg):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        except Exception as e:  # noqa: BLE001
            rospy.logerr_throttle(5.0, "cv_bridge conversion failed: %s", e)
            return None
        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        arr[arr == 0] = np.nan  # 0 mm = invalid depth
        return arr * self.depth_scale

    def _depth_to_points(self, depth):
        h, w = depth.shape
        fx, fy = self.camera_model.fx(), self.camera_model.fy()
        cx, cy = self.camera_model.cx(), self.camera_model.cy()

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

    def _estimate_normals(self, points):
        n = points.shape[0]
        k = min(self.normal_k, n - 1)
        tree = cKDTree(points)
        _, idx = tree.query(points, k=k + 1)
        neighbors = points[idx[:, 1:]]  # drop the point itself

        diffs = neighbors - points[:, None, :]  # (n, k, 3)
        cov = np.einsum("nki,nkj->nij", diffs, diffs) / k
        _, eigvecs = np.linalg.eigh(cov)  # (n, 3, 3)
        normals = eigvecs[:, :, 0]        # smallest eigenvalue = surface normal

        # Orient normals toward the camera origin (outward from the surface).
        flip = np.sum(normals * (-points), axis=1) < 0
        normals[flip] *= -1
        return normals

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
