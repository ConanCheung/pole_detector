#!/usr/bin/env python3
"""
view_pole.py — live visualisation of the pole detector.

Renders the depth stream as a colour-mapped image and overlays the detected pole
axis (from /pole/pose) projected into the image, so you can see what the detector
is locking onto.

Usage (the detector must be running):

    source /opt/ros/noetic/setup.bash
    source ~/catkin_ws/install/setup.bash
    python3 view_pole.py                 # live window (needs a display / ssh -X / VNC)
    python3 view_pole.py --save ./frames # save PNG frames instead (headless)

Controls: 'q' or Esc to quit.

If no display is available (plain headless SSH), it automatically falls back to
saving PNG frames to ./pole_frames/.

Note: this tool uses OpenCV (cv2) purely for rendering. The detector node itself
does not depend on OpenCV.
"""

import argparse
import os

import cv2
import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image


class PoleViewer:
    def __init__(self, save_dir=None):
        self.frame_idx = 0

        # intrinsics, set from CameraInfo (same P/K logic as the node)
        self.fx = self.fy = self.cx = self.cy = None
        self.frame_id = None

        # latest pole pose (None == no detection)
        self.pole_pose = None

        # read the same params the detector uses (its private namespace)
        self.radius = float(rospy.get_param("/pole_detector/radius", 0.038))
        self.depth_min = float(rospy.get_param("/pole_detector/depth_min", 0.5))
        self.depth_max = float(rospy.get_param("/pole_detector/depth_max", 3.5))
        self.pole_height = float(rospy.get_param("/pole_detector/pole_height", 1.0))

        # display mode: explicit --save wins; otherwise live if DISPLAY is set,
        # else fall back to saving frames.
        self.save_dir = save_dir
        if save_dir is None and not os.environ.get("DISPLAY"):
            self.save_dir = self._make_save_dir()
            rospy.logwarn("No DISPLAY available; saving frames to %s", self.save_dir)

        rospy.Subscriber("/camera/depth/camera_info", CameraInfo, self.on_camera_info)
        rospy.Subscriber("/pole/pose", PoseStamped, self.on_pose)
        # depth drives the display loop; queue 1 to always show the latest frame
        rospy.Subscriber("/camera/depth/image_rect_raw", Image, self.on_depth,
                         queue_size=1)

    # -- callbacks ---------------------------------------------------------- #

    def on_camera_info(self, msg):
        if len(msg.P) == 12 and not all(v == 0 for v in msg.P):
            self.fx, self.fy = msg.P[0], msg.P[5]
            self.cx, self.cy = msg.P[2], msg.P[6]
        else:
            self.fx, self.fy = msg.K[0], msg.K[4]
            self.cx, self.cy = msg.K[2], msg.K[5]
        self.frame_id = msg.header.frame_id

    def on_pose(self, msg):
        self.pole_pose = msg.pose

    # -- depth decode ------------------------------------------------------- #

    @staticmethod
    def _depth_to_mm(msg):
        if msg.encoding in ("mono16", "16UC1"):
            dtype, bpp = np.uint16, 2
        elif msg.encoding in ("32FC1",):
            dtype, bpp, scale = np.float32, 4, 1000.0
            step = msg.step if msg.step else msg.width * bpp
            arr = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, step // bpp)[:, :msg.width]
            return arr * scale  # 32FC1 is already in metres
        else:
            return None
        step = msg.step if msg.step else msg.width * bpp
        arr = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, step // bpp)[:, :msg.width]
        return arr.astype(np.float32)

    # -- rendering ---------------------------------------------------------- #

    @staticmethod
    def _make_save_dir():
        d = os.path.join(os.getcwd(), "pole_frames")
        os.makedirs(d, exist_ok=True)
        return d

    def _write(self, vis):
        path = os.path.join(self.save_dir, "frame_%06d.png" % self.frame_idx)
        self.frame_idx += 1
        cv2.imwrite(path, vis)

    def on_depth(self, msg):
        mm = self._depth_to_mm(msg)
        if mm is None:
            rospy.logwarn_throttle(5.0, "Unsupported depth encoding: %s", msg.encoding)
            return

        # colour-map the depth, clipped to the detection range
        lo, hi = self.depth_min * 1000.0, self.depth_max * 1000.0
        norm = np.clip((mm - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        vis = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_VIRIDIS)

        if self.fx is not None and self.pole_pose is not None:
            self._draw_pole(vis)

        if self.fx is not None:
            self._draw_center_crosshair(vis)

        self._draw_status(vis)

        if self.save_dir is not None:
            self._write(vis)
            return

        try:
            cv2.imshow("pole_detector - depth + pole", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or Esc
                rospy.signal_shutdown("user quit")
        except cv2.error as e:
            rospy.logwarn("cv2.imshow failed (%s); falling back to saving frames", e)
            self.save_dir = self._make_save_dir()
            self._write(vis)

    def _project(self, pts):
        """Project (N,3) camera-frame points to (N,2) pixels; mask of z > 0."""
        z = pts[:, 2]
        ok = z > 1e-3
        zz = np.where(ok, z, 1.0)
        u = self.fx * pts[:, 0] / zz + self.cx
        v = self.fy * pts[:, 1] / zz + self.cy
        return np.stack([u, v], axis=-1), ok

    def _draw_pole(self, vis):
        p = self.pole_pose.position
        q = self.pole_pose.orientation
        centre = np.array([p.x, p.y, p.z], dtype=np.float64)

        # axis direction = rotate +Z by the pose quaternion
        axis = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply([0.0, 0.0, 1.0])
        axis /= np.linalg.norm(axis)

        # silhouette direction = perpendicular to both the axis and the view ray
        s = np.cross(axis, centre)
        sn = np.linalg.norm(s)
        s = np.array([1.0, 0.0, 0.0]) if sn < 1e-6 else s / sn

        t = np.linspace(-self.pole_height / 2.0, self.pole_height / 2.0, 40)
        axis_pts = centre[None, :] + np.outer(t, axis)
        lines = [
            (axis_pts + self.radius * s, (0, 140, 255), 1),   # edge 1
            (axis_pts - self.radius * s, (0, 140, 255), 1),   # edge 2
            (axis_pts, (0, 255, 0), 2),                        # centreline
        ]

        for pts, colour, thick in lines:
            pix, ok = self._project(pts)
            pts_i = pix[ok].astype(np.int32)
            if len(pts_i) >= 2:
                cv2.polylines(vis, [pts_i], False, colour, thick)

    def _draw_status(self, vis):
        detected = self.pole_pose is not None
        colour = (0, 255, 0) if detected else (0, 0, 255)
        cv2.putText(vis, "POLE DETECTED" if detected else "NO POLE",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2)
        if detected:
            p = self.pole_pose.position
            cv2.putText(vis, "xyz %.2f  %.2f  %.2f m" % (p.x, p.y, p.z),
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    def _draw_center_crosshair(self, vis):
        # Optical centre (u=cx, v=cy): the pole is "centred" when its axis sits here.
        cx, cy = int(round(self.cx)), int(round(self.cy))
        h, w = vis.shape[:2]
        if 0 <= cx < w and 0 <= cy < h:
            cv2.drawMarker(vis, (cx, cy), (255, 255, 255),
                           cv2.MARKER_CROSS, 20, 1)


def main():
    ap = argparse.ArgumentParser(description="Visualise the depth stream + detected pole.")
    ap.add_argument("--save", metavar="DIR", default=None,
                    help="save PNG frames to DIR instead of showing a window (headless)")
    args = ap.parse_args()

    if args.save:
        os.makedirs(args.save, exist_ok=True)

    rospy.init_node("pole_viewer", anonymous=True)
    viewer = PoleViewer(save_dir=args.save)  # noqa: F841 (held alive by subscribers)

    # Subscribers run in background threads; spin keeps the node alive.
    rospy.spin()


if __name__ == "__main__":
    main()
