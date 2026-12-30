# Build process & pipeline internals

This document records two things that are not obvious from the code alone: how the
package must be **built** on the Jetson, and how the **detection pipeline** works after a
refactor removed all OpenCV dependencies from the node. It also documents the exact
output to expect.

---

## 1. Build process

### 1.1 `catkin_make install` is required (not `catkin_make`)

`catkin_ws/src/pole_detector/CMakeLists.txt` uses standard CMake install rules:

```cmake
install(PROGRAMS
  scripts/pole_detector_node.py
  scripts/pole_geometry.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
install(DIRECTORY launch config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
```

Standard `install(PROGRAMS …)` / `install(DIRECTORY …)` rules only place files in the
**install** space — they take effect when you run `catkin_make install`. (The
catkin-specific `catkin_install_python(…)` macro would additionally wire up the devel
space, but this package deliberately does not use it.)

So the working build is:

```bash
source /opt/ros/noetic/setup.bash
cd ~/catkin_ws
catkin_make install
source ~/catkin_ws/install/setup.bash     # NOTE: install/, not devel/
```

Source `install/setup.bash` (not `devel/setup.bash`) in **every** terminal you launch from
— that is what puts the installed node, launch files and params on the ROS package path.

### 1.2 Adding the package later needs a clean reconfigure

`catkin_make` caches the list of packages it found in `src/` the first time it configures.
If you symlink `pole_detector` into `src/` *after* the first `catkin_make`, the new package
can be silently ignored. Force a clean rebuild:

```bash
cd ~/catkin_ws
rm -rf build devel install
catkin_make install
```

### 1.3 The symlink must actually resolve

If the package is symlinked into `~/catkin_ws/src/`, a dangling link makes catkin find
zero packages. Verify it resolves to a real `package.xml` before building:

```bash
readlink -f ~/catkin_ws/src/pole_detector     # must print a real path
ls ~/catkin_ws/src/pole_detector/package.xml  # must list a real file
rospack find pole_detector                     # after sourcing, prints the package path
```

---

## 2. Why OpenCV was removed from the node

The node originally used `cv_bridge` (to convert the depth `Image` into a numpy array)
and `image_geometry` (to read the camera intrinsics). Both link against OpenCV.

On the Jetson Xavier NX, JetPack ships its own OpenCV **4.5.4**, while
`ros-noetic-cv-bridge` is compiled against Ubuntu's OpenCV **4.2.0**. The two installs
coexist (`dpkg -l | grep libopencv` shows both), and importing `cv_bridge` crashes the
node with:

```
SystemError: initialization of cv_bridge_boost raised unreported exception
```

Rather than rebuild `cv_bridge` against JetPack's OpenCV (fragile and system-wide), the
node was changed to drop OpenCV entirely. Both library calls were trivial, so they are
replaced with pure numpy:

| Old (OpenCV) | New (numpy only) |
| --- | --- |
| `bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")` | `np.frombuffer(msg.data, dtype=np.uint16).reshape(h, step//2)[:, :w]` |
| `camera_model.fx() / fy() / cx() / cy()` | `P[0] / P[5] / P[2] / P[6]` from `CameraInfo` (fallback `K[0] / K[4] / K[2] / K[5]`) |

The depth image is `Z16` (16-bit mm), so the `frombuffer` decode is exact. The intrinsics
come straight from the `CameraInfo` message: the rectified projection matrix `P`
(`[fx, 0, cx, 0; 0, fy, cy, 0; 0, 0, 1, 0]`) is used when present, falling back to the raw
matrix `K` otherwise — identical to what `image_geometry` does internally.

The node now depends only on `rospy`, `numpy` and `scipy`. OpenCV (`cv2`) is used **only**
by the optional visualiser (`scripts/view_pole.py`), never by the detector itself.

---

## 3. Detection pipeline

Per depth frame (see `scripts/pole_detector_node.py`):

1. **Decode** — `np.frombuffer` unpacks the 16-bit depth image into a float array in
   **metres** (`depth_scale = 0.001`); `0` mm (no return) becomes `NaN`.
2. **Unproject** — every valid, strided pixel `(u, v)` is back-projected through the
   pinhole model into a camera-frame 3D point:

   ```
   x = (u − cx) / fx · z
   y = (v − cy) / fy · z
   ```

3. **Filter** — points outside `[depth_min, depth_max]` are dropped; if more than
   `max_points` remain they are randomly subsampled.
4. **Normals** — per-point surface normals from k-NN covariance PCA (`cKDTree`,
   `normal_k` neighbours). The smallest eigenvector of each local covariance is the
   surface normal, oriented toward the camera.
5. **RANSAC fit (known radius)** — `fit_known_radius_cylinder`:
   - two sampled surface normals → candidate axis via their cross product;
   - two sampled surface points, projected into the plane perpendicular to that axis →
     up to two candidate centres (`circle_center_candidates`), each at distance `radius`
     from both points;
   - the axis/centre pair with the most points whose radial distance
     `‖(p − centre) × axis‖` is within `inlier_tolerance` of `radius` wins.
6. **Refit** — on the inliers: axis = smallest eigenvector of the normal covariance matrix;
   centre = least-squares circle fit (`fit_center_on_inliers`). This gives a low-noise
   final estimate.
7. **Gate** — if inliers `< min_inliers`, the frame is rejected (marker deleted, no pose).
8. **Publish** — the axis/centre become a `PoseStamped` (`/pole/pose`) and a cylinder
   `Marker` (`/pole/marker`); optionally the filtered cloud (`/pole/cloud`).

---

## 4. Expected output

### 4.1 `/pole/pose` (`geometry_msgs/PoseStamped`)

- `header.frame_id` — the depth **optical** frame (e.g. `camera_depth_optical_frame`).
- `pose.position` — the point on the pole **axis** closest to the camera origin
  (`‖position‖` ≈ range to the pole; for a vertical pole this is roughly the horizontal
  offset plus forward distance — height is *not* estimated).
- `pose.orientation` — the unit quaternion that rotates `+Z` onto the detected axis. The
  axis is canonicalised (first non-zero component made positive), so up/down is not
  resolved against gravity.

Illustrative `rostopic echo /pole/pose` (exact numbers depend on the pole's position and
orientation relative to the camera):

```yaml
header:
  seq: 1171
  stamp:
    secs: 1798616296
    nsecs: 823000000
  frame_id: "camera_depth_optical_frame"
pose:
  position:
    x: 0.081
    y: -0.034
    z: 1.420
  orientation:
    x: 0.7071
    y: 0.0
    z: 0.0
    w: 0.7071
```

(Here `w ≈ x ≈ 0.7071` is a ~90° rotation mapping `+Z` onto a vertical axis — a pole that
is vertical in the camera frame. For other orientations the quaternion differs.)

### 4.2 `/pole/marker` (`visualization_msgs/Marker`)

A `CYLINDER` marker (ns `pole`, id `0`) with radius `2·radius`, height `pole_height`,
orange (`r=1.0, g=0.6, b=0.0, a=1.0`), placed at the same pose. View it in RViz.

### 4.3 When no pole is visible

- The marker is published with `action = DELETE` (it disappears in RViz).
- No `PoseStamped` is emitted.
- The node logs a throttled warning, e.g.:
  - `Too few points after filtering (N)`
  - `No pole detected (inliers=N)`

### 4.4 Verifying live

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/install/setup.bash
rostopic echo /pole/pose
```

Messages stream while the column is in view; they stop (and the marker deletes) when it is
not. To see the depth stream with the detected pole drawn on it, use the visualiser:

```bash
python3 ~/pole_detector/catkin_ws/src/pole_detector/scripts/view_pole.py
```
