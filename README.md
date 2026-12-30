# pole_detector

ROS 1 (Noetic) node that detects a **76 mm-diameter vertical lighting column** from a
RealSense D435i depth stream and publishes its pose. It is the perception component of
an FYP quadrotor: the published pose is consumed downstream by the flight controller.

## What it does

Per depth frame the node:

1. Reconstructs a camera-frame point cloud from `/camera/depth/image_rect_raw` +
   `/camera/depth/camera_info` (intrinsics read directly from the `CameraInfo`).
2. Crops by depth range, subsamples, and caps the point count.
3. Fits a **known-radius (38 mm) cylinder with a fixed vertical axis** (`fit_cylinder`) —
   a 2D circle RANSAC that recovers only the axis position (no tilt, no normals).
4. Gates the fit on inlier count and **vertical extent** (rejects false positives).
5. Publishes `geometry_msgs/PoseStamped` on `/pole/pose`, a centring signal on
   `/pole/alignment`, and an RViz `Marker` on `/pole/marker` (optional debug `/pole/cloud`).

Pose is emitted in the **camera depth optical frame**; conversion to body/NED for the
flight controller is a later step.

## Dataflow

```text
/camera/depth/camera_info  ── latched ──▶  PinholeCameraModel (intrinsics) + frame_id
/camera/depth/image_rect_raw ── per frame ──▶  [pipeline below] ──▶  /pole/pose
                                                                    /pole/marker
                                                                    /pole/cloud (optional)
```

The depth image drives the loop. `camera_info` is latched by `realsense2_camera`, so it
arrives once and the calibrated `PinholeCameraModel` (and its `frame_id`) is cached; the
node skips depth frames until that model is available.

Per depth frame:

| Step | What happens |
| ---- | ------------ |
| 1. Decode | `numpy.frombuffer` decodes the 16-bit image (mm) to a float array in **meters** (`depth_scale = 0.001`); `0` mm is treated as invalid (NaN). |
| 2. Unproject | Each valid, strided pixel is back-projected through the pinhole model into a 3D point `(x, y, z)` in the camera frame: `x = (u−cx)/fx·z`, `y = (v−cy)/fy·z`. |
| 3. Filter | Points are cropped to `[depth_min, depth_max]`, then randomly capped to `max_points`. |
| 4. Fit | `fit_cylinder` RANSACs a **known-radius** circle with the axis **fixed** to `axis_prior` (vertical): two points → up to two centres; the most inliers within `inlier_tolerance` wins, then the centre is refit. |
| 5. Gate | Reject if inliers `< min_inliers` **or** the inlier spread along the axis `< min_extent` (marker deleted, no pose). |
| 6. Publish | A `PoseStamped` (`/pole/pose`), a centring signal (`/pole/alignment`), and an RViz cylinder `Marker` (`/pole/marker`) are emitted (optionally the filtered cloud). |

## Pose output & coordinate frame

`/pole/pose` is a `geometry_msgs/PoseStamped` whose `header.frame_id` is the depth
camera's **optical frame** (taken from `camera_info`, typically
`camera_depth_optical_frame`).

- **Position** — the point on the pole **axis** closest to the camera origin. Because it
  is the closest point, the position vector is orthogonal to the axis; it encodes the
  lateral offset *and* range to the pole (for a vertical pole this is essentially the
  horizontal offset plus forward distance — the pole's height is not estimated).
- **Orientation** — the unit quaternion that rotates `+Z` onto the detected pole axis.
  The axis is canonicalised (first non-zero component made positive) so the published
  orientation is deterministic, but this means "up" vs "down" is **not** resolved
  against gravity/world.

The pose is **relative to the camera, not absolute**: coordinates are expressed in the
camera's optical frame at the instant of the depth frame, so the same physical pole
yields a different pose as the drone moves. It is also a *line* estimate — the pole is
modelled as an infinite known-radius cylinder, so only its axis (direction + offset) is
localised; the top/base endpoints and vertical extent are not (`pole_height` only scales
the RViz marker). Converting to an absolute body/NED pose requires composing this with
the camera's own pose (tf / onboard odometry) — a later step in the FYP pipeline.

## Requirements

- ROS 1 Noetic (target platform: Jetson Xavier NX)
- Python 3 with `rospy`, `numpy`, `scipy` (OpenCV `cv2` only for the optional visualiser)
- `realsense2_camera`

## Build & run

```bash
source /opt/ros/noetic/setup.bash
cd ~/catkin_ws && catkin_make install && source install/setup.bash
roslaunch pole_detector pole_detector.launch   # starts realsense2_camera + the node
rostopic echo /pole/pose                        # pole pose in the camera depth optical frame
```

The `catkin_ws/src/pole_detector/` folder can be copied/symlinked into the Jetson's
`~/catkin_ws/src/` unchanged.

## Topics

| Topic                          | Type                        | Direction   | Description                              |
| ------------------------------ | --------------------------- | ----------- | ---------------------------------------- |
| `/camera/depth/image_rect_raw` | `sensor_msgs/Image`         | subscribed  | 16-bit depth in mm                       |
| `/camera/depth/camera_info`    | `sensor_msgs/CameraInfo`    | subscribed  | camera intrinsics (latched)              |
| `/pole/pose`                   | `geometry_msgs/PoseStamped` | published   | detected pole pose                       |
| `/pole/alignment`              | `geometry_msgs/PointStamped`| published   | centring signal (x/y = normalised bearing, z = range) |
| `/pole/marker`                 | `visualization_msgs/Marker` | published   | RViz cylinder marker                     |
| `/pole/cloud`                  | `sensor_msgs/PointCloud2`   | published   | filtered point cloud (optional, debug)   |

## Parameters

Configured in `config/params.yaml` (loaded via `<rosparam>` in the launch file).

| Parameter           | Default | Description                                        |
| ------------------- | ------- | -------------------------------------------------- |
| `radius`            | `0.038` | pole radius in meters (76 mm diameter)             |
| `depth_min`         | `0.3`   | near depth crop, meters                            |
| `depth_max`         | `3.5`   | far depth crop, meters                             |
| `depth_scale`       | `0.001` | depth units → meters (D435i publishes mm)          |
| `subsample_stride`  | `2`     | take every Nth pixel along each axis               |
| `max_points`        | `50000` | cap on point count (random subsample if exceeded)  |
| `axis_prior`        | `[0,1,0]`| assumed vertical ("down") in camera frame (level-drone prior) |
| `min_extent`        | `0.3`   | meters; min inlier spread along the axis (rejects flat rings) |
| `ransac_iterations` | `200`   | RANSAC attempts per depth frame                    |
| `inlier_tolerance`  | `0.005` | meters; radial inlier band around the known radius |
| `min_inliers`       | `200`   | minimum inliers required to accept a cylinder fit  |
| `pole_height`       | `1.0`   | meters; marker visualization height along the axis |
| `publish_cloud`     | `false` | also republish the filtered point cloud (debug)    |

## Testing

The pure geometry code lives in `scripts/pole_geometry.py` (no ROS dependency) so it can
be unit-tested off-robot with plain numpy/scipy/pytest:

```bash
python -m pytest catkin_ws/src/pole_detector/test
```

## Visualisation

A standalone viewer (`scripts/view_pole.py`) renders the depth stream as a colour-mapped
image and overlays the detected pole axis (projected from `/pole/pose`). It uses OpenCV
(`cv2`) only for display — the detector node itself does not depend on OpenCV.

```bash
source ~/catkin_ws/install/setup.bash
python3 catkin_ws/src/pole_detector/scripts/view_pole.py             # live window
python3 catkin_ws/src/pole_detector/scripts/view_pole.py --save DIR  # headless: save PNGs
```

See [docs/PIPELINE.md](docs/PIPELINE.md) for the build-process details, the rationale for
the OpenCV removal, and the full pipeline / expected-output reference.

## License

[MIT](LICENSE)
