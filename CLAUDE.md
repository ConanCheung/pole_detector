# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

The perception component of an FYP quadrotor: a ROS 1 node that detects a 76 mm-diameter
vertical lighting column from a RealSense D435i depth stream and publishes its pose for the
flight controller.

## `pole_detector` package

Located at `catkin_ws/src/pole_detector/`. Pure-Python (`rospy` + `numpy`/`scipy`), no C++ build.

Per depth frame it:
1. Reconstructs a camera-frame point cloud from `/camera/depth/image_rect_raw` +
   `/camera/depth/camera_info` (`image_geometry.PinholeCameraModel`).
2. Crops by depth range, subsamples, and caps the point count.
3. Estimates surface normals via k-NN covariance PCA (`scipy.spatial.cKDTree`).
4. Fits a **known-radius (38 mm) cylinder** with RANSAC → pole axis + center.
5. Refits axis/center on the inliers for a low-noise estimate.
6. Publishes `geometry_msgs/PoseStamped` on `/pole/pose` and an RViz `Marker` on
   `/pole/marker` (optional debug `/pole/cloud`).

Tunables (radius, depth crop, RANSAC iterations/tolerance, …) live in `config/params.yaml`.

## Build and run (Jetson Xavier NX, ROS 1 Noetic)

```bash
source /opt/ros/noetic/setup.bash
cd ~/catkin_ws && catkin_make && source devel/setup.bash
roslaunch pole_detector pole_detector.launch   # starts realsense2_camera + the node
rostopic echo /pole/pose                        # pole pose in the camera depth optical frame
```

The `catkin_ws/src/pole_detector/` folder can be copied/symlinked into the Jetson's
`~/catkin_ws/src/` unchanged.

## Tests

The pure geometry code lives in `scripts/pole_geometry.py` (no ROS dependency) so it can
be unit-tested off-robot. Run with a Python that has numpy/scipy/pytest:

```bash
python -m pytest catkin_ws/src/pole_detector/test
```

## Key context

- Onboard stack is **ROS 1 Noetic / `catkin_make`**, not ROS 2 — perception must stay ROS 1 to
  avoid a ROS1↔ROS2 bridge into the flight controller. Treat any ROS 2 / `colcon build`
  references as superseded.
- Pose is emitted in the **camera depth optical frame**; conversion to body/NED for the flight
  controller is a later step.
