#!/usr/bin/env python3
"""
pole_geometry.py

Pure geometry helpers for the pole detector: quaternion construction, perp-basis
construction, known-radius circle/cylinder fitting (RANSAC + refit).

This module deliberately has NO ROS dependency (only numpy/scipy) so it can be
imported and unit-tested on any machine, including off-robot development boxes.
"""

import numpy as np
from scipy.optimize import least_squares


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


def rotate_vector(q, v):
    """Rotate vector `v` by the unit quaternion `q = (x, y, z, w)`."""
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    u, w = q[:3], q[3]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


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


def fit_cylinder(points, axis, radius, tolerance, iterations, rng):
    """
    RANSAC a cylinder of KNOWN radius and FIXED axis direction `axis` (unit
    vector). Only the axis *position* is estimated — a 2D known-radius circle in
    the plane perpendicular to `axis` — which is far more robust for thin,
    near-vertical poles than estimating the full axis from surface normals.

    Returns `(center, n_inliers, extent)`:
      - `center` is a point on the axis in the plane through the origin
        perpendicular to `axis` (i.e. the closest point on the axis to the
        origin);
      - `extent` is the inlier spread along the axis in metres (a small extent
        indicates a flat ring/blob rather than a tall pole).
    Returns `(None, 0, 0.0)` on failure.
    """
    axis = axis / np.linalg.norm(axis)
    n = points.shape[0]
    if n < 4:
        return None, 0, 0.0

    best_center = None
    best_count = 0

    for _ in range(iterations):
        i, j = rng.integers(0, n, size=2)
        if i == j:
            continue
        # Project the two sampled points onto the plane through the origin that is
        # perpendicular to the (fixed) axis; then solve for the circle centres.
        q1 = points[i] - np.dot(points[i], axis) * axis
        q2 = points[j] - np.dot(points[j], axis) * axis

        for center in circle_center_candidates(q1, q2, axis, radius):
            count = int(np.sum(np.abs(radial_distances(points, axis, center)
                                      - radius) <= tolerance))
            if count > best_count:
                best_count = count
                best_center = center

    if best_center is None:
        return None, 0, 0.0

    # Refit the centre on the inliers for a low-noise estimate.
    d = radial_distances(points, axis, best_center)
    inl = np.abs(d - radius) <= tolerance
    if inl.sum() >= 4:
        center = fit_center_on_inliers(points[inl], axis, radius)
    else:
        center = best_center

    # Final inlier set, count, and extent (spread along the axis).
    d = radial_distances(points, axis, center)
    inl = np.abs(d - radius) <= tolerance
    count = int(inl.sum())
    if count >= 2:
        proj = points[inl] @ axis
        extent = float(proj.max() - proj.min())
    else:
        extent = 0.0

    return center, count, extent


def body_to_camera_matrix(pitch_deg):
    """Fixed FC-body -> camera-optical rotation.

    FC/body frame (ENU, MAVROS): +X forward, +Y left, +Z up.
    Camera optical frame:        +Z forward, +X right, +Y down.
    `pitch_deg` tilts the camera down from body-forward (positive = looking down).

    Returns a 3x3 matrix mapping body vectors to camera vectors (v_cam = R @ v_body).
    """
    r0 = np.array([[0.0, -1.0, 0.0],
                   [0.0, 0.0, -1.0],
                   [1.0, 0.0, 0.0]])
    c = np.cos(np.deg2rad(pitch_deg))
    s = np.sin(np.deg2rad(pitch_deg))
    r_pitch = np.array([[1.0, 0.0, 0.0],
                        [0.0, c, -s],
                        [0.0, s, c]])
    return r_pitch @ r0
