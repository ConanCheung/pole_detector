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
