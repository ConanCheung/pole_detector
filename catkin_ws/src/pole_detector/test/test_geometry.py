"""Unit tests for the pure geometry helpers in pole_geometry.py.

Run from anywhere with pytest (no ROS required):

    py -3.13 -m pytest catkin_ws/src/pole_detector/test
"""

import numpy as np
import pytest

from pole_geometry import (
    quaternion_aligning_z_to,
    canonical_axis,
    perp_basis,
    circle_center_candidates,
    radial_distances,
    fit_center_on_inliers,
    fit_cylinder,
    body_to_camera_matrix,
    rotate_vector,
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def rotate_vec(q, v):
    """Rotate vector `v` by quaternion `q = (x, y, z, w)`."""
    q = np.asarray(q, dtype=float)
    q /= np.linalg.norm(q)
    u, w = q[:3], q[3]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def make_cylinder(axis, center, radius, n=2000, noise=0.0, height=2.0, seed=0):
    """Synthetic cylinder: points on a radius-`radius` surface + radial normals."""
    rng = np.random.default_rng(seed)
    axis = axis / np.linalg.norm(axis)
    e1, e2 = perp_basis(axis)
    theta = rng.uniform(0.0, 2.0 * np.pi, n)
    t = rng.uniform(-height / 2.0, height / 2.0, n)
    radial = (np.cos(theta)[:, None] * e1 + np.sin(theta)[:, None] * e2)
    points = center + radius * radial + t[:, None] * axis
    if noise > 0.0:
        points += rng.normal(0.0, noise, points.shape)
    return points, radial  # radial is the exact (unit) outward normal


# --------------------------------------------------------------------------- #
# quaternion_aligning_z_to
# --------------------------------------------------------------------------- #

def test_quaternion_identity_for_plus_z():
    q = quaternion_aligning_z_to(np.array([0.0, 0.0, 1.0]))
    assert np.allclose(q, [0.0, 0.0, 0.0, 1.0], atol=1e-9)


def test_quaternion_180_about_x_for_minus_z():
    q = quaternion_aligning_z_to(np.array([0.0, 0.0, -1.0]))
    assert np.allclose(q, [1.0, 0.0, 0.0, 0.0], atol=1e-9)


@pytest.mark.parametrize("v", [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, -1.0],
    [1.0, 2.0, 3.0],
    [-0.4, 0.7, -0.6],
])
def test_quaternion_rotates_z_onto_v(v):
    v = np.array(v, dtype=float)
    q = quaternion_aligning_z_to(v)
    # Unit quaternion.
    assert np.isclose(np.linalg.norm(q), 1.0, atol=1e-9)
    # Applying it to +Z lands on the unit vector along `v`.
    rotated = rotate_vec(q, np.array([0.0, 0.0, 1.0]))
    assert np.allclose(rotated, v / np.linalg.norm(v), atol=1e-9)


# --------------------------------------------------------------------------- #
# canonical_axis
# --------------------------------------------------------------------------- #

def test_canonical_axis_first_nonzero_positive():
    assert np.allclose(canonical_axis(np.array([-1.0, 0.0, 0.0])), [1.0, 0.0, 0.0])
    assert np.allclose(canonical_axis(np.array([0.0, -2.0, 0.0])), [0.0, 2.0, 0.0])
    assert np.allclose(canonical_axis(np.array([0.0, 0.0, 3.0])), [0.0, 0.0, 3.0])
    assert np.allclose(canonical_axis(np.array([1.0, -5.0, 2.0])), [1.0, -5.0, 2.0])


# --------------------------------------------------------------------------- #
# perp_basis
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("axis", [
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.3, 0.9, 0.2],
])
def test_perp_basis_is_orthonormal_and_perpendicular(axis):
    axis = np.array(axis, dtype=float)
    e1, e2 = perp_basis(axis)
    assert np.isclose(np.linalg.norm(e1), 1.0, atol=1e-9)
    assert np.isclose(np.linalg.norm(e2), 1.0, atol=1e-9)
    assert np.isclose(np.dot(e1, e2), 0.0, atol=1e-9)
    assert np.isclose(np.dot(e1, axis), 0.0, atol=1e-9)
    assert np.isclose(np.dot(e2, axis), 0.0, atol=1e-9)


# --------------------------------------------------------------------------- #
# circle_center_candidates
# --------------------------------------------------------------------------- #

def test_circle_center_candidates_contains_true_center():
    axis = np.array([0.0, 0.0, 1.0])
    radius = 1.0
    q1 = np.array([1.0, 0.0, 0.0])
    q2 = np.array([0.0, 1.0, 0.0])
    cands = circle_center_candidates(q1, q2, axis, radius)
    assert len(cands) == 2
    # True circle center (0,0,0) must be one of the two candidates.
    assert any(np.allclose(c, [0.0, 0.0, 0.0], atol=1e-9) for c in cands)
    # Both candidates are distance `radius` from each point.
    for c in cands:
        assert np.isclose(np.linalg.norm(c - q1), radius, atol=1e-9)
        assert np.isclose(np.linalg.norm(c - q2), radius, atol=1e-9)


def test_circle_center_candidates_degenerate():
    axis = np.array([0.0, 0.0, 1.0])
    radius = 1.0
    # Coincident points (chord length 0).
    assert circle_center_candidates(np.zeros(3), np.zeros(3), axis, radius) == []
    # Points too far apart (chord length > 2 * radius).
    assert circle_center_candidates(
        np.array([-3.0, 0.0, 0.0]), np.array([3.0, 0.0, 0.0]), axis, radius) == []


# --------------------------------------------------------------------------- #
# radial_distances
# --------------------------------------------------------------------------- #

def test_radial_distances():
    axis = np.array([0.0, 0.0, 1.0])
    center = np.array([0.1, -0.2, 0.0])
    radius = 0.5
    # A point on the cylinder surface, offset along the axis by some height.
    points = np.array([
        center + [radius, 0.0, 1.5],
        center + [0.0, radius, -0.7],
        center + [-radius, 0.0, 0.0],
    ])
    d = radial_distances(points, axis, center)
    assert np.allclose(d, radius, atol=1e-9)


# --------------------------------------------------------------------------- #
# fit_center_on_inliers
# --------------------------------------------------------------------------- #

def test_fit_center_on_inliers_recovers_center():
    axis = np.array([0.0, 0.0, 1.0])
    radius = 0.038
    true_center = np.array([0.1, -0.2, 0.0])
    rng = np.random.default_rng(1)
    theta = rng.uniform(0.0, 2.0 * np.pi, 500)
    t = rng.uniform(-1.0, 1.0, 500)
    points = np.stack([
        true_center[0] + radius * np.cos(theta),
        true_center[1] + radius * np.sin(theta),
        t,
    ], axis=-1)
    center = fit_center_on_inliers(points, axis, radius)
    # The z component is irrelevant (points are projected onto the perp plane).
    assert np.allclose(center[:2], true_center[:2], atol=1e-9)


# --------------------------------------------------------------------------- #
# fit_cylinder (fixed axis, known radius)
# --------------------------------------------------------------------------- #

def test_fit_cylinder_too_few_points():
    rng = np.random.default_rng(0)
    center, n_inliers, extent = fit_cylinder(
        np.zeros((3, 3)), np.array([0.0, 0.0, 1.0]), 0.038, 0.005, 10, rng)
    assert center is None and n_inliers == 0 and extent == 0.0


def test_fit_cylinder_recovers_center():
    axis = np.array([0.0, 0.0, 1.0])
    radius = 0.038
    e1, e2 = perp_basis(axis)
    true_center = 0.4 * e1 - 0.15 * e2
    points, _ = make_cylinder(axis, true_center, radius, n=2000,
                              noise=0.001, seed=7)

    center, n_inliers, extent = fit_cylinder(
        points, axis, radius, tolerance=0.005, iterations=500,
        rng=np.random.default_rng(0))

    assert center is not None
    assert np.linalg.norm(center - true_center) < 0.005
    assert n_inliers > 0.9 * points.shape[0]
    # make_cylinder default height=2.0 -> inliers span ~2 m along the axis.
    assert extent > 1.5


def test_fit_cylinder_with_background_clutter():
    axis = np.array([0.0, 0.0, 1.0])
    radius = 0.038
    e1, e2 = perp_basis(axis)
    true_center = 0.3 * e1 + 0.2 * e2
    pole, _ = make_cylinder(axis, true_center, radius, n=1500,
                            noise=0.001, seed=5)
    rng = np.random.default_rng(11)
    clutter = rng.uniform(-1.0, 1.0, (1500, 3))
    points = np.vstack([pole, clutter])

    center, n_inliers, extent = fit_cylinder(
        points, axis, radius, tolerance=0.005, iterations=1000,
        rng=np.random.default_rng(0))

    assert center is not None
    assert np.linalg.norm(center - true_center) < 0.005
    assert n_inliers > 0.8 * pole.shape[0]


def test_fit_cylinder_rejects_flat_ring():
    # Points on a circle at a single height fit the radius but have ~zero
    # vertical extent, so the extent gate must reject them.
    axis = np.array([0.0, 0.0, 1.0])
    radius = 0.038
    rng = np.random.default_rng(3)
    theta = rng.uniform(0.0, 2.0 * np.pi, 500)
    points = np.stack([radius * np.cos(theta), radius * np.sin(theta),
                       np.zeros(500)], axis=-1)

    center, n_inliers, extent = fit_cylinder(
        points, axis, radius, tolerance=0.005, iterations=200,
        rng=np.random.default_rng(0))

    assert n_inliers > 400      # it does fit the circle...
    assert extent < 0.02        # ...but the extent gate rejects it


# --------------------------------------------------------------------------- #
# body_to_camera_matrix
# --------------------------------------------------------------------------- #

def test_body_to_camera_matrix_level_maps_axes():
    R = body_to_camera_matrix(0.0)
    # body forward -> camera +Z (optical axis)
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-9)
    # body down -> camera +Y (down)
    assert np.allclose(R @ np.array([0.0, 0.0, -1.0]), [0.0, 1.0, 0.0], atol=1e-9)


def test_body_to_camera_matrix_pitch_down():
    # 90 deg down: camera looks straight down, so body "down" -> camera +Z.
    R = body_to_camera_matrix(90.0)
    assert np.allclose(R @ np.array([0.0, 0.0, -1.0]), [0.0, 0.0, 1.0], atol=1e-6)


def test_body_to_camera_matrix_is_orthonormal():
    for pitch in (0.0, 15.0, -20.0, 90.0):
        R = body_to_camera_matrix(pitch)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)


def test_rotate_vector_rotates_z_to_v():
    v = np.array([0.0, 1.0, 0.0])
    q = quaternion_aligning_z_to(v)
    assert np.allclose(rotate_vector(q, np.array([0.0, 0.0, 1.0])), v, atol=1e-9)


def test_rotate_vector_conjugate_is_inverse():
    v = np.array([0.3, -0.5, 0.8])
    v = v / np.linalg.norm(v)
    q = quaternion_aligning_z_to(v)
    conj = np.array([-q[0], -q[1], -q[2], q[3]])
    assert np.allclose(rotate_vector(conj, v), [0.0, 0.0, 1.0], atol=1e-9)
