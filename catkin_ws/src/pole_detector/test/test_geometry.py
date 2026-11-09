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
    fit_known_radius_cylinder,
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
# fit_known_radius_cylinder
# --------------------------------------------------------------------------- #

def test_fit_cylinder_too_few_points():
    rng = np.random.default_rng(0)
    axis, center, n_inliers = fit_known_radius_cylinder(
        np.zeros((3, 3)), np.zeros((3, 3)), 0.038, 0.005, 10, rng)
    assert axis is None and center is None and n_inliers == 0


@pytest.mark.parametrize("axis", [
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.3, 0.9, 0.2],
])
def test_fit_cylinder_recovers_axis_and_center(axis):
    axis = np.array(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    radius = 0.038
    # True center is chosen in the plane perpendicular to the axis, so the
    # returned "center" (a point on the axis closest to the origin) equals it.
    e1, e2 = perp_basis(axis)
    true_center = 0.5 * e1 - 0.3 * e2
    points, normals = make_cylinder(axis, true_center, radius, n=2000,
                                    noise=0.001, seed=3)

    fit_axis, fit_center, n_inliers = fit_known_radius_cylinder(
        points, normals, radius, tolerance=0.005, iterations=500,
        rng=np.random.default_rng(0))

    assert fit_axis is not None
    assert np.isclose(np.linalg.norm(fit_axis), 1.0, atol=1e-9)
    # Axis recovered up to sign.
    assert np.isclose(abs(np.dot(fit_axis, axis)), 1.0, atol=1e-3)
    # Center recovered within a few mm.
    assert np.linalg.norm(fit_center - true_center) < 0.005
    # Almost all points are inliers of the known radius.
    assert n_inliers > 0.9 * points.shape[0]
