"""Tests for the torch-free skin measures."""

import subprocess
import sys

import numpy as np
import pytest

from metacompskin.maya_rig_builder import CompressedSkin
from metacompskin.shear_free import nearest_rotation_scale
from metacompskin.skin_measures import shear_free_loss, weight_roughness

# A 3x3 grid of vertices, four quads; vertex 4 is the centre.
_GRID_QUADS = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]])
# A fan of four triangles around vertex 0.
_FAN_TRIANGLES = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]])


def _two_joints(first: np.ndarray) -> np.ndarray:
    return np.stack([first, 1.0 - first], axis=1)  # (N, 2)


class TestWeightRoughness:
    def test_constant_weights_are_smooth(self):
        weights = np.full((9, 2), 0.5)

        roughness = weight_roughness(weights, _GRID_QUADS)

        assert roughness.rms == 0.0
        assert roughness.lagging_vertices == 0
        assert roughness.laplacian_energy == 0.0

    def test_a_dip_in_a_quad_patch(self):
        first = np.ones(9)
        first[4] = 0.5  # the centre stays behind its neighbours
        weights = _two_joints(first)

        roughness = weight_roughness(weights, _GRID_QUADS, patch=0.5)

        # First joint: centre 0.5 below its 8 neighbours; corners 1/6 above
        # (neighbours 1, 1, 0.5); edges 0.1 above (1, 1, 1, 1, 0.5).
        # The second joint's neighbour means are all below 0.5: outside.
        expected = np.sqrt((0.5**2 + 4 * (1 / 6) ** 2 + 4 * 0.1**2) / 9)
        assert roughness.rms == pytest.approx(expected)
        assert roughness.lagging_vertices == 1

    def test_a_dip_in_a_triangle_fan(self):
        first = np.ones(5)
        first[0] = 0.0
        weights = _two_joints(first)

        roughness = weight_roughness(weights, _FAN_TRIANGLES, patch=0.5)

        # Centre 1 below its rim; each rim vertex 1/3 above (neighbours 0, 1, 1).
        assert roughness.rms == pytest.approx(np.sqrt((1 + 4 / 9) / 5))
        # The centre lags on the first joint; each rim vertex lags 1/3 on the
        # second, whose weight drops from 1 to 0 in a single ring.
        assert roughness.lagging_vertices == 5
        # Both joints have the same squared dips: (1 + 4/9) / 5 each.
        assert roughness.laplacian_energy == pytest.approx(2 * (1 + 4 / 9) / 5)

    def test_small_dips_do_not_lag(self):
        first = np.ones(9)
        first[4] = 0.9

        roughness = weight_roughness(_two_joints(first), _GRID_QUADS)

        assert roughness.rms > 0.0
        assert roughness.lagging_vertices == 0

    def test_rejects_weights_that_do_not_match_the_mesh(self):
        with pytest.raises(ValueError, match="vertices"):
            weight_roughness(np.ones((8, 1)), _GRID_QUADS)


_HEAD_OFFSET = np.array([0.0, 150.0, 0.0])  # the head sits well off the origin


def _one_joint_skin(changes: list[np.ndarray]) -> tuple[CompressedSkin, np.ndarray]:
    """The 3x3 grid fully weighted to one joint at its centre vertex.

    Stored as the solver writes it: the rest centred, the joint in the model's
    own space, one shape per 3x4 change acting on the centred rest.

    Returns:
        The skin and the model's own (uncentred) rest vertices.
    """
    xs, ys = np.meshgrid(np.arange(3.0), np.arange(3.0))
    model_rest = np.stack([xs.ravel(), ys.ravel(), np.zeros(9)], axis=1) + _HEAD_OFFSET
    rest_xform = np.eye(3, 4)[None].copy()
    rest_xform[0, :, 3] = model_rest[4]
    shape_xform = np.concatenate(changes, axis=0)  # (3S, 4): S blocks for P = 1
    skin = CompressedSkin(
        rest=model_rest - model_rest.mean(axis=0),
        quads=_GRID_QUADS,
        weights=np.ones((9, 1)),
        rest_xform=rest_xform,
        shape_xform=shape_xform,
    )
    return skin, model_rest


def _change(linear: np.ndarray, translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    """The 3x4 delta N for a joint that maps to ``linear`` and moves by ``translation``."""
    return np.c_[linear - np.eye(3), translation]


class TestShearFreeLoss:
    def test_rotations_scales_and_translations_lose_nothing(self):
        turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        skin, model_rest = _one_joint_skin(
            [_change(turn, (0.5, 0.0, 0.0)), _change(np.diag([1.5, 0.5, 1.0]))]
        )

        loss = shear_free_loss(skin, model_rest)

        np.testing.assert_allclose(loss.worst, 0.0, atol=1e-9)

    def test_a_shear_loses_what_its_nearest_rotation_and_scale_cannot_play(self):
        sheared = np.eye(3)
        sheared[0, 1] = 0.4
        skin, model_rest = _one_joint_skin([_change(sheared)])
        rotation, scale = nearest_rotation_scale(sheared)
        played = rotation * scale  # the joint keeps its position, so the
        offsets = model_rest - model_rest[4]  # difference acts about the joint

        loss = shear_free_loss(skin, model_rest)

        expected = np.linalg.norm(offsets @ (sheared - played).T, axis=1).max()
        assert loss.worst == pytest.approx([expected])

    def test_motion_is_each_shapes_largest_displacement(self):
        skin, model_rest = _one_joint_skin(
            [_change(np.eye(3), (0.0, 0.3, 0.0)), _change(np.diag([2.0, 1.0, 1.0]))]
        )

        loss = shear_free_loss(skin, model_rest)

        # Shapes act on the centred rest: doubling x moves the edge columns by 1.
        np.testing.assert_allclose(loss.motion, [0.3, 1.0])

    def test_rejects_a_model_rest_that_does_not_match(self):
        skin, model_rest = _one_joint_skin([_change(np.eye(3))])

        with pytest.raises(ValueError, match="vertex"):
            shear_free_loss(skin, model_rest[:8])

    def test_results_compare_by_identity_without_raising(self):
        skin, model_rest = _one_joint_skin([_change(np.eye(3))])
        loss = shear_free_loss(skin, model_rest)

        assert loss != shear_free_loss(skin, model_rest)
        assert len({loss, loss}) == 1


def test_the_measures_need_numpy_only():
    """Maya's Python gets the package without its dependencies, numpy aside."""
    script = (
        "import sys; sys.modules['scipy'] = None; sys.modules['torch'] = None; "
        "from metacompskin.skin_measures import shear_free_loss, weight_roughness"
    )

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
