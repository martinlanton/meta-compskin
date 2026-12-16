"""Tests for the nearest shear-free transforms: translate, rotate and scale only."""

import numpy as np
import pytest

from metacompskin.shear_free import nearest_rotation_scale, without_shear


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    skew = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew


def _error(linear, rotation, scale) -> np.ndarray:
    return np.linalg.norm(linear - rotation * scale[..., None, :], axis=(-2, -1))


class TestNearestRotationScale:
    @pytest.mark.parametrize(
        "scale", [[1.2, 0.8, 1.0], [-1.0, 1.0, 1.0], [0.9, -1.3, 1.1]]
    )
    def test_a_rotation_times_a_scale_round_trips(self, scale):
        linear = _rotation(np.array([1.0, 2.0, 0.5]), 0.7) * np.array(scale)

        rotation, fitted = nearest_rotation_scale(linear)

        np.testing.assert_allclose(rotation * fitted[None, :], linear, atol=1e-9)

    def test_fits_a_shear_closer_than_dropping_it(self):
        shear = 0.4
        linear = np.eye(3)
        linear[0, 1] = shear  # dropping the shear leaves the identity, off by 0.4

        rotation, scale = nearest_rotation_scale(linear)

        assert _error(linear, rotation, scale) < 0.9 * shear

    def test_rotations_are_proper(self):
        linear = np.random.default_rng(3).normal(size=(50, 3, 3))  # half mirrored

        rotation, _ = nearest_rotation_scale(linear)

        np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-9)
        np.testing.assert_allclose(
            rotation @ rotation.transpose(0, 2, 1),
            np.tile(np.eye(3), (50, 1, 1)),
            atol=1e-9,
        )

    def test_no_worse_than_the_polar_rotation_with_its_scale(self):
        linear = np.random.default_rng(4).normal(size=(50, 3, 3))
        left, _, right_t = np.linalg.svd(linear)
        polar = left @ right_t  # may be improper; its diagonal scale is a valid start
        polar_scale = np.einsum("nji,nji->ni", polar, linear)

        rotation, scale = nearest_rotation_scale(linear)

        assert (
            _error(linear, rotation, scale) <= _error(linear, polar, polar_scale) + 1e-9
        ).all()

    def test_keeps_the_leading_axes(self):
        linear = np.tile(np.eye(3), (2, 4, 1, 1))

        rotation, scale = nearest_rotation_scale(linear)

        assert rotation.shape == (2, 4, 3, 3)
        assert scale.shape == (2, 4, 3)


class TestWithoutShear:
    def test_keeps_the_translation_and_the_last_row(self):
        matrix = np.eye(4)
        matrix[:3, :3] = [[1.0, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        matrix[:3, 3] = [1.0, 2.0, 3.0]

        result = without_shear(matrix[None])[0]

        np.testing.assert_array_equal(result[:3, 3], matrix[:3, 3])
        np.testing.assert_array_equal(result[3], [0.0, 0.0, 0.0, 1.0])

    def test_leaves_a_shear_free_matrix_unchanged(self):
        matrix = np.eye(4)
        matrix[:3, :3] = _rotation(np.array([0.0, 1.0, 1.0]), -1.1) * [0.5, 1.5, 1.0]
        matrix[:3, 3] = [0.1, 0.2, 0.3]

        np.testing.assert_allclose(without_shear(matrix), matrix, atol=1e-9)

    def test_the_result_is_a_rotation_times_an_axis_scale(self):
        matrices = np.tile(np.eye(4), (20, 1, 1))
        matrices[:, :3, :] = np.random.default_rng(5).normal(size=(20, 3, 4))

        linear = without_shear(matrices)[:, :3, :3]

        gram = linear.transpose(0, 2, 1) @ linear  # D R^T R D = D^2: diagonal
        off_diagonal = gram - np.einsum("nii->ni", gram)[:, :, None] * np.eye(3)
        np.testing.assert_allclose(off_diagonal, 0.0, atol=1e-9)
