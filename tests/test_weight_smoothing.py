"""Tests for weight smoothing: a Laplacian penalty on each joint's weights.

The alpha Laplacian smooths the shapes' motion, never the weights, so
neighbouring vertices can carry quite different weights and still reproduce
every shape. Weight smoothing penalises those dips, so a joint moved alone
moves its patch evenly.
"""

import numpy as np
import pytest
import torch
from conftest import make_grid_model

from metacompskin.cli import _compressor_settings as compressor_settings
from metacompskin.cli import build_parser
from metacompskin.model_data import BlendshapeModelData
from metacompskin.model_fit import CompressedSkinningSolver
from metacompskin.skin_measures import weight_roughness

_FAST = {"iterations": 200, "total_nnz_B_rt": 60, "max_influences": 2}


def _grid_joints(n_joints: int = 6) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(5.0), np.arange(5.0))
    points = np.stack([xs.ravel(), ys.ravel(), np.zeros(25)], axis=1)[::4][:n_joints]
    matrices = np.tile(np.eye(4), (n_joints, 1, 1))
    matrices[:, :3, 3] = points
    return matrices


def _with_still_row(model: BlendshapeModelData) -> BlendshapeModelData:
    deltas = model.deltas.copy()
    deltas[:, 20:, :] = 0.0  # the last row of the grid never moves
    return BlendshapeModelData(
        model_name=model.model_name,
        deltas=deltas,
        rest_verts=model.rest_verts,
        rest_faces=model.rest_faces,
        inbetween_info=model.inbetween_info,
        combination_info=model.combination_info,
        alpha=model.alpha,
    )


def _solver(model=None, **settings) -> CompressedSkinningSolver:
    return CompressedSkinningSolver(
        model_data=model or make_grid_model(),
        rest_joint_matrices=_grid_joints(),
        **{**_FAST, **settings},
    )


def _weights(tmp_path, name, **settings) -> np.ndarray:
    output = tmp_path / f"{name}.npz"
    _solver(**settings).run(output)
    return np.load(output)["weights"]


class TestWeightSmoothing:
    def test_off_by_default(self, tmp_path):
        np.testing.assert_array_equal(
            _weights(tmp_path, "default"),
            _weights(tmp_path, "off", weight_smoothing=0.0),
        )

    def test_smooths_the_weights(self, tmp_path):
        faces = make_grid_model().rest_faces
        free = weight_roughness(_weights(tmp_path, "free"), faces)

        smooth = weight_roughness(
            _weights(tmp_path, "smooth", weight_smoothing=10.0), faces
        )

        # Two influences per vertex cap how smooth the grid can get: about half.
        assert smooth.laplacian_energy < 0.6 * free.laplacian_energy

    @pytest.mark.parametrize("strength", [-1.0, float("nan"), float("inf")])
    def test_must_be_a_finite_non_negative_number(self, strength):
        with pytest.raises(ValueError, match="weight_smoothing"):
            _solver(weight_smoothing=strength)

    def test_counts_pinned_vertices_with_their_root_weight(self, tmp_path):
        model = _with_still_row(make_grid_model())
        solver = _solver(model, weight_smoothing=2.0)
        output = tmp_path / "pinned.npz"
        solver.run(output)
        weights = np.load(output)["weights"]  # (N, P'), pinned rows on the root
        moving = np.flatnonzero(~solver.still_vertex_mask)

        term = solver._weight_smoothness_term(
            torch.tensor(weights[moving].T, device=solver.device)
        )

        energy = weight_roughness(weights, model.rest_faces).laplacian_energy
        mean_squared_motion = np.mean(np.square(model.deltas, dtype=np.float64))
        assert term.item() == pytest.approx(
            2.0 * mean_squared_motion * energy, rel=1e-5
        )

    def test_does_not_depend_on_the_weights_scale(self, tmp_path):
        """Raw weights in the warm-up must not shrink to dodge the penalty."""
        solver = _solver(weight_smoothing=1.0, still_vertices="none")
        output = tmp_path / "scaled.npz"
        solver.run(output)
        weights = torch.tensor(np.load(output)["weights"].T, device=solver.device)

        unit = solver._weight_smoothness_term(weights)
        shrunk = solver._weight_smoothness_term(0.25 * weights)

        assert shrunk.item() == pytest.approx(unit.item(), rel=1e-5)


class TestCommandLine:
    def test_passes_weight_smoothing_to_the_solver(self):
        args = build_parser().parse_args(
            ["in.npz", "out.npz", "--weight-smoothing", "0.5"]
        )

        assert compressor_settings(args)["weight_smoothing"] == 0.5

    def test_leaves_the_solver_default_when_not_given(self):
        settings = compressor_settings(build_parser().parse_args(["in.npz", "out.npz"]))

        assert "weight_smoothing" not in settings
