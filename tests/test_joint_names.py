"""Tests for carrying the rig's joint names from the export into the compressed archive."""

import numpy as np
import pytest
from conftest import make_grid_model, write_model_npz

from metacompskin.cli import main
from metacompskin.maya_exporter import short_node_names
from metacompskin.model_fit import SYNTHETIC_ROOT_NAME, CompressedSkinningSolver

_NAMES = ["C_jaw", "L_lip", "R_lip", "L_brow", "R_brow", "C_chin"]
_FAST = ["--iterations", "200", "--total-nnz-b-rt", "100", "--max-influences", "2"]


def _joint_matrices(n_joints: int = 6) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(5.0), np.arange(5.0))
    points = np.stack([xs.ravel(), ys.ravel(), np.zeros(25)], axis=1)[::4][:n_joints]
    matrices = np.tile(np.eye(4), (n_joints, 1, 1))
    matrices[:, :3, 3] = points
    return matrices


def _solver(**settings) -> CompressedSkinningSolver:
    return CompressedSkinningSolver(
        model_data=make_grid_model(),
        iterations=200,
        rest_joint_matrices=_joint_matrices(),
        max_influences=2,
        total_nnz_B_rt=60,
        **settings,
    )


class TestShortNodeNames:
    def test_drops_the_dag_path_and_the_namespace(self):
        names = short_node_names(
            ["|face_GRP|C_jaw", "rig:L_lip", "|rig:face|rig:R_lip", "C_chin"]
        )

        assert names == ["C_jaw", "L_lip", "R_lip", "C_chin"]


class TestSolverJointNames:
    def test_names_need_joint_matrices(self):
        with pytest.raises(ValueError, match="rest_joint_matrices"):
            CompressedSkinningSolver(
                model_data=make_grid_model(), number_of_bones=6, joint_names=_NAMES
            )

    def test_names_need_one_entry_per_joint(self):
        with pytest.raises(ValueError, match="one name per joint"):
            _solver(joint_names=_NAMES[:-1])

    def test_run_names_every_bone_with_the_synthetic_root_last(self, tmp_path):
        output = tmp_path / "named.npz"

        _solver(joint_names=_NAMES).run(output)

        assert np.load(output)["jointNames"].tolist() == [*_NAMES, SYNTHETIC_ROOT_NAME]

    def test_a_supplied_root_joint_keeps_its_own_name(self, tmp_path):
        output = tmp_path / "named.npz"

        _solver(joint_names=_NAMES, root_joint=0).run(output)

        assert np.load(output)["jointNames"].tolist() == _NAMES


class TestCliJointNames:
    def _model(self, tmp_path):
        return write_model_npz(
            tmp_path / "grid.npz",
            make_grid_model(),
            rest_joint_matrices=_joint_matrices(),
            joint_names=np.array(_NAMES),
        )

    def test_names_in_the_model_file_reach_the_archive(self, tmp_path):
        output = tmp_path / "out.npz"

        main([str(self._model(tmp_path)), str(output), *_FAST])

        assert np.load(output)["jointNames"].tolist() == [*_NAMES, SYNTHETIC_ROOT_NAME]

    def test_ignoring_the_joint_matrices_leaves_the_names_out(self, tmp_path):
        output = tmp_path / "out.npz"

        main(
            [
                str(self._model(tmp_path)),
                str(output),
                *_FAST,
                "--ignore-joint-matrices",
                "--number-of-bones",
                "6",
            ]
        )

        assert "jointNames" not in np.load(output).files
