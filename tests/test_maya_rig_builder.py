"""Unit tests for the torch-free math behind the Maya rig builder.

These tests do not need Maya. They cover loading the compressed archive,
slicing it into per-(shape, joint) blocks, recovering the centring offset
from a mesh placed anywhere in a scene, and the per-frame joint world
matrices that a Maya skin cluster needs to reproduce the compressed skinning.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from metacompskin.maya_rig_builder import (
    CompressedSkin,
    build_skinned_rig,
    frame_joint_matrices,
    joint_bind_matrices,
    joint_key_matrices,
    joint_node_names,
    resolve_joint_names,
    rest_to_scene_matrix,
    shape_frames,
    validate_shape_names,
    weighted_joint_centroids,
)

_N_VERTS = 6
_N_SHAPES = 2
_N_BONES = 3


def _translation(offset) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, 3] = offset
    return matrix


def _make_compressed_skin(seed: int = 0) -> CompressedSkin:
    rng = np.random.default_rng(seed)
    rest = rng.normal(size=(_N_VERTS, 3)).astype(np.float32)
    rest -= rest.mean(axis=0)
    weights = rng.random((_N_VERTS, _N_BONES))
    weights[:, 2] = 0.0  # keep at most two influences per vertex
    weights /= weights.sum(axis=1, keepdims=True)
    return CompressedSkin(
        rest=rest,
        quads=np.array([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=np.int32),
        weights=weights.astype(np.float32),
        rest_xform=np.array([np.eye(3, 4)] * _N_BONES, dtype=np.float32),
        shape_xform=(0.1 * rng.normal(size=(3 * _N_SHAPES, 4 * _N_BONES))).astype(
            np.float32
        ),
    )


def _write_npz(path: Path, skin: CompressedSkin, **extra) -> Path:
    np.savez(
        path,
        rest=skin.rest,
        quads=skin.quads,
        weights=skin.weights,
        restXform=skin.rest_xform,
        shapeXform=skin.shape_xform,
        **extra,
    )
    return path


class TestCompressedSkin:
    def test_from_npz_exposes_dimensions_of_the_archive(self, tmp_path):
        path = _write_npz(tmp_path / "skin.npz", _make_compressed_skin())

        skin = CompressedSkin.from_npz(path)

        assert skin.n_vertices == _N_VERTS
        assert skin.n_shapes == _N_SHAPES
        assert skin.n_bones == _N_BONES
        assert skin.max_influences == 2

    def test_from_npz_rejects_archive_missing_a_required_key(self, tmp_path):
        path = tmp_path / "broken.npz"
        np.savez(path, rest=np.zeros((2, 3)))

        with pytest.raises(ValueError, match="shapeXform"):
            CompressedSkin.from_npz(path)

    def test_from_npz_reads_the_joint_names_the_archive_carries(self, tmp_path):
        names = np.array(["L_brow", "R_brow", "compskin_root_influence"])
        path = _write_npz(
            tmp_path / "skin.npz", _make_compressed_skin(), jointNames=names
        )

        skin = CompressedSkin.from_npz(path)

        assert skin.joint_names == ("L_brow", "R_brow", "compskin_root_influence")

    def test_an_archive_without_joint_names_has_none(self, tmp_path):
        path = _write_npz(tmp_path / "skin.npz", _make_compressed_skin())

        skin = CompressedSkin.from_npz(path)

        assert skin.joint_names == ()

    def test_delta_transforms_slices_shape_xform_into_blocks(self):
        skin = _make_compressed_skin()
        block = skin.shape_xform[3:6, 8:12]  # shape 1, joint 2

        deltas = skin.delta_transforms()

        assert deltas.shape == (_N_SHAPES, _N_BONES, 3, 4)
        np.testing.assert_array_equal(deltas[1, 2], block)

    def test_bind_matrices_promote_rest_xform_to_homogeneous(self):
        skin = _make_compressed_skin()
        skin.rest_xform[1, :, 3] = [1.0, 2.0, 3.0]

        bind = skin.bind_matrices()

        assert bind.shape == (_N_BONES, 4, 4)
        np.testing.assert_array_equal(bind[1], _translation([1.0, 2.0, 3.0]))
        np.testing.assert_array_equal(bind[:, 3], [[0, 0, 0, 1]] * _N_BONES)


class TestRestToSceneMatrix:
    def test_recovers_translation_of_a_mesh_moved_off_the_origin(self):
        skin = _make_compressed_skin()
        offset = np.array([10.0, -2.0, 4.0])
        mesh_points = skin.rest.astype(np.float64) + offset

        matrix = rest_to_scene_matrix(mesh_points, skin.rest, np.eye(4))

        np.testing.assert_allclose(matrix, _translation(offset), atol=1e-6)

    def test_includes_the_mesh_world_matrix(self):
        skin = _make_compressed_skin()
        offset = np.array([1.0, 1.0, 1.0])
        world = np.diag([2.0, 2.0, 2.0, 1.0])
        mesh_points = skin.rest.astype(np.float64) + offset

        matrix = rest_to_scene_matrix(mesh_points, skin.rest, world)

        np.testing.assert_allclose(matrix, world @ _translation(offset), atol=1e-6)

    def test_rejects_a_mesh_with_a_different_vertex_count(self):
        skin = _make_compressed_skin()

        with pytest.raises(ValueError, match="vertex count"):
            rest_to_scene_matrix(skin.rest[:-1], skin.rest, np.eye(4))

    def test_rejects_a_mesh_whose_vertex_order_differs(self):
        skin = _make_compressed_skin()
        reordered = skin.rest[::-1].astype(np.float64)

        with pytest.raises(ValueError, match="vertex order"):
            rest_to_scene_matrix(reordered, skin.rest, np.eye(4))


class TestFrameJointMatrices:
    def test_first_frame_is_the_bind_pose(self):
        skin = _make_compressed_skin()
        bind = skin.bind_matrices()
        bind[0] = _translation([5.0, 0.0, 0.0])

        frames = frame_joint_matrices(
            skin.delta_transforms(), bind, _translation([1.0, 2.0, 3.0])
        )

        assert frames.shape == (_N_SHAPES + 1, _N_BONES, 4, 4)
        np.testing.assert_allclose(frames[0], bind)

    def test_frames_reproduce_reference_skinning_in_scene_space(self):
        skin = _make_compressed_skin()
        bind = skin.bind_matrices()
        bind[1] = _translation([0.0, 3.0, 0.0])
        rest_to_scene = _translation([10.0, -2.0, 4.0])
        rest_to_scene[:3, :3] = np.diag([1.0, 2.0, 1.0])
        rest_homog = np.c_[skin.rest, np.ones(_N_VERTS)]  # (N, 4)
        deltas = skin.delta_transforms()

        frames = frame_joint_matrices(deltas, bind, rest_to_scene)

        for shape in range(_N_SHAPES):
            # Reference: Equation 7 skinning on the centred rest, then to scene.
            per_bone = np.eye(3, 4) + deltas[shape]  # (P, 3, 4)
            centred = np.einsum("ip,pcd,id->ic", skin.weights, per_bone, rest_homog)
            expected = (rest_to_scene @ np.c_[centred, np.ones(_N_VERTS)].T).T[:, :3]
            # Maya: skinned = sum_j w_ij * (bindPreMatrix_j * world_j) * scene point.
            scene_points = (rest_to_scene @ rest_homog.T).T  # (N, 4)
            skin_matrices = frames[shape + 1] @ np.linalg.inv(bind)  # (P, 4, 4)
            actual = np.einsum(
                "ip,pcd,id->ic", skin.weights, skin_matrices, scene_points
            )[:, :3]
            np.testing.assert_allclose(actual, expected, atol=1e-5)


class TestValidateShapeNames:
    def test_generates_placeholder_names_when_none_are_given(self):
        names = validate_shape_names(None, 3)

        assert names == ["shape_000", "shape_001", "shape_002"]

    def test_returns_the_given_names_as_strings(self):
        names = validate_shape_names(np.array(["jawOpen", "smile"]), 2)

        assert names == ["jawOpen", "smile"]

    def test_rejects_a_name_count_that_differs_from_the_archive(self):
        with pytest.raises(ValueError, match="2 shape names"):
            validate_shape_names(["jawOpen", "smile"], 3)


class TestJointNodeNames:
    def test_numbers_the_joints_after_the_prefix_when_no_names_are_given(self):
        joints, drivers = joint_node_names(None, 2, "rig")

        assert joints == ["rig_joint_000", "rig_joint_001"]
        assert drivers == ["rig_joint_000_driver", "rig_joint_001_driver"]

    def test_gives_each_joint_its_name_and_its_driver_that_name_plus_driver(self):
        joints, drivers = joint_node_names(["L_brow", "R_brow"], 2, "rig")

        assert joints == ["L_brow", "R_brow"]
        assert drivers == ["L_brow_driver", "R_brow_driver"]

    def test_rejects_a_name_count_that_differs_from_the_bones(self):
        with pytest.raises(ValueError, match="2 joint names"):
            joint_node_names(["L_brow", "R_brow"], 3, "rig")

    def test_rejects_a_repeated_name(self):
        with pytest.raises(ValueError, match="L_brow"):
            joint_node_names(["L_brow", "L_brow"], 2, "rig")

    @pytest.mark.parametrize(
        "bad", ["face:L_brow", "L brow", "1_brow", "", "head|L_brow"]
    )
    def test_rejects_a_name_maya_cannot_give_a_node(self, bad):
        with pytest.raises(ValueError, match="not a valid Maya node name"):
            joint_node_names(["C_head", bad], 2, "rig")

    def test_rejects_a_name_that_another_joints_driver_takes(self):
        with pytest.raises(ValueError, match="L_brow_driver"):
            joint_node_names(["L_brow", "L_brow_driver"], 2, "rig")

    @pytest.mark.parametrize("own", ["rig_root", "rig_skinned", "rig_skinCluster"])
    def test_rejects_a_name_the_builder_gives_one_of_its_own_nodes(self, own):
        with pytest.raises(ValueError, match=own):
            joint_node_names(["C_head", own], 2, "rig")


class TestResolveJointNames:
    _STORED = ("L_brow", "R_brow", "compskin_root_influence")

    def test_stored_gives_the_names_the_archive_carries(self):
        skin = replace(_make_compressed_skin(), joint_names=self._STORED)

        names = resolve_joint_names("stored", skin)

        assert names == list(self._STORED)

    def test_stored_numbers_the_joints_of_an_archive_without_names(self):
        names = resolve_joint_names("stored", _make_compressed_skin())

        assert names is None

    def test_numbered_numbers_the_joints_even_with_stored_names(self):
        skin = replace(_make_compressed_skin(), joint_names=self._STORED)

        names = resolve_joint_names("numbered", skin)

        assert names is None

    def test_a_list_of_names_is_used_as_given(self):
        skin = replace(_make_compressed_skin(), joint_names=self._STORED)

        names = resolve_joint_names(("C_head", "L_eye", "R_eye"), skin)

        assert names == ["C_head", "L_eye", "R_eye"]

    def test_rejects_any_other_word(self):
        with pytest.raises(ValueError, match="'stored', 'numbered'"):
            resolve_joint_names("original", _make_compressed_skin())


class TestJointPlacement:
    def test_archive_with_only_identity_matrices_has_no_joint_placement(self):
        skin = _make_compressed_skin()

        assert skin.has_joint_placement is False

    def test_archive_with_a_non_identity_matrix_has_joint_placement(self):
        skin = _make_compressed_skin()
        skin.rest_xform[1, :, 3] = [1.0, 2.0, 3.0]

        assert skin.has_joint_placement is True

    def test_weighted_centroids_average_the_vertices_each_joint_influences(self):
        points = np.array([[0, 0, 0], [2, 0, 0], [0, 4, 0], [0, 0, 6]], dtype=float)
        weights = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 0.5], [0.0, 0.5]])

        centroids = weighted_joint_centroids(weights, points)

        np.testing.assert_allclose(centroids, [[1, 0, 0], [0, 2, 3]])

    def test_weighted_centroids_fall_back_to_the_mesh_centre_for_unused_joints(self):
        points = np.array([[0, 0, 0], [2, 0, 0], [0, 4, 0], [0, 0, 6]], dtype=float)
        weights = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])

        centroids = weighted_joint_centroids(weights, points)

        np.testing.assert_allclose(centroids[1], points.mean(axis=0))

    def test_bind_matrices_use_the_provided_joint_matrices_when_present(self):
        skin = _make_compressed_skin()
        skin.rest_xform[:, :, 3] = [[1.0, 2.0, 3.0]] * _N_BONES

        bind = joint_bind_matrices(skin, _translation([10.0, 0.0, 0.0]))

        np.testing.assert_array_equal(bind, skin.bind_matrices())

    def test_bind_matrices_sit_at_scene_space_centroids_without_placement(self):
        skin = _make_compressed_skin()
        rest_to_scene = _translation([10.0, -2.0, 4.0])
        rest_to_scene[:3, :3] = np.diag([1.0, 2.0, 1.0])
        scene_points = skin.rest @ rest_to_scene[:3, :3].T + rest_to_scene[:3, 3]

        bind = joint_bind_matrices(skin, rest_to_scene)

        expected = weighted_joint_centroids(skin.weights, scene_points)
        np.testing.assert_allclose(bind[:, :3, 3], expected, atol=1e-6)
        np.testing.assert_allclose(bind[:, :3, :3], [np.eye(3)] * _N_BONES)


class TestShapeFrames:
    def test_one_shape_per_frame_after_the_neutral_frame_by_default(self):
        assert shape_frames(3) == [1, 2, 3]

    def test_a_frame_step_spaces_the_keyed_poses(self):
        assert shape_frames(3, frame_step=2) == [2, 4, 6]

    def test_returning_to_neutral_puts_a_neutral_pose_between_shapes(self):
        assert shape_frames(3, frame_step=2, return_to_neutral=True) == [2, 6, 10]

    def test_rejects_a_frame_step_below_one(self):
        with pytest.raises(ValueError, match="frame_step"):
            shape_frames(3, frame_step=0)


class TestJointKeyMatrices:
    """Every frame between two keyed poses gets the joints' exact blend of the two."""

    @staticmethod
    def _poses() -> np.ndarray:
        rng = np.random.default_rng(3)
        return rng.normal(
            size=(_N_SHAPES + 1, _N_BONES, 4, 4)
        )  # neutral, then each shape

    def test_keyed_poses_keep_their_own_matrices(self):
        poses = self._poses()
        keys = dict(joint_key_matrices(poses, frame_step=2, interpolation="spline"))
        assert np.allclose(keys[0], poses[0]) and np.allclose(keys[2], poses[1])
        assert np.allclose(keys[4], poses[2])

    def test_a_spline_in_between_frame_is_the_halfway_blend(self):
        poses = self._poses()
        keys = dict(
            joint_key_matrices(
                poses, frame_step=2, interpolation="spline", return_to_neutral=True
            )
        )
        assert np.allclose(keys[1], 0.5 * (poses[0] + poses[1]))
        assert np.allclose(keys[3], 0.5 * (poses[1] + poses[0]))

    def test_a_spline_blend_eases_in_and_out(self):
        poses = self._poses()
        keys = dict(joint_key_matrices(poses, frame_step=4, interpolation="spline"))
        eased = 0.25 * 0.25 * (3.0 - 2.0 * 0.25)  # flat tangents at both keys
        assert np.allclose(keys[1], (1.0 - eased) * poses[0] + eased * poses[1])

    def test_a_linear_blend_moves_at_a_constant_rate(self):
        poses = self._poses()
        keys = dict(joint_key_matrices(poses, frame_step=4, interpolation="linear"))
        for time, share in ((1, 0.25), (2, 0.5), (3, 0.75)):
            assert np.allclose(keys[time], (1.0 - share) * poses[0] + share * poses[1])

    def test_a_stepped_rig_keys_only_its_poses(self):
        times = [
            time
            for time, _ in joint_key_matrices(
                self._poses(), frame_step=2, interpolation="step"
            )
        ]
        assert times == [0, 2, 4]


class TestBuildSkinnedRigArguments:
    def test_rejects_a_frame_step_below_one_before_touching_maya(self, tmp_path):
        with pytest.raises(ValueError, match="frame_step"):
            build_skinned_rig(tmp_path / "compressed.npz", frame_step=0)

    def test_rejects_an_unknown_interpolation_before_touching_maya(self, tmp_path):
        with pytest.raises(ValueError, match="interpolation.*spline"):
            build_skinned_rig(tmp_path / "compressed.npz", interpolation="bezier")

    def test_keying_the_joints_themselves_needs_shear_off_before_touching_maya(
        self, tmp_path
    ):
        with pytest.raises(ValueError, match="shear=False"):
            build_skinned_rig(tmp_path / "compressed.npz", driver_transforms=False)
