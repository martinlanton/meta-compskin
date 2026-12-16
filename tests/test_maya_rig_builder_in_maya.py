"""End-to-end tests of the Maya rig builder, run inside a mayapy subprocess.

Skipped when no mayapy is found. Set the ``MAYAPY`` environment variable to
point at a specific interpreter; otherwise the newest Maya install in the
standard locations is used.
"""

from pathlib import Path

import numpy as np
import pytest
from conftest import MAYA_SCRIPTS, requires_mayapy

from metacompskin.animation_generator import AnimationFrameGenerator
from metacompskin.maya_rig_builder import (
    CompressedSkin,
    frame_joint_matrices,
    joint_bind_matrices,
    joint_key_matrices,
    rest_to_scene_matrix,
    weighted_joint_centroids,
)
from metacompskin.shear_free import without_shear

pytestmark = requires_mayapy

_SCRIPT = MAYA_SCRIPTS / "build_rig_in_maya.py"
_ATOL = 1e-4
_SOURCE_NAME = "head_GEO"


def _reference_frames(model_data, compressed: Path) -> np.ndarray:
    """Centred vertex positions per frame: rest first, then each shape at 1.0."""
    generator = AnimationFrameGenerator(compressed, model_data)
    frames = [generator.compute_frame_vertices(np.zeros(model_data.n_blendshapes))]
    for shape in range(model_data.n_blendshapes):
        one_hot = np.zeros(model_data.n_blendshapes)
        one_hot[shape] = 1.0
        frames.append(generator.compute_frame_vertices(one_hot))
    return np.stack(frames)  # (S + 1, N, 3)


def _custom_rest_xform(n_bones: int) -> np.ndarray:
    """Distinct rigid matrices per joint, shape (P, 3, 4)."""
    rng = np.random.default_rng(7)
    angle = np.deg2rad(10.0)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    matrices = np.tile(np.eye(3, 4), (n_bones, 1, 1))
    matrices[:, :, :3] = rotation
    matrices[:, :, 3] = rng.normal(size=(n_bones, 3))
    return matrices


def _to_column_matrices(flat_row_major) -> np.ndarray:
    """Maya's flat row-vector matrices (P, 16) to column-vector (P, 4, 4)."""
    return np.array(flat_row_major).reshape(-1, 4, 4).transpose(0, 2, 1)


def _scene_space(world: np.ndarray, points: np.ndarray) -> np.ndarray:
    homog = np.concatenate([points, np.ones((*points.shape[:-1], 1))], axis=-1)
    return (homog @ world.T)[..., :3]


@pytest.fixture(scope="module")
def maya_report(compressed_model, run_maya_script, tmp_path_factory):
    model_data, compressor, compressed = compressed_model
    workdir = tmp_path_factory.mktemp("maya")
    shape_names = [f"grid_shape_{k}" for k in range(model_data.n_blendshapes)]
    joint_names = [f"C_tweak_{k:02d}" for k in range(compressor.number_of_bones)]

    archive = dict(np.load(compressed))
    custom_rest_xform = _custom_rest_xform(compressor.number_of_bones)
    compressed_custom = workdir / "compressed_custom.npz"
    np.savez(compressed_custom, **{**archive, "restXform": custom_rest_xform})
    compressed_named = workdir / "compressed_named.npz"
    np.savez(compressed_named, **{**archive, "jointNames": np.array(joint_names)})

    scene_input = workdir / "scene_input.npz"
    np.savez(
        scene_input,
        rest_verts=model_data.rest_verts,
        faces=model_data.rest_faces,
        shape_names=np.array(shape_names),
        joint_names=np.array(joint_names),
    )
    report_path = workdir / "report.json"

    report = run_maya_script(
        _SCRIPT,
        [
            str(compressed),
            str(compressed_custom),
            str(compressed_named),
            str(scene_input),
            str(report_path),
        ],
        report_path,
    )
    report["expected_centred_frames"] = _reference_frames(model_data, compressed)
    report["rest_verts"] = model_data.rest_verts
    report["weights"] = archive["weights"]
    report["custom_rest_xform"] = custom_rest_xform
    report["shape_names"] = shape_names
    report["joint_names"] = joint_names
    report["n_bones"] = compressor.number_of_bones
    report["skin"] = CompressedSkin.from_npz(compressed)
    return report


def _scene_poses(report, scenario: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The exact joint matrices of a scenario's scene: (poses, bind, rest to scene).

    Poses are the neutral pose and every shape, shape (S + 1, P, 4, 4).
    """
    skin = report["skin"]
    source_world = _to_column_matrices(report[scenario]["source_world_matrix"])
    rest_to_scene = rest_to_scene_matrix(
        report["rest_verts"], skin.rest, source_world[0]
    )
    bind = joint_bind_matrices(skin, rest_to_scene)
    poses = frame_joint_matrices(skin.delta_transforms(), bind, rest_to_scene)
    return poses, bind, rest_to_scene


def _skinned_in_scene(report, matrices, bind, rest_to_scene) -> np.ndarray:
    """Linear blend skinning of the rest mesh, one result per frame, (F, N, 3)."""
    skin = report["skin"]
    rest_scene = _scene_space(rest_to_scene, skin.rest)  # (N, 3)
    homog = np.c_[rest_scene, np.ones(len(rest_scene))]
    skinning = matrices @ np.linalg.inv(bind)  # (F, P, 4, 4)
    blended = np.einsum("np,fpij->fnij", skin.weights, skinning)
    return np.einsum("fnij,nj->fni", blended, homog)[..., :3]


def _shear_free_frames(
    report, scenario: str = "without_shear"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What a shear-free rig should play: (keyed matrices, bind, rest to scene)."""
    poses, bind, rest_to_scene = _scene_poses(report, scenario)
    return without_shear(poses), bind, rest_to_scene


def _played_matrices(report, scenario: str) -> np.ndarray:
    """World matrices of the keyed nodes on every frame, shape (S + 1, P, 4, 4)."""
    return np.stack(
        [
            _to_column_matrices(frame)
            for frame in report[scenario]["driver_world_matrices"]
        ]
    )


def test_duplicating_leaves_the_source_mesh_untouched(maya_report):
    scenario = maya_report["duplicate"]

    assert scenario["source_skin_clusters"] == []
    assert scenario["mesh"] != _SOURCE_NAME


def test_one_joint_per_bone_each_under_its_driver_in_a_flat_hierarchy(maya_report):
    scenario = maya_report["duplicate"]

    assert len(scenario["joints"]) == maya_report["n_bones"]
    assert scenario["joint_parents"] == scenario["drivers"]
    assert set(scenario["driver_parents"]) == {scenario["root"]}


def test_named_joints_take_the_given_names_whatever_the_prefix(maya_report):
    scenario = maya_report["named_joints"]
    names = maya_report["joint_names"]

    assert scenario["joints"] == names
    assert scenario["drivers"] == [f"{name}_driver" for name in names]
    assert scenario["scene_joints"] == sorted([*names, "review_root"])


def test_a_joint_name_already_in_the_scene_stops_the_build_before_it_starts(
    maya_report,
):
    scenario = maya_report["named_joints_taken"]

    assert maya_report["joint_names"][1] in scenario["error"]
    assert scenario["nodes_created"] == []
    assert scenario["joints"] == []


def test_joints_take_the_names_stored_in_the_archive_by_default(maya_report):
    scenario = maya_report["stored_names"]
    names = maya_report["joint_names"]

    assert scenario["joints"] == names
    assert scenario["drivers"] == [f"{name}_driver" for name in names]


def test_numbered_joints_ignore_the_names_stored_in_the_archive(maya_report):
    scenario = maya_report["stored_names_numbered"]

    assert scenario["joints"] == [
        f"compskin_joint_{index:03d}" for index in range(maya_report["n_bones"])
    ]


def test_without_driver_transforms_each_joint_sits_under_the_root_and_is_keyed(
    maya_report,
):
    scenario = maya_report["joints_only"]

    assert scenario["drivers"] == scenario["joints"]
    assert set(scenario["joint_parents"]) == {scenario["root"]}
    assert scenario["transforms_under_root"] == []
    assert {name[:-1] for name in scenario["keyed_attributes"]} == {
        "translate",
        "rotate",
        "scale",
    }


def test_without_driver_transforms_the_joints_play_the_nearest_shear_free_matrices(
    maya_report,
):
    expected, _, _ = _shear_free_frames(maya_report, "joints_only")

    played = _played_matrices(maya_report, "joints_only")

    np.testing.assert_allclose(played, expected, atol=_ATOL)


def test_without_driver_transforms_the_joints_skin_the_mesh_with_those_matrices(
    maya_report,
):
    expected, bind, rest_to_scene = _shear_free_frames(maya_report, "joints_only")

    points = _skinned_in_scene(maya_report, expected, bind, rest_to_scene)

    np.testing.assert_allclose(maya_report["joints_only"]["frames"], points, atol=_ATOL)


@pytest.mark.parametrize(
    "name",
    [
        "duplicate",
        "custom_placement",
        "selected",
        "spline_back_to_neutral",
        "named_joints",
        "stored_names",
    ],
)
def test_skinned_mesh_matches_reference_on_every_shape_frame(maya_report, name):
    scenario = maya_report[name]
    world = _to_column_matrices([scenario["source_world_matrix"]])[0]
    scene = maya_report["expected_centred_frames"] + maya_report["rest_verts"].mean(
        axis=0
    )
    expected = _scene_space(world, scene)

    actual = np.array(scenario["frames"])

    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=_ATOL)


def test_joints_sit_at_weighted_vertex_centroids_without_placement(maya_report):
    scenario = maya_report["duplicate"]
    world = _to_column_matrices([scenario["source_world_matrix"]])[0]
    scene_points = _scene_space(world, maya_report["rest_verts"])
    expected = weighted_joint_centroids(maya_report["weights"], scene_points)

    bind = _to_column_matrices(scenario["joint_bind_matrices"])

    np.testing.assert_allclose(bind[:, :3, 3], expected, atol=_ATOL)
    np.testing.assert_allclose(bind[:, :3, :3], [np.eye(3)] * len(bind), atol=_ATOL)


def test_joints_use_the_provided_matrices_when_present(maya_report):
    scenario = maya_report["custom_placement"]
    expected = np.tile(np.eye(4), (maya_report["n_bones"], 1, 1))
    expected[:, :3, :] = maya_report["custom_rest_xform"]

    bind = _to_column_matrices(scenario["joint_bind_matrices"])

    np.testing.assert_allclose(bind, expected, atol=_ATOL)


def test_selected_mesh_is_skinned_in_place(maya_report):
    scenario = maya_report["selected"]

    assert scenario["mesh"] == _SOURCE_NAME
    assert scenario["source_skin_clusters"] == [scenario["skin_cluster"]]


def test_selected_mesh_with_deformers_aborts_before_creating_anything(maya_report):
    scenario = maya_report["selected_with_blendshape"]

    assert scenario["error"] is not None
    assert "head_BS" in scenario["error"]
    assert scenario["nodes_created"] == []
    assert scenario["source_skin_clusters"] == []


def test_root_attribute_names_the_current_shape_on_each_frame(maya_report):
    scenario = maya_report["duplicate"]

    assert scenario["current_shape"] == ["rest", *maya_report["shape_names"]]


def test_timeline_spans_rest_frame_and_every_shape(maya_report):
    scenario = maya_report["duplicate"]

    assert scenario["playback_range"] == [0, len(maya_report["shape_names"])]


def test_skin_cluster_limits_influences_to_the_compressed_budget(maya_report):
    assert maya_report["duplicate"]["max_influences"] <= 8


def test_keys_hold_each_shape_by_default(maya_report):
    assert maya_report["duplicate"]["tangent_types"] == ["linear", "step"]


def test_returning_to_neutral_puts_the_neutral_pose_between_shapes(maya_report):
    scenario = maya_report["spline_back_to_neutral"]
    n_shapes = len(maya_report["shape_names"])
    neutral = np.array(scenario["timeline"])[0::4]  # frames 0, 4, 8, ..., 4S

    assert scenario["playback_range"] == [0, 4 * n_shapes]
    assert scenario["current_shape"] == ["rest", *maya_report["shape_names"]]
    assert set(scenario["timeline_shape"][0::4]) == {"rest"}
    np.testing.assert_allclose(neutral, neutral[[0] * len(neutral)], atol=_ATOL)


def test_spline_interpolation_blends_the_frames_between_keys(maya_report):
    scenario = maya_report["spline_back_to_neutral"]
    timeline = np.array(scenario["timeline"])  # (4S + 1, N, 3)
    keyed, between = timeline[0::2], timeline[1::2]

    away_from_previous = np.abs(between - keyed[:-1]).max(axis=(1, 2))
    away_from_next = np.abs(between - keyed[1:]).max(axis=(1, 2))

    assert (away_from_previous > _ATOL).all()
    assert (away_from_next > _ATOL).all()


def test_spline_in_between_frames_play_the_exact_blend_of_the_poses(maya_report):
    poses, bind, rest_to_scene = _scene_poses(maya_report, "spline_back_to_neutral")
    keyed = joint_key_matrices(
        poses, frame_step=2, interpolation="spline", return_to_neutral=True
    )
    matrices = np.stack([frame_matrices for _, frame_matrices in keyed])
    expected = _skinned_in_scene(maya_report, matrices, bind, rest_to_scene)

    np.testing.assert_allclose(
        maya_report["spline_back_to_neutral"]["timeline"], expected, atol=_ATOL
    )


def test_spline_keys_have_flat_tangents(maya_report):
    scenario = maya_report["spline_back_to_neutral"]

    assert scenario["tangent_angles"] == [0.0]


def test_without_shear_keys_only_translate_rotate_and_scale(maya_report):
    scenario = maya_report["without_shear"]

    assert {name[:-1] for name in scenario["keyed_attributes"]} == {
        "translate",
        "rotate",
        "scale",
    }
    np.testing.assert_array_equal(scenario["shear_values"], 0.0)


def test_without_shear_drivers_play_the_nearest_shear_free_matrices(maya_report):
    expected, _, _ = _shear_free_frames(maya_report)

    played = _played_matrices(maya_report, "without_shear")

    np.testing.assert_allclose(played, expected, atol=_ATOL)


def test_without_shear_skins_the_mesh_with_those_matrices(maya_report):
    expected, bind, rest_to_scene = _shear_free_frames(maya_report)

    points = _skinned_in_scene(maya_report, expected, bind, rest_to_scene)

    np.testing.assert_allclose(
        maya_report["without_shear"]["frames"], points, atol=_ATOL
    )
