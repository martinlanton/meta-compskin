"""Runs the one-call pipeline inside mayapy and reports what it produced.

Run by tests/test_maya_pipeline_in_maya.py::

    mayapy run_pipeline_in_maya.py <scene_input.npz> <python_with_torch> \\
        <output_dir> <report.json>

``scene_input.npz`` holds ``rest_verts`` (N, 3), ``faces`` (F, 4), ``deltas``
(S, N, 3) and ``shape_names`` (S,). The rest mesh gets a blendShape node with
one target per shape, then ``compress_and_build_rig`` runs on it, once without
joints and once with joints named after a rig's. Mesh resolution rules are
probed separately in fresh scenes.
"""

import json
import os
import sys
from pathlib import Path

import maya.standalone
import numpy as np

maya.standalone.initialize()

from maya import cmds  # noqa: E402
from maya_test_helpers import (  # noqa: E402
    SOURCE_NAME,
    create_mesh,
    driver_tangent_angles,
    driver_tangent_types,
    new_scene_with_source,
    sample_rig,
    skin_clusters_on,
    world_matrix,
)

from metacompskin.maya_pipeline import (  # noqa: E402
    compress_and_build_rig,
    resolve_python_executable,
    resolve_source_mesh,
)

ACTIVE_WEIGHT = 0.4  # shape 0 is left partially on to check it is restored
# Joints on grid vertices 0, 6, 18 and 24, given as a user might name them:
# by DAG path, or in the rig's namespace.
RIG_JOINTS = {
    "|face_GRP|C_jaw": (0.0, 0.0, 0.0),
    "|face_GRP|C_chin": (1.0, 1.0, 0.0),
    "rig:L_lip": (3.0, 3.0, 0.0),
    "rig:R_lip": (4.0, 4.0, 0.0),
}


def source_with_blendshape(scene) -> tuple[str, str]:
    """A fresh scene with the rest mesh driven by one blendShape target per shape."""
    source = new_scene_with_source(scene)
    targets = [
        create_mesh(scene["rest_verts"] + delta, scene["faces"], str(name))
        for delta, name in zip(scene["deltas"], scene["shape_names"], strict=True)
    ]
    blendshape = cmds.blendShape(*targets, source, name="head_BS")[0]
    cmds.select(source)
    return source, blendshape


def create_rig_joints() -> list[str]:
    """Creates RIG_JOINTS in the scene and returns their names, as listed there."""
    cmds.group(empty=True, name="face_GRP")
    cmds.namespace(add="rig")
    for path, position in RIG_JOINTS.items():
        parent, _, name = path.rpartition("|")
        placement = {"parent": parent} if parent else {}
        joint = cmds.createNode("joint", name=name, **placement)
        cmds.xform(joint, translation=position, worldSpace=True)
    return list(RIG_JOINTS)


def run_pipeline_with_joints(scene, python: str, output_dir: Path) -> dict:
    """Compresses on a rig's joints, in the scene that holds them."""
    source, _ = source_with_blendshape(scene)
    cmds.xform(source, translation=(0, 0, 0), rotation=(0, 0, 0))
    joints = create_rig_joints()
    cmds.select(source)

    result = compress_and_build_rig(
        python_executable=python,
        output_dir=output_dir,
        joints=joints,
        iterations=300,
        max_influences=3,
        total_nnz_B_rt=60,
    )
    with np.load(result.model_path) as model, np.load(result.compressed_path) as out:
        return {
            "exported_joint_names": model["joint_names"].tolist(),
            "archive_joint_names": out["jointNames"].tolist(),
            "rig_joints": result.rig.joints,
        }


def run_pipeline(scene, python: str, output_dir: Path) -> dict:
    source, blendshape = source_with_blendshape(scene)
    targets = list(scene["shape_names"])
    cmds.setAttr(f"{blendshape}.weight[0]", ACTIVE_WEIGHT)

    result = compress_and_build_rig(
        python_executable=python,
        output_dir=output_dir,
        iterations=300,
        number_of_bones=10,
        max_influences=3,
        total_nnz_B_rt=100,
        frame_step=2,
        interpolation="spline",
        return_to_neutral=True,
    )
    frames, current_shape = sample_rig(result.rig, [0, *range(2, 4 * len(targets), 4)])
    return {
        "source_mesh": result.source_mesh,
        "model_path": str(result.model_path),
        "compressed_path": str(result.compressed_path),
        "rig_mesh": result.rig.mesh.split("|")[-1],
        "n_joints": len(result.rig.joints),
        "frames": frames,
        "current_shape": current_shape,
        "tangent_types": driver_tangent_types(result.rig),
        "tangent_angles": driver_tangent_angles(result.rig),
        "playback_end": cmds.playbackOptions(q=True, maxTime=True),
        "source_world_matrix": world_matrix(source),
        "source_skin_clusters": skin_clusters_on(source),
        "envelope_after": cmds.getAttr(f"{blendshape}.envelope"),
        "weight_after": cmds.getAttr(f"{blendshape}.weight[0]"),
    }


def probe_resolution(scene) -> dict:
    outcomes = {}

    new_scene_with_source(scene)
    cmds.select(clear=True)
    outcomes["single_mesh_unselected"] = resolve_source_mesh(cmds, None)

    shape = cmds.listRelatives(SOURCE_NAME, shapes=True, fullPath=True)[0]
    outcomes["shape_name_given"] = resolve_source_mesh(cmds, shape)

    create_mesh(scene["rest_verts"], scene["faces"], "other_GEO")
    cmds.select(clear=True)
    outcomes["two_meshes_unselected"] = _error(lambda: resolve_source_mesh(cmds, None))

    cmds.file(new=True, force=True)
    outcomes["no_mesh"] = _error(lambda: resolve_source_mesh(cmds, None))
    return outcomes


def _error(call) -> str | None:
    try:
        call()
    except ValueError as error:
        return str(error)
    return None


def detect_interpreter() -> str | None:
    os.environ.pop("METACOMPSKIN_PYTHON", None)
    try:
        return str(resolve_python_executable(None))
    except ValueError:
        return None


def main(scene_input: Path, python: str, output_dir: Path, report: Path) -> None:
    scene = np.load(scene_input)
    report.write_text(
        json.dumps(
            {
                "pipeline": run_pipeline(scene, python, output_dir),
                "with_joints": run_pipeline_with_joints(
                    scene, python, output_dir / "with_joints"
                ),
                "resolution": probe_resolution(scene),
                "detected_interpreter": detect_interpreter(),
            }
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
    maya.standalone.uninitialize()
