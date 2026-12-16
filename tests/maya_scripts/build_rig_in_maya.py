"""Builds compressed-skin rigs inside mayapy and reports what they produced.

Run by tests/test_maya_rig_builder_in_maya.py through a mayapy subprocess::

    mayapy build_rig_in_maya.py <compressed.npz> <compressed_custom.npz> \\
        <compressed_named.npz> <scene_input.npz> <report.json>

``scene_input.npz`` holds ``rest_verts`` (N, 3), ``faces`` (F, 4),
``shape_names`` (S,) and ``joint_names`` (P,). ``compressed_custom.npz`` is the
same archive with user-supplied ``restXform`` matrices, ``compressed_named.npz``
the same archive with ``joint_names`` stored as its ``jointNames``. Every
scenario runs in a fresh scene; the pytest side computes the expected values
and asserts.
"""

import json
import sys
from pathlib import Path

import maya.standalone
import numpy as np

maya.standalone.initialize()

from maya import cmds  # noqa: E402
from maya_test_helpers import (  # noqa: E402
    create_mesh,
    driver_tangent_angles,
    driver_tangent_types,
    new_scene_with_source,
    sample_rig,
    skin_clusters_on,
    world_matrix,
)

from metacompskin.maya_rig_builder import build_skinned_rig  # noqa: E402


def describe_rig(rig, source: str, times) -> dict:
    cmds.currentTime(0)
    bind_matrices = [world_matrix(joint) for joint in rig.joints]
    frames, current_shape = sample_rig(rig, times)
    return {
        "mesh": rig.mesh.split("|")[-1],
        "root": rig.root,
        "joints": rig.joints,
        "drivers": rig.drivers,
        "skin_cluster": rig.skin_cluster,
        "joint_parents": [cmds.listRelatives(j, parent=True)[0] for j in rig.joints],
        "driver_parents": [cmds.listRelatives(d, parent=True)[0] for d in rig.drivers],
        "joint_bind_matrices": bind_matrices,
        "source_world_matrix": world_matrix(source),
        "source_skin_clusters": skin_clusters_on(source),
        "max_influences": cmds.getAttr(f"{rig.skin_cluster}.maxInfluences"),
        "frames": frames,
        "current_shape": current_shape,
        "playback_range": [
            cmds.playbackOptions(q=True, minTime=True),
            cmds.playbackOptions(q=True, maxTime=True),
        ],
        "tangent_types": driver_tangent_types(rig),
        "tangent_angles": driver_tangent_angles(rig),
    }


def run_duplicate(compressed: Path, scene, names: list[str]) -> dict:
    source = new_scene_with_source(scene)
    rig = build_skinned_rig(compressed, shape_names=names)
    return describe_rig(rig, source, range(len(names) + 1))


def run_spline_back_to_neutral(compressed: Path, scene, names: list[str]) -> dict:
    """Neutral on 0, shape 1 on 2, neutral on 4, shape 2 on 6, ..., neutral last."""
    source = new_scene_with_source(scene)
    rig = build_skinned_rig(
        compressed,
        shape_names=names,
        frame_step=2,
        interpolation="spline",
        return_to_neutral=True,
    )
    report = describe_rig(rig, source, [0, *range(2, 4 * len(names), 4)])
    report["timeline"], report["timeline_shape"] = sample_rig(
        rig, range(4 * len(names) + 1)
    )
    return report


def describe_keys(rig, source: str, times) -> dict:
    """The rig, plus the keyed nodes' world matrices on each frame and their keyed channels."""
    report = describe_rig(rig, source, times)
    report["driver_world_matrices"] = []
    for frame in times:
        cmds.currentTime(frame)
        report["driver_world_matrices"].append(
            [world_matrix(driver) for driver in rig.drivers]
        )
    cmds.currentTime(0)
    report["keyed_attributes"] = sorted(
        {
            plug.split(".")[-1]
            for plug in cmds.listConnections(
                rig.drivers,
                type="animCurve",
                source=True,
                plugs=False,
                connections=True,
            )[0::2]
        }
    )
    return report


def run_without_shear(compressed: Path, scene, names: list[str]) -> dict:
    """Keys translate, rotate and scale only; reports what the drivers play."""
    source = new_scene_with_source(scene)
    rig = build_skinned_rig(compressed, shape_names=names, shear=False)
    report = describe_keys(rig, source, range(len(names) + 1))
    report["shear_values"] = [cmds.getAttr(f"{d}.shear")[0] for d in rig.drivers]
    return report


def run_joints_only(compressed: Path, scene, names: list[str]) -> dict:
    """Keys the joints themselves, without a driver transform above each."""
    source = new_scene_with_source(scene)
    rig = build_skinned_rig(
        compressed, shape_names=names, shear=False, driver_transforms=False
    )
    report = describe_keys(rig, source, range(len(names) + 1))
    children = cmds.listRelatives(rig.root, children=True) or []
    report["transforms_under_root"] = [
        child for child in children if cmds.nodeType(child) == "transform"
    ]
    return report


def run_stored_names(compressed_named: Path, scene, names: list[str]) -> dict:
    """The archive carries joint names and the call does not choose any."""
    source = new_scene_with_source(scene)
    rig = build_skinned_rig(compressed_named, shape_names=names)
    return describe_rig(rig, source, range(len(names) + 1))


def run_stored_names_numbered(compressed_named: Path, scene, names: list[str]):
    """The archive carries joint names, but the call asks for numbered joints."""
    source = new_scene_with_source(scene)
    rig = build_skinned_rig(compressed_named, shape_names=names, joint_names="numbered")
    return describe_rig(rig, source, range(len(names) + 1))


def run_named_joints(compressed: Path, scene, names: list[str], joints: list[str]):
    """Joints named after a rig's, with a prefix of its own for the other nodes."""
    source = new_scene_with_source(scene)
    rig = build_skinned_rig(
        compressed, shape_names=names, name="review", joint_names=joints
    )
    report = describe_rig(rig, source, range(len(names) + 1))
    report["scene_joints"] = sorted(cmds.ls(type="joint"))
    return report


def run_named_joints_taken(compressed: Path, scene, names: list[str], joints):
    """A node already holds one of the names: the build stops before creating anything."""
    new_scene_with_source(scene)
    cmds.createNode("transform", name=joints[1])
    try:
        build_skinned_rig(compressed, shape_names=names, joint_names=joints)
    except ValueError as error:
        message = str(error)
    else:
        message = None
    return {
        "error": message,
        "nodes_created": cmds.ls("compskin_*"),
        "joints": cmds.ls(type="joint"),
    }


def run_selected(compressed: Path, scene, names: list[str]) -> dict:
    source = new_scene_with_source(scene)
    rig = build_skinned_rig(compressed, shape_names=names, duplicate_mesh=False)
    return describe_rig(rig, source, range(len(names) + 1))


def run_selected_with_blendshape(compressed: Path, scene, names: list[str]) -> dict:
    source = new_scene_with_source(scene)
    target = create_mesh(
        scene["rest_verts"] + [0.0, 0.0, 1.0], scene["faces"], "smile_GEO"
    )
    cmds.blendShape(target, source, name="head_BS")
    cmds.select(source)
    try:
        build_skinned_rig(compressed, shape_names=names, duplicate_mesh=False)
    except ValueError as error:
        message = str(error)
    else:
        message = None
    return {
        "error": message,
        "nodes_created": cmds.ls("compskin_*"),
        "source_skin_clusters": skin_clusters_on(source),
    }


def main(  # noqa: PLR0913, PLR0917
    compressed: Path,
    compressed_custom: Path,
    compressed_named: Path,
    scene_input: Path,
    report: Path,
):
    scene = np.load(scene_input)
    names = [str(name) for name in scene["shape_names"]]
    joints = [str(name) for name in scene["joint_names"]]
    report.write_text(
        json.dumps(
            {
                "duplicate": run_duplicate(compressed, scene, names),
                "custom_placement": run_duplicate(compressed_custom, scene, names),
                "spline_back_to_neutral": run_spline_back_to_neutral(
                    compressed, scene, names
                ),
                "without_shear": run_without_shear(compressed, scene, names),
                "selected": run_selected(compressed, scene, names),
                "selected_with_blendshape": run_selected_with_blendshape(
                    compressed, scene, names
                ),
                "named_joints": run_named_joints(compressed, scene, names, joints),
                "named_joints_taken": run_named_joints_taken(
                    compressed, scene, names, joints
                ),
                "stored_names": run_stored_names(compressed_named, scene, names),
                "stored_names_numbered": run_stored_names_numbered(
                    compressed_named, scene, names
                ),
                "joints_only": run_joints_only(compressed, scene, names),
            }
        )
    )


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:6]))
    maya.standalone.uninitialize()
