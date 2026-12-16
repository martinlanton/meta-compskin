"""Measures of a compressed skin, without torch.

They read the solver's output arrays, so they run anywhere the archive can be
loaded, Maya's Python included.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from metacompskin.maya_rig_builder import (
    CompressedSkin,
    frame_joint_matrices,
    joint_bind_matrices,
    rest_to_scene_matrix,
)
from metacompskin.mesh_graph import neighbour_mean
from metacompskin.shear_free import without_shear

DEFAULT_PATCH = 0.1
DEFAULT_LAG = 0.25


@dataclass(frozen=True)
class WeightRoughness:
    r"""How far each vertex's weights stray from its neighbours'.

    A vertex whose weight for a joint is well below its neighbours' stays
    behind when that joint moves alone, as a tweaker does.

    Attributes:
        rms: Root mean square of ``w_j(v) - n_j(v)`` over the (vertex, joint)
            pairs inside a joint's patch, where ``n_j(v)`` is the mean of
            ``w_j`` over v's neighbours. 0 for perfectly smooth weights.
        lagging_vertices: Vertices with some ``n_j(v) - w_j(v)`` above the lag
            threshold: the ones that visibly stay behind.
        laplacian_energy: :math:`\sum_j \mathrm{mean}_v (n_j(v) - w_j(v))^2`
            over every vertex and joint, the quantity the solver's weight
            smoothing penalises.
    """

    rms: float
    lagging_vertices: int
    laplacian_energy: float


def weight_roughness(
    weights: npt.NDArray[np.floating],
    faces: npt.NDArray[np.integer],
    patch: float = DEFAULT_PATCH,
    lag: float = DEFAULT_LAG,
) -> WeightRoughness:
    """Measures how rough the skinning weights are across the mesh.

    Every weight column counts, the root's included.

    Args:
        weights: Skinning weights, shape (N, P).
        faces: Face index array, shape (F, verts_per_face).
        patch: A (vertex, joint) pair is inside the joint's patch when the
            neighbours' mean weight for that joint is at least this.
        lag: A vertex lags when its weight for some joint is more than this
            below its neighbours' mean.

    Returns:
        The roughness of the weights.

    Raises:
        ValueError: If the weights do not have one row per mesh vertex.
    """
    n_vertices = int(faces.max()) + 1
    if weights.shape[0] != n_vertices:
        raise ValueError(
            f"weights have {weights.shape[0]} rows but the mesh has {n_vertices} vertices"
        )
    around = neighbour_mean(weights, faces)  # (N, P)
    dip = around - weights  # (N, P), positive where a vertex stays behind
    in_patch = around >= patch
    rms = float(np.sqrt(np.mean(dip[in_patch] ** 2))) if in_patch.any() else 0.0
    return WeightRoughness(
        rms=rms,
        lagging_vertices=int((dip > lag).any(axis=1).sum()),
        laplacian_energy=float((dip**2).sum(axis=1).mean()),
    )


@dataclass(frozen=True, eq=False)  # numpy fields: compared by identity
class ShearFreeLoss:
    """How far the skin moves when each joint plays only translate, rotate and scale.

    Each shape is measured at full weight, every joint replaced by its nearest
    shear-free transform (:func:`metacompskin.shear_free.without_shear`), in
    the model's units.

    Attributes:
        worst: Largest vertex distance between the exact and the shear-free
            skin, per shape, shape (S,).
        motion: Largest vertex displacement of the exact skin, per shape,
            shape (S,), to read the loss against.
    """

    worst: npt.NDArray[np.float64]
    motion: npt.NDArray[np.float64]


def shear_free_loss(
    skin: CompressedSkin, model_rest: npt.NDArray[np.floating]
) -> ShearFreeLoss:
    """Measures what keying only translate, rotate and scale loses, per shape.

    The joints sit where the scene builder places them, in the model's own
    space. The archive stores the rest pose centred and the joint matrices in
    the model's space, so the model's own rest vertices are needed to put the
    two together: a shear acts about its joint.

    Args:
        skin: The compressed archive.
        model_rest: The model's rest vertices as given to the compressor
            (``BlendshapeModelData.rest_verts``), shape (N, 3).

    Returns:
        The loss and the motion of every shape.

    Raises:
        ValueError: If ``model_rest`` is not the archive's rest pose up to a
            translation.
    """
    identity = np.eye(4)
    rest_to_model = rest_to_scene_matrix(np.asarray(model_rest), skin.rest, identity)
    bind = joint_bind_matrices(skin, rest_to_model)  # (P, 4, 4)
    shapes = frame_joint_matrices(skin.delta_transforms(), bind, rest_to_model)[1:]
    unbind = np.linalg.inv(bind)
    rest = np.c_[model_rest, np.ones(skin.n_vertices)]  # (N, 4)
    worst = np.empty(skin.n_shapes)
    motion = np.empty(skin.n_shapes)
    for shape, joints in enumerate(shapes):  # one shape at a time bounds the memory
        exact = joints @ unbind  # (P, 4, 4), maps rest points to shape points
        played = without_shear(joints) @ unbind
        worst[shape] = _largest_offset(skin.weights, exact - played, rest)
        motion[shape] = _largest_offset(skin.weights, exact - identity, rest)
    return ShearFreeLoss(worst=worst, motion=motion)


def _largest_offset(
    weights: npt.NDArray[np.floating],
    matrices: npt.NDArray[np.float64],
    points: npt.NDArray[np.float64],
) -> float:
    """The longest offset linear blend skinning gives any point.

    Args:
        weights: Skinning weights, shape (N, P).
        matrices: Joint offset matrices, shape (P, 4, 4).
        points: Homogeneous points, shape (N, 4).

    Returns:
        The largest length of the skinned offsets.
    """
    rows = matrices[:, :3, :].reshape(len(matrices), 12)
    blended = (weights @ rows).reshape(len(points), 3, 4)  # (N, 3, 4)
    offsets = np.einsum("nij,nj->ni", blended, points)
    return float(np.linalg.norm(offsets, axis=1).max())
