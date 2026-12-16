r"""The nearest shear-free transforms: translate, rotate and scale only.

Animation channels in most game engines are translate, rotate and scale. A
joint's compressed transform :math:`I + \sum_k c_k N_k` generally is not of
that form: the linearised rotation stretches across its axis, a scale along
the model's axes combined with a rotation shears, and blends of shapes or of
frames are linear in the matrices. This module finds, for each matrix, the
closest one an engine can key.
"""

import numpy as np
import numpy.typing as npt

_ITERATIONS = 50
_TOLERANCE = 1e-12
# A mirrored matrix needs one negative scale; which axis is best depends on
# the matrix, so the fit starts once with each axis flipped, and once without.
_SIGN_FLIPS = np.array(
    [[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]
)


def nearest_rotation_scale(
    linear: npt.NDArray[np.floating],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Finds the rotation and per-axis scale closest to each linear map.

    Minimises :math:`\| A - R \, \mathrm{diag}(s) \|_F` over proper rotations
    R and scales s, which may be negative so mirrored maps stay mirrored. It
    alternates the two exact half-steps: for fixed s, R is the proper
    orthogonal Procrustes solution for :math:`A \, \mathrm{diag}(s)`; for
    fixed R, :math:`s_i = (R^T A)_{ii}`. Each step lowers the error. It runs
    from four starts (no axis flipped, then each one) and keeps the best, so
    a map that is exactly a rotation times a scale is recovered.

    Args:
        linear: Linear maps A, shape (..., 3, 3).

    Returns:
        Rotations R, shape (..., 3, 3), and scales s, shape (..., 3), with
        :math:`A \approx R \, \mathrm{diag}(s)`.
    """
    maps = np.asarray(linear, dtype=np.float64)
    flipped = maps[..., None, :, :] * _SIGN_FLIPS[:, None, :]  # (..., 4, 3, 3)
    rotation, scale = _alternate(flipped)
    scale = scale * _SIGN_FLIPS  # undo the flip: A = (A F) F
    error = np.linalg.norm(
        maps[..., None, :, :] - rotation * scale[..., None, :], axis=(-2, -1)
    )
    best = error.argmin(axis=-1)[..., None]  # (..., 1)
    rotation = np.take_along_axis(rotation, best[..., None, None], axis=-3)[
        ..., 0, :, :
    ]
    scale = np.take_along_axis(scale, best[..., None], axis=-2)[..., 0, :]
    return rotation, scale


def without_shear(matrices: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    """Replaces each matrix's linear part by its nearest rotation times scale.

    The translation and the last row are kept, so the result is exactly what
    translate, rotate and scale channels can play.

    Args:
        matrices: Column-vector affine matrices, shape (..., 4, 4).

    Returns:
        Shear-free matrices, shape (..., 4, 4).
    """
    result = np.array(matrices, dtype=np.float64)
    rotation, scale = nearest_rotation_scale(result[..., :3, :3])
    result[..., :3, :3] = rotation * scale[..., None, :]
    return result


def _alternate(
    maps: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Runs the alternating fit from the polar rotation of each map.

    Args:
        maps: Linear maps, shape (..., 3, 3).

    Returns:
        Rotations, shape (..., 3, 3), and scales, shape (..., 3).
    """
    rotation = _nearest_proper_rotation(maps)
    scale = _diagonal(rotation, maps)
    for _ in range(_ITERATIONS):
        rotation = _nearest_proper_rotation(maps * scale[..., None, :])
        updated = _diagonal(rotation, maps)
        converged = np.abs(updated - scale).max() < _TOLERANCE
        scale = updated
        if converged:
            break
    return rotation, scale


def _nearest_proper_rotation(maps: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Orthogonal Procrustes with det +1: the rotation closest to each map.

    Args:
        maps: Matrices, shape (..., 3, 3).

    Returns:
        Rotations, shape (..., 3, 3).
    """
    left, _, right_t = np.linalg.svd(maps)
    sign = np.sign(np.linalg.det(left @ right_t))
    left[..., :, 2] *= sign[..., None]  # the smallest singular direction flips
    return left @ right_t


def _diagonal(
    rotation: npt.NDArray[np.float64], maps: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """The diagonal of :math:`R^T A`, the best scales for a fixed rotation.

    Args:
        rotation: Rotations, shape (..., 3, 3).
        maps: Linear maps, shape (..., 3, 3).

    Returns:
        Scales, shape (..., 3).
    """
    return np.einsum("...ji,...ji->...i", rotation, maps)
