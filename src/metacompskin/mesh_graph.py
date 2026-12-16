"""Vertex neighbourhoods of a polygon mesh, with numpy only.

Two vertices are neighbours when they share a face, diagonals of quads
included. The solver's Laplacian and the skin measures use the same
neighbourhood, so a measure reads what the solver smooths. Numpy only, so the
measures also run in Maya's Python.
"""

from itertools import combinations

import numpy as np
import numpy.typing as npt


def face_vertex_pairs(
    faces: npt.NDArray[np.integer],
) -> tuple[npt.NDArray[np.integer], npt.NDArray[np.integer]]:
    """Lists every pair of vertices that share a face, with repeats.

    Args:
        faces: Face index array, shape (F, verts_per_face).

    Returns:
        Two index arrays of equal length, one pair per entry.
    """
    verts_per_face = faces.shape[1]
    pair_cols = np.array(list(combinations(range(verts_per_face), 2)))
    return faces[:, pair_cols[:, 0]].ravel(), faces[:, pair_cols[:, 1]].ravel()


def vertex_neighbours(
    faces: npt.NDArray[np.integer],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Lists each vertex's neighbours once, in both directions.

    Connects every pair of vertices that share a face (all combinations within
    each face), matching libigl's adjacency_matrix behaviour for quad meshes.

    Args:
        faces: Face index array, shape (F, verts_per_face).

    Returns:
        (vertex, neighbour) index arrays, sorted by vertex then neighbour.
    """
    first, second = face_vertex_pairs(faces)
    pairs = np.stack(
        [np.concatenate([first, second]), np.concatenate([second, first])], axis=1
    ).astype(np.int64)
    pairs = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)
    return pairs[:, 0], pairs[:, 1]


def neighbour_mean(
    values: npt.NDArray[np.floating], faces: npt.NDArray[np.integer]
) -> npt.NDArray[np.float64]:
    r"""Averages a per-vertex value over each vertex's 1-ring.

    The solver's Laplacian is this mean minus the value itself:
    :math:`L = D^{-1} A - I`.

    Args:
        values: One value (or row of values) per vertex, shape (N, ...).
        faces: Face index array, shape (F, verts_per_face).

    Returns:
        The neighbours' mean of each vertex, shape (N, ...).

    Raises:
        ValueError: If a vertex belongs to no face, so has no neighbours.
    """
    values = np.asarray(values, dtype=np.float64)
    vertex, neighbour = vertex_neighbours(faces)
    degree = np.bincount(vertex, minlength=len(values))
    if (degree == 0).any():
        raise ValueError(
            f"{int((degree == 0).sum())} vertices belong to no face, so have no neighbours"
        )
    totals = np.zeros_like(values)
    np.add.at(totals, vertex, values[neighbour])
    return totals / degree.reshape(-1, *([1] * (values.ndim - 1)))
