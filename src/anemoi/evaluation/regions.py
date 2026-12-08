"""Region masks; plain (N,) boolean arrays at the API boundary, they may overlap. YAML specs map onto them in `config`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from anemoi.evaluation.frame import Grid


def all(grid: Grid) -> np.ndarray:  # noqa: A001
    """Every node."""
    return np.ones(grid.n, dtype=bool)


def bbox(grid: Grid, north: float, west: float, south: float, east: float) -> np.ndarray:
    """Nodes inside a latitude/longitude box, longitude wrap handled by anemoi-transform."""
    from anemoi.transform.spatial import cropping_mask

    return np.asarray(cropping_mask(grid.latitudes, grid.longitudes, north, west, south, east), dtype=bool)


def from_file(path: str | Path, grid: Grid) -> np.ndarray:
    """Boolean (N,) mask from a .npy file."""
    return grid.check_shape(np.load(path), str(path)).astype(bool)


def _xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def from_points(path: str | Path, grid: Grid, tolerance: float = 1e-5) -> np.ndarray:
    """Nodes at the coordinates of a .npz file with `latitudes` and `longitudes` in degrees: each point marks its
    nearest node, which must be within `tolerance` degrees (great-circle) and not marked by another point. The file
    does not depend on the grid's size or node order, so one file serves every grid that holds its points (a LAM
    and the cutouts of different global grids around it)."""
    from scipy.spatial import cKDTree

    with np.load(path) as points:
        lat = np.asarray(points["latitudes"], dtype=np.float64).reshape(-1)
        lon = np.asarray(points["longitudes"], dtype=np.float64).reshape(-1)
    if lat.shape != lon.shape or lat.size == 0:
        raise ValueError(
            f"points file {path}: latitudes {lat.shape} and longitudes {lon.shape} must be equal and non-empty"
        )
    chord, node = cKDTree(_xyz(grid.latitudes, grid.longitudes)).query(_xyz(lat, lon))
    distance = np.degrees(2 * np.arcsin(np.minimum(chord / 2, 1.0)))
    far = np.flatnonzero(distance > tolerance)
    if far.size:
        i = far[0]
        raise ValueError(
            f"points file {path}: {far.size} of {lat.size} points have no node within {tolerance} degrees, e.g. "
            f"({lat[i]}, {lon[i]}) is {distance[i]:.3g} degrees from the nearest node"
        )
    shared = node.size - np.unique(node).size
    if shared:
        raise ValueError(f"points file {path}: {shared} points share a node with another point")
    mask = np.zeros(grid.n, dtype=bool)
    mask[node] = True
    return mask


def stack(regions: dict[str, np.ndarray], n: int) -> tuple[list[str], np.ndarray]:
    """Region names and the (N, R) boolean mask matrix."""
    if not regions:
        raise ValueError("at least one region is required")
    masks = []
    for name, mask in regions.items():
        mask = np.asarray(mask)
        if mask.shape != (n,) or mask.dtype != bool:
            raise ValueError(f"region {name!r} must be a boolean array of shape {(n,)}, got {mask.dtype} {mask.shape}")
        masks.append(mask)
    return list(regions), np.stack(masks, axis=1)
