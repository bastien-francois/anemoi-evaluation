import numpy as np
import pytest

from anemoi.evaluation import regions
from anemoi.evaluation.config import build_region
from anemoi.evaluation.frame import Grid

# a "LAM" of 4 nodes followed by global nodes; longitudes in 0..360 on the grid, -180..180 in the points file
LAM_LAT = [52.0, 52.0, 52.02, 52.02]
LAM_LON = [355.0, 355.03, 355.0, 355.03]


def points_file(tmp_path, lat, lon, name="points.npz"):
    path = tmp_path / name
    np.savez(path, latitudes=np.asarray(lat, dtype=np.float64), longitudes=np.asarray(lon, dtype=np.float64))
    return str(path)


def test_points_region_on_two_cutouts(tmp_path):
    path = points_file(tmp_path, [52.0, 52.02], [-5.0, -4.97])  # nodes 0 and 3
    small = Grid(LAM_LAT + [60.0], LAM_LON + [10.0])  # LAM + a narrow band
    large = Grid(LAM_LAT + [60.0, -30.0, 0.0], LAM_LON + [10.0, 200.0, 90.0])  # LAM + the rest of the globe
    for grid in (small, large):
        mask = build_region({"points": path}, grid)
        assert mask.dtype == bool and mask.shape == (grid.n,)
        assert np.flatnonzero(mask).tolist() == [0, 3]


def test_points_region_errors(tmp_path):
    grid = Grid(LAM_LAT, LAM_LON)
    with pytest.raises(ValueError, match="1 of 2 points have no node within"):
        regions.from_points(points_file(tmp_path, [52.0, 52.01], [-5.0, -5.0]), grid)
    with pytest.raises(ValueError, match="1 points share a node"):
        regions.from_points(points_file(tmp_path, [52.0, 52.0], [-5.0, 355.0]), grid)
    with pytest.raises(ValueError, match="must be equal and non-empty"):
        regions.from_points(points_file(tmp_path, [], []), grid)
    # within the tolerance (1e-5 degrees) a point still finds its node
    mask = regions.from_points(points_file(tmp_path, [52.0 + 5e-6], [-5.0]), grid)
    assert mask.tolist() == [True, False, False, False]
