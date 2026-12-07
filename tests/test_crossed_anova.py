import datetime
import json

import numpy as np
import pytest
import torch
import xarray as xr

from anemoi.evaluation import metrics
from anemoi.evaluation import statistics as st
from anemoi.evaluation.__main__ import main
from anemoi.evaluation.evaluate import Evaluation
from anemoi.evaluation.output import load_state
from anemoi.evaluation.output import write

HOUR = datetime.timedelta(hours=1)
T0 = datetime.datetime(2024, 1, 1)
INITS = [T0, T0 + 12 * HOUR]
ROWS, COLS = 2, 3
SPEC = {"crossed_anova": {"rows": ROWS, "cols": COLS}}


def crossed_members(rows=3, cols=4, variables=2, nodes=500, offset=0.0, seed=0):
    """(rows * cols, V, N) float32 members with row, column and interaction effects, and a (1, V, N) target."""
    rng = np.random.default_rng(seed)
    row = rng.normal(0.0, 1.0, (rows, 1, variables, nodes))
    col = rng.normal(0.0, 0.7, (1, cols, variables, nodes))
    interaction = rng.normal(0.0, 0.4, (rows, cols, variables, nodes))
    table = offset + row + col + interaction
    pred = table.reshape(rows * cols, variables, nodes).astype(np.float32)
    target = rng.normal(offset, 1.0, (1, variables, nodes)).astype(np.float32)
    return pred, target


def reference(pred, rows, cols):
    """numpy float64 two-way layout without replication: (var_rows, var_cols, ms_int), each (V, N)."""
    table = pred.astype(np.float64).reshape(rows, cols, *pred.shape[1:])
    row_means, col_means = table.mean(1), table.mean(0)
    grand = table.mean((0, 1))
    residual = table - row_means[:, None] - col_means[None] + grand
    return (
        row_means.var(0, ddof=1),
        col_means.var(0, ddof=1),
        (residual**2).sum((0, 1)) / ((rows - 1) * (cols - 1)),
    )


def terms(pred, target, rows, cols):
    aux = {}
    return [
        st.CrossedMeanSquare(term, rows, cols).compute(torch.from_numpy(pred), torch.from_numpy(target), aux).numpy()
        for term in st.CROSSED_TERMS
    ]


@pytest.mark.parametrize("offset", [0.0, 1.0e5])
def test_crossed_mean_squares_match_numpy(offset):
    pred, target = crossed_members(offset=offset)
    for value, expected in zip(terms(pred, target, 3, 4), reference(pred, 3, 4)):
        np.testing.assert_allclose(value, expected, rtol=1e-9, atol=1e-12)
    var_rows, var_cols, ms_int = terms(pred, target, 3, 4)
    table = pred.astype(np.float64).reshape(3, 4, *pred.shape[1:])
    total = ((table - table.mean((0, 1))) ** 2).sum((0, 1))
    np.testing.assert_allclose(4 * 2 * var_rows + 3 * 3 * var_cols + 2 * 3 * ms_int, total, rtol=1e-9)


def test_within_row_and_column_variances_are_the_layout_identities():
    """The two checks of a crossed design: the mean variance within a row is `V_cols + I`, the mean variance within
    a column `V_rows + I`, with the components unclipped."""
    rows, cols = 5, 6
    pred, target = crossed_members(rows, cols)
    var_rows, var_cols, ms_int = terms(pred, target, rows, cols)
    table = pred.astype(np.float64).reshape(rows, cols, *pred.shape[1:])
    within_rows = table.var(1, ddof=1).mean(0)
    within_cols = table.var(0, ddof=1).mean(0)
    v_rows, v_cols = var_rows - ms_int / cols, var_cols - ms_int / rows
    np.testing.assert_allclose(within_rows, v_cols + ms_int, rtol=1e-9)
    np.testing.assert_allclose(within_cols, v_rows + ms_int, rtol=1e-9)


def test_additive_table_has_no_interaction():
    rng = np.random.default_rng(1)
    row = rng.integers(-64, 65, (3, 1, 1, 200)) / 16  # exact in float32, so the float32 table stays additive
    col = rng.integers(-64, 65, (1, 4, 1, 200)) / 16
    pred = (row + col).reshape(12, 1, 200).astype(np.float32)
    var_rows, var_cols, ms_int = terms(pred, np.zeros((1, 1, 200), np.float32), 3, 4)
    table = pred.astype(np.float64).reshape(3, 4, 1, 200)
    assert np.abs(ms_int).max() < 1e-12
    np.testing.assert_allclose(var_rows, table[:, 0].var(0, ddof=1), rtol=1e-9)
    np.testing.assert_allclose(var_cols, table[0].var(0, ddof=1), rtol=1e-9)
    same_rows = np.tile(pred[:4], (3, 1, 1))  # every row the same: no row effect, no interaction
    var_rows, var_cols, ms_int = terms(same_rows, np.zeros((1, 1, 200), np.float32), 3, 4)
    assert np.abs(var_rows).max() < 1e-12 and np.abs(ms_int).max() < 1e-12


def test_terms_share_one_pass_and_ignore_the_target():
    pred, target = crossed_members()
    aux = {}
    first = st.CrossedMeanSquare("var_rows", 3, 4).compute(torch.from_numpy(pred), torch.from_numpy(target), aux)
    assert list(aux) == ["crossed_mean_squares_3x4"]
    other = torch.from_numpy(target + 10.0)
    again = st.CrossedMeanSquare("var_rows", 3, 4).compute(torch.from_numpy(pred), other)
    assert torch.equal(first, again)


@pytest.mark.parametrize("rows, cols", [(1, 4), (4, 1), (2.0, 3), (True, 3), (2, "3")])
def test_layout_must_be_integers_of_at_least_two(rows, cols):
    with pytest.raises(ValueError, match="must be an integer >= 2"):
        metrics.from_spec({"crossed_anova": {"rows": rows, "cols": cols}})


def test_member_count_must_fill_the_table(fake_sources):
    pred, target = crossed_members(3, 4)
    statistic = st.CrossedMeanSquare("ms_int", 2, 5)
    with pytest.raises(ValueError, match="built for 2 x 5 = 10 members but the frame has 12"):
        statistic.compute(torch.from_numpy(pred), torch.from_numpy(target))
    with pytest.raises(ValueError, match="reads 2 x 3 = 6 members, the run has 5"):
        metrics.build([SPEC], members=5)
    with pytest.raises(ValueError, match="crossed term must be one of"):
        st.CrossedMeanSquare("total", 2, 3)
    forecast, targets = fake_sources(members=4)
    with pytest.raises(ValueError, match="the run has 4"):
        Evaluation(forecast, targets, INITS, "24h", [SPEC])


def test_spec_round_trip():
    metric = metrics.from_spec(SPEC)
    assert metric.spec == SPEC and metric.min_members == ROWS * COLS
    assert metrics.from_spec(json.loads(json.dumps(metric.spec))).statistics.keys() == metric.statistics.keys()


def test_crossed_anova_end_to_end(fake_sources, tmp_path):
    """The fake members are offset by `spread * (m - (M - 1) / 2)`: on a row-major table that is additive, row
    effect `spread * cols * k`, column effect `spread * j`, so the interaction is 0 and the two variances are known
    at every node, lead and init."""
    spread = 0.8
    forecast, targets = fake_sources(members=ROWS * COLS, drift=0.5, spread=spread)
    evaluation = Evaluation(forecast, targets, INITS, "24h", ["rmse", SPEC])
    state = evaluation.run()
    dataset = state.to_xarray(evaluation.metrics)
    anova = dataset["crossed_anova"]
    assert anova.dims == ("lead_time", "bin", "variable", "region", "anova_term")
    assert dataset["anova_term"].values.tolist() == ["var_rows", "var_cols", "ms_int"]
    values = anova.sel(bin="all").values
    np.testing.assert_allclose(values[..., 0], np.var(spread * COLS * np.arange(ROWS), ddof=1), rtol=1e-6)
    np.testing.assert_allclose(values[..., 1], np.var(spread * np.arange(COLS), ddof=1), rtol=1e-6)
    assert np.abs(values[..., 2]).max() < 1e-10
    assert json.loads(dataset.attrs["metrics"]) == ["rmse", SPEC]

    path = tmp_path / "anova.nc"
    write(dataset, path)
    with xr.open_dataset(path, decode_timedelta=True) as stored:
        assert stored["crossed_anova"].dims == anova.dims
    loaded = load_state(path)
    rebuilt = metrics.build(json.loads(dataset.attrs["metrics"]), members=ROWS * COLS)
    np.testing.assert_array_equal(loaded.to_xarray(rebuilt)["crossed_anova"].values, anova.values)

    shards = [evaluation.run([init]) for init in INITS]
    parts = [str(tmp_path / f"part{i}.nc") for i in range(len(INITS))]
    for shard, part in zip(shards, parts):
        write(shard.to_xarray(evaluation.metrics), part)
    output = tmp_path / "merged.nc"
    main(["merge", *parts, "-o", str(output)])
    with xr.open_dataset(output, decode_timedelta=True) as merged:
        xr.testing.assert_allclose(merged["crossed_anova"].load(), anova, rtol=1e-14)


def test_crossed_anova_does_not_perturb_the_other_sums(fake_sources):
    base_metrics = ["rmse", "crps", "spread"]
    forecast, targets = fake_sources(members=ROWS * COLS, drift=0.5, spread=0.3)
    base = Evaluation(forecast, targets, INITS, "24h", base_metrics).run()
    forecast, targets = fake_sources(members=ROWS * COLS, drift=0.5, spread=0.3)
    extended = Evaluation(forecast, targets, INITS, "24h", [*base_metrics, SPEC]).run()
    assert all(torch.equal(extended.sums[name], total) for name, total in base.sums.items())
    assert torch.equal(extended.weights, base.weights)
