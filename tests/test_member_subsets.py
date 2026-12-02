"""`member_subsets`: sub-ensembles of one rollout (leading members 1..m, or named lists of member positions)."""

import datetime
import os

import numpy as np
import pytest
import torch
import xarray as xr

from anemoi.evaluation.__main__ import format_output_path
from anemoi.evaluation.config import EvaluationConfig
from anemoi.evaluation.evaluate import MultiEvaluation
from anemoi.evaluation.evaluate import build
from anemoi.evaluation.frame import Frame
from anemoi.evaluation.frame import Grid
from anemoi.evaluation.member_subsets import select_members
from anemoi.evaluation.output import merge
from anemoi.evaluation.sources.fake import ArrayTargets
from anemoi.evaluation.sources.fake import FakeForecastSource

HOUR = datetime.timedelta(hours=1)
T0 = datetime.datetime(2024, 1, 1)
N = 40
VARIABLES = ["2t", "msl", "tp"]
DATES = [T0 + 6 * k * HOUR for k in range(6)]
WET = {"label": "wet", "thresholds": {"tp": 0.5}}
METRICS = ["rmse", "mae", "bias", "crps", "fair_crps", "spread", "spread_skill", "member_rmse", "rank_histogram"]
METRICS += [{"brier": WET}, {"reliability": WET}]
RUN = {
    "forecast": {"persistence": {"timestep": "6h"}},  # replaced by the forecast given to `build`
    "lead_time": "18h",
    "init_times": {"dates": [T0.isoformat(), (T0 + 6 * HOUR).isoformat()]},
    "metrics": METRICS,
    "weights": {"uniform": {}},
    "regions": {"all": "all", "south": {"bbox": {"north": 50.0, "west": -10.0, "south": 30.0, "east": 20.0}}},
    "include_lead_zero": True,
    "forecast_minimum": {"tp": 0.0},
}


class CountingTargets(ArrayTargets):
    reads = 0

    def frame(self, *args, **kwargs):
        type(self).reads += 1
        return super().frame(*args, **kwargs)


def _targets(cls=ArrayTargets):
    rng = np.random.default_rng(0)
    lat, lon = np.linspace(40.0, 60.0, N), np.linspace(-5.0, 15.0, N)
    fields = {
        date: np.stack([280 + rng.normal(0, 2, N), 1e5 + rng.normal(0, 300, N), np.abs(rng.normal(0, 1, N))]).astype(
            np.float32
        )
        for date in DATES
    }
    return cls(Grid(lat, lon), VARIABLES, fields)


class IndexedMembers(FakeForecastSource):
    """Member i = persistence + drift per step + a noise field of its own, which depends on (i, init time, step)
    only and not on the ensemble size, as the seeded members of a model do; lead 0 differs per member too."""

    rollouts = 0
    initial = 0
    checks = 0
    ids = None  # the members' identities (their noise), by default 0..M-1: a run of chosen members alone

    @staticmethod
    def _noise(member, init_time, step, shape):
        rng = np.random.default_rng([member, int(init_time.timestamp()), step])
        return torch.from_numpy(rng.normal(size=shape).astype(np.float32))

    def _members(self, base, init_time, step, scale):
        ids = range(self.members) if self.ids is None else self.ids
        noise = torch.stack([self._noise(i, init_time, step, base.shape[1:]) for i in ids])
        return (base + step * self.drift + scale * noise).float()

    def frames(self, init_time, lead_time, variables, device):
        type(self).rollouts += 1
        base = self.targets.frame(init_time, variables, device)
        for step, lead in enumerate(self.lead_times(lead_time), 1):
            yield Frame(
                init_time, lead, init_time + lead, list(variables), self._members(base, init_time, step, self.spread)
            )

    def initial_frame(self, init_time, variables, device):
        type(self).initial += 1
        base = self.targets.frame(init_time, variables, device)
        return Frame(init_time, 0 * HOUR, init_time, list(variables), self._members(base, init_time, 0, 0.1))

    def check_init_times(self, init_times, lead_time):
        type(self).checks += 1


@pytest.fixture(autouse=True)
def _reset():
    IndexedMembers.rollouts = IndexedMembers.initial = IndexedMembers.checks = 0
    CountingTargets.reads = 0


def _forecast(members):
    return IndexedMembers(_targets(), 6 * HOUR, members=members, drift=0.3, spread=0.8, device="cpu")


def _alone(members):
    """The run of the first `members` members on their own, or of the members at the positions `members`."""
    if isinstance(members, int):
        forecast = _forecast(members)
    else:
        forecast = _forecast(len(members))
        forecast.ids = list(members)
    evaluation = build(RUN, forecast=forecast, targets=_targets())
    return evaluation.run().to_xarray(evaluation.metrics)


def _assert_same(got: xr.Dataset, expected: xr.Dataset, label: str) -> None:
    assert sorted(got.data_vars) == sorted(expected.data_vars), label
    for name in expected.data_vars:
        xr.testing.assert_equal(got[name], expected[name])
    assert got.attrs["members"] == expected.attrs["members"], label


def test_each_subset_equals_a_run_of_its_members_from_one_rollout():
    evaluation = build({**RUN, "member_subsets": [2, 3, 5]}, forecast=_forecast(5), targets=_targets(CountingTargets))
    assert isinstance(evaluation, MultiEvaluation) and evaluation.kind == "member_subset"
    assert evaluation.dataset_names == ["2", "3", "5"]
    assert IndexedMembers.checks == 1  # the date check opens every member's input: once, not once per subset
    states = evaluation.run()
    assert IndexedMembers.rollouts == 2  # one rollout per init time, shared by the subsets
    assert IndexedMembers.initial == 2  # one lead-0 frame per init time
    assert CountingTargets.reads == 2 * 4  # one target row per valid time (lead 0 and three leads), not per subset
    for name, members in (("2", 2), ("3", 3), ("5", 5)):
        state = states[name]
        assert state.attrs["member_subset"] == name and state.members == members
        got = state.to_xarray(evaluation.metrics[name])
        _assert_same(got, _alone(members), f"subset {name}")
        assert got.attrs["member_subset"] == name
    # the subsets are different ensembles: a score that depends on the ensemble size differs
    crps = [states[name].to_xarray(evaluation.metrics[name])["crps"].isel(lead_time=-1).values for name in ("2", "5")]
    assert not np.allclose(*crps)
    plans = evaluation.plan(step_time=1.0)["datasets"]
    calls = evaluation.evaluations["2"].model_calls_per_init()[0]
    for name in ("2", "3", "5"):  # the device holds and the model runs the rollout's 5 members, whatever the subset
        assert plans[name]["time"]["model_per_init_s"] == calls * 5 * 1.0
        assert plans[name]["bytes"]["frame"] == 5 * len(VARIABLES) * N * 4


def test_named_member_lists_equal_runs_of_those_members_from_one_rollout():
    """Named lists of member positions, in any order and across the member axis, score the forecasts of those
    members alone; the rollout, the lead-0 frame, the date check and the target rows are still shared."""
    lists = {"eda1x3": [0, 1, 2], "spread": [4, 0, 2], "tail+2": [3, 4], "pair": [3, 1], "all": [0, 1, 2, 3, 4]}
    evaluation = build({**RUN, "member_subsets": lists}, forecast=_forecast(5), targets=_targets(CountingTargets))
    assert evaluation.dataset_names == list(lists)
    states = evaluation.run()
    assert (IndexedMembers.checks, IndexedMembers.rollouts, IndexedMembers.initial) == (1, 2, 2)
    assert CountingTargets.reads == 2 * 4
    for name, members in lists.items():
        state = states[name]
        assert state.attrs["member_subset"] == name and state.members == len(members)
        _assert_same(state.to_xarray(evaluation.metrics[name]), _alone(members), f"subset {name}")
    assert evaluation.evaluations["spread"].forecast.describe()["member_positions"] == [4, 0, 2]
    # the same members in another order are the same ensemble (up to the float32 summation order)
    again = build(
        {**RUN, "member_subsets": {"a": [0, 2, 4], "b": [4, 2, 0]}}, forecast=_forecast(5), targets=_targets()
    )
    scores = {name: state.to_xarray(again.metrics[name]) for name, state in again.run().items()}
    for key in ("crps", "fair_crps", "spread", "rmse", "rank_histogram"):
        np.testing.assert_allclose(scores["a"][key].values, scores["b"][key].values, rtol=1e-6, err_msg=key)


def test_select_members_views_leading_members_and_runs_and_copies_other_lists():
    data = torch.arange(6 * 2 * 3, dtype=torch.float32).reshape(6, 2, 3)
    frame = Frame(T0, 6 * HOUR, T0 + 6 * HOUR, ["2t", "msl"], data)
    for selection, expected, view in (
        (4, [0, 1, 2, 3], True),
        ((2, 3, 4), [2, 3, 4], True),
        ((5, 0, 3), [5, 0, 3], False),
    ):
        subset = select_members(frame, selection)
        assert torch.equal(subset.data, data[expected]), selection
        assert (subset.data.untyped_storage().data_ptr() == data.untyped_storage().data_ptr()) is view, selection
    assert select_members(frame, tuple(range(6))) is frame
    with pytest.raises(ValueError, match="member 6 of a 6-member frame"):
        select_members(frame, (0, 6))


def test_shards_of_a_subset_merge_into_the_whole_run():
    config = {**RUN, "member_subsets": [2, 4]}
    whole = build(config, forecast=_forecast(4), targets=_targets()).run()
    first = build(config, forecast=_forecast(4), targets=_targets()).run([T0])
    second = build(config, forecast=_forecast(4), targets=_targets()).run([T0 + 6 * HOUR])
    for name in ("2", "4"):
        merged = merge([first[name], second[name]])
        assert merged.init_times == whole[name].init_times and merged.members == whole[name].members
        for key, total in whole[name].sums.items():
            torch.testing.assert_close(merged.sums[key], total, rtol=0, atol=0, equal_nan=True, msg=f"{name} {key}")
        assert torch.equal(merged.weights, whole[name].weights)
    with pytest.raises(ValueError, match="member subsets"):
        merge([first["2"], second["4"]])


def test_config_and_build_checks():
    for sizes in ([], [0, 2], [3, 2], [2, 2], {}, {"a": []}, {"a": [0, 0]}, {"a": [-1, 2]}, {"a/b": [0]}, {"": [0]}):
        with pytest.raises(ValueError, match="member_subsets"):
            EvaluationConfig.model_validate({**RUN, "member_subsets": sizes})
    lists = EvaluationConfig.model_validate({**RUN, "member_subsets": {"eda1x2": [0, 5], "ctrl": [1]}})
    assert lists.member_subset_selections() == {"eda1x2": (0, 5), "ctrl": (1,)}
    assert EvaluationConfig.model_validate({**RUN, "member_subsets": [2, 5]}).member_subset_selections() == {
        "2": 2,
        "5": 5,
    }
    with pytest.raises(ValueError, match="member subset b: member_subsets: member 5 of a 5-member forecast"):
        build({**RUN, "member_subsets": {"a": [0, 4], "b": [1, 5]}}, forecast=_forecast(5), targets=_targets())
    with pytest.raises(ValueError, match="member_subset"):
        EvaluationConfig.model_validate({**RUN, "member_subsets": [2], "output": {"path": "out/run-{shard}.nc"}})
    EvaluationConfig.model_validate({**RUN, "member_subsets": [2], "output": {"path": "out/m{member_subset}/run.nc"}})
    truths = {"an": {"targets": {"anemoi_dataset": {"dataset": "an"}}, "variables": ["2t"]}}
    with pytest.raises(ValueError, match="cannot be combined"):
        EvaluationConfig.model_validate({**RUN, "truths": truths, "member_subsets": [2]})
    with pytest.raises(ValueError, match="a subset of 6 members of a 5-member forecast"):
        build({**RUN, "member_subsets": [2, 6]}, forecast=_forecast(5), targets=_targets())
    with pytest.raises(ValueError, match="member subset 1:"):
        build({**RUN, "member_subsets": [1, 5]}, forecast=_forecast(5), targets=_targets())
    assert format_output_path("out/m{member_subset}/run-{shard}.nc", 1, 4, "10", "member_subset") == "out/m10/run-1.nc"
    with pytest.raises(ValueError, match="member_subset"):
        format_output_path("out/run-{shard}.nc", 1, 4, "10", "member_subset")


def test_subsets_of_an_inference_rollout_equal_runs_with_fewer_members(tmp_path, monkeypatch):
    """Through the anemoi-inference source: the members are seeded by their index, so members 1..m of a 5-member
    rollout are the members of a run with `members: m`, lead 0 included."""
    import _multi_dataset as fixture
    from test_member_parallel import _config
    from test_member_parallel import _launcher_env
    from test_member_parallel import _noisy_runners

    for name in _launcher_env(os.environ):
        monkeypatch.delenv(name)
    checkpoint = fixture.save_checkpoint(tmp_path / "era5.ckpt", ("era5",))
    _noisy_runners(monkeypatch, checkpoint, ("era5",))
    config = {**_config(tmp_path, "sub", checkpoint, 5, include_lead_zero=True), "member_subsets": [2, 5]}
    config["output"] = {"path": str(tmp_path / "sub-{member_subset}-{shard}-{shards}.nc")}
    subsets = build(config)
    try:
        states = subsets.run()
    finally:
        subsets.close()
    for members in (2, 5):
        alone = build(_config(tmp_path, f"m{members}", checkpoint, members, include_lead_zero=True))
        try:
            expected = alone.run().to_xarray(alone.metrics)
        finally:
            alone.close()
        got = states[str(members)].to_xarray(subsets.metrics[str(members)])
        _assert_same(got, expected, f"subset {members}")
        assert (got["spread"].isel(lead_time=slice(1, None)).values > 0).all()  # the members differ


@pytest.mark.parametrize("subsets", [[2, 5], {"ends": [4, 0], "mid": [1, 2, 3]}], ids=["leading", "lists"])
def test_a_member_group_writes_the_files_of_the_unsplit_subsets(tmp_path, monkeypatch, subsets):
    """`run --member-group` on 3 spawned gloo ranks writes, for every subset, the file of the unsplit run of the
    same config (bit for bit apart from the summed counters): leading subsets (the subset of 2 lying on rank 0's
    members only) and lists whose members lie on different ranks."""
    import _multi_dataset as fixture
    import yaml
    from test_member_parallel import CLI_THREADS
    from test_member_parallel import _cli_worker
    from test_member_parallel import _config
    from test_member_parallel import _free_port
    from test_member_parallel import _launcher_env
    from test_member_parallel import _patch
    from test_member_parallel import _same_file
    from test_member_parallel import _spawn

    from anemoi.evaluation.__main__ import main

    for name in _launcher_env(os.environ):
        monkeypatch.delenv(name)
    checkpoint = fixture.save_checkpoint(tmp_path / "era5.ckpt", ("era5",))
    case = {"kind": "forecaster", "checkpoint": str(checkpoint), "names": ("era5",)}
    _patch(monkeypatch, case)

    def config(label):
        path = str(tmp_path / f"{label}-{{member_subset}}-{{shard}}-{{shards}}.nc")
        content = {**_config(tmp_path, label, checkpoint, 5, include_lead_zero=True), "member_subsets": subsets}
        content["output"] = {"path": path}
        (tmp_path / f"{label}.yaml").write_text(yaml.safe_dump(content))
        return str(tmp_path / f"{label}.yaml")

    threads = torch.get_num_threads()
    torch.set_num_threads(CLI_THREADS)
    try:
        main(["run", config("unsplit")])
    finally:
        torch.set_num_threads(threads)
    cases = [{**case, "config": config("split"), "ranks": 3, "port": _free_port(), "args": []}]
    _spawn(_cli_worker, 3, cases, timeout=180.0)
    for subset in [str(name) for name in subsets]:
        _same_file(str(tmp_path / f"split-{subset}-0-1.nc"), str(tmp_path / f"unsplit-{subset}-0-1.nc"), 3)
