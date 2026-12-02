"""Sub-ensembles of one rollout scored from that rollout (`member_subsets:` in the config).

The model runs once per init time for all `M` members; every frame is then scored again for each subset, by that
subset's own `Evaluation` inside a `MultiEvaluation(kind="member_subset")`, which writes one result file per subset.
A subset is either a size `m`, the leading members `1..m`, or an explicit list of member positions (counted from 0
along the member axis, which is the global member order, also in a member group). A member does not depend on the
ensemble size (its seed is its index's), so a subset scores exactly the forecasts of a run of those members alone:
`members: m` and the first `m` seeds, or for a list the list's member inputs and seeds.

What every subset would otherwise repeat is done once: the date check of the inputs, the lead-0 frame of an init
time and the target row of a valid time.
"""

from __future__ import annotations

import dataclasses
import datetime
from collections.abc import Iterator
from collections.abc import Mapping
from typing import Any

import torch

from anemoi.evaluation.frame import Frame

Selection = int | tuple[int, ...]  # the leading `m` members, or the positions of the members


def leading_members(frame: Frame, members: int) -> Frame:
    """`frame` restricted to its first `members` members, a view of its data (no copy)."""
    if members > frame.members:
        raise ValueError(f"a subset of {members} members of a {frame.members}-member frame")
    return frame if members == frame.members else dataclasses.replace(frame, data=frame.data[:members])


def select_members(frame: Frame, selection: Selection) -> Frame:
    """`frame` restricted to a subset: its leading `selection` members, or the members at the positions
    `selection`, in that order. Leading members and ascending runs of positions are views of the data; other
    lists a copy of the selected members."""
    if isinstance(selection, int):
        return leading_members(frame, selection)
    if max(selection) >= frame.members:
        raise ValueError(f"member {max(selection)} of a {frame.members}-member frame (members are counted from 0)")
    first = selection[0]
    if list(selection) == list(range(first, first + len(selection))):
        return (
            frame
            if len(selection) == frame.members
            else dataclasses.replace(frame, data=frame.data[first : first + len(selection)])
        )
    index = torch.as_tensor(selection, device=frame.data.device)
    return dataclasses.replace(frame, data=frame.data.index_select(0, index))


class _SubsetFrames(Mapping):
    """The subsets' frames of one step, each built when it is read and not kept: a copied subset lives only while
    it is scored, so a step never holds the copies of all its subsets at once."""

    def __init__(self, frame: Frame, selections: dict[str, Selection]) -> None:
        self._frame = frame
        self._selections = selections

    def __getitem__(self, name: str) -> Frame:
        return select_members(self._frame, self._selections[name])

    def __iter__(self) -> Iterator[str]:
        return iter(self._selections)

    def __len__(self) -> int:
        return len(self._selections)


class SubsetRollout:
    """`multi_frames` of one forecast source for several member subsets: `selections[name]` is subset `name`'s
    `Selection`. The lead-0 frame and the date check are shared by the subsets."""

    def __init__(self, source: Any, selections: dict[str, Selection]) -> None:
        self.source = source
        self.selections = dict(selections)
        self._checked: set[tuple] = set()
        self._initial: tuple[tuple, Frame] | None = None
        self._split = None

    def multi_frames(self, init_time, lead_time, variables: dict[str, list[str]], device) -> Iterator[dict[str, Frame]]:
        """One rollout of every member, each frame given to every subset as its members."""
        self._initial = None  # the lead-0 frames are scored before the rollout: free them before the first model call
        names = list(variables)
        wanted = variables[names[0]]
        if any(variables[name] != wanted for name in names):
            raise ValueError("the member subsets of a run score the same variables")
        # the subsets' frames are built from the step's frame when they are read (views, or copies for other lists);
        # the step's frame is released after the yield, so that no step is kept on the device through the next
        # model call (a generator's locals would be)
        selections = {name: self.selections[name] for name in names}
        for frame in self.source.frames(init_time, lead_time, wanted, device):
            split = _SubsetFrames(frame, selections)
            del frame
            yield split
            del split

    def initial_frame(self, init_time: datetime.datetime, variables: list[str], device: torch.device) -> Frame:
        """The lead-0 frame of every member, built once per init time and variables for all the subsets."""
        key = (init_time, tuple(variables), str(device))
        if self._initial is None or self._initial[0] != key:
            self._initial = None
            self._initial = (key, self.source.initial_frame(init_time, variables, device))
        return self._initial[1]

    def check_init_times(self, init_times: list[datetime.datetime], lead_time: datetime.timedelta) -> None:
        """The source's date check, run once for all the subsets (it opens every member's input)."""
        key = (tuple(init_times), lead_time)
        if key not in self._checked:
            self.source.check_init_times(init_times, lead_time)
            self._checked.add(key)

    def split_members(self, group: Any) -> None:
        """Split the rollout's members over a member group, once for all the subsets."""
        if getattr(self.source, "split_members", None) is None:
            raise ValueError(
                f"{type(self.source).__name__} cannot split its members over ranks, only an anemoi_inference "
                "forecast can"
            )
        if self._split is not group:
            self.source.split_members(group)
            self._split = group

    def __getattr__(self, name: str) -> Any:
        if name in ("source", "selections", "_checked", "_initial", "_split"):
            raise AttributeError(name)
        return getattr(self.source, name)

    def close(self) -> None:
        """Release the forecast source."""
        self._initial = None
        self.source.close()


class MemberSubsetForecast:
    """One subset of the members of the forecast source of `rollout` (its leading `selection` members, or the
    members at the positions `selection`), as the forecast source of one subset's `Evaluation`; everything but the
    members is the source's."""

    def __init__(self, rollout: SubsetRollout, selection: Selection) -> None:
        total = rollout.source.members
        if isinstance(selection, int):
            if not 1 <= selection <= total:
                raise ValueError(f"member_subsets: a subset of {selection} members of a {total}-member forecast")
            members = selection
        else:
            selection = tuple(selection)
            if not selection or len(set(selection)) != len(selection) or min(selection) < 0:
                raise ValueError(f"member_subsets: a list of distinct member positions, got {list(selection)}")
            if max(selection) >= total:
                raise ValueError(
                    f"member_subsets: member {max(selection)} of a {total}-member forecast (members are counted from 0)"
                )
            members = len(selection)
        self.rollout = rollout
        self.selection = selection
        self.members = members

    @property
    def rollout_members(self) -> int:
        """The members of the shared rollout, which the device holds and the model runs (for the plan)."""
        return self.rollout.source.members

    def frames(self, init_time, lead_time, variables, device) -> Iterator[Frame]:
        """The source's frames restricted to this subset (a run of this subset alone; a `member_subsets` run
        goes through `SubsetRollout.multi_frames`)."""
        for frame in self.rollout.source.frames(init_time, lead_time, variables, device):
            subset = select_members(frame, self.selection)
            del frame
            yield subset
            del subset

    def initial_frame(self, init_time, variables, device) -> Frame:
        """The shared lead-0 frame restricted to this subset."""
        return select_members(self.rollout.initial_frame(init_time, variables, device), self.selection)

    def check_init_times(self, init_times, lead_time) -> None:
        self.rollout.check_init_times(init_times, lead_time)

    def split_members(self, group: Any) -> None:
        self.rollout.split_members(group)

    def describe(self) -> dict:
        return {
            **self.rollout.source.describe(),
            "members": self.members,
            "rollout_members": self.rollout.source.members,
            **({} if isinstance(self.selection, int) else {"member_positions": list(self.selection)}),
        }

    def __getattr__(self, name: str) -> Any:
        if name in ("rollout", "selection", "members"):
            raise AttributeError(name)
        return getattr(self.rollout.source, name)

    def close(self) -> None:
        self.rollout.source.close()


class SharedTargets:
    """One target source for all the subsets: the row of a valid time is read once and handed to every subset
    (they score the same variables, one after the other, at every frame)."""

    def __init__(self, source: Any) -> None:
        self.source = source
        self._last: tuple[tuple, torch.Tensor] | None = None

    def frame(self, valid_time: datetime.datetime, variables: list[str], device: torch.device) -> torch.Tensor:
        key = (valid_time, tuple(variables), str(device))
        if self._last is None or self._last[0] != key:
            self._last = None
            self._last = (key, self.source.frame(valid_time, variables, device))
        return self._last[1]

    def __getattr__(self, name: str) -> Any:
        if name in ("source", "_last"):
            raise AttributeError(name)
        return getattr(self.source, name)

    def close(self) -> None:
        self._last = None
        self.source.close()
