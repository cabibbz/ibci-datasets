"""The common in-memory form every reader produces and every writer consumes.

A reader turns one source file into one or more :class:`Recording` objects. Writers
(NWB, torch_brain) only ever see :class:`Recording`, so each dataset is parsed once.

Releases differ in bin size, threshold, normalization and layout, so a Recording
carries that provenance with it. Nothing here pools or re-normalizes data.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import Any

import numpy as np


@dataclasses.dataclass
class Channels:
    """One row per recording channel (electrode)."""

    ids: np.ndarray  # (C,) str, unique within the recording, e.g. "v6v-07"
    arrays: np.ndarray  # (C,) str, the array each channel belongs to, e.g. "v6v"
    locations: np.ndarray  # (C,) str, brain area, e.g. "ventral 6v"

    def __post_init__(self) -> None:
        n = len(self.ids)
        if len(self.arrays) != n or len(self.locations) != n:
            raise ValueError("Channels: ids, arrays and locations must have equal length")
        if len(set(self.ids.tolist())) != n:
            raise ValueError("Channels: ids must be unique")

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def empty(cls) -> "Channels":
        """No channels, for releases that hold sorted units only."""
        e = np.array([], dtype=str)
        return cls(ids=e, arrays=e.copy(), locations=e.copy())


@dataclasses.dataclass
class Feature:
    """One binned neural feature over all channels, e.g. threshold crossings."""

    name: str  # "threshold_crossings" | "spike_band_power" | ...
    data: np.ndarray  # (T, C) float32, aligned with Recording.timestamps and .channels
    unit: str  # "count", "z-score", ...
    description: str
    threshold_rms: float | None = None  # e.g. -4.5 for -4.5 x RMS crossings
    normalization: str = "none"  # how the release normalized it, in words


@dataclasses.dataclass
class Signal:
    """A non-neural signal sampled on the recording's bins, e.g. cursor position."""

    name: str  # "cursor_position", "assist_amount", ...
    data: np.ndarray  # (T,) or (T, D), aligned with Recording.timestamps
    unit: str
    description: str
    components: tuple[str, ...] = ()  # names of the D columns, e.g. ("x", "y")


@dataclasses.dataclass
class Units:
    """Spike-sorted units, kept apart from Channels (which are electrodes).

    Releases often do not say which electrode a unit came from, so a unit refers to no
    channel; what is known about it (brain area, its index in the release) goes in
    ``columns``. ``binned`` holds the release's own binned versions of the units, if any,
    as Features of shape (T, U) on the recording's timestamps, columns in unit order.
    """

    ids: np.ndarray  # (U,) str, unique within the recording, e.g. "6d-007"
    spike_times: list[np.ndarray]  # U arrays, float64 seconds on the recording's timeline, sorted
    columns: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)  # each (U,)
    descriptions: dict[str, str] = dataclasses.field(default_factory=dict)
    binned: list[Feature] = dataclasses.field(default_factory=list)
    description: str = ""  # how the units were sorted, in words
    resolution: float | None = None  # smallest spike-time step in seconds, e.g. 1 / 30000

    def __post_init__(self) -> None:
        n = len(self.ids)
        if self.resolution is not None and not self.resolution > 0:
            raise ValueError("Units: resolution must be positive")
        if len(set(np.asarray(self.ids).tolist())) != n:
            raise ValueError("Units: ids must be unique")
        if len(self.spike_times) != n:
            raise ValueError(f"Units: {len(self.spike_times)} spike trains for {n} ids")
        for uid, s in zip(np.asarray(self.ids).tolist(), self.spike_times):
            if not isinstance(s, np.ndarray) or s.ndim != 1 or s.dtype != np.float64:
                raise ValueError(f"Units: spike times of {uid!r} must be a 1-D float64 array")
            if not np.all(np.isfinite(s)) or np.any(np.diff(s) < 0):
                raise ValueError(f"Units: spike times of {uid!r} must be finite and sorted")
        for k, v in self.columns.items():
            if len(v) != n:
                raise ValueError(f"Units: column {k!r} has {len(v)} rows, expected {n}")
        names = [f.name for f in self.binned]
        if len(set(names)) != len(names):
            raise ValueError("Units: binned feature names must be unique")
        for f in self.binned:
            if f.data.ndim != 2 or f.data.shape[1] != n:
                raise ValueError(f"Units: binned feature {f.name!r} has shape {f.data.shape}, expected (T, {n})")

    def __len__(self) -> int:
        return len(self.ids)


@dataclasses.dataclass
class Trials:
    """Trial table. ``start`` and ``end`` are seconds on the recording's timeline."""

    start: np.ndarray  # (N,) float64
    end: np.ndarray  # (N,) float64
    columns: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)
    descriptions: dict[str, str] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.start)
        if len(self.end) != n:
            raise ValueError("Trials: start and end must have equal length")
        if np.any(self.end <= self.start):
            raise ValueError("Trials: every trial must end after it starts")
        for k, v in self.columns.items():
            if len(v) != n:
                raise ValueError(f"Trials: column {k!r} has {len(v)} rows, expected {n}")

    def __len__(self) -> int:
        return len(self.start)


@dataclasses.dataclass
class Recording:
    """One session (or one session split) from one dataset."""

    dataset_id: str  # catalog id, e.g. "card2024_speech"
    session_id: str  # unique within the dataset, e.g. "t15.2023.08.11_train"
    participant_id: str  # consortium code, e.g. "T15"
    split: str | None  # release split ("train" / "val" / "test") or None
    bin_size_s: float
    timestamps: np.ndarray  # (T,) float64, bin centres in seconds
    channels: Channels
    features: list[Feature]
    trials: Trials | None = None
    session_date: dt.date | None = None
    post_implant_day: int | None = None
    task: str = ""
    timeline: str = "continuous"  # "continuous" or "concatenated-trials"
    provenance: dict[str, Any] = dataclasses.field(default_factory=dict)
    behavior: list[Signal] = dataclasses.field(default_factory=list)
    units: Units | None = None  # sorted units, if the release has them

    def __post_init__(self) -> None:
        t = len(self.timestamps)
        if t and np.any(np.diff(self.timestamps) <= 0):
            raise ValueError("Recording: timestamps must be strictly increasing")
        names = [f.name for f in self.features]
        if self.units is not None:
            for f in self.units.binned:
                if f.data.shape[0] != t:
                    raise ValueError(
                        f"Recording: binned unit feature {f.name!r} has {f.data.shape[0]} rows, expected {t}")
            names += [f.name for f in self.units.binned]  # written side by side, so names must differ
        if len(set(names)) != len(names):
            raise ValueError("Recording: feature names must be unique")
        for f in self.features:
            if f.data.shape != (t, len(self.channels)):
                raise ValueError(
                    f"Recording: feature {f.name!r} has shape {f.data.shape}, "
                    f"expected {(t, len(self.channels))}"
                )
        names = [s.name for s in self.behavior]
        if len(set(names)) != len(names):
            raise ValueError("Recording: behavior signal names must be unique")
        for s in self.behavior:
            if s.data.ndim not in (1, 2) or s.data.shape[0] != t:
                raise ValueError(
                    f"Recording: behavior signal {s.name!r} has shape {s.data.shape}, expected ({t}, ...)"
                )
            if s.components and (s.data.ndim != 2 or len(s.components) != s.data.shape[1]):
                raise ValueError(f"Recording: behavior signal {s.name!r} components do not match its columns")

    def feature(self, name: str) -> Feature:
        for f in self.features:
            if f.name == name:
                return f
        raise KeyError(name)
