"""Reader for Willsey et al. 2025 (Nat Med), finger decoding and quadcopter control (T5).

Source: https://datadryad.org/dataset/doi:10.5061/dryad.1jwstqk4f (CC0-1.0).
Companion code: https://github.com/WillseyBCILab/BCI_Finger_Decoding_Quadcopter
(``ManuscriptFigsFinal.ipynb`` ``LoadData`` and ``CalculateTrialStats``; ``t5_parse.m``).

One zip, ``FingerDecodingQuadcopterData.zip``, under ``Data/``:

* ``<YYYYMMDD>/RedisMat/t5_t5.YYYY.MM.DD_Data_RedisMat_<YYYYMMDD>_<HHMMSS>_(<block>).mat``:
  58 closed-loop finger blocks on 7 days (2023-03-09 to 04-13), MATLAB v5. ``binnedNeural_hlfp``
  (T x 256, float32), ``binnedNeural_redisClock`` / ``binnedNeural_xpcClock`` (ms); task
  streams ``binned_taskOutput_stream_{redis_clock, estimated, target, hand_color}`` (virtual
  finger positions and targets, 6 columns: thumb flexion, thumb abduction, index, middle,
  ring, small, in 0-1); ``holdTime`` and ``fn_hold_threshold`` (strings, s and half-width).
* ``OpenLoopData/``: two blocks of 2023-04-06 where T5 attempted to move his fingers along
  with virtual fingers; ``binnedNeural_hlfp`` / ``binnedNeural_redisClock`` and
  ``taskOutput_stream_{redis_clock, target, hand_color}`` (hand_color 2 = fingers moving to
  the target, 1 or 3 = stationary, per the README).
* ``20230712/RedisMat/..._(14).mat``: quadcopter x, y, z only (81,601 samples), with no neural
  data and no clock. Skipped: nothing to align it with.
* ``<day>/Decoders/``: PyTorch ``.pt`` decoders and their ``NetworkHyperParameters`` .mat
  files. Never opened (extract with ``--extract-suffix .mat`` and they are skipped too).

Findings from the data, beyond the README (checked on all 60 neural files):

* **Bins are 50 ms** (not stated in the README): ``binnedNeural_xpcClock`` steps by exactly
  50 ms after the start of every file; the Redis clock by 45-55 ms (99.6% within 49-51). The notebook
  also uses ``dt = 0.05``.
* **Each file starts with about 80 bins 20 ms apart** (then, in some files, one 10, 30, 40
  or 60 ms step), whose ``hlfp`` is 0.37-0.41 times the rest (per-file medians): ``hlfp`` is
  summed over each bin, so these are shorter bins (a 40 ms transition bin holds about 0.8
  times). The clocks therefore mark bin ends. These bins come before the task streams start;
  the notebook drops "the first 80 samples" when z-scoring and otherwise cuts the neural
  data to the task streams' time range, which removes them too. The reader starts each Recording
  at the first regular 50 ms bin (77-89 rows dropped per file, recorded in the provenance).
* Columns 192-255 of ``hlfp`` are zero in every file (T5 has 192 electrodes; the decoders'
  masks are 1 x 256). The reader keeps columns 0-191.
* The ``binned_taskOutput_stream_*`` fields are not on the neural bins despite the name:
  they run at about 1 kHz on the same Redis clock (84,000-424,000 samples against
  1,500-6,900 neural bins per file) and start about 7.3 s after the neural data in closed-loop
  files and about 2.4 s after in open-loop files. The reader samples them at each
  neural bin's Redis time (the last sample at or before it, no interpolation; NaN outside the
  streams), as behaviour signals. The notebook interpolates linearly instead.
* Index and middle, and ring and small, are identical in every sample (positions and
  targets), so there are 4 degrees of freedom; in 2-DOF blocks thumb abduction and
  ring-small stay at 0.5.
* Trials: ``hand_color`` (column 0; columns 1-3 are always 0) is 2 while a target is
  active. In closed loop it turns 2 about 10 ms after each target change and drops to 1 for
  about 10 ms between targets. A trial ends after the 0.5 s hold or at the ~10 s timeout:
  being inside every target (``fn_hold_threshold``) for the last ``holdTime`` matches
  "ended before 10 s" in 3,170 of 3,172 trials. ``success`` uses the notebook's criterion.
* Open loop: each file has 100 epochs of 2.0 s (hand_color 2), 1.0 s apart, with constant
  targets: 44 move one thumb DOF or one finger pair away from 0.5, each followed by an epoch
  whose targets return to 0.5, and 12 keep every target at 0.5. The companion
  ``RunAnalysis.m`` labels every all-0.5 epoch "rest", so its rest condition includes the 44
  returns; the trial column ``kind`` separates them.

* **On 2023-04-13 the arrays are swapped.** The release does not name the arrays; columns
  0-95 / 96-191 are labelled ``a1`` / ``a2``, which matches Pun 2024 T5 ``a1`` / ``a2`` and
  Deo 2026 T5 ``d2`` / ``d1`` (``ibci verify-mapping``). In all 20 blocks of 2023-04-13 the two
  halves are the other way round: each electrode's median spike band power, a stable
  per-electrode level, matches the other six days only after swapping the halves (r
  0.84-0.89, against 0.21-0.26 unswapped; every other block matches unswapped at 0.85-1.00),
  with channel order inside each array unchanged. ``verify-mapping`` agrees (``mismatch``
  against 2023-04-06 and 2023-03-14, both scorings, every resample, and against Pun 2024
  T5). For that day the reader labels columns 0-95 ``a2`` and 96-191 ``a1``, keeping the
  data as released; pool by channel id, not by column position.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Iterator

import numpy as np

from ..schema import Channels, Feature, Recording, Signal, Trials

DATASET_ID = "willsey2024_finger"
DOI = "doi:10.5061/dryad.1jwstqk4f"
BIN_S = 0.050
N_PER_ARRAY = 96
N_ELECTRODES = 192
LOCATION = "hand knob, precentral gyrus"
FINGERS = ("thumb_flexion", "thumb_abduction", "index", "middle", "ring", "small")
REGULAR_MS = (45, 55)  # a bin step inside this range is a regular 50 ms bin
REGULAR_RUN = 20  # the regular part starts with this many regular steps in a row

# Days whose files hold the two arrays in the opposite column order (see the module docstring).
SWAPPED_ARRAY_DATES = {dt.date(2023, 4, 13)}
SWAP_EVIDENCE = (
    "columns 0-95 and 96-191 are swapped relative to every other day of the release: per-electrode "
    "median spike band power matches the other days only after swapping the halves (r 0.84-0.89 vs "
    "0.21-0.26 straight, all 20 blocks; channel order inside each array preserved, r 0.81-0.89), and "
    "ibci verify-mapping gives 'mismatch' against 2023-04-06 and 2023-03-14 (both scorings, every "
    "resample) and against Pun 2024 T5; the reader therefore labels columns 0-95 a2 and 96-191 a1"
)

_FILE_RE = re.compile(
    r"t5_t5\.(\d{4})\.(\d{2})\.(\d{2})_Data_RedisMat_(\d{8})_(\d{6})_\((\d+)\)\.mat$")


def find_files(root: str | Path) -> list[Path]:
    """Block files with neural data: ``RedisMat`` and ``OpenLoopData`` .mat files.

    The quadcopter file (no neural data) is filtered out when read; ``Decoders`` folders are
    never listed."""
    found = [p for p in Path(root).rglob("t5_t5.*.mat")
             if _FILE_RE.search(p.name) and "Decoders" not in p.parts]

    def key(p: Path):
        m = _FILE_RE.search(p.name)
        return (m.group(1), m.group(2), m.group(3), m.group(5), int(m.group(6)))

    return sorted(found, key=key)


def channels(swapped: bool = False) -> Channels:
    """Channels in column order; ``swapped`` for files that hold array a2 first."""
    ids, arrays = [], []
    for a in (("a2", "a1") if swapped else ("a1", "a2")):
        for i in range(N_PER_ARRAY):
            ids.append(f"{a}-{i:02d}")
            arrays.append(a)
    return Channels(ids=np.array(ids), arrays=np.array(arrays), locations=np.full(len(ids), LOCATION))


def _first_regular_row(clock: np.ndarray) -> int:
    """First row that closes a regular 50 ms bin and starts a run of them.

    Clock values mark bin ends, so row ``i + 1`` is regular when ``clock[i + 1] - clock[i]``
    is; row 0's own length is unknown and it is never kept."""
    step = np.diff(clock)
    ok = (step >= REGULAR_MS[0]) & (step <= REGULAR_MS[1])
    run = min(REGULAR_RUN, len(ok))
    for i in range(len(ok) - run + 1):
        if ok[i:i + run].all():
            return i + 1
    raise ValueError("no run of regular 50 ms bins")


def _sample_at(src_clock: np.ndarray, values: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Last stream sample at or before each time in ``at`` (NaN outside the stream)."""
    idx = np.searchsorted(src_clock, at, side="right") - 1
    out = np.full((len(at),) + values.shape[1:], np.nan, dtype=np.float32)
    ok = (idx >= 0) & (at <= src_clock[-1])
    out[ok] = values[idx[ok]]
    return out


def _str_param(m: dict, key: str) -> float | None:
    if key not in m:
        return None
    return float(str(np.asarray(m[key]).ravel()[0]))


def read_file(path: str | Path) -> Recording | None:
    """Read one block file. Returns None for the quadcopter file (no neural data)."""
    import scipy.io

    path = Path(path)
    fm = _FILE_RE.search(path.name)
    if not fm:
        raise ValueError(f"not a Willsey 2024 block file: {path.name}")
    date = dt.date(int(fm.group(1)), int(fm.group(2)), int(fm.group(3)))
    block = int(fm.group(6))
    m = scipy.io.loadmat(str(path))
    if "binnedNeural_hlfp" not in m:
        return None
    open_loop = "OpenLoopData" in path.parts or "binned_taskOutput_stream_redis_clock" not in m

    hlfp = np.asarray(m["binnedNeural_hlfp"])
    redis = np.asarray(m["binnedNeural_redisClock"]).ravel().astype(np.int64)
    xpc = np.asarray(m["binnedNeural_xpcClock"]).ravel().astype(np.int64) if "binnedNeural_xpcClock" in m else None
    n = len(redis)
    if hlfp.ndim != 2 or hlfp.shape[0] != n or hlfp.shape[1] < N_ELECTRODES:
        raise ValueError(f"{path.name}: binnedNeural_hlfp has shape {hlfp.shape} for {n} clock rows")
    if xpc is not None and len(xpc) != n:
        raise ValueError(f"{path.name}: xpc clock has {len(xpc)} rows, expected {n}")
    if np.any(hlfp[:, N_ELECTRODES:] != 0):
        raise ValueError(f"{path.name}: hlfp columns {N_ELECTRODES}+ are not all zero")
    if np.any(np.diff(redis) <= 0):
        raise ValueError(f"{path.name}: binnedNeural_redisClock is not increasing")

    k0 = _first_regular_row(xpc if xpc is not None else redis)
    rows = slice(k0, n)
    r_clock = redis[rows]
    t_origin_ms = r_clock[0] - BIN_S * 1000  # start of the first kept bin (clock marks bin ends)
    timestamps = (r_clock - t_origin_ms) / 1000.0 - BIN_S / 2

    def to_rec_s(ms):
        return (np.asarray(ms, dtype=np.float64) - t_origin_ms) / 1000.0

    pre = "taskOutput_stream_" if open_loop else "binned_taskOutput_stream_"
    t_clock = np.asarray(m[pre + "redis_clock"]).ravel().astype(np.int64)
    target = np.asarray(m[pre + "target"], dtype=np.float32)
    color = np.asarray(m[pre + "hand_color"])
    color = (color if color.shape[0] == len(t_clock) else color.T)[:, 0].astype(np.int64)
    if target.shape != (len(t_clock), len(FINGERS)) or len(color) != len(t_clock):
        raise ValueError(f"{path.name}: task streams do not match their clock")
    if np.any(np.diff(t_clock) < 0):
        raise ValueError(f"{path.name}: task stream clock goes backwards")

    behavior = []
    est = None
    if not open_loop:
        est = np.asarray(m[pre + "estimated"], dtype=np.float32)
        if est.shape != target.shape:
            raise ValueError(f"{path.name}: estimated finger positions do not match the targets")
        behavior.append(Signal(
            "finger_position", _sample_at(t_clock, est, r_clock), "fraction of range",
            "Decoded virtual finger positions (binned_taskOutput_stream_estimated, ~1 kHz), taken at "
            "each bin's Redis time (last sample at or before it; NaN outside the stream). Index = "
            "middle and ring = small in every sample", FINGERS))
    behavior.append(Signal(
        "finger_target", _sample_at(t_clock, target, r_clock), "fraction of range",
        f"Finger targets ({pre}target), sampled like finger_position", FINGERS))
    behavior.append(Signal(
        "hand_color", _sample_at(t_clock, color.astype(np.float32), r_clock), "code",
        f"{pre}hand_color column 0: 2 while a target is active (fingers moving), 1 or 3 stationary; "
        "sampled like finger_position"))
    if xpc is not None:
        behavior.append(Signal(
            "xpc_clock", (xpc[rows] - xpc[k0]).astype(np.float64), "ms",
            "binnedNeural_xpcClock relative to the first kept bin (the real-time machine's clock)"))

    # Trials: epochs with hand_color == 2.
    up = np.flatnonzero(np.diff(np.r_[0, (color == 2).astype(np.int8)]) == 1)
    down = np.flatnonzero(np.diff(np.r_[(color == 2).astype(np.int8), 0]) == -1) + 1  # exclusive
    hold = _str_param(m, "holdTime")
    thr = _str_param(m, "fn_hold_threshold")
    starts, ends = [], []
    cols = {k: [] for k in ("success", "truncated", "kind", *[f"target_{f}" for f in FINGERS])}
    rec_end_ms = r_clock[-1]
    rec_start_ms = t_origin_ms
    prev_at_rest = True
    for a, b in zip(up, down):
        at_rest = bool(np.all(np.abs(target[a] - 0.5) < 1e-3))
        kind = ("rest" if prev_at_rest else "return") if at_rest else "move"
        prev_at_rest = at_rest
        t0 = t_clock[a]
        t1 = t_clock[b] if b < len(t_clock) else t_clock[-1]
        cut = b >= len(t_clock)
        if t1 <= rec_start_ms or t0 >= rec_end_ms:
            continue  # outside the neural data
        if t0 < rec_start_ms or t1 > rec_end_ms:
            cut = True
        t0, t1 = max(t0, rec_start_ms), min(t1, rec_end_ms)
        if t1 <= t0:
            continue
        starts.append(t0)
        ends.append(t1)
        tg = target[a]
        for f, v in zip(FINGERS, tg):
            cols[f"target_{f}"].append(float(v))
        cols["truncated"].append(cut)
        cols["kind"].append(kind)
        if est is None or hold is None or thr is None or cut:
            cols["success"].append(False)
        else:
            # the notebook's criterion: inside every target for the last holdTime of the trial,
            # i.e. samples with t > t_end - holdTime (a 500-sample window at 1 kHz, not 501)
            lo = np.searchsorted(t_clock, t_clock[b - 1] - hold * 1000, side="right")
            cols["success"].append(bool(np.all(np.abs(est[lo:b] - tg) < thr)))
    trials = None
    if starts:
        dtypes = {"success": bool, "truncated": bool, "kind": str}
        columns = {k: np.array(v, dtype=dtypes.get(k, np.float64)) for k, v in cols.items()}
        descriptions = {f"target_{f}": f"Target for {f.replace('_', ' ')} (0-1) during the trial"
                        for f in FINGERS}
        descriptions["truncated"] = "True if the trial was cut by the start or end of the neural data or the task stream"
        if open_loop:
            del columns["success"]
            descriptions["kind"] = ("move: some target leaves 0.5; return: every target is back at 0.5 after a "
                                    "move; rest: every target stays at 0.5 (the companion code calls both of the "
                                    "last two 'rest')")
        else:
            del columns["kind"]
            descriptions["success"] = ("Every finger within fn_hold_threshold of its target for the last holdTime "
                                       "of the trial (the companion notebook's criterion); False if truncated")
        trials = Trials(start=to_rec_s(starts), end=to_rec_s(ends), columns=columns, descriptions=descriptions)

    varying = [f for f, c in zip(FINGERS, target.T) if np.ptp(c) > 0]
    dof = 2 if set(varying) <= {"thumb_flexion", "index", "middle"} else 4
    if open_loop:
        task = ("Open-loop: T5 attempted single-finger movements in sync with virtual fingers moving to "
                "cued targets (2 s movements)")
    else:
        task = (f"Closed-loop finger BCI, {dof} degrees of freedom: T5 moved virtual fingers to targets "
                f"(hold {hold} s within {thr} of the target, ~10 s timeout)")
    return Recording(
        dataset_id=DATASET_ID,
        session_id=f"t5_{date.isoformat()}_block{block:02d}" + ("_openloop" if open_loop else ""),
        participant_id="T5",
        split=None,
        bin_size_s=BIN_S,
        timestamps=timestamps,
        channels=channels(swapped=date in SWAPPED_ARRAY_DATES),
        features=[Feature(
            name="spike_band_power",
            data=np.ascontiguousarray(hlfp[rows, :N_ELECTRODES], dtype=np.float32),
            unit="a.u.",
            description="Spike band power (binnedNeural_hlfp) per electrode, summed over each 50 ms bin "
                        "(values scale with bin length)",
            normalization="none (raw)")],
        behavior=behavior,
        trials=trials,
        session_date=date,
        task=task,
        timeline="continuous",
        provenance={
            "source": f"https://datadryad.org/dataset/{DOI}",
            "license": "CC0-1.0",
            "file": "/".join(path.parts[-3:]) if not open_loop else "/".join(path.parts[-2:]),
            "block": block,
            "subset": "open-loop" if open_loop else "closed-loop",
            "degrees_of_freedom": None if open_loop else dof,
            "task_parameters": {"hold_time_s": hold, "hold_threshold": thr},
            "leading_rows_dropped": k0,
            "leading_rows_note": "bins before the first regular 50 ms bin (20 ms bins and one transition "
                                 "bin; hlfp scales with bin length) are not converted",
            "padding_columns_dropped": int(hlfp.shape[1] - N_ELECTRODES),
            "behavior_alignment": "task streams (~1 kHz, Redis clock) sampled at each neural bin's Redis time, "
                                  "last sample at or before it; no interpolation",
            "time_origin": "start of the first converted bin (its Redis time minus 50 ms); the neural "
                           "clocks mark bin ends",
            "electrode_mapping_source": (
                SWAP_EVIDENCE if date in SWAPPED_ARRAY_DATES else
                "columns 0-95 = a1 and 96-191 = a2 by position; the release does not name the arrays. "
                "verify-mapping matches a1 / a2 to Pun 2024 T5 a1 / a2 and Deo 2026 T5 d2 / d1 (see ERRATA.md)"),
            **({"release_column_order": "a2, a1"} if date in SWAPPED_ARRAY_DATES else {}),
            "subject_sex": "M",
            "citation": "Willsey MS, Shah NP, Avansino DT, et al. A high-performance brain-computer interface "
                        "for finger decoding and quadcopter game control in an individual with paralysis. "
                        "Nat Med 31 (2025).",
            "doi": "doi:10.1038/s41591-024-03341-8",
            "experimenters": ["Willsey, Matthew S."],
            "institution": "Stanford University",
            "experiment_description": (
                "BrainGate2 participant T5 controlled virtual fingers (thumb in two dimensions, index-middle "
                "and ring-small groups) with a neural-network decoder of spike band power from two "
                "96-channel arrays in the hand knob area."
            ),
            "keywords": ["brain-computer interface", "finger decoding", "quadcopter", "BrainGate",
                         "intracortical", "spike band power"],
        },
    )


def iter_recordings(root: str | Path) -> Iterator[Recording]:
    files = find_files(root)
    if not files:
        raise FileNotFoundError(f"no t5_t5.*_Data_RedisMat_*.mat files under {root}")
    for p in files:
        rec = read_file(p)
        if rec is not None:
            yield rec


def read(root: str | Path) -> list[Recording]:
    return list(iter_recordings(root))


# Uniform per-file access, used by tools that select files before loading them.
def find_sources(root: str | Path) -> list[Path]:
    import scipy.io

    return [p for p in find_files(root)
            if any(name == "binnedNeural_hlfp" for name, _, _ in scipy.io.whosmat(str(p)))]


def read_source(path: str | Path) -> list[Recording]:
    rec = read_file(path)
    return [] if rec is None else [rec]
