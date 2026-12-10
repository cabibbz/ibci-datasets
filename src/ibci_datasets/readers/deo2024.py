"""Reader for Deo et al. 2024 (Sci Rep), bimanual control of two cursors with RNN decoders.

Source: https://datadryad.org/dataset/doi:10.5061/dryad.sn02v6xbb (CC0-1.0).
Companion code (MATLAB): https://github.com/d-r-deo/bimanualBCI (``tuningAnalysis.m``)

One zip, ``bimanualData.zip``, holding ``readme.txt`` and 13 MATLAB v5 files
``t5_MM_DD_YYYY.mat``, one per session (2021-06-02 to 2021-10-13), participant T5, two
96-channel arrays in the hand knob area. Per ``readme.txt``, each file holds:

* ``tx`` (192 x T, uint8): threshold-crossing counts, 20 ms bins, -3.5 x RMS threshold.
* ``blockNum`` (1 x T): block of each bin. Data between blocks was not recorded, so each
  block becomes one continuous Recording here.
* ``Cp`` / ``Tp`` (4 x T): cursor / target positions, rows right x, right y, left x, left y.
* ``goCue`` (1 x R): bin index of each trial's go cue, 1-based (the readme's example is
  ``Cp(:, goCue(5))``, and the companion script indexes MATLAB arrays with it).
* ``durationBinnedDelay`` / ``durationBinnedMove`` (1 x R): bins before / from the go cue.
  Delay = 1-based bins ``goCue - delay .. goCue - 1``, move = ``goCue .. goCue + move - 1``;
  bins outside both are inter-trial.
* ``moveType`` (1 x R): 1 UniR, 2 UniL, 3 Bi (``moveTypeName``). ``Notes``: one line.

The readme's "Experiment Block Conditions" table gives each block's phase (open-loop
instructed delay, closed-loop recalibration, closed-loop), decoder, gain and strategy. It
is copied into :data:`BLOCK_CONDITIONS` and goes into each Recording's task and provenance.
Every file's blocks match it exactly.

Findings from the data, beyond the readme (checked on all 13 files):

* Bin size: closed-loop move periods are capped at 499 bins (1,078 trials at exactly 499,
  at most 3 at any value from 480 to 498): 9.98 s, the readme's 10 s timeout at 20 ms bins.
  The release has no success flag; ``at_time_limit`` marks those trials.
* On 12 of 13 sessions, open-loop cursor paths are straight lines to the target
  (prescribed motion, as documented); the cursor starts moving 10-12 bins (200-240 ms)
  after the go bin, and on 9 sessions about a third of trials still move in the 1-2 bins
  after the move window. On 2021-06-02 the cursor starts at the go bin and keeps moving for
  up to 27 bins after the window in every open-loop trial, and some paths are not straight:
  that day's move windows end before the cursor arrives. In closed-loop blocks the cursors move during the
  delay too.
* Targets switch to the next trial's 2 bins (40 ms) before the delay window that
  ``durationBinnedDelay`` gives, in every trial; each block also starts 2 bins before its
  first delay. The readme counts those bins as inter-trial; the trial table follows the
  readme.
* Open-loop delays last 0.96-2.96 s (48-148 bins) in 11 of 13 sessions and 1.46-2.46 s on
  2021-06-02 and 06-04; the readme says 1-2 s. Closed-loop delays are 0.96-1.96 s.
* In every block the readme lists as "unimanual trials only" (open-loop), trial 0 is
  labelled ``Bi``: it starts from the cursors' start positions (right x = 100, left x =
  -100) and moves both cursors. One more ``Bi`` label in a unimanual-only block
  (2021-09-29 block 20, trial 13) has the right cursor already on its target. Labels are
  kept as released; ``block_trial`` identifies trial 0.
* Four files (09-27, 09-29, 10-11, 10-13) do not store their blocks in block-number order,
  so rows are not in recording order across blocks. The reader returns blocks in
  block-number order.
* Cursor positions clip at x = +-960 and y = +-540 in closed-loop blocks, so positions are
  probably pixels on a 1920 x 1080 screen centred on 0 (the readme gives no unit). Targets
  lie within +-300.
* The readme does not name the arrays. Channels 0-95 and 96-191 are labelled ``a1`` and
  ``a2``, like Pun 2024's T5 columns. ``ibci verify-mapping``: every session matches the
  previous one (12 pairs, both scorings, margins 0.48-0.72); the first and last sessions
  match Pun 2024 T5 ``a1`` / ``a2`` in that order (``consistent``, margins 0.23-0.26; Pun
  dates by post-implant day, so the gap is unknown) and Deo 2026 T5 ``d2`` / ``d1`` (margins
  0.21-0.22, but 398-531 days away, so no verdict). T5 is outside the T15-only calibration.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Iterator

import numpy as np

from ..schema import Channels, Feature, Recording, Signal, Trials

DATASET_ID = "deo2024_bimanual"
DOI = "doi:10.5061/dryad.sn02v6xbb"
BIN_S = 0.020
N_PER_ARRAY = 96
LOCATION = "hand knob, precentral gyrus"
MOVE_LIMIT_BINS = 499  # closed-loop move periods stop here (10 s timeout)
CURSOR_COMPONENTS = ("right_x", "right_y", "left_x", "left_y")

_FILE_RE = re.compile(r"^t5_(\d{2})_(\d{2})_(\d{4})\.mat$")

_OL, _CLR, _CL = "open-loop", "closed-loop recalibration", "closed-loop"
_MIXED, _UNI = "unimanual and bimanual intermixed", "unimanual only"


def _rows(date, blocks, phase, trials, decoder=None, gains=None, decoders=None, strategy=None):
    out = {}
    for i, b in enumerate(blocks):
        c = {"phase": phase, "trials": trials}
        if decoders is not None:
            c["decoder"] = decoders[i]
        elif decoder is not None:
            c["decoder"] = decoder
        if gains is not None:
            c["gain"] = gains[i]
        if strategy is not None:
            c["strategy"] = strategy
        out[(date, b)] = c
    return out


def _r(a, b):
    return list(range(a, b + 1))


# readme.txt, "Experiment Block Conditions", one entry per (session date, block).
BLOCK_CONDITIONS: dict[tuple[str, int], dict] = {
    **_rows("2021-06-02", _r(12, 28), _OL, _MIXED),
    **_rows("2021-06-04", _r(2, 6), _OL, _MIXED),
    **_rows("2021-06-23", _r(6, 9), _OL, _MIXED),
    **_rows("2021-06-28", _r(5, 9), _OL, _MIXED),
    **_rows("2021-06-28", _r(11, 14), _CLR, _MIXED, decoder="RNN"),
    **_rows("2021-06-28", _r(15, 20), _CL, _MIXED, decoder="RNN"),
    **_rows("2021-06-30", _r(9, 13), _OL, _MIXED),
    **_rows("2021-06-30", _r(15, 18), _CLR, _MIXED, decoder="RNN"),
    **_rows("2021-06-30", _r(20, 27), _CL, _MIXED, decoder="RNN"),
    **_rows("2021-07-12", _r(8, 12), _OL, _MIXED),
    **_rows("2021-07-12", _r(14, 17), _CLR, _MIXED, decoder="RNN"),
    **_rows("2021-07-12", _r(18, 21), _CL, _MIXED, decoder="RNN"),
    **_rows("2021-07-14", [7, 8, 14, 15], _OL, _MIXED),
    **_rows("2021-07-14", [16, 17, 18, 20, 21], _CL, _MIXED, decoder="RNN"),
    **_rows("2021-09-13", _r(1, 4), _OL, _UNI),
    **_rows("2021-09-13", _r(6, 9), _CLR, _UNI, decoders=["linear", "RNN", "linear", "RNN"]),
    **_rows("2021-09-13", [12, 14, 16, 18, 20, 21], _CL, _MIXED, decoder="linear",
            gains=[0.5, 0.4, 0.3, 0.8, 1.0, 1.4]),
    **_rows("2021-09-13", [13, 15, 17, 19], _CL, _MIXED, decoder="RNN", gains=[0.3, 0.4, 0.2, 0.5]),
    **_rows("2021-09-15", [1, 2, 3, 5], _OL, _UNI),
    **_rows("2021-09-15", _r(6, 9), _CLR, _UNI, decoders=["linear", "linear", "RNN", "RNN"]),
    **_rows("2021-09-15", [17, 19, 21, 23], _CL, _MIXED, decoder="linear", gains=[1.0, 0.8, 1.1, 0.9]),
    **_rows("2021-09-15", [16, 18, 20, 22], _CL, _MIXED, decoder="RNN", gains=[0.5, 0.7, 0.4, 0.6]),
    **_rows("2021-09-15", [25, 27, 29, 31], _CL, _UNI, decoder="linear", gains=[1.1, 0.9, 0.8, 1.2]),
    **_rows("2021-09-15", [24, 26, 28, 30, 32], _CL, _UNI, decoder="RNN", gains=[0.7, 0.5, 0.6, 0.4, 0.8]),
    **_rows("2021-09-27", _r(1, 4) + _r(12, 17) + _r(22, 27), _OL, _UNI),
    **_rows("2021-09-27", [7, 9, 19, 21, 29, 31], _CL, _UNI, decoder="RNN trained with augmented data"),
    **_rows("2021-09-27", [8, 10, 18, 20, 28, 30], _CL, _UNI, decoder="RNN trained with raw (non-augmented) data"),
    **_rows("2021-09-29", _r(1, 7), _OL, _UNI),
    **_rows("2021-09-29", [9, 13, 15, 17, 19, 21], _CL, _UNI, decoder="RNN trained with augmented data"),
    **_rows("2021-09-29", [8, 12, 14, 16, 20, 22], _CL, _UNI, decoder="RNN trained with raw (non-augmented) data"),
    **_rows("2021-10-11", [1, 4, 6, 8], _OL, _UNI),
    **_rows("2021-10-11", [7, 9, 19, 28], _OL, _MIXED),
    **_rows("2021-10-11", [22, 25, 30, 32], _CL, _MIXED, decoder="RNN",
            strategy="sequential unimanual (one cursor at a time)"),
    **_rows("2021-10-11", [23, 29, 31, 33], _CL, _MIXED, decoder="RNN",
            strategy="true bimanual (both cursors at once)"),
    **_rows("2021-10-13", [2, 4, 6, 8], _OL, _UNI),
    **_rows("2021-10-13", [5, 7, 9, 27], _OL, _MIXED),
    **_rows("2021-10-13", [22, 24, 26, 29, 32], _CL, _MIXED, decoder="RNN",
            strategy="sequential unimanual (one cursor at a time)"),
    **_rows("2021-10-13", [20, 23, 25, 28, 31], _CL, _MIXED, decoder="RNN",
            strategy="true bimanual (both cursors at once)"),
}

_PHASE_TASK = {
    _OL: "Open-loop instructed-delay cursor task: two cursors moved automatically to their "
         "targets while T5 attempted the matching hand movements",
    _CLR: "Closed-loop recalibration: assisted two-cursor BCI control (lock mode, push and "
          "error assistance)",
    _CL: "Closed-loop two-cursor BCI control, instructed delay, 10 s to acquire both targets",
}


def find_files(root: str | Path) -> list[Path]:
    """Session files ``t5_MM_DD_YYYY.mat`` under ``root``, in date order."""
    found = [p for p in Path(root).rglob("t5_*.mat") if _FILE_RE.match(p.name)]
    return sorted(found, key=lambda p: _date(p).isoformat())


def _date(path: Path) -> dt.date:
    mm, dd, yyyy = _FILE_RE.match(path.name).groups()
    return dt.date(int(yyyy), int(mm), int(dd))


def channels() -> Channels:
    ids, arrays = [], []
    for a in ("a1", "a2"):
        for i in range(N_PER_ARRAY):
            ids.append(f"{a}-{i:02d}")
            arrays.append(a)
    return Channels(ids=np.array(ids), arrays=np.array(arrays), locations=np.full(len(ids), LOCATION))


def _vec(m: dict, key: str) -> np.ndarray:
    return np.asarray(m[key]).ravel()


def _move_type_names(m: dict) -> list[str]:
    raw = np.asarray(m.get("moveTypeName", np.array([["UniR", "UniL", "Bi"]], dtype=object))).ravel()
    return [str(np.asarray(x).ravel()[0]) if np.asarray(x).size else "" for x in raw]


def _task(cond: dict | None) -> str:
    if cond is None:
        return "Two-cursor instructed-delay task (block not listed in the release's readme)"
    parts = [_PHASE_TASK[cond["phase"]], cond["trials"]]
    if "decoder" in cond:
        parts.append(f"{cond['decoder']} decoder")
    if "gain" in cond:
        parts.append(f"gain {cond['gain']}")
    if "strategy" in cond:
        parts.append(f"strategy: {cond['strategy']}")
    return "; ".join(parts)


def read_file(path: str | Path) -> list[Recording]:
    """Read one session file into one Recording per block."""
    import scipy.io

    path = Path(path)
    if not _FILE_RE.match(path.name):
        raise ValueError(f"not a Deo 2024 session file: {path.name}")
    date = _date(path)
    m = scipy.io.loadmat(str(path))

    tx = np.asarray(m["tx"])
    if tx.ndim != 2 or tx.shape[0] != 2 * N_PER_ARRAY:
        raise ValueError(f"{path.name}: tx has shape {tx.shape}, expected (192, T)")
    n = tx.shape[1]
    block = _vec(m, "blockNum").astype(np.int64)
    cp, tp = np.asarray(m["Cp"]), np.asarray(m["Tp"])
    if len(block) != n or cp.shape != (4, n) or tp.shape != (4, n):
        raise ValueError(f"{path.name}: blockNum, Cp or Tp do not match tx's {n} bins")
    go = _vec(m, "goCue").astype(np.int64) - 1  # 1-based -> 0-based go bin
    delay = _vec(m, "durationBinnedDelay").astype(np.int64)
    move = _vec(m, "durationBinnedMove").astype(np.int64)
    mtype = _vec(m, "moveType").astype(np.int64)
    k = len(go)
    if not (len(delay) == len(move) == len(mtype) == k):
        raise ValueError(f"{path.name}: per-trial fields have different lengths")
    if k and (go.min() < 0 or go.max() >= n or delay.min() < 1 or move.min() < 1):
        raise ValueError(f"{path.name}: goCue or durations out of range")
    names = _move_type_names(m)
    if k and (mtype.min() < 1 or mtype.max() > len(names)):
        raise ValueError(f"{path.name}: moveType outside moveTypeName")
    notes = " ".join(str(x) for x in np.asarray(m.get("Notes", np.array([""]))).ravel()).strip()
    ch = channels()

    recs = []
    for b in sorted(set(block.tolist())):  # block-number order; some files store blocks out of order
        rows = np.flatnonzero(block == b)
        r0, r1 = int(rows[0]), int(rows[-1]) + 1
        if len(rows) != r1 - r0:
            raise ValueError(f"{path.name}: block {b} is not contiguous")
        sel = np.flatnonzero((go >= r0) & (go < r1))
        g = go[sel] - r0
        start, end = g - delay[sel], g + move[sel]
        if len(sel) and (start.min() < 0 or end.max() > r1 - r0):
            raise ValueError(f"{path.name}: a trial of block {b} runs past the block's edges")
        cond = BLOCK_CONDITIONS.get((date.isoformat(), int(b)))
        closed = cond is not None and cond["phase"] != _OL
        trials = None
        if len(sel):
            trials = Trials(
                start=start * BIN_S, end=end * BIN_S,
                columns={
                    "move_type": np.array([names[t - 1] for t in mtype[sel]], dtype=str),
                    "move_type_id": mtype[sel],
                    "go_time": g * BIN_S,
                    "block_trial": np.arange(len(sel), dtype=np.int64),
                    "go_cue": go[sel] + 1,
                    "at_time_limit": (move[sel] >= MOVE_LIMIT_BINS) & closed,
                },
                descriptions={
                    "move_type": "Movement type as released: UniR (right cursor only), UniL (left cursor "
                                 "only) or Bi (both). In open-loop blocks the readme lists as unimanual only, "
                                 "trial 0 is labelled Bi and moves both cursors from their start positions",
                    "move_type_id": "moveType as released (1 UniR, 2 UniL, 3 Bi)",
                    "go_time": "Go cue: start of the move period (delay before it, move from it)",
                    "block_trial": "Trial number within the block, from 0",
                    "go_cue": "The release's goCue: 1-based bin index into the session file",
                    "at_time_limit": "Closed-loop trial whose move period reached the 499-bin (10 s) "
                                     "limit; probably a failed trial (the release has no success flag)",
                },
            )
        x = np.ascontiguousarray(tx[:, r0:r1].T, dtype=np.float32)
        recs.append(Recording(
            dataset_id=DATASET_ID,
            session_id=f"t5_{date.isoformat()}_block{int(b):02d}",
            participant_id="T5",
            split=None,
            bin_size_s=BIN_S,
            timestamps=BIN_S * (np.arange(r1 - r0) + 0.5),
            channels=ch,
            features=[Feature(
                name="threshold_crossings", data=x, unit="count",
                description="Threshold crossings per electrode per 20 ms bin",
                threshold_rms=-3.5, normalization="none (raw counts)")],
            behavior=[
                Signal("cursor_position", np.ascontiguousarray(cp[:, r0:r1].T, dtype=np.float32),
                       "screen units (probably pixels)",
                       "Cursor positions (readme rows Cp 1-4). Closed-loop cursors clip at x = +-960 and "
                       "y = +-540, so units are probably pixels on a 1920 x 1080 screen centred on 0",
                       CURSOR_COMPONENTS),
                Signal("target_position", np.ascontiguousarray(tp[:, r0:r1].T, dtype=np.float32),
                       "screen units (probably pixels)",
                       "Target positions (readme rows Tp 1-4); a target equal to its cursor's position "
                       "means that cursor has no movement to make",
                       CURSOR_COMPONENTS),
            ],
            trials=trials,
            session_date=date,
            task=_task(cond),
            timeline="continuous",
            provenance={
                "source": f"https://datadryad.org/dataset/{DOI}",
                "license": "CC0-1.0",
                "file": path.name,
                "block": int(b),
                "block_condition": cond or "not listed in the release's readme.txt",
                "release_notes": notes,
                "time_origin": "start of the block (gaps between blocks were not recorded)",
                "electrode_mapping_source": "channels 0-95 = a1 and 96-191 = a2 by position; the release "
                                            "does not name the arrays. verify-mapping matches a1 / a2 to "
                                            "Pun 2024 T5 a1 / a2 and Deo 2026 T5 d2 / d1 (see ERRATA.md)",
                "subject_sex": "M",
                "citation": "Deo DR, Willett FR, Avansino DT, Hochberg LR, Henderson JM, Shenoy KV. "
                            "Brain control of bimanual movement enabled by recurrent neural networks. "
                            "Sci Rep 14 (2024).",
                "doi": "doi:10.1038/s41598-024-51617-3",
                "experimenters": ["Deo, Darrel R."],
                "institution": "Stanford University",
                "experiment_description": (
                    "BrainGate2 participant T5 attempted unimanual and bimanual hand movements (gripping "
                    "imagined joysticks) to move two on-screen cursors, first with prescribed cursor "
                    "motion (open-loop), then under real-time RNN or linear decoder control (closed-loop)."
                ),
                "keywords": ["brain-computer interface", "bimanual", "cursor control",
                             "recurrent neural network", "BrainGate", "intracortical"],
            },
        ))
    return recs


def iter_recordings(root: str | Path) -> Iterator[Recording]:
    files = find_files(root)
    if not files:
        raise FileNotFoundError(f"no t5_MM_DD_YYYY.mat files under {root}")
    for p in files:
        yield from read_file(p)


def read(root: str | Path) -> list[Recording]:
    return list(iter_recordings(root))


# Uniform per-file access. One file holds several blocks, so read_source returns a list.
def find_sources(root: str | Path) -> list[Path]:
    return find_files(root)


def read_source(path: str | Path) -> list[Recording]:
    return read_file(path)
