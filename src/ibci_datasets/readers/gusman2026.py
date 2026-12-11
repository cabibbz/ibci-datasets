"""Reader for Gusman et al. 2026 (PNAS), observation-related activity and effector anthropomorphicity.

Source: https://datadryad.org/dataset/doi:10.5061/dryad.37pvmcw08 (CC0-1.0, version 2).
Companion code (MATLAB): https://github.com/jgusman/anthropomorphicity (``GetTrialMeans.m``,
``GetWindowAroundEvents.m``, ``VA_ApplySIMS.m``, ``RasterPlots_NaiveJD.m``).

Seven MATLAB v7 files ``sAs_<task>Task_<participant>[_<area>].mat``, each a cell array
``sAs`` of session structs: Jittered Dots (JD; T11 three sessions, T17 one), Naive Jittered
Dots (T11, one) and Virtual Effector (VE; T11 three, T17 one). T17's 6d and 6v units come
in separate files. Per the README, each session struct holds:

* ``feat`` (nStep x nUnit): sorted-unit firing rates, 20 ms bins, included blocks
  concatenated; ``blockStartStops`` (inclusive 1-based rows) and ``blks`` (block numbers).
* ``spikeTrains.spikeTrains`` (1 x nUnit cells): sorted spike times in seconds;
  ``slcNspTimeStamps`` (one value per 20 ms step of every acquired block) and its per-block
  split ``slcNspTimeStampsPerBlock``; ``nspStartTimeStamps``.
* ``events`` (Go cue), ``presEvents``, ``reachedTargetEvents``, ``endHoldEvents``: 1-based
  rows of ``feat``, one per trial. ``labels``: block, grip, scenario, effector, and in the
  standard JD files an ARS rating. Code-to-name tables for grip, scenario and effector.

Loaded with ``scipy.io.loadmat(squeeze_me=False, struct_as_record=True)``: with
``squeeze_me=True`` a unit with a single spike would become a scalar and a 1 x 1 ``sAs`` a
bare struct.

Findings from the data, beyond the README (all seven files; ERRATA.md has the numbers):

* **Spike times are on the session's NSP clock, not on the feat rows.** They span the whole
  session (to 7,679-23,569 s, against 3,952-6,348 s of ``feat`` rows), including acquired
  blocks that are not in ``feat``: 1.3-21.4% of each session's spikes fall outside the
  included blocks. The companion code places feat row r at ``slcNspTimeStamps`` row r of the
  included blocks (acquisition block i = ``slcNspTimeStampsPerBlock{i}``); block lengths
  match ``blockStartStops`` exactly in every session. Each slc value marks the **end** of its
  bin: binning spikes into ``[slc[r-1], slc[r])`` reproduces ``feat`` (as counts) in all but
  98-213 bins per T17 file, all on the first row of a block, while moving the bins one row
  either way leaves only 73-78% of them matching.
* **The first row of every block is empty in feat** (it has no slc value before it): 0 for
  every T11 unit and block, 0 or 1-2 Hz in T17.
* **T11 blocks start before the recording does.** In 110 of the 111 T11 blocks the bins
  begin 0.19-0.84 s (up to 43 bins) before the block's ``nspStartTimeStamps``. No unit has a
  spike before it and ``feat`` is 0 in every bin that ends before it, so those rows were not
  recorded; they are not silence. The companion code takes ``nspStartTimeStamps`` as a
  block's start (``RasterPlots_NaiveJD.m``). ``Units.observed`` runs from the later of the NSP
  start and the block's first bin (T17's NSP starts come 1.4-4.8 s first) to the block's last
  bin end. Two VE trials, each the first of its block (T11 sessions 2 and 3), are presented
  0.19 and 0.47 s before the NSP start.
* **Most T11 units are offset by about 0.7 ms.** In six of the seven T11 sessions, 5-17 units
  match feat with the bins above (one bin differs in all of them together); the other units,
  and all 85 of VE session 2 (which the README says has one array only), match best with bins
  ending about 0.7 ms later (0.6-0.8 ms by unit, 0.55-0.85 ms between the blocks of VE
  session 2, and no single shift is exact), so about 3.5% of their spikes (2.2-6.1% by unit)
  sit one bin away from where ``feat`` counts them. Both are kept as released.
* **feat is count / bin length, rounded.** For T17 ``round(count / dt)``, dt the bin's slc
  length, matches every non-empty bin (``50 * count`` matches 87-88%). For T11 neither
  formula is exact: with the bins above, ``50 * count`` matches 87-95% of non-empty bins and
  ``round(count / dt)`` 83-91% (91-99% and 86-95% at each unit's best offset). Stored as
  uint16, or uint8 in T11 JD sessions 2 and 3, where no bin holds more than 5 spikes (at most
  252 Hz), so nothing saturates.
* slc steps are 19.6-20.4 ms (T11) or 19-21 ms (T17), so bins are not a regular 20 ms grid;
  timestamps here are each bin's slc centre on the session clock. Every spike time is a whole
  number of 30 kHz samples (``Units.resolution`` = 1/30000 s), and no unit has two spikes
  closer than 1.5 ms.
* In the T11 VE sessions the reached-target and end-hold markers spread widely (movement
  51-93 bins, hold 17-38; 46-67% of trials outside 61-63 and 66-75% outside 25-27 bins),
  where the other sessions sit at 61-63 and 25-27 bins (1.25 s and 0.5 s per the README) in
  all but at most 2 and 5 trials each. Three VE trials (T11 sessions 2 and 3, T17) have
  presEvents on the first row of a block and a Go cue 6.9-12.1 s later.
* NaiveJD labels use effector code 14, which is not in ``effectorCodes``, for 30 of the 45
  trials of acquisition block 3, the Semi-Jittered block per the README (its other 15 are
  Empty trials, code 9). The companion's ``GetTrialMeans.m`` remaps 14 to 24 (Semi-Jittered).
  The reader names it Semi-Jittered and keeps code 14. Empty power, Empty pinch and
  Empty/relax are separate conditions (the README's VE design: power and pinch for each
  effector plus Empty/relax), so Empty trials carry grip codes 1, 2 and 4 in equal parts,
  except in NaiveJD blocks 2-5 (Relax only); code 4 occurs on Empty trials only.

Layout here: one Recording per included block (as in the Deo 2024 reader), on the release's
session clock, so spike times are exactly as released and blocks keep their real separation.
Channels are empty (no electrode data is released, and the release does not say which
electrode or array each unit came from); the units go in ``Recording.units`` with the spikes
inside the block's bins and the block's rows of ``feat`` as ``units.binned`` ("firing_rate",
Hz, float32). Unit ids name the release session and the area, e.g. ``t11_jd_session1/6d-007``,
so a unit has the same id in every block of its session and no other unit shares it. T17's
6d and 6v files share one timeline (identical ``blks``, ``blockStartStops``, events, labels,
slc clock and NSP starts), so each T17 block holds both areas' units. Trials run from the
start of the presentation bin to the end of the end-hold bin; event times are bin starts (the
companion code aligns spikes to the slc value of the event row, the bin's end, 20 ms later).
The README gives post-implant trial days per task but does not map them to sessions, so
``post_implant_day`` is set only where a task has one session (T11 NaiveJD 372, T17 JD 62,
T17 VE 90); the README's list is in the provenance. Both participants are "in his 30s" per the
README, stored as the age range P30Y/P39Y.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import numpy as np

from ..schema import Channels, Feature, Recording, Trials, Units

DATASET_ID = "gusman2026_anthropomorphicity"
DOI = "doi:10.5061/dryad.37pvmcw08"
BIN_S = 0.020
STEP_RANGE_S = (0.015, 0.025)  # an slc step outside this is not a 20 ms bin
SPIKE_RESOLUTION_S = 1 / 30000  # every spike time is a whole number of 30 kHz samples

_FILE_RE = re.compile(r"^sAs_(JD|NaiveJD|VE)Task_(T\d+)(?:_(6d|6v))?\.mat$")

# README, "BCI behavioral tasks": trial days by task, in the README's order. The files do not
# say which session each day belongs to.
README_TRIAL_DAYS = {
    ("JD", "T11"): [385, 387, 412],
    ("NaiveJD", "T11"): [372],
    ("VE", "T11"): [262, 276, 280],
    ("JD", "T17"): [62],
    ("VE", "T17"): [90],
}

TASKS = {
    "JD": "Jittered Dots: passive observation of eight stimuli from a virtual human hand through six "
          "dot stimuli (JD0-JD5) to an empty fixation cross, power or pinch grip; hand-likeness rated "
          "(ARS 1-4) after every trial",
    "NaiveJD": "Naive Jittered Dots: passive observation of dot stimuli before being told they depict a "
               "hand (blocks 2-5: Jittered, Semi-Jittered, Non-Jittered, Human Hand), then Active and "
               "Passive blocks",
    "VE": "Virtual Effector: instructed-delay observation of a human hand, robot hand, robot claw, cube or "
          "empty screen performing power or pinch grips (Active blocks: attempt the grip; Passive: observe)",
}

LOCATION = {
    "T11": "area 6d, hand knob of the left precentral gyrus",
    "T17": {"6d": "area 6d, left precentral gyrus", "6v": "area 6v, left precentral gyrus"},
}

# NaiveJD effector code 14 is not in effectorCodes. It labels 30 of the 45 trials of acquisition
# block 3, the Semi-Jittered block per the README; the companion's GetTrialMeans.m remaps it to 24.
EXTRA_EFFECTORS = {"NaiveJD": {14.0: "Semi-Jittered"}}
EXTRA_EFFECTOR_NOTE = ("effector code 14 is not in effectorCodes; it labels 30 of the 45 trials of acquisition "
                       "block 3, the Semi-Jittered block per the README (the other 15 are Empty trials), and the "
                       "companion's GetTrialMeans.m remaps it to 24 (Semi-Jittered); named Semi-Jittered here, "
                       "code kept as released")
AHA_BLOCK, AHA_AFTER_TRIAL = 4, 18  # README: T11's remark came during acquisition block 4, after trial 18
SUBJECT_AGE = "P30Y/P39Y"  # README: both participants are "in his 30s"


# ---- loading ----

def _str(v) -> str:
    a = np.asarray(v).ravel()
    return "" if a.size == 0 else str(a[0])


def _load(path: Path) -> list[dict]:
    """Session dicts of one file, plain numpy, nothing squeezed."""
    import scipy.io

    m = scipy.io.loadmat(str(path), squeeze_me=False, struct_as_record=True)
    out = []
    for cell in np.asarray(m["sAs"]).ravel():
        s = cell[0, 0]
        st = s["spikeTrains"][0, 0]
        names = s.dtype.names
        d = {
            "spikes": [np.asarray(x, dtype=np.float64).ravel() for x in st["spikeTrains"].ravel()],
            "slc": np.asarray(st["slcNspTimeStamps"], dtype=np.float64),
            "slc_lens": [np.asarray(x).shape[0] for x in st["slcNspTimeStampsPerBlock"].ravel()],
            "nsp_start": np.asarray(st["nspStartTimeStamps"], dtype=np.float64).ravel(),
            "blks": np.asarray(s["blks"]).ravel().astype(np.int64),
            "participant": _str(s["participantID"]),
            "area": _str(s["arrayLocationLabel"]),
            "feat": np.asarray(s["feat"]),
            "sample_period": float(np.asarray(s["samplePeriod"]).ravel()[0]),
            "bss": np.asarray(s["blockStartStops"]).astype(np.int64).reshape(-1, 2),
            "pres": np.asarray(s["presEvents"]).ravel().astype(np.int64),
            "go": np.asarray(s["events"]).ravel().astype(np.int64),
            "reached": np.asarray(s["reachedTargetEvents"]).ravel().astype(np.int64),
            "endhold": np.asarray(s["endHoldEvents"]).ravel().astype(np.int64),
            "labels": np.asarray(s["labels"], dtype=np.float64),
            "task": _str(s["taskType"]),
            "codes": {k: (np.asarray(s[f"{k}Codes"]).ravel().astype(np.float64),
                          [_str(x) for x in np.asarray(s[f"{k}Names"]).ravel()])
                      for k in ("grip", "scenario", "effector")},
        }
        if "ratingCodes" in names:
            d["rating_codes"] = np.asarray(s["ratingCodes"]).ravel().astype(np.float64)
            d["rating_descriptions"] = [_str(x) for x in np.asarray(s["ratingDescriptions"]).ravel()]
        out.append(d)
    return out


def _bins(d: dict, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Start and end of every feat row on the session clock (slc marks each bin's end)."""
    lens = d["slc_lens"]
    if sum(lens) != len(d["slc"]):
        raise ValueError(f"{name}: slcNspTimeStampsPerBlock does not add up to slcNspTimeStamps")
    acq = np.repeat(np.arange(1, len(lens) + 1), lens)  # acquisition block of each slc row
    if d["blks"].min() < 1 or d["blks"].max() > len(lens):
        raise ValueError(f"{name}: blks outside the {len(lens)} acquired blocks")
    end = d["slc"][np.isin(acq, d["blks"]), 0]
    n = d["feat"].shape[0]
    if len(end) != n:
        raise ValueError(f"{name}: {len(end)} slc rows for the included blocks, feat has {n}")
    bss = d["bss"]
    if (len(bss) != len(d["blks"]) or bss[0, 0] != 1 or bss[-1, 1] != n
            or np.any(bss[1:, 0] != bss[:-1, 1] + 1)):
        raise ValueError(f"{name}: blockStartStops do not tile the feat rows")
    if not np.array_equal(bss[:, 1] - bss[:, 0] + 1, [lens[b - 1] for b in d["blks"]]):
        raise ValueError(f"{name}: blockStartStops lengths differ from the slc blocks")
    start = np.empty_like(end)
    start[1:] = end[:-1]
    start[bss[:, 0] - 1] = end[bss[:, 0] - 1] - BIN_S
    step = end - start
    if step.min() < STEP_RANGE_S[0] or step.max() > STEP_RANGE_S[1]:
        raise ValueError(f"{name}: slc steps of {step.min():.4f}-{step.max():.4f} s, expected about 0.02")
    return start, end


def _same_timeline(a: dict, b: dict) -> bool:
    return (all(np.array_equal(a[k], b[k]) for k in ("blks", "bss", "pres", "go", "reached", "endhold",
                                                     "labels", "slc", "nsp_start"))
            and a["slc_lens"] == b["slc_lens"] and a["feat"].shape[0] == b["feat"].shape[0]
            and a["task"] == b["task"] and a["participant"] == b["participant"])


# ---- files ----

def find_files(root: str | Path) -> list[Path]:
    """The release's ``sAs_*.mat`` files under ``root``, by task, participant and area."""
    found = [p for p in Path(root).rglob("sAs_*.mat") if _FILE_RE.match(p.name)]
    return sorted(found, key=lambda p: _FILE_RE.match(p.name).groups(default=""))


def _groups(files: list[Path]) -> list[list[Path]]:
    """Files of one task and participant (T17's 6d and 6v files) belong together."""
    out: dict[tuple, list[Path]] = {}
    for p in files:
        task, pid, _ = _FILE_RE.match(p.name).groups()
        out.setdefault((task, pid, p.parent), []).append(p)
    return list(out.values())


# ---- recordings ----

def _name(names_codes, code: float, extra: dict | None = None) -> str:
    codes, names = names_codes
    hit = np.flatnonzero(codes == code)
    if len(hit):
        return names[hit[0]]
    return (extra or {}).get(float(code), "")


def read_group(paths: list[Path]) -> Iterator[Recording]:
    """Read the files of one task and participant (one, or T17's 6d + 6v) block by block."""
    paths = sorted(Path(p) for p in paths)
    loaded = [(p, _load(p)) for p in paths]
    n_sessions = {len(s) for _, s in loaded}
    if len(n_sessions) != 1:
        raise ValueError(f"{[p.name for p in paths]}: different numbers of sessions")
    task_code, pid, _ = _FILE_RE.match(paths[0].name).groups()
    n = n_sessions.pop()
    for si in range(n):
        parts = [(p, s[si]) for p, s in loaded]
        ref_path, ref = parts[0]
        for p, d in parts[1:]:
            if not _same_timeline(ref, d):
                raise ValueError(f"{ref_path.name} and {p.name} session {si + 1}: timelines differ")
        for p, d in parts:
            if d["task"] != task_code or d["participant"].upper() != pid:
                raise ValueError(f"{p.name}: taskType {d['task']!r} / participantID {d['participant']!r} "
                                 "do not match the file name")
            if abs(d["sample_period"] - BIN_S) > 1e-9:
                raise ValueError(f"{p.name}: samplePeriod {d['sample_period']}, expected {BIN_S}")
            if len(d["spikes"]) != d["feat"].shape[1]:
                raise ValueError(f"{p.name}: {len(d['spikes'])} spike trains for {d['feat'].shape[1]} feat columns")
        yield from _session_recordings(parts, task_code, pid, si + 1, n)


def _session_recordings(parts, task_code: str, pid: str, session: int, n_sessions: int) -> Iterator[Recording]:
    ref_path, ref = parts[0]
    start, end = _bins(ref, ref_path.name)
    nsp = ref["nsp_start"]
    if len(nsp) != len(ref["slc_lens"]):
        raise ValueError(f"{ref_path.name} session {session}: {len(nsp)} nspStartTimeStamps for "
                         f"{len(ref['slc_lens'])} acquired blocks")
    days = README_TRIAL_DAYS[(task_code, pid)]
    day = days[0] if len(days) == 1 and n_sessions == 1 else None  # otherwise the README does not say which
    prefix = f"{pid.lower()}_{task_code.lower()}_session{session}"
    lab = ref["labels"]
    n_trials = len(ref["go"])
    if lab.shape[0] != n_trials or not (len(ref["pres"]) == len(ref["reached"]) == len(ref["endhold"]) == n_trials):
        raise ValueError(f"{ref_path.name} session {session}: event and label rows differ")
    ev = np.stack([ref["pres"], ref["go"], ref["reached"], ref["endhold"]], axis=1)
    if np.any(np.diff(ev, axis=1) < 0):
        raise ValueError(f"{ref_path.name} session {session}: events out of order within a trial")
    block_of = lab[:, 0].astype(np.int64)

    ids, area_col, file_col, index_col, trains, rates = [], [], [], [], [], []
    for p, d in parts:
        area = d["area"]
        for k, s in enumerate(d["spikes"]):
            if np.any(np.diff(s) < 0):
                s = np.sort(s)  # none in the release; sorted spike times are part of the schema
            ids.append(f"{prefix}/{area}-{k + 1:03d}")
            area_col.append(area)
            file_col.append(p.name)
            index_col.append(k + 1)
            trains.append(s)
        rates.append(d["feat"])
    ids = np.array(ids)
    is_jd = lab.shape[1] >= 5

    for bi, b in enumerate(ref["blks"].tolist()):
        r0, r1 = int(ref["bss"][bi, 0]) - 1, int(ref["bss"][bi, 1])  # 0-based [r0, r1)
        t0, t1 = start[r0], end[r1 - 1]
        rows = np.flatnonzero(block_of == b)
        if len(rows) and (ev[rows].min() - 1 < r0 or ev[rows].max() - 1 >= r1):
            raise ValueError(f"{ref_path.name} session {session} block {b}: a trial event lies outside the block")
        spikes = [s[np.searchsorted(s, t0, side="left"):np.searchsorted(s, t1, side="left")] for s in trains]
        # Recording starts at the block's NSP start; T11 bins can begin before it.
        obs0 = max(t0, float(nsp[b - 1]))
        if obs0 >= t1:
            raise ValueError(f"{ref_path.name} session {session} block {b}: the NSP starts after the block's bins")
        if any(len(x) and x[0] < obs0 for x in spikes):
            raise ValueError(f"{ref_path.name} session {session} block {b}: spikes before the block's NSP start")
        n_unrec = int(np.count_nonzero(start[r0:r1] < obs0))
        rate = np.concatenate([np.asarray(f[r0:r1], dtype=np.float32) for f in rates], axis=1)
        trials = _trials(ref, rows, start, end, task_code, is_jd) if len(rows) else None
        scen = sorted({_name(ref["codes"]["scenario"], c) for c in lab[rows, 2]}) if len(rows) else []
        areas = sorted(set(area_col))
        loc = LOCATION[pid] if pid == "T11" else "; ".join(LOCATION[pid][a] for a in areas)
        extra = EXTRA_EFFECTORS.get(task_code, {})
        used_extra = bool(len(rows)) and any(float(c) in extra and not np.any(ref["codes"]["effector"][0] == c)
                                             for c in lab[rows, 3])
        yield Recording(
            dataset_id=DATASET_ID,
            session_id=f"{pid.lower()}_{task_code.lower()}_session{session}_block{b:02d}",
            participant_id=pid,
            split=None,
            bin_size_s=BIN_S,
            timestamps=(start[r0:r1] + end[r0:r1]) / 2,
            channels=Channels.empty(),
            features=[],
            units=Units(
                ids=ids,
                spike_times=spikes,
                columns={"area": np.array(area_col), "release_file": np.array(file_col),
                         "release_unit": np.array(index_col, dtype=np.int64)},
                descriptions={
                    "area": f"Cortical area of the unit's array (arrayLocationLabel): {loc}",
                    "release_file": "File the unit comes from",
                    "release_unit": "1-based index of the unit in that file's spikeTrains and feat columns",
                },
                binned=[Feature(
                    name="firing_rate", data=rate, unit="Hz",
                    description="Firing rate of each sorted unit per bin as released (feat): spike count over "
                                "the bin's length, rounded to an integer; bins end at slcNspTimeStamps. The "
                                "block's first row is empty (0, or 1-2 Hz in T17)"
                                + ("; rows that end before the block's NSP start are 0 because nothing was recorded "
                                   "there (Units.observed); for most T11 units the counted bins end about 0.7 ms after "
                                   "slcNspTimeStamps (see ERRATA.md)" if pid == "T11" else ""),
                    normalization="none (as released)")],
                description="Sorted single units: waveform shape and amplitude sorting with custom software, "
                            "checked manually in Offline Sorter (Plexon). A unit's id is the same in every block "
                            "of its session; units of different sessions may be the same neurons but are not "
                            "matched across sessions",
                resolution=SPIKE_RESOLUTION_S,
                observed=(obs0, t1),
            ),
            trials=trials,
            session_date=None,
            post_implant_day=day,
            task=TASKS[task_code] + (f"; block scenario: {', '.join(scen)}" if scen else ""),
            timeline="continuous",
            provenance={
                "source": f"https://datadryad.org/dataset/{DOI}",
                "license": "CC0-1.0",
                "files": [p.name for p, _ in parts],
                "session_index": session,
                "block": int(b),
                "task_type": task_code,
                "areas": areas,
                "release_rows": [r0 + 1, r1],
                "time_origin": "the release's session clock (spikeTrains and slcNspTimeStamps, seconds from the "
                               "session's start); blocks keep their session times",
                "bin_alignment": "feat row r spans [slc[r-1], slc[r]) of the included blocks' slcNspTimeStamps "
                                 "(the first row of a block starts 20 ms before its slc); timestamps are bin centres",
                "spikes_note": "spikes inside the block's bins only; spikeTrains also hold spikes of blocks not in "
                               "feat and between blocks",
                "nsp_start_s": float(nsp[b - 1]),
                **({"unrecorded_note": f"the block's first {n_unrec} bins begin before its nspStartTimeStamps "
                                       f"({obs0 - t0:.3f} s after the first bin starts); no spikes were recorded "
                                       "before it, so bins that end before it have firing rate 0 (the last of these "
                                       "bins is partly recorded); Units.observed starts at the NSP start"}
                   if n_unrec else {}),
                **({"effector_code_note": EXTRA_EFFECTOR_NOTE} if used_extra else {}),
                "readme_trial_days": README_TRIAL_DAYS[(task_code, pid)],
                "trial_day_note": "post-implant trial days listed in the README for this task and participant; "
                                  + ("one session, so post_implant_day is that day" if day is not None else
                                     "the files do not say which session is which day"),
                "subject_sex": "M",
                "subject_age": SUBJECT_AGE,
                "citation": "Gusman J, Beckman Z, Singer-Clark T, et al. Observation-related activity in the "
                            "human motor cortex increases with effector anthropomorphicity. Proc Natl Acad Sci "
                            "USA (2026).",
                "doi": "doi:10.1073/pnas.2537457123",
                "experimenters": ["Gusman, Jacob"],
                "institution": "Brown University",
                "experiment_description": (
                    f"BrainGate2 participant {pid} observed (and in Active blocks attempted) grasping movements of "
                    "virtual effectors of varying anthropomorphicity while sorted single units were recorded "
                    "from motor cortex."
                ),
                "keywords": ["brain-computer interface", "action observation", "anthropomorphicity",
                             "motor cortex", "single units", "BrainGate", "intracortical"],
            },
        )


def _trials(d: dict, rows: np.ndarray, start: np.ndarray, end: np.ndarray, task_code: str, is_jd: bool) -> Trials:
    lab = d["labels"][rows]
    p, g, r, h = (d[k][rows] - 1 for k in ("pres", "go", "reached", "endhold"))  # 0-based rows
    codes = d["codes"]
    extra = EXTRA_EFFECTORS.get(task_code, {})
    columns = {
        "presentation_time": start[p], "go_time": start[g],
        "reached_target_time": start[r], "end_hold_time": start[h],
        "grip": np.array([_name(codes["grip"], c) for c in lab[:, 1]], dtype=str),
        "grip_code": lab[:, 1].astype(np.int64),
        "scenario": np.array([_name(codes["scenario"], c) for c in lab[:, 2]], dtype=str),
        "scenario_code": lab[:, 2].astype(np.int64),
        "effector": np.array([_name(codes["effector"], c, extra) for c in lab[:, 3]], dtype=str),
        "effector_code": lab[:, 3].astype(np.int64),
        "block_trial": np.arange(len(rows), dtype=np.int64),
        "presentation_row": p + 1, "go_row": g + 1, "reached_target_row": r + 1, "end_hold_row": h + 1,
    }
    descriptions = {
        "presentation_time": "Start of the stimulus presentation bin (presEvents)",
        "go_time": "Start of the Go cue bin, the start of the tested movement epoch (events)",
        "reached_target_time": "Start of the bin where the outward movement reaches the target posture "
                               "(reachedTargetEvents)",
        "end_hold_time": "Start of the bin where the target-posture hold ends, the Stop cue (endHoldEvents)",
        "grip": "Grip (gripNames). " + (
            "Jittered Dots files label Empty trials Power or Pinch" if task_code == "JD" else
            "Empty power, Empty pinch and Empty/relax are separate conditions, so Empty trials are labelled "
            "Power, Pinch or Relax in equal parts (in NaiveJD blocks 2-5 Relax only); Relax occurs on Empty "
            "trials only"),
        "grip_code": "Grip code as released (1 Power, 2 Pinch, 4 Relax)",
        "scenario": "Active (attempt the grip) or Passive (observe only) (scenarioNames)",
        "scenario_code": "Scenario code as released (1 Active, 2 Passive)",
        "effector": "Effector or stimulus (effectorNames)" + (
            "; code 14, not in effectorCodes, is named Semi-Jittered (30 trials of acquisition block 3; the "
            "companion's GetTrialMeans.m remaps it to 24)" if task_code == "NaiveJD" else ""),
        "effector_code": "Effector code as released",
        "block_trial": "Trial number within the block, from 0",
        "presentation_row": "The release's presEvents: 1-based row into the session's feat",
        "go_row": "The release's events (Go cue): 1-based row into the session's feat",
        "reached_target_row": "The release's reachedTargetEvents: 1-based row into the session's feat",
        "end_hold_row": "The release's endHoldEvents: 1-based row into the session's feat",
    }
    if task_code == "NaiveJD":
        blk = lab[:, 0].astype(np.int64)
        after = (blk == AHA_BLOCK) & (columns["block_trial"] >= AHA_AFTER_TRIAL)
        columns["after_aha_report"] = (blk > AHA_BLOCK) | after
        descriptions["after_aha_report"] = (
            "True after T11 remarked that the dots were a hand, which the README places after trial 18 of "
            "acquisition block 4: block 4 from block_trial 18 on, and all later blocks (the companion code's "
            "split row, block start + 4972, falls between the same two trials)")
    if is_jd:
        scale = ", ".join(f"{c:g} {t}" for c, t in zip(d.get("rating_codes", []), d.get("rating_descriptions", [])))
        columns["ars_rating"] = lab[:, 4].astype(np.float64)
        descriptions["ars_rating"] = (f"Anthropomorphicity Rating Scale response as recorded ({scale}); two T11 "
                                      "session-1 trials hold 1.5 and 2.5")
    return Trials(start=start[p], end=end[h], columns=columns, descriptions=descriptions)


def iter_recordings(root: str | Path) -> Iterator[Recording]:
    files = find_files(root)
    if not files:
        raise FileNotFoundError(f"no sAs_*Task_*.mat files under {root}")
    for group in _groups(files):
        yield from read_group(group)


def read(root: str | Path) -> list[Recording]:
    return list(iter_recordings(root))


# Uniform per-source access. T17's 6d and 6v files form one source, named by its first file.
def find_sources(root: str | Path) -> list[Path]:
    return [g[0] for g in _groups(find_files(root))]


def read_source(path: str | Path) -> list[Recording]:
    path = Path(path)
    m = _FILE_RE.match(path.name)
    if not m:
        raise ValueError(f"not a Gusman 2026 file: {path.name}")
    group = [p for g in _groups(find_files(path.parent)) for p in g
             if _FILE_RE.match(p.name).groups()[:2] == m.groups()[:2]]
    return list(read_group(group or [path]))
