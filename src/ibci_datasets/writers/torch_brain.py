"""Write a Recording as a torch_brain ``Data`` object (one ``.h5`` per recording).

Binned features are stored as an ``IrregularTimeSeries`` named ``neural`` with one
attribute per feature (e.g. ``neural.threshold_crossings``, shape (T, C)), timestamps at
bin centres and a domain of one interval per trial. Irregular rather than regular,
because trial-concatenated releases have gaps between trials.

Sorted units follow torch_brain's spiking pipelines: ``spikes`` (timestamps and
``unit_index``, time-sorted) and ``units`` (``id`` and the per-unit columns), plus
``binned_units`` for the release's binned rates. A units-only recording has no ``neural``
or ``channels``, and its device's ``recording_tech`` is ``UTAH_ARRAY_SPIKES``. When the
units say where spikes were recorded (``Units.observed``), that interval is the domain of
``spikes`` and of the recording, so no sample window covers time that was not recorded;
binned data keep the domain of their bins.

Unit ids are written as given. torch_brain's spiking datasets can prefix each unit id with
``session.id`` (``spiking_dataset_mixin_uniquify_unit_ids``). Readers that write one file
per block of a session (Gusman 2026) already put the release session in the id, so a unit
keeps one id across its blocks only with that prefixing off.

The release split becomes the recording's train/valid/test domain. Unlabeled test
splits get an empty train/valid domain and keep their trials for inference only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..schema import Recording

_SPLIT_TO_DOMAIN = {"train": "train", "val": "valid", "valid": "valid", "test": "test"}


def _utf8(v) -> np.ndarray:
    """Bytes for HDF5. Not astype("S"), which is ASCII-only (Kunz 2025 cues include arrows)."""
    return np.array([str(x).encode("utf-8") for x in np.asarray(v).ravel()], dtype=object).astype(bytes)


def to_data(rec: Recording, brainset_id: str | None = None):
    try:
        from torch_brain.data import (
            ArrayDict,
            BrainsetDescription,
            Data,
            DeviceDescription,
            Interval,
            IrregularTimeSeries,
            SessionDescription,
            SubjectDescription,
        )
    except ImportError as e:  # pragma: no cover
        raise ImportError("torch_brain output needs torch_brain: pip install 'ibci-datasets[torch-brain]'") from e
    import datetime as dt

    # Trial-only releases have data only inside trials; continuous ones cover the whole span.
    if rec.timeline == "concatenated-trials" and rec.trials is not None and len(rec.trials):
        domain = Interval(start=rec.trials.start.astype(np.float64), end=rec.trials.end.astype(np.float64))
    else:
        half = rec.bin_size_s / 2
        domain = Interval(start=np.array([rec.timestamps[0] - half]), end=np.array([rec.timestamps[-1] + half]))
    bins_domain = domain  # where the binned data live
    if rec.units is not None and rec.units.observed is not None:
        a, b = rec.units.observed
        domain = Interval(start=np.array([a]), end=np.array([b]))  # where spikes were recorded

    parts = dict(domain=domain)
    if rec.features or len(rec.channels):  # units-only recordings have neither
        parts["neural"] = IrregularTimeSeries(
            timestamps=rec.timestamps.astype(np.float64),
            domain=bins_domain,
            **{f.name: f.data.astype(np.float32) for f in rec.features},
        )
        parts["channels"] = ArrayDict(
            id=_utf8(rec.channels.ids),
            array=_utf8(rec.channels.arrays),
            location=_utf8(rec.channels.locations),
        )
    if rec.units is not None:
        parts.update(_units(rec, domain, bins_domain, ArrayDict, IrregularTimeSeries))
    if rec.behavior:
        parts["behavior"] = IrregularTimeSeries(
            timestamps=rec.timestamps.astype(np.float64),
            domain=bins_domain,
            **{s.name: np.asarray(s.data) for s in rec.behavior},
        )
    if rec.trials is not None and len(rec.trials):
        cols = {}
        for k, v in rec.trials.columns.items():
            cols[k] = _utf8(v) if v.dtype.kind in "US" else v
        parts["trials"] = Interval(start=rec.trials.start.astype(np.float64),
                                   end=rec.trials.end.astype(np.float64), **cols)

    recording_date = None
    if rec.session_date is not None:
        recording_date = dt.datetime(rec.session_date.year, rec.session_date.month, rec.session_date.day)
    tech = "UTAH_ARRAY_SPIKES" if rec.units is not None and not rec.features else "UTAH_ARRAY_THRESHOLD_CROSSINGS"
    data = Data(
        brainset=BrainsetDescription(
            id=brainset_id or rec.dataset_id,
            origin_version=str(rec.provenance.get("source", "")),
            derived_version="ibci-datasets",
            source=str(rec.provenance.get("source", "")),
            description=f"{rec.task}. Converted by ibci-datasets; timeline={rec.timeline}.",
        ),
        subject=SubjectDescription(id=rec.participant_id, species="HOMO_SAPIENS"),
        session=SessionDescription(id=rec.session_id, recording_date=recording_date, task=rec.task),
        device=DeviceDescription(id=f"{rec.participant_id}_arrays", recording_tech=tech),
        **parts,
    )
    empty = Interval(start=np.array([]), end=np.array([]))
    which = _SPLIT_TO_DOMAIN.get(rec.split or "", "train")
    for name in ("train", "valid", "test"):
        setattr(data, f"{name}_domain", domain if name == which else empty)
    return data


def _units(rec: Recording, domain, bins_domain, ArrayDict, IrregularTimeSeries) -> dict:
    """Sorted units the way torch_brain's spiking pipelines store them: ``spikes`` (all spike
    times, time-sorted, with ``unit_index`` into ``units``) and ``units`` (``id`` plus the
    per-unit columns). The release's binned rates, if any, go in ``binned_units``, columns in
    ``units`` order."""
    u = rec.units
    trains = [np.asarray(s, dtype=np.float64) for s in u.spike_times]
    spikes = IrregularTimeSeries(
        timestamps=np.concatenate(trains) if trains else np.zeros(0),
        unit_index=np.concatenate([np.full(len(s), i, dtype=np.int64) for i, s in enumerate(trains)])
        if trains else np.zeros(0, dtype=np.int64),
        domain=domain,
    )
    spikes.sort()
    cols = {k: _utf8(v) if np.asarray(v).dtype.kind in "US" else np.asarray(v) for k, v in u.columns.items()}
    out = {"spikes": spikes, "units": ArrayDict(id=_utf8(u.ids), **cols)}
    if u.binned:
        out["binned_units"] = IrregularTimeSeries(
            timestamps=rec.timestamps.astype(np.float64),
            domain=bins_domain,
            **{f.name: f.data.astype(np.float32) for f in u.binned},
        )
    return out


def write(rec: Recording, out_dir: str | Path, brainset_id: str | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{rec.session_id}.h5"
    to_data(rec, brainset_id).save(path)
    return path
