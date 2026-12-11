import numpy as np
import pytest

from ibci_datasets import catalog
from ibci_datasets.readers import gusman2026

# Three acquired blocks; block 1 (a reference block) is not in feat. slc values are the bins'
# end times on the session clock. Block 2 has one 21 ms step (rows 6-10 are 1 ms later).
SLC = [1.00 + 0.02 * np.arange(5),
       10.00 + 0.02 * np.arange(10) + np.r_[np.zeros(5), np.full(5, 0.001)],
       20.00 + 0.02 * np.arange(8)]
JD_CODES = dict(grip=([1, 2], ["Power", "Pinch"]), scenario=([2], ["Passive"]),
                effector=([1, 28, 29, 30, 31, 32, 33, 9], ["Human", "JD0", "JD1", "JD2", "JD3", "JD4", "JD5", "Empty"]))
VE_CODES = dict(grip=([1, 2, 4], ["Power", "Pinch", "Relax"]), scenario=([1, 2], ["Active", "Passive"]),
                effector=([1, 7, 8, 6, 9], ["Human", "RobotHand", "RobotClaw", "Cube", "Empty"]))


def _cells(items, shape):
    out = np.empty(shape, dtype=object)
    for i, x in enumerate(items):
        out.flat[i] = x
    return out


def _session(spikes, events, labels, codes, task="JD", pid="t11", area="6d", slc=SLC, blks=(2, 3), seed=0):
    """One session struct in the release's layout. ``events``: per trial (pres, go, reached,
    endhold), 1-based rows of feat."""
    rng = np.random.default_rng(seed)
    lens = [len(slc[b - 1]) for b in blks]
    n = sum(lens)
    stops = np.cumsum(lens)
    ev = np.array(events, dtype=np.int32).reshape(-1, 4)
    d = {
        "spikeTrains": {
            "spikeTrains": _cells([np.array(s, dtype=np.float64)[None, :] for s in spikes], (1, len(spikes))),
            "slcNspTimeStamps": np.concatenate(slc)[:, None],
            "slcNspTimeStampsPerBlock": _cells([np.asarray(x)[:, None] for x in slc], (len(slc), 1)),
            "nspStartTimeStamps": np.array([x[0] - 0.5 for x in slc])[:, None],
        },
        "blks": np.array(blks, dtype=np.uint8)[None, :],
        "participantID": pid,
        "arrayLocationLabel": area,
        "feat": (rng.integers(0, 4, (n, len(spikes))) * 50).astype(np.uint16),
        "samplePeriod": np.array([[0.02]]),
        "blockStartStops": np.stack([stops - np.array(lens) + 1, stops], axis=1).astype(np.int32),
        "events": ev[:, 1:2], "presEvents": ev[:, 0:1], "reachedTargetEvents": ev[:, 2:3],
        "endHoldEvents": ev[:, 3:4],
        "labels": np.array(labels, dtype=np.float32),
        "taskType": task,
    }
    for k, (c, names) in codes.items():
        d[f"{k}Codes"] = np.array(c, dtype=np.float32)[None, :]
        d[f"{k}Names"] = _cells(list(names), (len(names), 1))
    if task == "JD":
        d["ratingCodes"] = np.array([[1, 2, 3, 4]], dtype=np.uint8)
        d["ratingDescriptions"] = _cells(["Definitely did not see a hand", "Think I did not see a hand",
                                          "Think I saw a hand", "Definitely saw a hand"], (4, 1))
    return d


def _write(path, sessions):
    import scipy.io

    path.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(str(path), {"sAs": _cells(sessions, (1, len(sessions)))})


# unit 1: one spike in excluded block 1, one in the 20 ms before block 2's first slc (row 1),
# rows 2 and 3 of block 2, one exactly on block 2's last slc (the end of its last bin, so in
# no bin), one between blocks, one in block 3. Unit 2 never fires. Unit 3 has a single spike
# (a scalar under squeeze_me=True).
SPIKES = [[1.05, 9.985, 10.005, 10.03, float(SLC[1][-1]), 15.0, 20.011], [], [10.101]]
JD_EVENTS = [(2, 4, 7, 9), (12, 13, 15, 17)]
JD_LABELS = [[2, 1, 2, 28, 4.0], [3, 2, 2, 9, 1.5]]


@pytest.fixture
def gus_root(tmp_path):
    root = tmp_path / "raw"
    _write(root / "sAs_JDTask_T11.mat", [_session(SPIKES, JD_EVENTS, JD_LABELS, JD_CODES),
                                         _session(SPIKES[:1], JD_EVENTS, JD_LABELS, JD_CODES, seed=1)])
    (root / "README.md").write_text("not a data file")
    return root


def _by_id(root):
    return {r.session_id: r for r in gusman2026.read(root)}


def test_one_recording_per_included_block(gus_root):
    recs = _by_id(gus_root)
    assert sorted(recs) == ["t11_jd_session1_block02", "t11_jd_session1_block03",
                            "t11_jd_session2_block02", "t11_jd_session2_block03"]
    rec = recs["t11_jd_session1_block02"]
    assert rec.participant_id == "T11" and rec.timeline == "continuous" and rec.bin_size_s == 0.02
    assert len(rec.channels) == 0 and rec.features == [] and rec.post_implant_day is None  # 2 sessions, 3 days
    assert rec.provenance["readme_trial_days"] == [385, 387, 412]
    assert rec.provenance["subject_age"] == "P30Y/P39Y"
    assert rec.provenance["release_rows"] == [1, 10]
    assert recs["t11_jd_session1_block03"].provenance["release_rows"] == [11, 18]


def test_timestamps_are_bin_centres_on_the_session_clock(gus_root):
    rec = _by_id(gus_root)["t11_jd_session1_block02"]
    # slc marks each bin's end; the first bin of a block starts 20 ms before its slc
    np.testing.assert_allclose(rec.timestamps[:3], [9.99, 10.01, 10.03])
    np.testing.assert_allclose(rec.timestamps[5], (10.08 + 10.101) / 2)  # the 21 ms bin
    np.testing.assert_allclose(_by_id(gus_root)["t11_jd_session1_block03"].timestamps[0], 19.99)


def test_spikes_inside_the_block_kept_verbatim(gus_root):
    recs = _by_id(gus_root)
    b2, b3 = recs["t11_jd_session1_block02"].units, recs["t11_jd_session1_block03"].units
    assert list(b2.ids) == ["t11_jd_session1/6d-001", "t11_jd_session1/6d-002", "t11_jd_session1/6d-003"]
    assert list(b3.ids) == list(b2.ids)  # one id per unit across the session's blocks
    assert recs["t11_jd_session2_block02"].units.ids[0] == "t11_jd_session2/6d-001"
    # 1.05 (excluded block), the spike on block 2's last slc and 15.0 (between blocks) are
    # dropped; times are not shifted
    np.testing.assert_array_equal(b2.spike_times[0], [9.985, 10.005, 10.03])
    np.testing.assert_array_equal(b3.spike_times[0], [20.011])
    assert len(b2.spike_times[1]) == 0 and b2.spike_times[1].dtype == np.float64
    np.testing.assert_array_equal(b2.spike_times[2], [10.101])
    assert list(b2.columns["release_unit"]) == [1, 2, 3] and set(b2.columns["area"]) == {"6d"}
    # the NSP started before the bins (as in T17), so spikes are observed over the bins' span
    assert b2.observed == (pytest.approx(9.98), SLC[1][-1]) and b3.observed == (pytest.approx(19.98), SLC[2][-1])
    assert "unrecorded_note" not in recs["t11_jd_session1_block02"].provenance


def test_bins_before_the_nsp_start_are_not_observed(tmp_path):
    # block 2's NSP starts inside its third bin [10.02, 10.04): bins 1-3 begin before it
    d = _session([[10.03, 10.05]], JD_EVENTS, JD_LABELS, JD_CODES)
    d["spikeTrains"]["nspStartTimeStamps"][1, 0] = 10.025
    _write(tmp_path / "sAs_JDTask_T11.mat", [d])
    recs = {r.session_id: r for r in gusman2026.read(tmp_path)}
    rec = recs["t11_jd_session1_block02"]
    assert rec.units.observed == (10.025, SLC[1][-1])
    assert rec.provenance["nsp_start_s"] == 10.025 and "first 3 bins" in rec.provenance["unrecorded_note"]
    assert len(rec.timestamps) == 10  # the release's rows are all kept
    assert "unrecorded_note" not in recs["t11_jd_session1_block03"].provenance


def test_spikes_before_the_nsp_start_are_an_error(tmp_path):
    d = _session([[10.005, 10.05]], JD_EVENTS, JD_LABELS, JD_CODES)
    d["spikeTrains"]["nspStartTimeStamps"][1, 0] = 10.025
    _write(tmp_path / "sAs_JDTask_T11.mat", [d])
    with pytest.raises(ValueError, match="spikes before the block's NSP start"):
        gusman2026.read(tmp_path)


def test_binned_rates_are_the_blocks_feat_rows(gus_root):
    import scipy.io

    raw = scipy.io.loadmat(str(gus_root / "sAs_JDTask_T11.mat"))["sAs"][0, 0][0, 0]["feat"]
    recs = _by_id(gus_root)
    fr = recs["t11_jd_session1_block03"].units.binned[0]
    assert fr.name == "firing_rate" and fr.unit == "Hz" and fr.data.dtype == np.float32
    np.testing.assert_array_equal(fr.data, raw[10:18].astype(np.float32))
    np.testing.assert_array_equal(recs["t11_jd_session1_block02"].units.binned[0].data, raw[:10])


def test_trial_times_from_one_based_rows(gus_root):
    tr = _by_id(gus_root)["t11_jd_session1_block02"].trials
    # pres row 2 starts at row 1's end (10.00); go row 4 at 10.04; reached row 7 at row 6's end
    # (10.101); end-hold row 9 starts at 10.141 and ends at 10.161
    np.testing.assert_allclose(tr.start, [10.00])
    np.testing.assert_allclose(tr.columns["go_time"], [10.04])
    np.testing.assert_allclose(tr.columns["reached_target_time"], [10.101])
    np.testing.assert_allclose(tr.columns["end_hold_time"], [10.141])
    np.testing.assert_allclose(tr.end, [10.161])
    assert list(tr.columns["go_row"]) == [4] and list(tr.columns["end_hold_row"]) == [9]
    tr3 = _by_id(gus_root)["t11_jd_session1_block03"].trials
    np.testing.assert_allclose(tr3.start, [20.00])  # row 12 = block 3's second row
    np.testing.assert_allclose(tr3.end, [20.12])


def test_labels_named_and_ratings_kept(gus_root):
    recs = _by_id(gus_root)
    t2, t3 = recs["t11_jd_session1_block02"].trials, recs["t11_jd_session1_block03"].trials
    assert list(t2.columns["grip"]) == ["Power"] and list(t2.columns["effector"]) == ["JD0"]
    assert list(t3.columns["effector"]) == ["Empty"] and list(t3.columns["grip"]) == ["Pinch"]
    assert list(t3.columns["scenario"]) == ["Passive"] and list(t3.columns["effector_code"]) == [9]
    assert list(t3.columns["ars_rating"]) == [1.5]  # intermediate ratings are kept as recorded
    assert "1 Definitely did not see a hand" in t3.descriptions["ars_rating"]
    assert "after_aha_report" not in t3.columns


def test_t17_areas_share_one_timeline(tmp_path):
    root = tmp_path / "raw"
    ve_events, ve_labels = [(2, 4, 7, 9)], [[2, 1, 1, 7]]
    a = _session([[10.005], [10.03]], ve_events, ve_labels, VE_CODES, task="VE", pid="t17", area="6d", blks=(2,))
    b = _session([[10.05]], ve_events, ve_labels, VE_CODES, task="VE", pid="t17", area="6v", blks=(2,), seed=3)
    _write(root / "sAs_VETask_T17_6d.mat", [a])
    _write(root / "sAs_VETask_T17_6v.mat", [b])
    (rec,) = gusman2026.read(root)
    assert rec.session_id == "t17_ve_session1_block02"
    assert list(rec.units.ids) == ["t17_ve_session1/6d-001", "t17_ve_session1/6d-002", "t17_ve_session1/6v-001"]
    assert rec.post_implant_day == 90  # T17 has one VE session, trial day 90 per the README
    assert list(rec.units.columns["area"]) == ["6d", "6d", "6v"]
    np.testing.assert_array_equal(rec.units.binned[0].data,
                                  np.concatenate([a["feat"], b["feat"]], axis=1).astype(np.float32))
    np.testing.assert_array_equal(rec.units.spike_times[2], [10.05])
    assert rec.provenance["files"] == ["sAs_VETask_T17_6d.mat", "sAs_VETask_T17_6v.mat"]
    assert list(rec.trials.columns["effector"]) == ["RobotHand"] and list(rec.trials.columns["scenario"]) == ["Active"]
    assert [p.name for p in gusman2026.find_sources(root)] == ["sAs_VETask_T17_6d.mat"]
    assert len(gusman2026.read_source(root / "sAs_VETask_T17_6d.mat")[0].units) == 3


def test_t17_timelines_that_differ_are_an_error(tmp_path):
    root = tmp_path / "raw"
    a = _session([[10.005]], [(2, 4, 7, 9)], [[2, 1, 1, 7]], VE_CODES, task="VE", pid="t17", area="6d", blks=(2,))
    b = _session([[10.05]], [(2, 4, 7, 8)], [[2, 1, 1, 7]], VE_CODES, task="VE", pid="t17", area="6v", blks=(2,))
    _write(root / "sAs_VETask_T17_6d.mat", [a])
    _write(root / "sAs_VETask_T17_6v.mat", [b])
    with pytest.raises(ValueError, match="timelines differ"):
        gusman2026.read(root)


def test_naive_jd_names_code_14_and_marks_trials_after_the_remark(tmp_path):
    # acquisition blocks 3, 4 and 5 (block 1 and 2 not in feat); block 4 holds 19 trials
    slc = [1.0 + 0.02 * np.arange(4), 3.0 + 0.02 * np.arange(4), 5.0 + 0.02 * np.arange(10),
           10.0 + 0.02 * np.arange(100), 20.0 + 0.02 * np.arange(10)]
    ev = ([(2, 3, 4, 5)] + [(11 + 5 * k, 12 + 5 * k, 13 + 5 * k, 14 + 5 * k) for k in range(19)]
          + [(112, 113, 114, 115)])
    labels = [[3, 1, 2, 14]] + [[4, 1 + k % 2, 2, 13] for k in range(19)] + [[5, 4, 2, 9]]
    codes = dict(grip=([1, 2, 4], ["Power", "Pinch", "Relax"]), scenario=([1, 2], ["Active", "Passive"]),
                 effector=([1, 13, 24, 25, 9], ["Human", "Non-Jittered", "Semi-Jittered", "Jittered", "Empty"]))
    _write(tmp_path / "sAs_NaiveJDTask_T11.mat",
           [_session([[5.01]], ev, labels, codes, task="NaiveJD", slc=slc, blks=(3, 4, 5))])
    recs = {r.provenance["block"]: r for r in gusman2026.read(tmp_path)}
    t3, t4, t5 = (recs[b].trials for b in (3, 4, 5))
    assert list(t3.columns["effector"]) == ["Semi-Jittered"] and list(t3.columns["effector_code"]) == [14]
    assert "effector_code_note" in recs[3].provenance and "effector_code_note" not in recs[4].provenance
    assert list(t3.columns["after_aha_report"]) == [False]
    assert list(t4.columns["after_aha_report"]) == [False] * 18 + [True]
    assert list(t5.columns["after_aha_report"]) == [True]
    assert list(t5.columns["grip"]) == ["Relax"] and "ars_rating" not in t5.columns
    assert {r.post_implant_day for r in recs.values()} == {372}
    assert "30 of the 45 trials" in recs[3].provenance["effector_code_note"]


def test_blocks_that_do_not_tile_feat_are_an_error(tmp_path):
    d = _session(SPIKES, JD_EVENTS, JD_LABELS, JD_CODES)
    d["blockStartStops"][1, 0] += 1
    _write(tmp_path / "sAs_JDTask_T11.mat", [d])
    with pytest.raises(ValueError, match="do not tile"):
        gusman2026.read(tmp_path)


def test_event_outside_its_block_is_an_error(tmp_path):
    d = _session(SPIKES, [(2, 4, 7, 11), (12, 13, 15, 17)], JD_LABELS, JD_CODES)
    _write(tmp_path / "sAs_JDTask_T11.mat", [d])
    with pytest.raises(ValueError, match="outside the block"):
        gusman2026.read(tmp_path)


def test_missing_root_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        gusman2026.read(tmp_path)


def test_catalog_points_at_reader():
    d = catalog.get("gusman2026_anthropomorphicity")
    assert d.reader == "gusman2026" and d.layout == "units"


def test_provenance_names_the_paper(gus_root):
    for rec in gusman2026.read(gus_root):
        assert rec.provenance["doi"] == catalog.get("gusman2026_anthropomorphicity").paper_doi


def test_nwb_roundtrip(gus_root, tmp_path):
    pynwb = pytest.importorskip("pynwb")
    from ibci_datasets.writers import nwb

    rec = _by_id(gus_root)["t11_jd_session1_block02"]
    path = nwb.write(rec, tmp_path / "out")
    assert path.name == "sub-T11_ses-t11-jd-session1-block02.nwb"
    with pynwb.NWBHDF5IO(str(path), "r") as io:
        f = io.read()
        assert f.electrodes is None  # no electrodes are invented for units
        units = f.units
        assert units.resolution == 1 / 30000
        assert list(units["unit_name"][:]) == [f"t11_jd_session1/6d-00{i}" for i in (1, 2, 3)]
        np.testing.assert_allclose(units["obs_intervals"][0], [list(rec.units.observed)])
        assert f.subject.age == "P30Y/P39Y"
        assert list(units["area"][:]) == ["6d"] * 3 and list(units["release_unit"][:]) == [1, 2, 3]
        for i in range(3):
            np.testing.assert_array_equal(units["spike_times"][i], rec.units.spike_times[i])
        ts = f.processing["ecephys"]["firing_rate"]
        np.testing.assert_array_equal(ts.data[:], rec.units.binned[0].data)
        np.testing.assert_array_equal(ts.timestamps[:], rec.timestamps)
        assert "units table" in ts.description
        np.testing.assert_array_equal(f.trials["go_time"][:], rec.trials.columns["go_time"])
        assert list(f.trials["effector"][:]) == ["JD0"]
        assert f.subject.subject_id == "T11" and f.related_publications[0] == "doi:10.1073/pnas.2537457123"


def test_cli_convert_nwb(gus_root, tmp_path):
    pytest.importorskip("pynwb")
    from ibci_datasets.cli import main

    rc = main(["convert", "gusman2026_anthropomorphicity", "--source", str(gus_root), "--to", "nwb",
               "--out", str(tmp_path / "nwb")])
    assert rc == 0 and len(list((tmp_path / "nwb").rglob("*.nwb"))) == 4
