import numpy as np
import pytest

from ibci_datasets import catalog
from ibci_datasets.readers import deo2024


def _session(blocks, trials, n_per_block=300, seed=0):
    """Synthetic session in the readme's layout (features x time, 1-based goCue).

    ``blocks``: block numbers in file order. ``trials``: per block, (go, delay, move, type)
    with ``go`` a 0-based bin within the block."""
    rng = np.random.default_rng(seed)
    n = n_per_block * len(blocks)
    block = np.repeat(np.array(blocks, dtype=np.uint8), n_per_block)
    go, dl, mv, mt = [], [], [], []
    for i, b in enumerate(blocks):
        for g, d, m, t in trials[b]:
            go.append(i * n_per_block + g + 1)  # 1-based, as released
            dl.append(d)
            mv.append(m)
            mt.append(t)
    names = np.empty((1, 3), dtype=object)
    names[0, :] = [np.array(["UniR"]), np.array(["UniL"]), np.array(["Bi"])]
    return {
        "tx": rng.integers(0, 6, (192, n)).astype(np.uint8),
        "blockNum": block[None, :],
        "Cp": rng.uniform(-300, 300, (4, n)).astype(np.float32).astype(np.float64),
        "Tp": rng.uniform(-300, 300, (4, n)).astype(np.float32).astype(np.float64),
        "goCue": np.array(go, dtype=np.int32)[None, :],
        "durationBinnedDelay": np.array(dl, dtype=np.uint8)[None, :],
        "durationBinnedMove": np.array(mv, dtype=np.uint16)[None, :],
        "moveType": np.array(mt, dtype=np.uint8)[None, :],
        "moveTypeName": names,
        "Notes": np.array(["synthetic session"]),
    }


def _write(path, d):
    import scipy.io

    path.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(str(path), d)


@pytest.fixture
def deo24_root(tmp_path):
    root = tmp_path / "bimanualData"
    # 2021-09-13: block 12 is closed-loop (linear, gain 0.5), block 1 open-loop unimanual-only;
    # stored grouped by condition (12 before 1), as in some release files.
    _write(root / "t5_09_13_2021.mat", _session(
        [12, 1],
        {12: [(52, 50, 100, 3), (180, 50, 120, 1)],  # second trial hits nothing special
         1: [(60, 50, 90, 3), (200, 60, 95, 2)]}))
    # 2021-06-02: one open-loop block, and a closed-loop-looking long move that must not be
    # flagged (the time limit applies to closed-loop blocks only).
    _write(root / "t5_06_02_2021.mat", _session(
        [12], {12: [(60, 55, 230, 1)]}, n_per_block=300, seed=1))
    (root / "readme.txt").write_text("not a data file")
    return root


def _by_id(root):
    return {r.session_id: r for r in deo2024.read(root)}


def test_files_in_date_order_and_blocks_in_block_number_order(deo24_root):
    # the 09-13 fixture stores block 12 before block 1, as some release files do
    assert [r.session_id for r in deo2024.read(deo24_root)] == [
        "t5_2021-06-02_block12", "t5_2021-09-13_block01", "t5_2021-09-13_block12"]


def test_features_channels_and_behaviour(deo24_root):
    import scipy.io

    raw = scipy.io.loadmat(str(deo24_root / "t5_09_13_2021.mat"))
    rec = _by_id(deo24_root)["t5_2021-09-13_block01"]
    assert rec.participant_id == "T5" and rec.bin_size_s == 0.02 and rec.timeline == "continuous"
    assert str(rec.session_date) == "2021-09-13"
    assert rec.channels.ids[0] == "a1-00" and rec.channels.ids[96] == "a2-00" and len(rec.channels) == 192
    tx = rec.feature("threshold_crossings")
    assert tx.threshold_rms == -3.5 and tx.unit == "count" and tx.data.dtype == np.float32
    np.testing.assert_array_equal(tx.data, raw["tx"][:, 300:600].T)  # second block in the file
    cp = rec.behavior[0]
    assert cp.name == "cursor_position" and cp.components == ("right_x", "right_y", "left_x", "left_y")
    np.testing.assert_array_equal(cp.data, raw["Cp"][:, 300:600].T)
    np.testing.assert_allclose(rec.timestamps[:2], [0.01, 0.03])


def test_trial_timing_from_one_based_go_cue(deo24_root):
    rec = _by_id(deo24_root)["t5_2021-09-13_block01"]
    tr = rec.trials
    # go bin 60 (0-based in the block), delay 50 bins before it, move 90 bins from it
    np.testing.assert_allclose(tr.start, [0.20, 2.80])
    np.testing.assert_allclose(tr.columns["go_time"], [1.20, 4.00])
    np.testing.assert_allclose(tr.end, [3.00, 5.90])
    assert list(tr.columns["go_cue"]) == [361, 501]  # 1-based into the session file, as released
    assert list(tr.columns["move_type"]) == ["Bi", "UniL"]
    assert list(tr.columns["block_trial"]) == [0, 1]


def test_block_conditions_from_readme(deo24_root):
    recs = _by_id(deo24_root)
    ol, cl = recs["t5_2021-09-13_block01"], recs["t5_2021-09-13_block12"]
    assert ol.provenance["block_condition"] == {"phase": "open-loop", "trials": "unimanual only"}
    assert cl.provenance["block_condition"] == {
        "phase": "closed-loop", "trials": "unimanual and bimanual intermixed", "decoder": "linear", "gain": 0.5}
    assert "gain 0.5" in cl.task and cl.task.startswith("Closed-loop")
    assert ol.provenance["doi"] == catalog.get("deo2024_bimanual").paper_doi


def test_time_limit_only_in_closed_loop(tmp_path):
    root = tmp_path / "d"
    _write(root / "t5_09_13_2021.mat", _session(
        [12, 1], {12: [(60, 50, 499, 3), (200, 50, 80, 1)], 1: [(60, 50, 230, 1)]}, n_per_block=600))
    recs = _by_id(root)
    assert list(recs["t5_2021-09-13_block12"].trials.columns["at_time_limit"]) == [True, False]
    assert list(recs["t5_2021-09-13_block01"].trials.columns["at_time_limit"]) == [False]


def test_unlisted_block_is_kept_and_said_so(tmp_path):
    root = tmp_path / "d"
    _write(root / "t5_06_02_2021.mat", _session([99], {99: [(60, 50, 90, 1)]}))
    rec = deo2024.read(root)[0]
    assert rec.provenance["block_condition"] == "not listed in the release's readme.txt"
    assert "not listed" in rec.task


def test_trial_past_block_edge_is_an_error(tmp_path):
    root = tmp_path / "d"
    _write(root / "t5_06_02_2021.mat", _session([12, 13], {12: [(250, 50, 90, 1)], 13: []}))
    with pytest.raises(ValueError, match="runs past the block's edges"):
        deo2024.read(root)


def test_split_block_is_an_error(tmp_path):
    root = tmp_path / "d"
    d = _session([12, 13], {12: [], 13: []})
    d["blockNum"][0, 100:150] = 13
    _write(root / "t5_06_02_2021.mat", d)
    with pytest.raises(ValueError, match="not contiguous"):
        deo2024.read(root)


def test_missing_root_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        deo2024.read(tmp_path)


def test_catalog_points_at_reader():
    assert catalog.get("deo2024_bimanual").reader == "deo2024"


def test_nwb_roundtrip(deo24_root, tmp_path):
    pynwb = pytest.importorskip("pynwb")
    from ibci_datasets.writers import nwb

    rec = _by_id(deo24_root)["t5_2021-09-13_block12"]
    path = nwb.write(rec, tmp_path / "out")
    with pynwb.NWBHDF5IO(str(path), "r") as io:
        f = io.read()
        np.testing.assert_array_equal(f.processing["ecephys"]["threshold_crossings"].data[:],
                                      rec.feature("threshold_crossings").data)
        np.testing.assert_array_equal(f.processing["behavior"]["cursor_position"].data[:],
                                      rec.behavior[0].data)
        assert f.subject.sex == "M" and f.session_start_time.year == 2021
        assert list(f.trials["move_type"][:]) == ["Bi", "UniR"]


def test_provenance_names_the_paper(deo24_root):
    for rec in deo2024.read(deo24_root):
        assert rec.provenance["doi"] == catalog.get("deo2024_bimanual").paper_doi
