import numpy as np
import pytest

from ibci_datasets import catalog
from ibci_datasets.readers import willsey2024

REST = [0.5] * 6


def _clock(start, steps):
    return start + np.r_[0, np.cumsum(steps)].astype(np.int64)


def _closed_loop(seed=0):
    """Closed-loop RedisMat block: 10 short (20 ms) bins and one 40 ms bin, then 200 x 50 ms;
    ~1 kHz task streams starting 1 s after the first regular bin, three targets."""
    rng = np.random.default_rng(seed)
    steps = [20] * 10 + [40] + [50] * 200
    xpc = _clock(1000, steps)
    redis = xpc + 5000 + np.tile([0, 1, -1], len(xpc))[: len(xpc)]  # Redis time jitters by 1 ms
    n = len(xpc)
    hlfp = np.zeros((n, 256), np.float32)
    hlfp[:, :192] = rng.uniform(500, 3000, (n, 192))
    k0 = 12
    t0 = redis[k0] + 1000
    tc = np.arange(t0, redis[-1] - 500, dtype=np.int64)  # 1 ms samples
    m = len(tc)
    color = np.ones((m, 4), np.uint8)
    color[:, 1:] = 0
    targets = np.tile(np.array(REST, np.float32), (m, 1))
    est = np.tile(np.array(REST, np.float32), (m, 1))
    # As in the release, each new target appears about 10 ms before hand_color turns 2.
    # trial 1: [0, 2000) ms, thumb flexion to 0.9, reached and held for the last 600 ms -> success
    color[0:2000, 0] = 2
    targets[0:2000] = [0.9, 0.5, 0.5, 0.5, 0.5, 0.5]
    est[1400:2000, 0] = 0.88
    # 10 ms at 1, then trial 2: [2010, 5010), index-middle to 0.2, never reached -> failure
    color[2010:5010, 0] = 2
    targets[2000:5010] = [0.5, 0.5, 0.2, 0.2, 0.5, 0.5]
    # trial 3 runs to the end of the stream -> truncated
    color[5020:, 0] = 2
    targets[5010:] = [0.5, 0.5, 0.5, 0.5, 0.8, 0.8]
    return {
        "binnedNeural_hlfp": hlfp,
        "binnedNeural_redisClock": redis[:, None],
        "binnedNeural_xpcClock": xpc[None, :].astype(np.uint32),
        "binned_taskOutput_stream_redis_clock": tc[None, :],
        "binned_taskOutput_stream_estimated": est,
        "binned_taskOutput_stream_target": targets,
        "binned_taskOutput_stream_hand_color": color,
        "fn_hold_threshold": np.array(["0.1"]),
        "holdTime": np.array(["0.5"]),
    }


def _open_loop(seed=1):
    """OpenLoopData block: 8 short bins then 200 x 50 ms on the Redis clock only; 2 s epochs
    1 s apart: a move, its return to 0.5, and a rest."""
    rng = np.random.default_rng(seed)
    redis = _clock(20000, [20] * 8 + [50] * 200)
    n = len(redis)
    hlfp = np.zeros((n, 256), np.float32)
    hlfp[:, :192] = rng.uniform(500, 3000, (n, 192))
    tc = np.arange(redis[9] + 200, redis[9] + 200 + 9000, dtype=np.int64)
    color = np.ones(len(tc), np.float32)
    targets = np.tile(np.array(REST, np.float32), (len(tc), 1))
    for k, tgt in enumerate(([0.5, 1.0, 0.5, 0.5, 0.5, 0.5], REST, REST)):
        a = k * 3000
        color[a:a + 2000] = 2
        targets[a:a + 2000] = tgt
    color[2000:2100] = 3
    return {
        "binnedNeural_hlfp": hlfp,
        "binnedNeural_redisClock": redis[:, None],
        "taskOutput_stream_redis_clock": tc[None, :],
        "taskOutput_stream_target": targets,
        "taskOutput_stream_hand_color": color[None, :],
    }


def _write(path, d):
    import scipy.io

    path.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(str(path), d)


@pytest.fixture
def willsey_root(tmp_path):
    root = tmp_path / "Data"
    _write(root / "20230309" / "RedisMat" / "t5_t5.2023.03.09_Data_RedisMat_20230309_150822_(18).mat",
           _closed_loop())
    _write(root / "OpenLoopData" / "t5_t5.2023.04.06_Data_RedisMat_20230406_134920_(5).mat", _open_loop())
    _write(root / "20230712" / "RedisMat" / "t5_t5.2023.07.12_Data_RedisMat_20230712_151106_(14).mat",
           {"x": np.zeros((50, 1), np.float32), "y": np.zeros((50, 1), np.float32),
            "z": np.zeros((50, 1), np.float32)})
    dec = root / "20230406" / "Decoders"
    dec.mkdir(parents=True)
    (dec / "t5_t5.2023.04.06_Data_Decoders_gesture_RunParams_nn_43.pt").write_bytes(b"not a model")
    _write(dec / "t5_t5.2023.04.06_Data_Decoders_gesture_RunParams_NetworkHyperParameters_43.mat",
           {"mask": np.ones((1, 256))})
    return root


def _by_id(root):
    return {r.session_id: r for r in willsey2024.read(root)}


def test_finds_blocks_skips_quadcopter_and_decoders(willsey_root):
    assert sorted(_by_id(willsey_root)) == ["t5_2023-03-09_block18", "t5_2023-04-06_block05_openloop"]
    assert all("Decoders" not in p.parts for p in willsey2024.find_files(willsey_root))
    assert len(willsey2024.find_sources(willsey_root)) == 2


def test_leading_short_bins_and_padding_are_dropped(willsey_root):
    import scipy.io

    path = next(willsey_root.rglob("*_(18).mat"))
    raw = scipy.io.loadmat(str(path))
    rec = willsey2024.read_file(path)
    assert rec.provenance["leading_rows_dropped"] == 12  # 10 x 20 ms, one 40 ms, and row 0
    assert rec.provenance["padding_columns_dropped"] == 64
    sbp = rec.feature("spike_band_power")
    assert sbp.unit == "a.u." and sbp.threshold_rms is None and len(rec.channels) == 192
    np.testing.assert_array_equal(sbp.data, raw["binnedNeural_hlfp"][12:, :192])
    assert rec.bin_size_s == 0.05 and rec.timeline == "continuous"
    assert rec.timestamps[0] == pytest.approx(0.025)
    assert np.all(np.abs(np.diff(rec.timestamps) - 0.05) <= 0.0021)


def test_open_loop_prefix_found_on_redis_clock(willsey_root):
    rec = _by_id(willsey_root)["t5_2023-04-06_block05_openloop"]
    assert rec.provenance["leading_rows_dropped"] == 9
    assert rec.provenance["subset"] == "open-loop"
    assert "finger_position" not in {s.name for s in rec.behavior}
    assert "xpc_clock" not in {s.name for s in rec.behavior}


def test_task_streams_sampled_at_bins_without_interpolation(willsey_root):
    import scipy.io

    path = next(willsey_root.rglob("*_(18).mat"))
    raw = scipy.io.loadmat(str(path))
    rec = willsey2024.read_file(path)
    tgt = {s.name: s for s in rec.behavior}["finger_target"]
    assert tgt.components == willsey2024.FINGERS
    # the stream starts 1 s after the first kept bin's end: bins before it are NaN
    assert np.isnan(tgt.data[:20]).all() and not np.isnan(tgt.data[21]).any()
    tc = raw["binned_taskOutput_stream_redis_clock"].ravel()
    redis = raw["binnedNeural_redisClock"].ravel()[12:]
    j = 40
    i = np.searchsorted(tc, redis[j], side="right") - 1
    np.testing.assert_array_equal(tgt.data[j], raw["binned_taskOutput_stream_target"][i])


def test_closed_loop_trials(willsey_root):
    rec = _by_id(willsey_root)["t5_2023-03-09_block18"]
    tr = rec.trials
    assert len(tr) == 3
    np.testing.assert_allclose(tr.start, [1.05, 3.06, 6.07], atol=1e-9)  # stream starts 1 s after bin 0's end
    np.testing.assert_allclose(tr.end[:2], [3.05, 6.06], atol=1e-9)
    assert list(tr.columns["success"]) == [True, False, False]
    assert list(tr.columns["truncated"]) == [False, False, True]
    assert tr.columns["target_thumb_flexion"][0] == pytest.approx(0.9)
    assert "kind" not in tr.columns
    assert rec.provenance["degrees_of_freedom"] == 4 and rec.provenance["task_parameters"]["hold_time_s"] == 0.5


def test_open_loop_trial_kinds(willsey_root):
    tr = _by_id(willsey_root)["t5_2023-04-06_block05_openloop"].trials
    assert list(tr.columns["kind"]) == ["move", "return", "rest"]
    np.testing.assert_allclose(tr.end - tr.start, 2.0)
    assert "success" not in tr.columns


def test_nonzero_padding_is_an_error(tmp_path):
    d = _closed_loop()
    d["binnedNeural_hlfp"][5, 200] = 1.0
    path = tmp_path / "RedisMat" / "t5_t5.2023.03.09_Data_RedisMat_20230309_150822_(18).mat"
    _write(path, d)
    with pytest.raises(ValueError, match="not all zero"):
        willsey2024.read_file(path)


def test_swapped_day_relabels_arrays_without_moving_data(tmp_path):
    import scipy.io

    path = tmp_path / "20230413" / "RedisMat" / "t5_t5.2023.04.13_Data_RedisMat_20230413_131021_(7).mat"
    _write(path, _closed_loop())
    rec = willsey2024.read_file(path)
    assert list(rec.channels.ids[[0, 95, 96, 191]]) == ["a2-00", "a2-95", "a1-00", "a1-95"]
    assert rec.provenance["release_column_order"] == "a2, a1"
    raw = scipy.io.loadmat(str(path))
    np.testing.assert_array_equal(rec.feature("spike_band_power").data, raw["binnedNeural_hlfp"][12:, :192])


def test_other_days_keep_positional_labels(willsey_root):
    rec = _by_id(willsey_root)["t5_2023-03-09_block18"]
    assert rec.channels.ids[0] == "a1-00" and "release_column_order" not in rec.provenance


def test_missing_root_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        willsey2024.read(tmp_path)


def test_catalog_points_at_reader():
    d = catalog.get("willsey2024_finger")
    assert d.reader == "willsey2024" and d.bin_ms == "50"


def test_nwb_roundtrip(willsey_root, tmp_path):
    pynwb = pytest.importorskip("pynwb")
    from ibci_datasets.writers import nwb

    rec = _by_id(willsey_root)["t5_2023-03-09_block18"]
    path = nwb.write(rec, tmp_path / "out")
    with pynwb.NWBHDF5IO(str(path), "r") as io:
        f = io.read()
        ts = f.processing["ecephys"]["spike_band_power"]
        np.testing.assert_array_equal(ts.data[:], rec.feature("spike_band_power").data)
        np.testing.assert_allclose(ts.timestamps[:], rec.timestamps)
        np.testing.assert_array_equal(f.processing["behavior"]["finger_position"].data[:], rec.behavior[0].data)
        assert list(f.trials["success"][:]) == [True, False, False]


def test_provenance_names_the_paper(willsey_root):
    for rec in willsey2024.read(willsey_root):
        assert rec.provenance["doi"] == catalog.get("willsey2024_finger").paper_doi


def test_success_needs_exactly_the_hold_time(tmp_path):
    # Inside the target for exactly the last 500 samples (1 ms each) of trial 1, and outside
    # at the sample 500 ms before its end: the hold is complete, so the trial succeeds.
    d = _closed_loop()
    d["binned_taskOutput_stream_estimated"][:1500, 0] = 0.5
    d["binned_taskOutput_stream_estimated"][1500:2000, 0] = 0.88
    path = tmp_path / "20230309" / "RedisMat" / "t5_t5.2023.03.09_Data_RedisMat_20230309_150822_(18).mat"
    _write(path, d)
    assert list(willsey2024.read_file(path).trials.columns["success"]) == [True, False, False]
    # one sample short of the hold: failure
    d["binned_taskOutput_stream_estimated"][1500, 0] = 0.5
    _write(path, d)
    assert list(willsey2024.read_file(path).trials.columns["success"]) == [False, False, False]


def test_streams_sampled_at_last_sample_at_or_before_each_bin(tmp_path):
    # A ramp stream (value = sample index, 1 ms apart) makes the expected value at each bin
    # plain arithmetic: index = bin Redis time - stream start, NaN before the start and after the end.
    d = _closed_loop()
    m = len(d["binned_taskOutput_stream_redis_clock"].ravel())
    d["binned_taskOutput_stream_estimated"][:, 0] = np.arange(m, dtype=np.float32)
    path = tmp_path / "20230309" / "RedisMat" / "t5_t5.2023.03.09_Data_RedisMat_20230309_150822_(18).mat"
    _write(path, d)
    rec = willsey2024.read_file(path)
    pos = {s.name: s for s in rec.behavior}["finger_position"].data[:, 0]
    redis = d["binnedNeural_redisClock"].ravel()[12:].astype(np.int64)   # the 12 short bins are dropped
    t0 = int(d["binned_taskOutput_stream_redis_clock"].ravel()[0])
    expected = (redis - t0).astype(float)
    expected[(redis < t0) | (redis - t0 > m - 1)] = np.nan
    np.testing.assert_array_equal(pos, expected)

