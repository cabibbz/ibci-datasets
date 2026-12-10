import numpy as np
import pytest

from ibci_datasets.schema import Channels, Feature, Recording, Units


def _units(n_bins=4, **kw):
    args = dict(
        ids=np.array(["6d-001", "6d-002"]),
        spike_times=[np.array([0.01, 0.05]), np.array([], dtype=np.float64)],
        columns={"area": np.array(["6d", "6d"])},
        binned=[Feature("firing_rate", np.zeros((n_bins, 2), np.float32), "Hz", "rates")],
    )
    args.update(kw)
    return Units(**args)


def _rec(units, channels=None, features=()):
    return Recording(dataset_id="x", session_id="s", participant_id="T0", split=None, bin_size_s=0.02,
                     timestamps=0.02 * (np.arange(4) + 0.5), channels=channels or Channels.empty(),
                     features=list(features), units=units)


def test_units_only_recording_is_valid():
    rec = _rec(_units())
    assert len(rec.channels) == 0 and rec.features == [] and len(rec.units) == 2
    assert rec.units.binned[0].data.shape == (4, 2)


def test_recordings_without_units_are_unchanged():
    ch = Channels(np.array(["a-0"]), np.array(["a"]), np.array(["x"]))
    rec = Recording(dataset_id="x", session_id="s", participant_id="T0", split=None, bin_size_s=0.02,
                    timestamps=np.array([0.01, 0.03]), channels=ch,
                    features=[Feature("threshold_crossings", np.zeros((2, 1), np.float32), "count", "tx")])
    assert rec.units is None


@pytest.mark.parametrize("kw, match", [
    ({"ids": np.array(["u", "u"])}, "unique"),
    ({"spike_times": [np.array([0.01])]}, "1 spike trains for 2 ids"),
    ({"spike_times": [np.array([0.05, 0.01]), np.array([], dtype=np.float64)]}, "sorted"),
    ({"spike_times": [np.array([0.01, np.nan]), np.array([], dtype=np.float64)]}, "finite"),
    ({"spike_times": [np.array([1, 2]), np.array([], dtype=np.float64)]}, "float64"),
    ({"spike_times": [np.zeros((2, 1)), np.array([], dtype=np.float64)]}, "1-D"),
    ({"columns": {"area": np.array(["6d"])}}, "column 'area' has 1 rows"),
    ({"resolution": 0.0}, "resolution must be positive"),
    ({"binned": [Feature("r", np.zeros((4, 3), np.float32), "Hz", "")]}, r"expected \(T, 2\)"),
    ({"binned": [Feature("r", np.zeros((4, 2), np.float32), "Hz", ""),
                 Feature("r", np.zeros((4, 2), np.float32), "Hz", "")]}, "names must be unique"),
])
def test_units_validation(kw, match):
    with pytest.raises(ValueError, match=match):
        _units(**kw)


def test_binned_rows_must_match_timestamps():
    with pytest.raises(ValueError, match="has 5 rows, expected 4"):
        _rec(_units(n_bins=5))


def test_binned_names_must_differ_from_feature_names():
    ch = Channels(np.array(["a-0"]), np.array(["a"]), np.array(["x"]))
    clash = Feature("firing_rate", np.zeros((4, 1), np.float32), "count", "")
    with pytest.raises(ValueError, match="feature names must be unique"):
        _rec(_units(), channels=ch, features=[clash])
