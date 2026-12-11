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


def test_ids_and_columns_given_as_lists_become_arrays():
    u = _units(ids=["6d-001", "6d-002"], columns={"area": ["6d", "6d"]})
    assert isinstance(u.ids, np.ndarray) and isinstance(u.columns["area"], np.ndarray)


def test_observed_span():
    u = _units(observed=(0, 0.06))
    assert u.observed == (0.0, 0.06)
    _rec(u)  # inside the recording's bins


@pytest.mark.parametrize("observed, match", [
    ((0.05, 0.01), "start < end"),
    ((0.0, np.inf), "start < end"),
    ((0.02, 0.06), "outside observed"),  # the spike at 0.01 is before it
    ((0.0, 0.05), "outside observed"),  # the spike at 0.05 is at its (open) end
])
def test_observed_must_hold_every_spike(observed, match):
    with pytest.raises(ValueError, match=match):
        _units(observed=observed)


def test_spikes_far_outside_the_bins_are_an_error():
    with pytest.raises(ValueError, match="outside the recording's bins"):
        _rec(_units(spike_times=[np.array([0.01, 5.0]), np.array([], dtype=np.float64)]))
    with pytest.raises(ValueError, match="observed span lies outside"):
        _rec(_units(observed=(0.0, 3.0)))


@pytest.mark.parametrize("kw, match", [
    ({"ids": np.array(["u", "u"])}, "unique"),
    ({"spike_times": [np.array([0.01])]}, "1 spike trains for 2 ids"),
    ({"spike_times": [np.array([0.05, 0.01]), np.array([], dtype=np.float64)]}, "sorted"),
    ({"spike_times": [np.array([0.01, np.nan]), np.array([], dtype=np.float64)]}, "finite"),
    ({"spike_times": [np.array([1, 2]), np.array([], dtype=np.float64)]}, "float64"),
    ({"spike_times": [np.zeros((2, 1)), np.array([], dtype=np.float64)]}, "1-D"),
    ({"columns": {"area": np.array(["6d"])}}, r"column 'area' has shape \(1,\)"),
    ({"resolution": 0.0}, "resolution must be positive"),
    ({"resolution": np.inf}, "positive and finite"),
    ({"ids": np.array([["6d-001", "6d-002"]])}, "one-dimensional"),
    ({"columns": {"id": np.array(["a", "b"])}}, "'id' is reserved"),
    ({"columns": {"unit_name": np.array(["a", "b"])}}, "'unit_name' is reserved"),
    ({"columns": {"spike_times": np.array([1, 2])}}, "'spike_times' is reserved"),
    ({"columns": {"xy": np.zeros((2, 2))}}, r"shape \(2, 2\), expected \(2,\)"),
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
