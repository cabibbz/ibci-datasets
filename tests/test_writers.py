import numpy as np
import pytest

from ibci_datasets.readers import card2024
from ibci_datasets.schema import Channels, Feature, Recording, Trials, Units


@pytest.fixture
def train_rec(card_root):
    root, csv = card_root
    return card2024.read(root, block_table_csv=csv)[0]


def _units_rec(with_channels=False, observed=None):
    """Three units over 1 s of 20 ms bins starting at 100 s: unit c never fires."""
    t = 100.0 + 0.02 * (np.arange(50) + 0.5)
    units = Units(
        ids=np.array(["6d-001", "6v-001", "6v-002"]),
        spike_times=[np.array([100.013, 100.5, 100.91]), np.array([100.2, 100.21]), np.array([], dtype=np.float64)],
        columns={"area": np.array(["6d", "6v", "6v"]), "release_unit": np.array([1, 1, 2])},
        descriptions={"area": "Cortical area"},
        binned=[Feature("firing_rate", np.arange(150, dtype=np.float32).reshape(50, 3), "Hz", "Rates as released")],
        description="Sorted single units",
        resolution=1 / 30000,
        observed=observed,
    )
    ch, feats = Channels.empty(), []
    if with_channels:
        ch = Channels(np.array(["a-00", "a-01"]), np.array(["a", "a"]), np.array(["x", "x"]))
        feats = [Feature("threshold_crossings", np.ones((50, 2), np.float32), "count", "tx")]
    return Recording(
        dataset_id="test", session_id="t17_units", participant_id="T17", split=None, bin_size_s=0.02,
        timestamps=t, channels=ch, features=feats, units=units,
        trials=Trials(start=np.array([100.1, 100.6]), end=np.array([100.4, 100.9]),
                      columns={"grip": np.array(["Power", "Pinch"])}),
        provenance={"doi": "doi:10.0/x", "source": "https://example.org/units"})


@pytest.mark.parametrize("with_channels", [False, True])
def test_nwb_units_roundtrip(tmp_path, with_channels):
    pynwb = pytest.importorskip("pynwb")
    from ibci_datasets.writers import nwb

    rec = _units_rec(with_channels)
    with pynwb.NWBHDF5IO(str(nwb.write(rec, tmp_path)), "r") as io:
        f = io.read()
        assert list(f.units["unit_name"][:]) == ["6d-001", "6v-001", "6v-002"]
        assert list(f.units["area"][:]) == ["6d", "6v", "6v"] and list(f.units["release_unit"][:]) == [1, 1, 2]
        assert f.units.description == "Sorted single units" and f.units.resolution == 1 / 30000
        for i, s in enumerate(rec.units.spike_times):
            got = np.asarray(f.units["spike_times"][i])
            assert got.dtype == np.float64 and np.array_equal(got, s)
        fr = f.processing["ecephys"]["firing_rate"]
        np.testing.assert_array_equal(fr.data[:], rec.units.binned[0].data)
        assert fr.rate == 50.0 and fr.starting_time == pytest.approx(100.01)
        assert "Columns follow the units table" in fr.description
        if with_channels:
            assert len(f.electrodes) == 2 and "threshold_crossings" in f.processing["ecephys"].data_interfaces
        else:
            assert f.electrodes is None and not f.devices
            assert list(f.processing["ecephys"].data_interfaces) == ["firing_rate"]


def test_torch_brain_units_roundtrip(tmp_path):
    pytest.importorskip("torch_brain")
    import h5py
    from torch_brain.data import Data
    from ibci_datasets.writers import torch_brain as tb

    rec = _units_rec()
    path = tb.write(rec, tmp_path)
    with h5py.File(path, "r") as f:
        data = Data.from_hdf5(f, lazy=False)
        assert data.device.recording_tech == "UTAH_ARRAY_SPIKES"
        assert not hasattr(data, "neural") and not hasattr(data, "channels")
        assert [x.decode() for x in data.units.id] == ["6d-001", "6v-001", "6v-002"]
        assert [x.decode() for x in data.units.area] == ["6d", "6v", "6v"]
        # all spikes, time-sorted, each pointing at its unit
        np.testing.assert_array_equal(data.spikes.timestamps, [100.013, 100.2, 100.21, 100.5, 100.91])
        np.testing.assert_array_equal(data.spikes.unit_index, [0, 1, 1, 0, 0])
        np.testing.assert_array_equal(data.binned_units.firing_rate, rec.units.binned[0].data)
        assert len(data.trials) == 2
        # slicing keeps the spikes in the window, on the window's clock
        sl = data.slice(100.15, 100.6)
        np.testing.assert_allclose(sl.spikes.timestamps, [0.05, 0.06, 0.35])
        np.testing.assert_array_equal(sl.spikes.unit_index, [1, 1, 0])


def test_torch_brain_units_with_channels(tmp_path):
    pytest.importorskip("torch_brain")
    import h5py
    from torch_brain.data import Data
    from ibci_datasets.writers import torch_brain as tb

    with h5py.File(tb.write(_units_rec(with_channels=True), tmp_path), "r") as f:
        data = Data.from_hdf5(f, lazy=False)
        assert data.neural.threshold_crossings.shape == (50, 2) and len(data.channels) == 2
        assert len(data.units) == 3 and len(data.spikes) == 5


def test_observed_span_in_nwb_and_torch_brain(tmp_path):
    # spikes recorded from 100.01 s only, although the bins start at 100.0 s
    rec = _units_rec(observed=(100.01, 101.0))
    pynwb = pytest.importorskip("pynwb")
    from ibci_datasets.writers import nwb

    with pynwb.NWBHDF5IO(str(nwb.write(rec, tmp_path / "nwb")), "r") as io:
        units = io.read().units
        for i in range(3):
            np.testing.assert_allclose(units["obs_intervals"][i], [[100.01, 101.0]])
    pytest.importorskip("torch_brain")
    import h5py
    from torch_brain.data import Data
    from ibci_datasets.writers import torch_brain as tb

    with h5py.File(tb.write(rec, tmp_path / "tb"), "r") as f:
        data = Data.from_hdf5(f, lazy=False)
        for dom in (data.domain, data.spikes.domain, data.train_domain):
            np.testing.assert_allclose([dom.start[0], dom.end[0]], [100.01, 101.0])
        # the binned rates keep their bins' span
        np.testing.assert_allclose([data.binned_units.domain.start[0], data.binned_units.domain.end[0]], [100.0, 101.0])


def test_recordings_without_units_write_as_before(tmp_path):
    """No units: electrodes and features only in NWB; neural and channels on the bins' span in torch_brain."""
    t = 5.0 + 0.02 * (np.arange(10) + 0.5)
    rec = Recording(dataset_id="test", session_id="plain", participant_id="T5", split=None, bin_size_s=0.02,
                    timestamps=t, channels=Channels(np.array(["a-00"]), np.array(["a"]), np.array(["x"])),
                    features=[Feature("threshold_crossings", np.ones((10, 1), np.float32), "count", "tx")],
                    provenance={"source": "https://example.org/plain"})
    pynwb = pytest.importorskip("pynwb")
    from ibci_datasets.writers import nwb

    with pynwb.NWBHDF5IO(str(nwb.write(rec, tmp_path / "nwb")), "r") as io:
        f = io.read()
        assert f.units is None and len(f.electrodes) == 1 and len(f.devices) == 1
        assert list(f.processing["ecephys"].data_interfaces) == ["threshold_crossings"]
        assert "Columns follow the electrodes table" in f.processing["ecephys"]["threshold_crossings"].description
    pytest.importorskip("torch_brain")
    import h5py
    from torch_brain.data import Data
    from ibci_datasets.writers import torch_brain as tb

    with h5py.File(tb.write(rec, tmp_path / "tb"), "r") as f:
        data = Data.from_hdf5(f, lazy=False)
        assert data.device.recording_tech == "UTAH_ARRAY_THRESHOLD_CROSSINGS"
        assert not any(hasattr(data, k) for k in ("spikes", "units", "binned_units"))
        for dom in (data.domain, data.neural.domain, data.train_domain):
            np.testing.assert_allclose([dom.start[0], dom.end[0]], [5.0, 5.2])
        assert len(data.valid_domain) == 0 and len(data.test_domain) == 0


def test_nwb_roundtrip(train_rec, tmp_path):
    pynwb = pytest.importorskip("pynwb")
    from ibci_datasets.writers import nwb

    path = nwb.write(train_rec, tmp_path)
    assert path.name == "sub-T15_ses-t15-2023-08-11-train.nwb"
    with pynwb.NWBHDF5IO(str(path), "r") as io:
        f = io.read()
        assert f.subject.subject_id == "T15"
        tx = f.processing["ecephys"]["threshold_crossings"]
        np.testing.assert_allclose(tx.data[:], train_rec.feature("threshold_crossings").data)
        np.testing.assert_allclose(tx.timestamps[:], train_rec.timestamps)
        trials = f.trials.to_dataframe()
        assert list(trials["sentence"]) == list(train_rec.trials.columns["sentence"])
        assert len(f.electrodes) == 256
        assert f.electrodes["channel_id"][0] == "v6v-00"


def test_torch_brain_roundtrip(train_rec, tmp_path):
    pytest.importorskip("torch_brain")
    import h5py
    from torch_brain.data import Data
    from ibci_datasets.writers import torch_brain as tb

    path = tb.write(train_rec, tmp_path)
    with h5py.File(path, "r") as f:
        data = Data.from_hdf5(f, lazy=False)
        assert data.session.id == "t15.2023.08.11_train"
        np.testing.assert_allclose(data.neural.threshold_crossings, train_rec.feature("threshold_crossings").data)
        assert len(data.trials) == 3
        assert len(data.train_domain) == 3 and len(data.test_domain) == 0
        # slicing one trial returns only that trial's bins
        t0, t1 = float(train_rec.trials.start[1]), float(train_rec.trials.end[1])
        assert len(data.slice(t0, t1).neural) == 30
