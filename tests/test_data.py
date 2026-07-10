import h5py
import numpy as np
import pytest
from tinypop.data import Event, EventSet, InjectionSet
from tinypop.io import write_hdf5, write_npz


def test_event_validation_catches_mismatched_lengths_and_nans():
    with pytest.raises(ValueError, match="lengths"):
        Event("bad", {"x": [1, 2]}, [0])
    with pytest.raises(ValueError, match="NaN"):
        Event("bad", {"x": [1, np.nan]}, [0, 0])
    with pytest.raises(ValueError):
        Event("bad", {"x": [[1]]}, [0])


def test_eventset_rejects_empty_and_reports_missing_columns():
    with pytest.raises(ValueError):
        EventSet([])
    evs = EventSet([Event("e1", {"x": [1]}, [0]), Event("e2", {"y": [1]}, [0])])
    with pytest.raises(KeyError) as err:
        evs.require_columns(["x", "z"])
    assert "e1" in str(err.value) and "e2" in str(err.value) and "z" in str(err.value)


def test_injection_validation_and_order():
    with pytest.raises(ValueError):
        InjectionSet({"x": [1, 2]}, [0, 0], 1)
    inj = InjectionSet({"b": [2], "a": [1]}, [0], 1)
    assert inj.columns == ("a", "b")
    assert list(inj.theta(["b", "a"])) == ["b", "a"]


def test_hdf5_npz_roundtrip(tmp_path):
    evs = EventSet([Event("e", {"x": [0.2, 0.4], "y": [1, 2]}, [0, -np.inf])])
    inj = InjectionSet({"x": [0.2, 0.4], "y": [1, 2]}, [0, -np.inf], 4)
    h5 = tmp_path / "d.h5"
    npz = tmp_path / "d.npz"
    write_hdf5(h5, evs, inj)
    write_npz(npz, evs, inj)
    assert EventSet.from_hdf5(h5).names == ["e"]
    assert InjectionSet.from_hdf5(h5).n_generated == 4
    assert EventSet.from_npz(npz).names == ["e"]
    assert InjectionSet.from_npz(npz).n_detected == 2


def test_malformed_hdf5_and_npz_have_structural_errors(tmp_path):
    hdf5_path = tmp_path / "bad.h5"
    with h5py.File(hdf5_path, "w") as file:
        file.create_group("events")
        injections = file.create_group("injections")
        injections.create_dataset("x", data=[1.0])
    with pytest.raises(ValueError, match="log_draw_pdf"):
        InjectionSet.from_hdf5(hdf5_path)

    npz_path = tmp_path / "bad.npz"
    np.savez(
        npz_path,
        event__event__x=np.array([1.0]),
        inj__x=np.array([1.0]),
        inj__n_generated=np.array(1),
    )
    with pytest.raises(ValueError, match="event event missing log_ref_prior"):
        EventSet.from_npz(npz_path)
    with pytest.raises(ValueError, match="inj__log_draw_pdf"):
        InjectionSet.from_npz(npz_path)
