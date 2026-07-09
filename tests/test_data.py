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
