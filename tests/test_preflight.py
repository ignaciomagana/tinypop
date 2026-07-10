import pytest

from tinypop.data import Event, EventSet, InjectionSet
from tinypop.io import write_hdf5, write_npz
from tinypop.preflight import summarize_dataset


@pytest.mark.parametrize(("suffix", "writer"), [(".h5", write_hdf5), (".npz", write_npz)])
def test_data_summary_is_format_independent_and_reports_warnings(
    tmp_path,
    suffix,
    writer,
):
    events = EventSet([Event("event", {"x": [1.0, 2.0]}, [0.0, 0.0])])
    injections = InjectionSet({"y": [1.0, 2.0]}, [0.0, 0.0], 4)
    path = tmp_path / f"data{suffix}"
    writer(path, events, injections)

    summary = summarize_dataset(path)

    assert summary.format == ("npz" if suffix == ".npz" else "hdf5")
    assert summary.event_names == ["event"]
    assert summary.samples_per_event == {"event": 2}
    assert summary.event_log_ref_prior == {"event": True}
    assert summary.injections_have_log_draw_pdf is True
    assert any("do not overlap" in warning for warning in summary.warnings)
    assert any("very few" in warning for warning in summary.warnings)


def test_data_summary_rejects_unknown_auto_extension(tmp_path):
    with pytest.raises(ValueError, match="set data.format explicitly"):
        summarize_dataset(tmp_path / "data.unknown")
