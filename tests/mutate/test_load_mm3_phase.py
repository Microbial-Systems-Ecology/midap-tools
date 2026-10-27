import numpy as np
import pandas as pd
import pytest
from mutate.load import load_mm3_phase_data


@pytest.fixture
def mm3_csv(tmp_path):
    df = pd.DataFrame({
        "fov":             [3, 3, 3, 3, 3, 7, 7],
        "peak":            [10, 10, 10, 20, 20, 10, 10],
        "frame":           [0, 1, 1, 0, 1, 0, 1],
        "label":           [1, 1, 2, 1, 1, 1, 1],
        "track_id":        [1, 2, 3, 1, 1, 1, 1],
        "lineage_id":      [1, 1, 1, 1, 1, 1, 1],
        "track_id_d1":     [2, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        "track_id_d2":     [3, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        "track_id_mother": [np.nan, 1, 1, np.nan, np.nan, np.nan, np.nan],
        "split":           [1, 0, 0, 0, 0, 0, 0],
        "area_px2":        [100.0, 50.0, 55.0, 80.0, 90.0, 70.0, 75.0],
    })
    path = tmp_path / "measurements.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_splits_by_fov(mm3_csv):
    result = load_mm3_phase_data(mm3_csv)
    assert list(result.keys()) == ["pos3", "pos7"]
    assert len(result["pos3"]) == 5
    assert len(result["pos7"]) == 2


def test_columns_renamed(mm3_csv):
    df = load_mm3_phase_data(mm3_csv)["pos3"]
    for col in ["trackID", "lineageID", "trackID_d1", "trackID_d2", "trackID_mother", "labelID", "area", "chamber"]:
        assert col in df.columns
    assert "track_id" not in df.columns
    assert "peak" not in df.columns


def test_chambers_fused_with_unique_track_ids(mm3_csv):
    df = load_mm3_phase_data(mm3_csv)["pos3"]
    assert list(df["trackID"]) == [1, 2, 3, 4, 4]
    assert list(df["trackID_chamber"]) == [1, 2, 3, 1, 1]
    assert df.loc[0, "trackID_d1"] == 2
    assert df.loc[1, "trackID_mother"] == 1


def test_frame_range_and_global_id(mm3_csv):
    df = load_mm3_phase_data(mm3_csv)["pos3"]
    assert list(df["first_frame"]) == [0, 1, 1, 0, 0]
    assert list(df["last_frame"]) == [0, 1, 1, 1, 1]
    assert list(df["globalID"]) == [1, 2, 3, 4, 5]


def test_position_selection(mm3_csv):
    result = load_mm3_phase_data(mm3_csv, positions=["pos7"])
    assert list(result.keys()) == ["pos7"]


def test_unknown_position_raises(mm3_csv):
    with pytest.raises(KeyError):
        load_mm3_phase_data(mm3_csv, positions=["pos99"])
