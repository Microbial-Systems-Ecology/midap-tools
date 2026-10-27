import numpy as np
import pandas as pd
import pytest
from fluid_experiment.fluid_experiment import FluidExperiment


def _track_df(n_tracks):
    """two rows per track, track 1 divides into tracks 2 and 3"""
    track_ids = np.repeat(np.arange(1, n_tracks + 1), 2)
    d1 = np.where(track_ids == 1, 2.0, np.nan)
    d2 = np.where(track_ids == 1, 3.0, np.nan)
    mother = np.where(track_ids > 1, 1.0, np.nan)
    return pd.DataFrame({
        "globalID":       np.arange(1, len(track_ids) + 1),
        "frame":          np.tile([0, 1], n_tracks),
        "trackID":        track_ids,
        "lineageID":      np.ones(len(track_ids), dtype=int),
        "trackID_d1":     d1,
        "trackID_d2":     d2,
        "trackID_mother": mother,
    })


def _make_experiment(positions, channels, n_tracks=3):
    """Build a minimal FluidExperiment without loading from disk."""
    exp = FluidExperiment.__new__(FluidExperiment)
    exp.path = "."
    exp.name = "test"
    exp.data_type = "mother_machine"
    exp.positions = list(positions)
    exp.color_channels = list(channels)
    exp.metadata = None
    exp.filter_history = {p: {c: [] for c in channels} for p in positions}
    exp.file_paths = {p: "." for p in positions}
    exp.data = {p: {c: _track_df(n_tracks) for c in channels} for p in positions}
    exp._update_information()
    return exp


# ---------------------------------------------------------------------------
# fuse_color_channels
# ---------------------------------------------------------------------------

def test_fuse_color_channels_adds_channels():
    exp = _make_experiment(["pos1", "pos2"], ["gfp"])
    other = _make_experiment(["pos1", "pos2"], ["ph_t", "ph_b"])
    exp.fuse_color_channels(other)
    assert exp.color_channels == ["gfp", "ph_t", "ph_b"]
    for p in exp.positions:
        assert set(exp.data[p].keys()) == {"gfp", "ph_t", "ph_b"}
        assert set(exp.filter_history[p].keys()) == {"gfp", "ph_t", "ph_b"}


def test_fuse_color_channels_copies_data():
    exp = _make_experiment(["pos1"], ["gfp"])
    other = _make_experiment(["pos1"], ["ph_t"])
    exp.fuse_color_channels(other)
    exp.data["pos1"]["ph_t"].loc[0, "trackID"] = 99
    assert other.data["pos1"]["ph_t"].loc[0, "trackID"] == 1


def test_fuse_color_channels_position_mismatch_raises():
    exp = _make_experiment(["pos1", "pos2"], ["gfp"])
    other = _make_experiment(["pos1", "pos3"], ["ph_t"])
    with pytest.raises(ValueError):
        exp.fuse_color_channels(other)


def test_fuse_color_channels_channel_collision_raises():
    exp = _make_experiment(["pos1"], ["gfp"])
    other = _make_experiment(["pos1"], ["gfp"])
    with pytest.raises(ValueError):
        exp.fuse_color_channels(other)


# ---------------------------------------------------------------------------
# concat_color_channels
# ---------------------------------------------------------------------------

def test_concat_color_channels_stacks_rows():
    exp = _make_experiment(["pos1"], ["ph_t", "ph_b"])
    exp.concat_color_channels("ph_comb", ["ph_t", "ph_b"])
    assert exp.color_channels == ["ph_t", "ph_b", "ph_comb"]
    assert len(exp.data["pos1"]["ph_comb"]) == 12
    assert exp.filter_history["pos1"]["ph_comb"] == []


def test_concat_color_channels_unique_ids():
    exp = _make_experiment(["pos1"], ["ph_t", "ph_b"])
    exp.concat_color_channels("ph_comb", ["ph_t", "ph_b"])
    df = exp.data["pos1"]["ph_comb"]
    assert sorted(df["trackID"].unique()) == [1, 2, 3, 4, 5, 6]
    assert sorted(df["lineageID"].unique()) == [1, 4]
    assert list(df["globalID"]) == list(range(1, 13))
    # links of the second channel are shifted together with its trackIDs
    second = df.iloc[6:]
    assert second.loc[second["trackID"] == 4, "trackID_d1"].iloc[0] == 5
    assert set(second["trackID_mother"].dropna()) == {4}


def test_concat_color_channels_source_untouched():
    exp = _make_experiment(["pos1"], ["ph_t", "ph_b"])
    exp.concat_color_channels("ph_comb", ["ph_t", "ph_b"])
    assert list(exp.data["pos1"]["ph_b"]["trackID"].unique()) == [1, 2, 3]


def test_concat_color_channels_existing_name_raises():
    exp = _make_experiment(["pos1"], ["ph_t", "ph_b"])
    with pytest.raises(KeyError):
        exp.concat_color_channels("ph_t", ["ph_t", "ph_b"])


def test_concat_color_channels_missing_channel_raises():
    exp = _make_experiment(["pos1"], ["ph_t"])
    with pytest.raises(KeyError):
        exp.concat_color_channels("ph_comb", ["ph_t", "ph_b"])
