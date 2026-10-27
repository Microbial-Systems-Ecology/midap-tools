
import os
import glob
import h5py
import re
from typing import Literal
import numpy as np
import pandas as pd
from PIL import Image

from mutate.fuse import fuse_track_output

def load_tracking_data(path, group, data_type:Literal["family_machine","mother_machine"]):
    
    if data_type == "family_machine":
        res_path = os.path.join(path,group, "track_output","*.csv")
    elif data_type == "mother_machine":
        print("Loading from mother machine. Multiple operations will not be supported (plot_frame / spatial maps, densities and more)")
        res_path = os.path.join(path,group, "combined_lineages.csv")
    else:
        raise ValueError(f"unsupported data_type {data_type}")
    
    res_path = glob.glob(res_path)
    if len(res_path) == 0:
        raise FileNotFoundError(f"Results data  (track_output/*.csv) for {group} at position path {path} does not exist!")
    tracking_file = res_path[0]
    data = pd.read_csv(tracking_file)
    
    if data_type == "mother_machine":
        data["trackID_chamber"] = data["trackID"]
        df_list = [df.copy() for _, df in data.groupby("chamber")]
        data = fuse_track_output(df_list)
    
    return data

# mm3 column names -> midap column names
MM3_COLUMN_MAP = {
    "label": "labelID",
    "track_id": "trackID",
    "lineage_id": "lineageID",
    "track_id_d1": "trackID_d1",
    "track_id_d2": "trackID_d2",
    "track_id_mother": "trackID_mother",
    "peak": "chamber",
    "area_px2": "area",
    "length_px": "major_axis_length",
    "width_px": "minor_axis_length",
    "centroid_x_px": "x",
    "centroid_y_px": "y",
    "bbox_y0": "edges_min_row",
    "bbox_x0": "edges_min_col",
    "bbox_y1": "edges_max_row",
    "bbox_x1": "edges_max_col",
    "mean_intensity": "intensity_mean",
    "max_intensity": "intensity_max",
    "min_intensity": "intensity_min",
}

def mm3_position_name(fov) -> str:
    return f"pos{int(fov)}"

def load_mm3_phase_data(file_path: str, positions=None) -> dict:
    """
    Loads a combined mm3 phase tracking csv (all fovs and peaks in a single file) and splits it into
    one DataFrame per position (fov). Column names are mapped to midap conventions (see MM3_COLUMN_MAP),
    "peak" becomes "chamber". trackIDs restart in each chamber, so chambers are fused per position
    (as for mother_machine data), keeping the original id in "trackID_chamber".

    Args:
        file_path (str): path to the combined csv file
        positions (list[str], optional): position names (pos<fov>) to keep. Defaults to all fovs.

    Returns:
        dict: position name -> pd.DataFrame
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"mm3 phase measurement file {file_path} does not exist!")
    data = pd.read_csv(file_path)
    missing = [c for c in ["fov", "peak", "frame", "track_id"] if c not in data.columns]
    if missing:
        raise KeyError(f"mm3 phase measurement file {file_path} is missing required columns {missing}")
    data = data.rename(columns=MM3_COLUMN_MAP)

    result = {}
    for fov, df_fov in data.groupby("fov", sort=True):
        p = mm3_position_name(fov)
        if positions is not None and p not in positions:
            continue
        df_fov = df_fov.copy()
        df_fov["trackID_chamber"] = df_fov["trackID"]
        df_list = [df.copy() for _, df in df_fov.groupby("chamber", sort=True)]
        df_pos = fuse_track_output(df_list)
        track_frames = df_pos.groupby("trackID")["frame"]
        df_pos["first_frame"] = track_frames.transform("min")
        df_pos["last_frame"] = track_frames.transform("max")
        df_pos.insert(0, "globalID", np.arange(1, len(df_pos) + 1))
        result[p] = df_pos

    if positions is not None:
        not_found = [p for p in positions if p not in result]
        if not_found:
            raise KeyError(f"positions {not_found} not found in {file_path}. available fovs: {sorted(data['fov'].unique())}")
    return result

def load_segmentations_h5(path, group, binary = True):
    res_path = os.path.join(path,group, "track_output","segmentations*.h5")
    res_path = glob.glob(res_path)
    if len(res_path) == 0:
        raise FileNotFoundError(f"Segmentation data (track_output/segmentations_*.h5) for {group} at position path {path} does not exist!")
    tracking_file = res_path[0]
    with h5py.File(tracking_file, 'r') as f:
        data = f["segmentations"][:]
    if binary:
        data = data > 0
        
    return data

def load_tracking_h5(path, group):
    res_path = os.path.join(path,group, "track_output","tracking*.h5")
    res_path = glob.glob(res_path)
    if len(res_path) == 0:
        raise FileNotFoundError(f"tracking data (track_output/tracking_*.h5) for {group} at position path {path} does not exist!")
    tracking_file = res_path[0]
    
    with h5py.File(tracking_file, 'r') as f:
        data = f["labels"][:]
    return data

def load_cut_im_stack(path: str, group: str, invert: bool = False) -> np.ndarray:
    """
    Load a sequential stack of cut images from disk into a NumPy array.
    The function expects images named with a frame index pattern
    (e.g. frame0001.png, frame0002.png, ..., frameNNNN.png) located at:

        {path}/{group}/cut_im/

    Images are loaded using PIL, converted to single-channel grayscale,
    sorted numerically by frame index, and stacked into a 3D NumPy array.

    Parameters
    ----------
    path : str
        Root directory containing the group folder.
    group : str
        Group identifier subdirectory.
    invert : bool, optional
        If True, invert image intensities (255 - intensity) such that:
        - black corresponds to high signal
        - white corresponds to low signal


    Returns
    -------
    np.ndarray
        A 3D array of shape (num_frames, height, width) with dtype uint8.

    Raises
    ------
    FileNotFoundError
        If no matching frame images are found.
    ValueError
        If a frame number cannot be extracted from a filename.

    Notes
    -----
    - Frame ordering is determined strictly by the numeric value following
      the substring "frame" in the filename.
    - All images are coerced to 8-bit grayscale ("L" mode).
    - If your data are not single-channel, this function is not suitable
      without modification.
    """

    im_path = os.path.join(path, group, "cut_im", "*frame*.png")
    im_paths = glob.glob(im_path)

    if not im_paths:
        raise FileNotFoundError(f"No images found matching {im_path}")

    frame_re = re.compile(r"frame(\d+)", re.IGNORECASE)

    def frame_index(p: str) -> int:
        m = frame_re.search(os.path.basename(p))
        if not m:
            raise ValueError(f"Cannot extract frame number from {p}")
        return int(m.group(1))

    im_paths.sort(key=frame_index)

    frames = []
    for p in im_paths:
        with Image.open(p) as im:
            im = im.convert("L")  # enforce single-channel grayscale
            arr = np.asarray(im, dtype=np.uint8)

            if invert:
                arr = 255 - arr

            arr = arr / 255  #renoramlize between 0-1
            frames.append(arr)

    return np.stack(frames, axis=0)


def save_tracking_data(data: pd.DataFrame, 
                       path: str, 
                       group: str, 
                       postfix = "custom"):
    """
    Save tracking data DataFrame to CSV in path/group/track_output/track_output_postfix.csv.

    Parameters:
        data (pd.DataFrame): Tracking data to save.
        path (str): Base directory.
        group (str): Subdirectory group name.
        postfix (str): postifx used for the file. defaults to custom
    """
    save_dir = os.path.join(path, group, "track_output")
    os.makedirs(save_dir, exist_ok=True)

    filename = os.path.join(save_dir, f"track_output_{postfix}.csv")
    data.to_csv(filename, index=False)
    return filename


def save_segmentations_h5(data: np.ndarray, 
                          path: str, 
                          group: str, 
                          binary: bool = True,
                          file_postfix = "custom"):
    """
    Save segmentation data to HDF5 file at path/group/track_output/prefix_postfix.h5

    Parameters:
        data (np.ndarray): The segmentation mask to save.
        path (str): Base directory path.
        group (str): Subdirectory group name.
        binary (bool): If True, data is saved as binary (0/1). Otherwise, values are preserved.
        file_postfix (str): postifx used for the file. defaults to custom
    """
    save_group = "labels"
    file_prefix = "tracking"
    save_dir = os.path.join(path, group, "track_output")
    os.makedirs(save_dir, exist_ok=True)

    if binary:
        data = (data > 0).astype(np.uint8)
        save_group = "segmentations"
        file_prefix = "segmentations"

    filename = os.path.join(save_dir, f"{file_prefix}_{file_postfix}.h5")
    
    with h5py.File(filename, 'w') as f:
        f.create_dataset(save_group, data=data)

    return filename
