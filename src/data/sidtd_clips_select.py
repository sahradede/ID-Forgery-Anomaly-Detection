"""Choose the SIDTD smartphone frames (clips_cropped) used in experiment E4, from file names only.

Rule (fixed before any frame is scored, see docs/decisions.md):
- only videos of documents in the test part of the grouped split (genuine: the video of a test
  source document; forged: the video of a forged template in the test split);
- per video, FRAMES_PER_VIDEO frames evenly spaced over its frame numbers (all frames if fewer);
- for forged frames also their annotation file.
Writes data/sidtd_clips/selection_test.csv (column "name", for sidtd_clips_remote fetch) and
splits/sidtd_clips_test.csv (one row per selected frame with label, video, template and group).

With --reference (E4c, docs/decisions.md): genuine videos of the training and validation documents,
REFERENCE_FRAMES_PER_VIDEO interior frames each (at 1/3 and 2/3 of the video), written to
data/sidtd_clips/selection_reference.csv and splits/sidtd_clips_reference.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FRAMES_PER_VIDEO = 10
REFERENCE_FRAMES_PER_VIDEO = 2
REAL = r"^clips_cropped/Images/reals/(?P<video>(?P<doc>[a-z_]+?)_\d+)_frame_(?P<frame>\d+)_template\.jpg$"
FAKE = r"^clips_cropped/Images/fakes/(?P<video>(?P<doc>[a-z_]+?)_\d+_fake_\d+_\d+)_frame_(?P<frame>\d+)_dewarped\.jpg$"


def parse(members: pd.DataFrame, pattern: str, label: int, folder: str) -> pd.DataFrame:
    rows = members["name"].str.extract(pattern).dropna()
    rows["name"] = members.loc[rows.index, "name"]
    rows["label"] = label
    rows["frame"] = rows["frame"].astype(int)
    rows["image_path"] = f"templates/Images/{folder}/" + rows["video"] + ".jpg"
    return rows


def evenly(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("frame")
    if len(group) <= FRAMES_PER_VIDEO:
        return group
    return group.iloc[np.unique(np.linspace(0, len(group) - 1, FRAMES_PER_VIDEO).round().astype(int))]


def interior(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("frame")
    positions = np.linspace(0, len(group) - 1, REFERENCE_FRAMES_PER_VIDEO + 2)[1:-1].round().astype(int)
    return group.iloc[np.unique(positions)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", action="store_true", help="E4c reference frames instead of test frames")
    args = parser.parse_args()
    members = pd.read_csv(ROOT / "data" / "sidtd_clips" / "members.csv")
    split = pd.read_csv(ROOT / "splits" / "sidtd_grouped.csv")
    frames = pd.concat([parse(members, REAL, 0, "reals"), parse(members, FAKE, 1, "fakes")])
    frames = frames.merge(split[["image_path", "doc_type", "source", "forgery_type", "field", "group", "split"]],
                          on="image_path", how="left", validate="many_to_one")
    assert frames["split"].notna().all(), "a video without a template in the split file"
    if args.reference:
        reference = frames[(frames["label"] == 0) & frames["split"].isin(["train", "val"])]
        chosen = pd.concat([interior(g) for _, g in reference.groupby("video")], ignore_index=True)
        pd.DataFrame({"name": chosen["name"]}).to_csv(
            ROOT / "data" / "sidtd_clips" / "selection_reference.csv", index=False)
        chosen[["name", "label", "video", "frame", "doc_type", "image_path", "source", "group", "split"]].rename(
            columns={"image_path": "template_path"}).to_csv(ROOT / "splits" / "sidtd_clips_reference.csv", index=False)
        size = members.set_index("name").loc[chosen["name"], "compress_size"].sum() / 1e9
        print(chosen.groupby("split").agg(videos=("video", "nunique"), frames=("name", "size")))
        print(f"{len(chosen)} files to fetch, {size:.2f} GB")
        return
    test = frames[frames["split"] == "test"]
    chosen = pd.concat([evenly(g) for _, g in test.groupby("video")], ignore_index=True)

    names = list(chosen["name"])
    fakes = chosen[chosen["label"] == 1]["name"]
    names += list(fakes.str.replace("/Images/", "/annotations/").str.replace("_dewarped.jpg", "_info.json"))
    known = set(members["name"])
    missing = [n for n in names if n not in known]
    assert not missing, f"{len(missing)} annotation files not in the archive, e.g. {missing[:2]}"

    pd.DataFrame({"name": names}).to_csv(ROOT / "data" / "sidtd_clips" / "selection_test.csv", index=False)
    columns = ["name", "label", "video", "frame", "doc_type", "image_path", "source", "forgery_type", "field", "group"]
    chosen[columns].rename(columns={"image_path": "template_path"}).to_csv(
        ROOT / "splits" / "sidtd_clips_test.csv", index=False)
    size = members.set_index("name").loc[names, "compress_size"].sum() / 1e9
    print(chosen.groupby(["label", "forgery_type"]).agg(videos=("video", "nunique"), frames=("name", "size")))
    print(f"{len(names)} files to fetch, {size:.2f} GB")


if __name__ == "__main__":
    main()
