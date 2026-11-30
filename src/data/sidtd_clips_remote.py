"""Read the SIDTD clips_cropped archive (28.5 GB) over HTTP without downloading all of it.

The server supports range requests, so the zip's central directory can be read on its own and
single members fetched one by one (remotezip).

    python -m src.data.sidtd_clips_remote list            # writes data/sidtd_clips/members.csv
    python -m src.data.sidtd_clips_remote fetch FILE.csv  # fetches the members named in FILE.csv (column "name")

Which frames are fetched is decided from members.csv and the grouped split, before any image is scored
(see docs/decisions.md).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parents[2]
URL = "http://datasets.cvc.uab.es/SIDTD/clips_cropped.zip"
OUT = ROOT / "data" / "sidtd_clips"


def list_members() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with RemoteZip(URL) as archive:
        infos = [i for i in archive.infolist() if not i.is_dir()]
    with open(OUT / "members.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "file_size", "compress_size"])
        for info in infos:
            writer.writerow([info.filename, info.file_size, info.compress_size])
    total = sum(i.compress_size for i in infos) / 1e9
    print(f"{len(infos)} files, {total:.1f} GB compressed -> {(OUT / 'members.csv').relative_to(ROOT)}")
    for info in infos[:5]:
        print(" ", info.filename)


def fetch(selection: Path) -> None:
    with open(selection) as f:
        names = [row["name"] for row in csv.DictReader(f)]
    todo = [n for n in names if not (OUT / "files" / n).exists()]
    print(f"{len(names)} selected, {len(names) - len(todo)} already here, fetching {len(todo)}")
    with RemoteZip(URL) as archive:
        for i, name in enumerate(todo, 1):
            archive.extract(name, OUT / "files")
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}")
    print("done")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    fetch_parser = sub.add_parser("fetch")
    fetch_parser.add_argument("selection", type=Path)
    args = parser.parse_args()
    list_members() if args.command == "list" else fetch(args.selection)


if __name__ == "__main__":
    main()
