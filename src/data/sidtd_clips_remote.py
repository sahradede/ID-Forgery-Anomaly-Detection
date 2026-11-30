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
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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


def fetch(selection: Path, workers: int = 4, retries: int = 3) -> None:
    """Fetch members in parallel; a request that stalls times out and is retried.

    Each file is written to a temporary name and renamed when complete, so an interrupted
    run never leaves a truncated file that a later run would skip.
    """
    with open(selection) as f:
        names = [row["name"] for row in csv.DictReader(f)]
    target = OUT / "files"
    todo = [n for n in names if not ((target / n).exists() and (target / n).stat().st_size > 0)]
    print(f"{len(names)} selected, {len(names) - len(todo)} already here, fetching {len(todo)}")
    local = threading.local()

    def get(name: str) -> str | None:
        for attempt in range(1, retries + 1):
            try:
                if not hasattr(local, "archive"):
                    local.archive = RemoteZip(URL, timeout=(10, 60))
                data = local.archive.read(name)
                path = target / name
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(path.suffix + ".part")
                tmp.write_bytes(data)
                tmp.replace(path)
                return None
            except Exception as error:  # network errors: start a new connection and retry
                local.__dict__.pop("archive", None)
                if attempt == retries:
                    return f"{name}: {error}"
                time.sleep(2 * attempt)

    failed = []
    with ThreadPoolExecutor(workers) as pool:
        for i, error in enumerate(pool.map(get, todo), 1):
            if error:
                failed.append(error)
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    print(f"done, {len(failed)} failed" + ("; run the same command again" if failed else ""))
    for error in failed[:5]:
        print("  ", error)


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
