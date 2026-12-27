"""Fetch a small part of IDNet for the web demo without downloading the archives.

IDNet (Guan et al., arXiv:2408.01690; Xie et al., IEEE BigData 2024; CC0) is a public set of synthetic
identity documents: 5,979 genuine cards per type and the same cards with six kinds of forgery. The
portraits are generated faces. The archives are 3 to 50 GB, so only the members we need are read, with
HTTP range requests to Zenodo.
"""
from __future__ import annotations

import io
import json
import random
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "idnet_demo"
ARCHIVE = "https://zenodo.org/records/{record}/files/{name}.zip?download=1"
RECORDS = {"SVK": 13852734}
FORGERIES = {"rewritten": "fraud5_inpaint_and_rewrite",    # one value erased and written in another typeface
             "identity": "fraud1_copy_and_move",           # all text replaced by another identity
             "photo": "fraud3_face_replacement"}           # portrait of another person
IDENTITY_FIELDS = ["surname", "given_name", "birthday", "personal_num", "card_num", "issue_date", "expire_date"]
SPLITS = {"reference": 60, "threshold": 60, "test": 40}
SEED = 2026


class RemoteFile(io.RawIOBase):
    """A file on a server that answers range requests, readable like a local one."""

    def __init__(self, url: str):
        self.url, self.position = url, 0
        with urlopen(Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as response:
            self.size = int(response.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        span = f"bytes={self.position}-{self.position + count - 1}"
        for attempt in range(8):
            try:
                with urlopen(Request(self.url, headers={"Range": span}), timeout=120) as response:
                    data = response.read()
                if len(data) == count:
                    break
            except (OSError, HTTPException):  # dropped connection, busy server
                if attempt == 7:
                    raise
            time.sleep(2 ** min(attempt, 4))
        else:
            raise OSError(f"incomplete answer from {self.url}")
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def open_archive(name: str, buffer: int = 1 << 18) -> zipfile.ZipFile:
    url = ARCHIVE.format(record=RECORDS[name], name=name)
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(url), buffer))


def fetch(name: str = "SVK", workers: int = 4) -> list[dict]:
    """Download the demo part of one card type; returns one row per image. Finished images are kept.

    Cards are drawn at random, one split per card. Genuine cards and two of the forgeries are PNG files in
    IDNet and the third is JPEG, so every PNG is saved once as JPEG with the tables of that forgery:
    otherwise the file history, and not the edit, could separate the classes.
    """
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    index = folder / "index.json"
    if index.exists():
        rows = json.loads(index.read_text(encoding="utf-8"))
        if all((folder / row["image"]).exists() for row in rows):
            return rows
    print("Downloading the example cards (about 40 MB); finished images are kept", flush=True)
    archive = open_archive(name, 1 << 20)
    members = [n for n in archive.namelist() if n.endswith((".png", ".jpg"))]
    genuine = {Path(n).stem: n for n in members if "/positive/" in n}
    forged = {}
    for kind, directory in FORGERIES.items():
        forged[kind] = {Path(n).stem.split("_fake_")[0]: n for n in members if f"/{directory}/" in n}

    def notes(file: str) -> dict:
        return json.loads(archive.read(f"{name}/meta/detailed_with_fraud_info/{name}_{file}.json"))

    fields = {Path(k).stem: v for k, v in notes("original_annotation").items()}
    rewritten = {k.split("_fake_")[0]: v for k, v in notes("inpaint_and_rewrite").items()}
    cards = sorted(set(genuine) & set(fields) & set(rewritten) & set.intersection(*(set(f) for f in forged.values())))
    chosen = random.Random(SEED).sample(cards, sum(SPLITS.values()))

    rows, start = [], 0
    for split, count in SPLITS.items():
        for card in chosen[start:start + count]:
            boxes = {f: v["bbox"] for f, v in fields[card].items() if isinstance(v, dict) and len(v.get("bbox") or []) == 4}
            row = {"card": card, "split": split, "kind": "genuine", "member": genuine[card],
                   "image": f"{card}_genuine.jpg", "boxes": boxes, "edited": []}
            rows.append(row)
            if split != "test":
                continue
            target = rewritten[card]["src"]["bbox"]
            edited = {"rewritten": [f for f, box in boxes.items() if box == target], "photo": ["face"],
                      "identity": [f for f in IDENTITY_FIELDS if f in boxes]}
            rows += [{**row, "kind": kind, "member": forged[kind][card], "image": f"{card}_{kind}.jpg",
                      "edited": edited[kind]} for kind in FORGERIES]
        start += count

    sample = Image.open(io.BytesIO(archive.read(next(iter(forged["rewritten"].values())))))
    tables = sample.quantization

    def save(part: list[dict]) -> None:
        remote = open_archive(name)
        for row in part:
            path = folder / row["image"]
            if path.exists():
                continue
            data = remote.read(row["member"])
            if row["member"].endswith(".jpg"):
                path.write_bytes(data)
            else:
                Image.open(io.BytesIO(data)).convert("RGB").save(path, "JPEG", qtables=tables, subsampling="4:2:0")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(save, [rows[i::workers] for i in range(workers)]))
    index.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows
