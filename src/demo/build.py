"""Build the demo card set and fit field-aware PatchCore on its genuine cards.

100 invented people, one card each, split by person before anything is drawn:
- reference (50): memory bank and per-field statistics (leave-one-card-out);
- threshold (20): genuine cards the model has not seen, threshold at BPCER 5%;
- test (30): genuine, and five edited copies of every card (surname, date of birth, identity number,
  document number, photo).
Model settings are the ones reported on FantasyID (384x576, k = 1, m = 9); nothing is tuned here.
The counts printed at the end say whether the demo works. They are not a result: card, capture and edits
are all simulated by this repository (docs/decisions.md, 2026-12-27).

Portraits are the generated faces of the MIDV-2020 mock passports contained in SIDTD, read from the local
copy of the dataset (data/sidtd); no real person is shown. Nothing of the set is committed.
Usage (project root):  python -m src.demo.build
Writes data/demo_cards/{<split>/*.jpg, index.csv, test_scores.csv, gallery.json} and
results/artifacts/field_patchcore_phone/demo_ardenya.pt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.datasets import default_transform
from src.demo.capture import capture, replace_photo, retype
from src.demo.card import FIELD_BOXES, H, W, render
from src.evaluation.metrics import threshold_for_bpcer
from src.inference.predictor import ARTIFACT_DIRS, match_training_compression
from src.models.field_patchcore import field_scores, nn_maps, to_map_boxes
from src.models.patchcore import PatchFeatures

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "demo_cards"
SIDTD = ROOT / "data" / "sidtd" / "templates"
SIZE, TOP_M, SEED = (384, 576), 9, 2026
SPLITS = {"reference": 50, "threshold": 20, "test": 30}
EDITS = ["surname", "birth_date", "identity_no", "document_no", "photo"]
OLDER_FACES = range(80, 90)  # the ten older portraits of grc_passport
BIRTH_YEARS, OLDER_BIRTH_YEARS = (1984, 2004), (1952, 1968)

SURNAMES = """Yıldırım Karaca Demirel Aksoy Korkmaz Şahin Öztürk Arslan Kılıç Aydın Çelik Yalçın Güneş Polat Erdoğdu
Taş Koç Bulut Keskin Uysal Tekin Özkan Avcı Işık Turan Güler Sezer Bozkurt Ateş Duman Kaplan Ünal Coşkun Toprak
Akın Sönmez Ergin Balcı Doğan Kurt""".split()
FEMALE = """Elif Zeynep Merve Ayşe Defne Selin Ece Derya İrem Gizem Nazlı Büşra Melis Ceren Pınar Esra Yasemin Damla
Aslı Beren""".split()
MALE = """Emre Mert Kerem Burak Can Ozan Kaan Yusuf Tolga Serkan Barış Onur Deniz Umut Cem Arda Volkan Selim Efe
Hakan""".split()


def upper_tr(text: str) -> str:
    return text.replace("i", "İ").replace("ı", "I").upper()


def load_faces(doc_type: str) -> list[tuple[Image.Image, str]]:
    """Portrait and sex of every mock document of one SIDTD type, in file order."""
    meta = json.loads((SIDTD / "Annotations" / "reals" / f"{doc_type}.json").read_text(encoding="utf-8"))
    faces = []
    for entry in sorted(meta["_via_img_metadata"].values(), key=lambda e: e["filename"]):
        regions = {r["region_attributes"].get("field_name"): r for r in entry["regions"]}
        box = regions["photo"]["shape_attributes"]
        sex = next(regions[k]["region_attributes"]["value"] for k in ("sex", "gender") if k in regions)
        image = Image.open(SIDTD / "Images" / "reals" / f"{doc_type}_{entry['filename']}").convert("RGB")
        mx, my = round(0.04 * box["width"]), round(0.04 * box["height"])  # leaves out the frame of the photo
        image = image.crop((box["x"] + mx, box["y"] + my, box["x"] + box["width"] - mx, box["y"] + box["height"] - my))
        faces.append((image, "F" if sex.strip().upper() in ("F", "ЖЕН.") else "M"))
    return faces


def invent_person(rng: np.random.Generator, sex: str, birth_years: tuple[int, int] = BIRTH_YEARS) -> dict:
    def day() -> str:
        return f"{rng.integers(1, 29):02d}.{rng.integers(1, 13):02d}"
    digits = "".join(str(d) for d in rng.integers(0, 10, 9))
    return {"surname": upper_tr(rng.choice(SURNAMES)), "given_name": upper_tr(rng.choice(FEMALE if sex == "F" else MALE)),
            "birth_date": f"{day()}.{rng.integers(*birth_years)}", "sex": "K / F" if sex == "F" else "E / M",
            "document_no": f"AR{rng.integers(1000000, 9999999)}", "nationality": "ARDENYA",
            "expiry_date": f"{day()}.{rng.integers(2027, 2036)}",
            "identity_no": f"{rng.integers(1, 10)}{digits[:3]} {digits[3:7]} {digits[7:]}"}


def edit(image: Image.Image, person: dict, field: str, rng: np.random.Generator, donors: list) -> tuple[Image.Image, str]:
    """One edited copy and the new value."""
    if field == "photo":
        same_sex = [face for face, sex in donors if sex == person["sex"][-1]]
        return replace_photo(image, same_sex[rng.integers(len(same_sex))]), "another person"
    if field == "surname":
        value = upper_tr(rng.choice([s for s in SURNAMES if upper_tr(s) != person["surname"]]))
    else:
        value = invent_person(rng, "F")[field]
    return retype(image, field, value), value


def build_images() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    faces = load_faces("grc_passport")
    donors = [face for i, face in enumerate(load_faces("rus_internalpassport")) if i not in range(80, 90)]  # 80-89 are gray
    order = rng.permutation(len(faces))
    assert len(order) == sum(SPLITS.values())
    rows, start = [], 0
    for split, count in SPLITS.items():
        (OUT / split).mkdir(parents=True, exist_ok=True)
        for i in order[start:start + count]:
            face, sex = faces[i]
            person = invent_person(rng, sex if sex == "F" else "M", OLDER_BIRTH_YEARS if i in OLDER_FACES else BIRTH_YEARS)
            image = capture(render(person, face, seed=int(i)), seed=1000 + int(i))
            versions = [("genuine", image, "")]
            if split == "test":
                versions += [(f, *edit(image, person, f, rng, donors)) for f in EDITS]
            for kind, picture, value in versions:
                name = f"{split}/{i:03d}_{kind}.jpg"
                picture.save(OUT / name, quality=92, subsampling=0)  # genuine and edited are saved once, alike
                rows.append({"image": name, "split": split, "card": int(i), "label": int(kind != "genuine"),
                             "field": "" if kind == "genuine" else kind, "new_value": value, **person})
        start += count
    index = pd.DataFrame(rows)
    index.to_csv(OUT / "index.csv", index=False)
    return index


class Cards(torch.utils.data.Dataset):
    """Images with the same preparation as in the predictor."""

    def __init__(self, names):
        self.names, self.transform = list(names), default_transform(SIZE)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return self.transform(match_training_compression(Image.open(OUT / self.names[i]).convert("RGB")))


def batches(model, names, device, batch_size: int = 4):
    for x in DataLoader(Cards(names), batch_size=batch_size):
        yield model(x.to(device)).cpu()


def write_gallery(test: pd.DataFrame) -> None:
    """The examples of the web demo, chosen from the scored test cards; every person appears once.

    They are chosen to show how the method works, so they say nothing about its accuracy: genuine cards that
    pass, text edits that are caught, and last a replaced photo as it comes, the known weak point.
    """
    plan = ["genuine", "birth_date", "identity_no", "genuine", "document_no", "genuine", "surname", "photo"]
    genuine = test[test["label"] == 0].set_index("card")["image"]
    false_alarms = test[(test["label"] == 0) & test["flagged"]]["card"]  # an edit of these would be flagged anyway
    test = test[~test["card"].isin(false_alarms)]
    used, items = set(), []
    for kind in plan:
        rows = test[(test["field"] == ("" if kind == "genuine" else kind)) & ~test["card"].isin(used)]
        if kind == "genuine":
            rows = rows[~rows["flagged"]]
        elif kind != "photo":
            rows = rows[rows["flagged"] & (rows["top_field"] == kind)]
        if rows.empty:
            print(f"gallery: no {kind} example of this kind, left out")
            continue
        row = rows.iloc[0]
        used.add(row["card"])
        forged = kind != "genuine"
        items.append({"id": f"demo-{len(items) + 1}", "group": "demo", "doc_type": "demo_ardenya", "forged": forged,
                      "image": f"data/demo_cards/{row['image']}", "fields": [kind] if forged else [],
                      "original": f"data/demo_cards/{genuine[row['card']]}" if forged else None})
    # real captures of the research data, copied earlier from FantasyID (fold 0); left out if missing
    folder = "results/demo_examples/fantasyid_portugal"
    for n, (name, fields) in enumerate([("1_gercek_kart", []),
                                        ("2_sahte_gorulmemis_saldiri_isim_tarih", ["name", "dob", "doe"])], start=1):
        items.append({"id": f"fantasyid-{n}", "group": "fantasyid", "doc_type": "fantasyid_portugal",
                      "forged": bool(fields), "image": f"{folder}/{name}.jpg", "original": None, "fields": fields})
    (OUT / "gallery.json").write_text(json.dumps(items, indent=2), encoding="utf-8")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gallery-only", action="store_true", help="choose the examples again from the saved scores")
    if parser.parse_args().gallery_only:
        write_gallery(pd.read_csv(OUT / "test_scores.csv", keep_default_na=False))
        return
    index = build_images()
    print(index.groupby(["split", "label"]).size().to_string(), flush=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = PatchFeatures().to(device).eval()
    names = {split: index[index["split"] == split]["image"] for split in SPLITS}
    reference = torch.cat([f.half() for f in batches(model, names["reference"], device)]).float()
    n, c, h, w = reference.shape
    memory = reference.permute(0, 2, 3, 1).reshape(-1, c).to(device)
    owner = torch.arange(n, device=device).repeat_interleave(h * w)
    boxes = to_map_boxes(FIELD_BOXES, (W, H), (h, w))
    fs = field_scores(nn_maps(reference, memory, owner, list(range(n))), boxes, TOP_M)
    mu, sd = fs.mean(axis=0), fs.std(axis=0) + 1e-8
    del reference
    z = {split: (np.concatenate([field_scores(nn_maps(f, memory), boxes, TOP_M)
                                 for f in batches(model, names[split], device)]) - mu) / sd
         for split in ("threshold", "test")}
    threshold = float(threshold_for_bpcer(z["threshold"].max(axis=1), bpcer=0.05))

    ARTIFACT_DIRS["phone"].mkdir(parents=True, exist_ok=True)
    torch.save({"doc_type": "demo_ardenya", "reference": f"{n} simulated genuine demo cards",
                "threshold_rule": f"BPCER 5% on {len(names['threshold'])} unseen genuine demo cards",
                "memory": memory.half().cpu(), "boxes": boxes, "field_mean": torch.tensor(mu),
                "field_std": torch.tensor(sd), "threshold": threshold, "top_m": TOP_M, "input_size": SIZE,
                "map_size": (h, w), "source_size": (W, H)}, ARTIFACT_DIRS["phone"] / "demo_ardenya.pt")

    test = index[index["split"] == "test"].copy()
    test["score"], test["top_field"] = z["test"].max(axis=1), [list(boxes)[j] for j in z["test"].argmax(axis=1)]
    test["flagged"] = test["score"] >= threshold
    test.to_csv(OUT / "test_scores.csv", index=False)
    write_gallery(test)
    print(f"\nThreshold {threshold:.2f}. Demo check (simulated cards, not a result):")
    for field, rows in test.groupby("field"):
        hit = (rows["flagged"] & (rows["top_field"] == field)).sum()
        print(f"  {field or 'genuine':<12} flagged {rows['flagged'].sum():>2} of {len(rows)}"
              + (f", edited field ranked first in {hit}" if field else ""))


if __name__ == "__main__":
    main()
