"""Score every example of the demo gallery the way the web page does and print the outcome.

Usage: python -m src.demo.check
"""
from __future__ import annotations

from PIL import Image

from app.main import ROOT, gallery, get_predictor


def main() -> None:
    print("| Example | Truth | Verdict | Score / threshold | Top field |")
    print("| --- | --- | --- | --- | --- |")
    for item in gallery().values():
        r = get_predictor().predict(Image.open(ROOT / item["image"]), item["doc_type"])
        truth = "edited: " + ", ".join(item["fields"]) if item["forged"] else "genuine"
        print(f"| {item['id']} | {truth} | {'suspicious' if r['suspicious'] else 'no anomaly'} "
              f"| {r['score']:.2f} / {r['threshold']:.2f} | {r['top_field']} |", flush=True)


if __name__ == "__main__":
    main()
