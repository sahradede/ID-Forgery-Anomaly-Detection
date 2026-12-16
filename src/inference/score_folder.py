"""Score every image of a folder with one artifact and print a table (for checking demo examples).

Usage: python -m src.inference.score_folder FOLDER DOC_TYPE
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from src.inference.predictor import FieldPatchCorePredictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("doc_type")
    args = parser.parse_args()
    predictor = FieldPatchCorePredictor()
    print(f"| {args.folder.name} | Score | Threshold | Flagged | Top field |")
    print("| --- | --- | --- | --- | --- |")
    for path in sorted(args.folder.glob("*.jp*g")):
        r = predictor.predict(Image.open(path), args.doc_type)
        print(f"| {path.name} | {r['score']:.3f} | {r['threshold']:.3f} | {'yes' if r['suspicious'] else 'no'} "
              f"| {r['top_field']} |")


if __name__ == "__main__":
    main()
