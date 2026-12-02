#!/usr/bin/env python3
"""Create zero-based COCO annotations without modifying source annotations.

D-FINE's generic COCO loader consumes category_id directly, so custom datasets
must use contiguous category IDs in [0, num_classes - 1]. This utility writes a
new JSON file next to each input file and leaves the input untouched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def convert(source: Path, output: Path) -> None:
    with source.open("r", encoding="utf-8") as file:
        data = json.load(file)

    categories = sorted(data.get("categories", []), key=lambda item: item["id"])
    if not categories:
        raise ValueError(f"No categories found in {source}")

    old_to_new = {category["id"]: index for index, category in enumerate(categories)}
    expected = set(old_to_new)
    used = {annotation["category_id"] for annotation in data.get("annotations", [])}
    unknown = used - expected
    if unknown:
        raise ValueError(f"Annotations in {source} use unknown category IDs: {sorted(unknown)}")

    for category in categories:
        category["id"] = old_to_new[category["id"]]
    for annotation in data.get("annotations", []):
        annotation["category_id"] = old_to_new[annotation["category_id"]]

    data["categories"] = categories
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, separators=(",", ":"))

    mapping = ", ".join(f"{old}->{new}" for old, new in old_to_new.items())
    print(f"Wrote {output} ({mapping})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="input COCO annotation JSON")
    parser.add_argument("output", type=Path, help="new zero-based annotation JSON")
    args = parser.parse_args()

    if args.source.resolve() == args.output.resolve():
        raise ValueError("Output must differ from the source; source files are never overwritten")
    convert(args.source, args.output)


if __name__ == "__main__":
    main()
