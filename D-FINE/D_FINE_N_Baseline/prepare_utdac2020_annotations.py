"""Create new zero-based UTDAC2020 annotation copies; never edit sources."""
import argparse
import json
from pathlib import Path


def prepare(data_root):
    annotations = Path(data_root) / "annotations"
    for split in ["train", "val"]:
        source = annotations / f"instances_{split}2017.json"
        target = annotations / f"instances_{split}2017_zero_based.json"
        data = json.loads(source.read_text())
        categories = sorted(data["categories"], key=lambda c: c["id"])
        expected = [(1, "echinus"), (2, "starfish"), (3, "holothurian"), (4, "scallop")]
        if [(c["id"], c["name"]) for c in categories] != expected:
            raise ValueError(f"Unexpected four-class categories in {source}")
        mapping = {c["id"]: i for i, c in enumerate(categories)}
        for category in data["categories"]:
            category["id"] = mapping[category["id"]]
        for annotation in data["annotations"]:
            annotation["category_id"] = mapping[annotation["category_id"]]
        if target.exists():
            if json.loads(target.read_text()) != data:
                raise FileExistsError(f"Refusing to overwrite different existing file: {target}")
            print(f"Already valid: {target}")
            continue
        with target.open("x", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, separators=(",", ":"))
        print(f"Created {target}: images={len(data['images'])}, boxes={len(data['annotations'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/root/sqwu/D-FINE/data/UTDAC2020")
    prepare(parser.parse_args().data_root)
