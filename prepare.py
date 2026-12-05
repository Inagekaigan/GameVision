"""Check dataset provenance fields, split coverage, decoding and byte duplicates."""
import argparse
import json
from collections import Counter

from dataset import PROJECT, read_manifest, verify_images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    rows, labels = read_manifest(args.manifest, args.root)
    verify_images(rows)
    counts = Counter((row["split"], row["label"], row.get("season", "")) for row in rows)
    print(json.dumps({
        "project": PROJECT,
        "labels": labels,
        "groups": len({row["group"] for row in rows}),
        "counts": [
            {"split": split, "label": label, **({"season": season} if season else {}), "n": n}
            for (split, label, season), n in sorted(counts.items())
        ],
    }, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()

