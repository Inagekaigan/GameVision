"""Run validation, one training epoch, and evaluation on generated fixtures."""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from dataset import FIELDS, PROJECT, SEASONS, load_image, read_manifest
from metrics import classification, grouped_interval


def run(*arguments):
    subprocess.run([sys.executable, *map(str, arguments)], check=True,
                   cwd=Path(__file__).resolve().parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="cnn", choices=("cnn", "resnet18"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--study", action="store_true", help="Also test the paired multi-seed workflow")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="vision-smoke-") as directory:
        root = Path(directory)
        manifest = root / "manifest.csv"
        rows = []
        for split in ("train", "val", "test"):
            seasons = SEASONS if split == "test" and PROJECT == "JapanLens" else ("spring",)
            for label, color in (("class-a", "teal"), ("class-b", "violet")):
                for season in seasons:
                    for replicate in range(2):
                        idx = len(rows)
                        group = f"{split}-{label}-{season}-{replicate}"
                        path = f"{idx:03}.png"
                        image = Image.new("RGB", (48, 36), color)
                        draw = ImageDraw.Draw(image)
                        draw.rectangle((0, 0, 7, 7), fill="red")
                        draw.point((10 + idx, 20), fill="white")
                        image.save(root / path)
                        row = dict(path=path, label=label, group=group, split=split,
                                   source="synthetic fixture", rights="project-generated")
                        if PROJECT == "JapanLens":
                            row["season"] = season
                        rows.append(row)
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)

        bad_manifest = root / "bad.csv"
        with bad_manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows([*rows[:-1], {**rows[-1], "group": rows[0]["group"]}])
        try:
            read_manifest(bad_manifest, root)
        except ValueError as exc:
            assert "more than one split" in str(exc)
        else:
            raise AssertionError("Group leakage was accepted")

        common = ("--root", root, "--manifest", manifest)
        run("prepare.py", *common)
        run_dir = root / "run"
        train_options = ("--holdout-season", "winter") if PROJECT == "JapanLens" else ()
        run("train.py", *common, "--out", run_dir, "--epochs", "1",
            "--size", "48", "--batch-size", "4", "--device", args.device,
            "--model", args.model, "--workers", args.workers, *train_options)
        output = root / "evaluation.json"
        boxes = root / "boxes.json"
        boxes.write_text("[[0, 0, 0.25, 0.25]]", encoding="utf-8")
        eval_options = ("--hud-boxes", boxes) if PROJECT == "GameVision" else ()
        run("evaluate.py", *common, "--checkpoint", run_dir / "best.pt", "--out", output,
            "--device", args.device, "--bootstrap", "50", *eval_options)
        result = json.loads(output.read_text(encoding="utf-8"))
        assert sum(result["paired_outcomes"].values()) == result["clean"]["n"]
        output_text = subprocess.check_output(
            [sys.executable, str(Path(__file__).with_name("predict.py")), "--checkpoint",
             str(run_dir / "best.pt"), "--image", str(root / rows[0]["path"]), "--device", args.device],
            text=True,
        )
        ranking = json.loads(output_text)
        assert {entry["label"] for entry in ranking} == {"class-a", "class-b"}
        assert ranking[0]["score"] >= ranking[1]["score"]
        assert abs(sum(entry["score"] for entry in ranking) - 1) < 1e-5
        assert len(result["predictions"]) == result["clean"]["n"]
        assert result["clean"]["accuracy_uncertainty"]["ci95"] is not None
        assert classification([0, 1], [1, 1], ["a", "b"])["balanced_accuracy"] == 0.5
        assert grouped_interval(["a", "b"], [1, 1], 10, 0)["ci95"] == [1, 1]
        if PROJECT == "JapanLens":
            assert result["config"]["holdout_season"] == "winter"
            assert all(result["by_season"][season]["n"] == 4 for season in SEASONS)
        else:
            assert result["masked"]["n"] == result["clean"]["n"] == 4
            assert result["paired_accuracy_drop"]["estimate"] == (
                result["clean"]["accuracy"] - result["masked"]["accuracy"]
            )
            masked = load_image(root / rows[0]["path"], [[0, 0, 0.25, 0.25]])
            assert masked.getpixel((1, 1)) == (114, 114, 114)
            assert masked.getpixel((20, 20)) == load_image(root / rows[0]["path"]).getpixel((20, 20))
        if args.study:
            study = root / "study"
            run("study.py", *common, "--out", study, "--seeds", "42", "43", "--epochs", "1",
                "--size", "48", "--batch-size", "4", "--device", args.device,
                *train_options, *eval_options)
            summary = json.loads((study / "summary.json").read_text())
            assert summary["seeds"] == [42, 43]
            for metric, diff in summary["resnet18_minus_cnn"].items():
                a = summary["models"]["cnn"][metric]["values"]
                b = summary["models"]["resnet18"][metric]["values"]
                assert diff["values"] == [y - x for x, y in zip(a, b, strict=True)]
    print("Smoke test passed (synthetic fixtures).")


if __name__ == "__main__":
    main()

