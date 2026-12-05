"""Run a prespecified paired-seed model comparison and summarize its endpoints."""
import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

from dataset import PROJECT, SEASONS, read_boxes, read_manifest, verify_images


def summarize(values):
    return {"values": values, "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values)}


def run(script, *args):
    subprocess.run([sys.executable, str(Path(__file__).with_name(script)), *map(str, args)],
                   check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--pretrained", action="store_true", help="Initialize ResNet with ImageNet weights")
    if PROJECT == "GameVision":
        parser.add_argument("--hud-boxes", required=True, type=Path)
    else:
        parser.add_argument("--holdout-season", choices=SEASONS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        parser.error("Choose at least two distinct training seeds")
    rows, _ = read_manifest(args.manifest, args.root)
    fingerprint = verify_images(rows)
    holdout = getattr(args, "holdout_season", None)
    if PROJECT == "JapanLens":
        seasons = [{r["label"] for r in rows if r["season"] == s and r["split"] == "test"}
                   for s in SEASONS]
        observed = [labels for labels in seasons if labels]
        if not holdout and (len(observed) < 2 or not set.intersection(*observed)):
            parser.error("Season-gap comparison needs two observed test seasons with shared classes")
    args.out.mkdir(parents=True, exist_ok=False)
    endpoint = ("masked_accuracy_drop" if PROJECT == "GameVision" else
                "holdout_balanced_accuracy" if holdout else "matched_season_gap")
    plan = {key: value for key, value in vars(args).items()
            if key not in {"root", "manifest", "out", "hud_boxes"}}
    plan.update(project=PROJECT, endpoint=endpoint, image_sha256=fingerprint,
                manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    evaluate_options = []
    if PROJECT == "GameVision":
        plan["hud_boxes"] = read_boxes(args.hud_boxes)
        frozen = args.out / "hud_boxes.json"
        frozen.write_text(json.dumps(plan["hud_boxes"]), encoding="utf-8")
        evaluate_options = ["--hud-boxes", frozen]
    (args.out / "protocol.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    common = ["--root", args.root, "--manifest", args.manifest, "--device", args.device,
              "--batch-size", args.batch_size]
    endpoints = {}
    for model in ("cnn", "resnet18"):
        values = {endpoint: [], "clean_macro_f1": []}
        for seed in args.seeds:
            directory = args.out / f"{model}-{seed}"
            options = ["--holdout-season", holdout] if holdout else []
            if model == "resnet18" and args.pretrained:
                options.append("--pretrained")
            run("train.py", *common, "--model", model, "--epochs", args.epochs, "--seed", seed,
                "--size", args.size, "--out", directory, *options)
            report = directory / "test.json"
            run("evaluate.py", *common, "--checkpoint", directory / "best.pt", "--out", report,
                *evaluate_options)
            result = json.loads(report.read_text(encoding="utf-8"))
            for key in ("image_sha256", "manifest_sha256"):
                if result["config"][key] != plan[key]:
                    raise ValueError("Dataset changed during the study")
            if PROJECT == "GameVision":
                score = result["paired_accuracy_drop"]["estimate"]
            elif holdout:
                score = result["by_season"][holdout]["balanced_accuracy"]
            else:
                score = result["matched_class_seasons"]["best_minus_worst"]
            values[endpoint].append(score)
            values["clean_macro_f1"].append(result["clean"]["macro_f1"])
        endpoints[model] = {key: summarize(series) for key, series in values.items()}
    difference = {}
    for metric in endpoints["cnn"]:
        baseline = endpoints["cnn"][metric]["values"]
        alternative = endpoints["resnet18"][metric]["values"]
        difference[metric] = summarize([b - a for a, b in zip(baseline, alternative, strict=True)])
    summary = {"seeds": args.seeds, "models": endpoints, "resnet18_minus_cnn": difference}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

