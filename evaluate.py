"""Evaluate the best checkpoint on the held-out test split."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import PROJECT, SEASONS, ImageDataset, read_boxes, read_manifest, verify_images
from metrics import classification, grouped_interval
from model import build_model, choose_device, preprocessing


def predict(model, rows, labels, size, batch_size, device, boxes=()):
    dataset = ImageDataset(rows, labels, preprocessing(size), boxes)
    truth, predictions = [], []
    with torch.inference_mode():
        for images, targets in DataLoader(dataset, batch_size=batch_size):
            truth.extend(targets.tolist())
            predictions.extend(model(images.to(device)).argmax(1).cpu().tolist())
    return truth, predictions


def score(rows, truth, predictions, labels, repeats, seed):
    report = classification(truth, predictions, labels)
    if report:
        report["accuracy_uncertainty"] = grouped_interval(
            [row["group"] for row in rows],
            [int(y == p) for y, p in zip(truth, predictions, strict=True)], repeats, seed
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap seed")
    if PROJECT == "GameVision":
        parser.add_argument("--hud-boxes", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.bootstrap < 0:
        parser.error("Use positive batch size and nonnegative bootstrap draws")
    rows, labels = read_manifest(args.manifest, args.root)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if checkpoint["project"] != PROJECT or checkpoint["manifest_sha256"] != digest or checkpoint["labels"] != labels:
        parser.error("Checkpoint requires the original project and unchanged CSV")
    if "image_sha256" in checkpoint and verify_images(rows) != checkpoint["image_sha256"]:
        parser.error("Image contents differ from the training snapshot")
    rows = [row for row in rows if row["split"] == "test"]
    device = choose_device(args.device)
    model = build_model(checkpoint["model"], len(labels))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    predict_args = (model, rows, labels, checkpoint["size"], args.batch_size, device)
    truth, clean = predict(*predict_args)
    report = {
        "config": {key: value for key, value in checkpoint.items() if key != "state_dict"},
        "bootstrap_draws": args.bootstrap, "bootstrap_seed": args.seed, "eval_device": device.type,
        "clean": score(rows, truth, clean, labels, args.bootstrap, args.seed),
    }
    details = [
        {"path": row["path"], "group": row["group"], "truth": labels[target], "clean": labels[guess]}
        for row, target, guess in zip(rows, truth, clean, strict=True)
    ]
    if PROJECT == "JapanLens":
        report["by_season"] = {}
        for season in SEASONS:
            indices = [i for i, row in enumerate(rows) if row["season"] == season]
            report["by_season"][season] = score(
                [rows[i] for i in indices], [truth[i] for i in indices], [clean[i] for i in indices],
                labels, args.bootstrap, args.seed
            )
        available = [item["balanced_accuracy"] for item in report["by_season"].values() if item]
        report["worst_observed_season_balanced_accuracy"] = min(available)
        for detail, row in zip(details, rows, strict=True):
            detail["season"] = row["season"]
    else:
        boxes = read_boxes(args.hud_boxes)
        _, masked = predict(*predict_args, boxes=boxes)
        report["hud_boxes"] = boxes
        report["masked"] = score(rows, truth, masked, labels, args.bootstrap, args.seed)
        differences = [
            int(target == original) - int(target == removed)
            for target, original, removed in zip(truth, clean, masked, strict=True)
        ]
        report["paired_accuracy_drop"] = {
            "estimate": sum(differences) / len(differences),
            **grouped_interval([row["group"] for row in rows], differences, args.bootstrap, args.seed),
        }
        transitions = {"both_correct": 0, "clean_only_correct": 0,
                       "masked_only_correct": 0, "both_wrong": 0}
        for target, original, removed in zip(truth, clean, masked, strict=True):
            if original == target:
                key = "both_correct" if removed == target else "clean_only_correct"
            else:
                key = "masked_only_correct" if removed == target else "both_wrong"
            transitions[key] += 1
        report["paired_outcomes"] = transitions
        for detail, guess in zip(details, masked, strict=True):
            detail["masked"] = labels[guess]
    report["predictions"] = details
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"Saved evaluation to {args.out}")


if __name__ == "__main__":
    main()

