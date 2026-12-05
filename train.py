"""Train an image classifier and save the best validation checkpoint."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import PROJECT, SEASONS, ImageDataset, read_manifest, verify_images
from metrics import classification
from model import build_model, choose_device, preprocessing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New run directory")
    parser.add_argument("--model", choices=("cnn", "resnet18"), default="cnn")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--fp32", action="store_true", help="Disable CUDA mixed precision")
    if PROJECT == "JapanLens":
        parser.add_argument("--holdout-season", choices=SEASONS)
    args = parser.parse_args()
    if args.size < 32 or min(args.epochs, args.batch_size) < 1 or args.workers < 0:
        parser.error("Use size >=32, positive epochs/batch size and nonnegative workers")
    if args.pretrained and args.model != "resnet18":
        parser.error("--pretrained requires --model resnet18")
    if args.lr is None:
        args.lr = 0.0003 if args.pretrained else 0.001
    if not 0 < args.lr < float("inf"):
        parser.error("--lr must be positive and finite")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    amp = device.type == "cuda" and not args.fp32
    rows, labels = read_manifest(args.manifest, args.root)
    holdout = getattr(args, "holdout_season", None)
    if holdout:
        if any(row["season"] == holdout and row["split"] != "test" for row in rows):
            parser.error("A held-out season must be absent from train and val")
        covered = {row["label"] for row in rows if row["season"] == holdout}
        if covered != set(labels):
            parser.error("A held-out season requires test examples for every class")

    model = build_model(args.model, len(labels), args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = nn.CrossEntropyLoss()
    loaders = {}
    for split in ("train", "val"):
        training = split == "train"
        dataset = ImageDataset([row for row in rows if row["split"] == split], labels,
                               preprocessing(args.size, training))
        loaders[split] = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=training,
            num_workers=args.workers, pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(args.seed),
        )

    metadata = {
        "project": PROJECT, "model": args.model, "labels": labels, "size": args.size,
        "seed": args.seed, "pretrained": args.pretrained, "holdout_season": holdout,
        "image_sha256": verify_images(rows),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
        "torch_version": str(torch.__version__), "device": device.type, "amp": amp,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    history = []
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, targets in loaders["train"]:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                loss = loss_fn(model(images), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.detach().item() * targets.numel()

        model.eval()
        truth, predicted = [], []
        with torch.inference_mode():
            for images, targets in loaders["val"]:
                truth.extend(targets.tolist())
                predicted.extend(model(images.to(device)).argmax(1).cpu().tolist())
        validation = classification(truth, predicted, labels)
        entry = {
            "epoch": epoch, "train_loss": train_loss / len(loaders["train"].dataset),
            "val": validation,
        }
        history.append(entry)
        if validation["macro_f1"] > best:
            best = validation["macro_f1"]
            temporary = args.out / "best.tmp"
            torch.save({**metadata, "epoch": epoch, "state_dict": model.state_dict()}, temporary)
            temporary.replace(args.out / "best.pt")
        (args.out / "history.json").write_text(
            json.dumps({"config": metadata, "epochs": history}, indent=2), encoding="utf-8"
        )
        print(f"epoch={epoch} train_loss={entry['train_loss']:.4f} val_macro_f1={best:.4f} (best)")


if __name__ == "__main__":
    main()

