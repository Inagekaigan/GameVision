"""Rank the known classes for one new image using a trained checkpoint."""
import argparse
import json

import torch

from dataset import PROJECT, load_image
from model import build_model, choose_device, preprocessing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if checkpoint["project"] != PROJECT:
        parser.error(f"Expected a {PROJECT} checkpoint")
    labels = checkpoint["labels"]
    device = choose_device(args.device)
    model = build_model(checkpoint["model"], len(labels))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    image = preprocessing(checkpoint["size"])(load_image(args.image))
    with torch.inference_mode():
        scores = model(image.unsqueeze(0).to(device))[0].softmax(0)
        values, indices = scores.topk(min(args.top_k, len(labels)))
    print(json.dumps([{"label": labels[i], "score": p}
                      for i, p in zip(indices.tolist(), values.tolist(), strict=True)]))


if __name__ == "__main__":
    main()

