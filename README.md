# GameVision

Classify gameplay screenshots by video game title. Measure how much a model trained on ordinary screenshots relies on areas that contain heads-up display (HUD) elements.

## Dataset preparation

Use screenshots you have permission to use for model development. Check the game publisher's terms and the rights attached to any third-party collection. Record the title, version, capture source, author or rights holder, and license or permission for each asset. Permission to capture or stream gameplay does not automatically grant dataset redistribution rights. Exclude overlays that expose player names, account IDs, chats or other personal information.

Capture gameplay at a consistent aspect ratio and HUD scale. Vary maps, modes, scenes and capture sessions for each title. Exclude title screens, menus, thumbnails and benchmark overlays when evaluating ordinary gameplay. Avoid class-correlated watermarks, borders and source signatures.

Write a UTF-8 CSV using this schema. The one example row shows the format.

```csv
path,label,group,split,source,rights
game-a/frame001.png,Game A,game-a-session014,train,authorized capture,permission recorded
```

Group frames from the same recording, match or capture session. If a repeat capture uses the same scene or replay, place the related frames in one group. Every game needs independent groups in train, validation and test. Where possible, reserve entire creators or capture sources for test and check for reposts or near-duplicate frames across splits.

## Windows setup

Use 64-bit Python 3.12. Run these commands from the extracted project directory in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Install a current NVIDIA driver compatible with the selected CUDA wheel. For CPU-only use, substitute `https://download.pytorch.org/whl/cpu` for the index URL. See [PyTorch's Windows install guide](https://pytorch.org/get-started/locally/) and [wheel version matrix](https://pytorch.org/get-started/previous-versions/).

```powershell
.\.venv\Scripts\python.exe smoke_test.py
```

The smoke test generates its own images in a temporary directory, checks group leakage, trains for one epoch and tests the evaluation report. Add `--model resnet18` to exercise the second architecture without a weights download. Add `--device cuda` to exercise CUDA on your machine. Fixture scores have no bearing on real-world performance.

## Train and evaluate

Keep your data and CSV under `data/`. Assign splits before training. Use forward slashes for paths relative to `--root`. Use stable IDs for groups, with the same ID applied across all correlated images. The validator checks file decoding, exact file duplicates, split coverage, metadata fields and cross-split group reuse. Manually check near-duplicates and verify rights for each input.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python prepare.py --root data/images --manifest data/manifest.csv
& $python train.py --root data/images --manifest data/manifest.csv --out runs/cnn-42 --device cuda --seed 42
& $python train.py --root data/images --manifest data/manifest.csv --out runs/resnet-42 --device cuda --seed 42 --model resnet18 --pretrained
& $python evaluate.py --root data/images --manifest data/manifest.csv --checkpoint runs/cnn-42/best.pt --hud-boxes hud_boxes.example.json --out runs/cnn-42/test.json --device cuda
```

The custom baseline uses four convolution, batch normalization and pooling blocks, global average pooling and a linear classifier. The optional ResNet-18 fine-tunes all layers from TorchVision's ImageNet weights and downloads those weights on first use. The baseline uses AdamW with a learning rate of 0.001. The pretrained model starts at 0.0003. Both select the checkpoint with the highest validation macro F1, breaking ties in favor of the earlier epoch.

For the RTX 3070 Ti 8 GB, start with 224 px inputs, batch size 16 and default CUDA mixed precision. If VRAM runs out, lower the batch size to 8 or 4. Windows defaults to zero loader workers. Try `--workers 2` after the first successful run. Use `--device cpu` on a CPU-only installation.

Each training run writes `best.pt` and `history.json` into a new directory. Evaluation verifies the manifest hash recorded at training, evaluates one checkpoint and writes a new JSON report with confusion matrices, accuracy, macro F1, balanced accuracy and per-image predictions. Matrix rows are ground truth and columns are predictions, in `config.labels` order. Metrics average over classes with ground-truth support in the relevant slice. The group bootstrap gives a percentile 95% interval for image-weighted accuracy and skips the interval where fewer than two groups are present. Few independent groups make intervals unstable.

## Reproducible reporting

Freeze the test split and evaluation choices before tuning. Use the same split and input size for both models. Repeat with at least three predeclared seeds, such as 42, 43 and 44, and report individual runs, mean and standard deviation. Group-bootstrap intervals quantify within-run test-set variation separately from variation across training seeds. CUDA runs may vary across environments even with identical seeds. Record the dependency versions, GPU, class coverage and settings. Store the manifest and image inventory privately so you can reconstruct the exact split.

Keep private photos, screenshots, manifests, runs and checkpoints outside version control. The supplied ignore rules cover `data/`, `runs/`, virtual environments and model artifacts. Review any files you move outside those directories before committing. The package includes no collected images or trained weights.


## Paired HUD masking protocol

1. Inspect training or validation screenshots to select a set of fixed rectangles covering the HUD across titles, then freeze the mask before opening the test set. Copy `hud_boxes.example.json` and replace its example coordinates with your frozen rectangles. Each box is `[left, top, right, bottom]` in the range 0–1, relative to the oriented image. Preview mask coverage across resolutions and report the fraction of the frame obscured. Use the same mask geometry across titles so the shape cannot encode the label.
2. Run evaluation with that JSON. The script fills the boxes with neutral gray before resizing and evaluates the same images and checkpoint twice. `paired_accuracy_drop.estimate` is clean minus masked accuracy on a 0–1 scale. Its confidence interval samples whole capture groups and preserves pairing.
3. For an occlusion control, predeclare a second mask with similar area and geometry over HUD-free pixels, and run evaluation with that mask into a separate JSON file. Compare both drops and document mask coverage, overlap with gameplay, and residual UI elements. For a stronger control, capture HUD-on and native HUD-off views in the same gameplay scene where the game supports it and analyze that matched dataset separately.

Masking also removes scene pixels and introduces artificial gray regions. Interpret the drop as sensitivity to the specified intervention. Evaluate the same frozen mask across both architectures. The task is closed-set title classification.


## Inspecting a result

The report includes `paired_outcomes`. Read clean-only correct and masked-only correct together to see how many individual predictions masking harmed or helped. Their difference divided by test size equals the reported accuracy drop.

Classify a new image after training. The JSON output ranks the known labels by softmax score. Scores are uncalibrated.

```powershell
& $python predict.py --checkpoint runs/cnn-42/best.pt --image data/example.jpg --top-k 3
```

## Running a model comparison

Prepare the grouped dataset described above and freeze the split before running the study. For the command below, replace the example mask with the validated study mask. Run from the project directory after setup.

```powershell
& $python study.py --root data/images --manifest data/manifest.csv --out runs/study01 --seeds 42 43 44 --epochs 20 --device cuda --hud-boxes hud_boxes.example.json
```

The runner writes the settings to `protocol.json` before training, trains both architectures from scratch for each seed, selects checkpoints on validation macro F1, and writes per-run held-out predictions. Add `--pretrained` for a separate experiment that also changes initialization and learning rate. Each new checkpoint records a SHA-256 fingerprint of the ordered image contents. Evaluation checks both those bytes and the manifest. Older checkpoints support only the original manifest check. Keep inputs read-only during each run.

In `summary.json`, values follow the listed seed order. The primary metric is clean minus HUD-masked accuracy. Interpret robustness alongside clean macro F1. A smaller gap or drop can coincide with poor accuracy in both conditions. Differences are ResNet-18 minus CNN at each shared seed. Sample standard deviations describe training variability conditional on this split. The test groups are reused across seeds, so counting each seed-image pair as independent would overstate precision.

Before reporting, record the collection criteria, independent group counts, exclusions, source mix, software environment and all attempted configurations. Reserve another independent test collection for claims about new sources. Run `smoke_test.py --study` to exercise a two-seed comparison on generated fixtures.

## Research context

Xiao et al. intervened on image backgrounds to study how classifiers use contextual evidence. GameVision applies a related intervention to HUD regions. An equal-area non-HUD control helps estimate how much degradation arises from simply removing pixels. Native HUD toggling in matched scenes provides a stronger intervention when available. [Xiao et al., Noise or Signal](https://arxiv.org/abs/2006.09994)
