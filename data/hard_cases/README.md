# Hard-case robustness set

The random test split is easy — the models clear it at 95–99%. That number says
little about the failures that matter in the real world. This folder holds a
hand-curated set of *adversarial* images to measure those failure modes directly.

Images here are gitignored (like the rest of `data/`); this README is the only
tracked file. There are two ways to populate it.

### Option A — mine from the existing splits (no new images needed)

Runs every checkpoint over the chosen split(s) and copies out the images the
models actually struggle with (errors, model disagreement, low-margin calls):

```bash
python src/mine_hard_cases.py --splits test          # or: --splits test val train
python src/hard_eval.py --model mobilenetv2 --checkpoint models/mobilenetv2_frozen_best.pth --gradcam
```

This is a *qualitative failure gallery* drawn from the same data used to report
accuracy — it shows where the model wobbles, not how it generalizes to new data.
On the mined test-set hard cases, MobileNetV2 falls from ~99% to ~86%, with its
worst failures being red foliage and twilight glow read as fire.

### Option B — hand-curate new adversarial images

Drop your own images into the layout below, then run `hard_eval.py`. This is the
stronger test (truly held-out), if you can source the images.

```bash
python src/hard_eval.py --model mobilenetv2 --checkpoint models/mobilenetv2_frozen_best.pth --gradcam
```

## Layout

```
data/hard_cases/
  fire/        # images that DO contain fire
    smoke_only/    # smoke plumes, little or no visible flame
    distant/       # small or far-away fires
    night/         # fires at dusk/night
  nofire/      # images that do NOT contain fire
    sunset/        # orange/red skies mistaken for fire
    red_foliage/   # autumn leaves, red rock, red flowers
    artificial/    # brake lights, red signage, lava-like textures, neon
```

- The **top-level** folder (`fire` / `nofire`) is the ground-truth label.
- The **subfolder** is a freeform category used for the per-category breakdown.
- Images dropped directly under `fire/` or `nofire/` are grouped as `uncategorized`.

Aim for ~10–15 images per category. Even ~50 total produces a far more honest
picture than the split test set.

## Output

`src/hard_eval.py` writes:
- `results/hard_cases_metrics.json` — overall accuracy (with 95% CI), fire recall,
  no-fire specificity, and a per-category failure table.
- `results/hard_cases_failures.png` — a montage of the misclassified images,
  most-confident mistakes first (the model's most dangerous errors).
