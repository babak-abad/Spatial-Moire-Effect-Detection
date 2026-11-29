"""Evaluate a trained moire detection checkpoint on clean/moire folder lists.

Default source is the test folder lists from src/config.py —
CLEAN_IMAGE_FOLDERS_TEST / MOIRE_IMAGE_FOLDERS_TEST, the same lists
train_baseline.py evaluates after training. Explicit --clean-folders /
--moire-folders pairs evaluate any other dataset (e.g. the foreign UHDM
test split) for a cross-dataset (out-of-distribution) check. The label
always comes from the folder alone, exactly like the pooled-dataset
contract.

The evaluation is sliding-window based, exactly like train_baseline.py's
test stage: one pass over the per-image patch grid yields the patch-level
metrics (evaluate_patches) and the whole-image decisions (evaluate_images)
— an image counts as moire when more than PATCH_MOIRE_COUNT_THRESHOLD
(--patch-count-threshold) of its grid patches are individually predicted
moire. The patch-level and image-level confusion matrices are both plotted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

SRC_ROOT = Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from spatial_moire.baseline.data import (  # noqa: E402
    build_patch_eval_transform,
    collect_class_samples,
    patch_moire_dataset,
)
from spatial_moire.baseline.engine import evaluate  # noqa: E402
from spatial_moire.baseline.metrics import (  # noqa: E402
    classification_report_text,
    evaluate_images,
    evaluate_patches,
    plot_confusion_matrix,
    save_metrics_json,
)
from spatial_moire.baseline.model import build_resnet18_classifier, load_model_checkpoint  # noqa: E402
from config import (  # noqa: E402
    BEST_MODEL_FILENAME,
    CLASSIFICATION_THRESHOLD,
    CLEAN_IMAGE_FOLDERS_TEST,
    CLEAN_LABEL,
    DEFAULT_OUTPUT_DIR,
    EVAL_BATCH_SIZE,
    EVAL_NUM_WORKERS,
    EVAL_SHUFFLE,
    IMAGE_CONFUSION_MATRIX_FILENAME,
    MOIRE_IMAGE_FOLDERS_TEST,
    MOIRE_LABEL,
    PATCH_BASE_SIZE,
    PATCH_CONFUSION_MATRIX_FILENAME,
    PATCH_MOIRE_COUNT_THRESHOLD,
    PATCH_OUTPUT_DIR,
    PATCH_SIZE,
    PATCH_STRIDE,
    PIN_MEMORY,
    TEST_METRICS_FILENAME,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained moire detection checkpoint on clean/moire folder lists.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help=f"directory holding the checkpoint (default: {DEFAULT_OUTPUT_DIR}, or {PATCH_OUTPUT_DIR} with --patches)",
    )
    parser.add_argument(
        "--patches",
        action="store_true",
        help=(
            "look for the checkpoint in the patch-mode training output (PATCH_OUTPUT_DIR); the evaluation "
            "itself always runs the sliding-window patch grid"
        ),
    )
    parser.add_argument("--clean-folders", type=Path, nargs="+", default=None, help="clean-class image folders (default: CLEAN_IMAGE_FOLDERS_TEST)")
    parser.add_argument("--moire-folders", type=Path, nargs="+", default=None, help="moire-class image folders (default: MOIRE_IMAGE_FOLDERS_TEST)")
    parser.add_argument("--output-dir", type=Path, default=None, help="directory for the metrics and the two confusion matrices (default: the model directory)")
    parser.add_argument("--batch-size", type=int, default=EVAL_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=EVAL_NUM_WORKERS)
    parser.add_argument("--threshold", type=float, default=CLASSIFICATION_THRESHOLD)
    parser.add_argument(
        "--patch-count-threshold",
        type=int,
        default=PATCH_MOIRE_COUNT_THRESHOLD,
        help=(
            "whole-image criterion (evaluate_images): an image counts as moire when more than this many of "
            "its grid windows are individually predicted moire (each window at the --threshold probability)"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (args.clean_folders is None) != (args.moire_folders is None):
        raise ValueError("--clean-folders and --moire-folders must be given together")
    clean_folders = list(args.clean_folders) if args.clean_folders is not None else list(CLEAN_IMAGE_FOLDERS_TEST)
    moire_folders = list(args.moire_folders) if args.moire_folders is not None else list(MOIRE_IMAGE_FOLDERS_TEST)
    if not clean_folders and not moire_folders:
        raise ValueError("no evaluation source: both the clean and moire folder lists are empty")
    model_dir = args.model_dir if args.model_dir is not None else (PATCH_OUTPUT_DIR if args.patches else DEFAULT_OUTPUT_DIR)
    output_dir = model_dir if args.output_dir is None else args.output_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    checkpoint_path = model_dir / BEST_MODEL_FILENAME
    model = build_resnet18_classifier(pretrained=False)
    checkpoint = load_model_checkpoint(model=model, checkpoint_path=checkpoint_path)
    model = model.to(device=device)
    if checkpoint["val_f1"] is None:
        print(f"loaded checkpoint from epoch {checkpoint['epoch']} (no validation — final training epoch)", flush=True)
    else:
        print(f"loaded checkpoint from epoch {checkpoint['epoch']} (val F1 = {checkpoint['val_f1']:.4f})", flush=True)

    clean_samples = collect_class_samples(folders=clean_folders, label=CLEAN_LABEL)
    moire_samples = collect_class_samples(folders=moire_folders, label=MOIRE_LABEL)
    samples = clean_samples + moire_samples
    print(
        f"evaluation source: {len(samples)} samples ({len(moire_samples)} moire / {len(clean_samples)} clean)"
        f" from {len(moire_folders)} moire and {len(clean_folders)} clean folders",
        flush=True,
    )
    dataset = patch_moire_dataset(samples=samples, transform=build_patch_eval_transform())
    print(
        f"sliding-window pass: {len(dataset)} patches over {len(samples)} images "
        f"({PATCH_SIZE}x{PATCH_SIZE} every {PATCH_STRIDE}px over the {PATCH_BASE_SIZE}x{PATCH_BASE_SIZE} base image)",
        flush=True,
    )
    loader = DataLoader(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=EVAL_SHUFFLE,
        num_workers=args.num_workers,
        pin_memory=PIN_MEMORY,
    )
    criterion = nn.BCEWithLogitsLoss()
    stats = evaluate(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        progress_desc="evaluate patches",
    )
    patch_metrics = evaluate_patches(stats=stats, threshold=args.threshold)
    image_stats, image_metrics = evaluate_images(
        stats=stats,
        image_index=dataset.image_index,
        count_threshold=args.patch_count_threshold,
        probability_threshold=args.threshold,
    )
    metrics: dict = {
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "clean_folders": [str(folder) for folder in clean_folders],
        "moire_folders": [str(folder) for folder in moire_folders],
    }
    metrics.update(patch_metrics)
    metrics.update(image_metrics)
    save_metrics_json(metrics=metrics, path=output_dir / TEST_METRICS_FILENAME)
    plot_confusion_matrix(
        labels=stats["labels"],
        probabilities=stats["probabilities"],
        output_path=output_dir / PATCH_CONFUSION_MATRIX_FILENAME,
        threshold=args.threshold,
    )
    plot_confusion_matrix(
        labels=image_stats["labels"],
        probabilities=image_stats["probabilities"],
        output_path=output_dir / IMAGE_CONFUSION_MATRIX_FILENAME,
        threshold=args.patch_count_threshold,
        strict=True,
    )
    print(classification_report_text(labels=stats["labels"], probabilities=stats["probabilities"], threshold=args.threshold))
    print(
        f"evaluate | evaluate_patches | {patch_metrics['patch_num_samples']} patches over {len(samples)} images "
        f"at threshold {args.threshold:g} | accuracy {patch_metrics['patch_accuracy']:.4f} | "
        f"precision {patch_metrics['patch_precision']:.4f} | recall {patch_metrics['patch_recall']:.4f} | "
        f"F1 {patch_metrics['patch_f1']:.4f} | patch loss {patch_metrics['patch_loss']:.4f}",
        flush=True,
    )
    print(
        classification_report_text(
            labels=image_stats["labels"],
            probabilities=image_stats["probabilities"],
            threshold=args.patch_count_threshold,
            strict=True,
        )
    )
    print(
        f"evaluate | evaluate_images | image is moire when more than {args.patch_count_threshold} of "
        f"{image_metrics['image_patches_per_image']} patches are moire | accuracy "
        f"{image_metrics['image_accuracy']:.4f} | precision {image_metrics['image_precision']:.4f} | "
        f"recall {image_metrics['image_recall']:.4f} | F1 {image_metrics['image_f1']:.4f}",
        flush=True,
    )
    print(f"outputs written to {output_dir}", flush=True)


if __name__ == "__main__":
    main()