"""Fine-tune an ImageNet-pretrained ResNet-18 as the deep-learning baseline for moire detection.

One run aggregates the whole baseline pipeline: training on the train split,
per-epoch validation on the val split and, after training, evaluation of the
best checkpoint on the held-out test split. The test stage additionally
reports whole-image metrics under the patch-count criterion — an image counts
as moire when more than PATCH_MOIRE_COUNT_THRESHOLD (config,
--patch-count-threshold) of its grid patches are individually predicted
moire; patch mode reuses the test patch pass, full-image mode runs one extra
patch-grid pass of the best checkpoint. The val and test folder lists in
src/config.py decide the optional stages: with no validation source (both val
lists empty) training runs without validation and the checkpoint is the final
epoch; with no test source the test evaluation is skipped.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler

SRC_ROOT = Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from spatial_moire.baseline.augmentation import augmented_moire_dataset  # noqa: E402
from spatial_moire.baseline.data import (  # noqa: E402
    balanced_moire_dataset,
    balanced_shuffle_sampler,
    build_eval_transform,
    build_patch_eval_transform,
    build_patch_train_transform,
    build_train_transform,
    moire_dataset,
    patch_grid_positions,
    patch_moire_dataset,
    split_datasets,
)
from spatial_moire.baseline.engine import evaluate, run_training  # noqa: E402
from spatial_moire.baseline.metrics import (  # noqa: E402
    aggregate_group_predictions,
    classification_report_text,
    compute_binary_metrics,
    plot_confusion_matrix,
    plot_training_history,
    save_metrics_json,
    whole_image_patch_count_metrics,
)
from spatial_moire.baseline.model import build_resnet18_classifier, load_model_checkpoint  # noqa: E402
from spatial_moire.baseline.report import write_training_report  # noqa: E402
from config import (  # noqa: E402
    BEST_MODEL_FILENAME,
    CLASSIFICATION_THRESHOLD,
    CONFUSION_MATRIX_FILENAME,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SEED,
    EVAL_BATCH_SIZE,
    EVAL_NUM_WORKERS,
    EVAL_SHUFFLE,
    GROUP_AUGMENT_COUNT_RANGE,
    HISTORY_FILENAME,
    JSON_ENCODING,
    JSON_INDENT,
    LEARNING_RATE,
    MOIRE_AUGMENT_PROB,
    MOIRE_LABEL,
    PATCH_BASE_SIZE,
    PATCH_MOIRE_COUNT_THRESHOLD,
    PATCH_OUTPUT_DIR,
    PATCH_SIZE,
    PATCH_STRIDE,
    PIN_MEMORY,
    TEST_METRICS_FILENAME,
    TRAIN_BALANCED_BATCHES,
    TRAIN_BATCH_SIZE,
    TRAIN_EPOCHS,
    TRAIN_NUM_WORKERS,
    TRAIN_PERSISTENT_WORKERS,
    TRAIN_PRETRAINED,
    TRAIN_SHUFFLE,
    TRAINING_CURVES_FILENAME,
    TRAINING_REPORT_FILENAME,
    VAL_NUM_WORKERS_DIVISOR,
    VAL_NUM_WORKERS_MIN,
    VAL_PATCHES_PER_IMAGE,
    VAL_PERSISTENT_WORKERS,
    WEIGHT_DECAY,
)
from spatial_moire.moire_types import MOIRE_TYPES, type_probabilities  # noqa: E402
from spatial_moire.synthesis.groups import AUGMENTATION_GROUPS  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train, validate and test-evaluate the ResNet-18 moire detection baseline on the local LCDMoire subset."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"directory for checkpoints and artifacts (default: {DEFAULT_OUTPUT_DIR}, or {PATCH_OUTPUT_DIR} with --patches)",
    )
    parser.add_argument(
        "--patches",
        action="store_true",
        help=(
            "patch mode: slice every image into the deterministic "
            f"{PATCH_SIZE}x{PATCH_SIZE} / {PATCH_STRIDE}px patch grid over the {PATCH_BASE_SIZE}x{PATCH_BASE_SIZE} base image "
            "and train on single patches; per-epoch validation and the test evaluation average each image's "
            "patch probabilities back into per-image decisions"
        ),
    )
    parser.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=TRAIN_BATCH_SIZE)
    parser.add_argument(
        "--no-balance-batches",
        action="store_false",
        dest="balance_batches",
        default=TRAIN_BALANCED_BATCHES,
        help=(
            "disable exactly balanced train batches (batch_size // 2 clean + batch_size // 2 moire per batch) "
            "and fall back to plain shuffled batches"
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="disable the ultralytics-style batch progress bars and epoch summary rows",
    )
    parser.add_argument("--num-workers", type=int, default=TRAIN_NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--threshold",
        type=float,
        default=CLASSIFICATION_THRESHOLD,
        help="decision threshold applied to the moire probability in the test evaluation",
    )
    parser.add_argument(
        "--patch-count-threshold",
        type=int,
        default=PATCH_MOIRE_COUNT_THRESHOLD,
        help=(
            "whole-image patch-count criterion: an image counts as moire when more than this many of its "
            "grid patches are individually predicted moire (each patch at the --threshold probability); "
            "patch mode reuses the test patch pass, full-image mode adds one patch-grid pass"
        ),
    )
    parser.add_argument(
        "--moire-augment-prob",
        type=float,
        default=None,
        help=(
            "probability that a moire-class train fetch receives one additional synthesized moire "
            "pattern; clean fetches never become moire and labels never change "
            f"(default: {MOIRE_AUGMENT_PROB}, or 0.0 with --patches)"
        ),
    )
    parser.add_argument(
        "--moire-augment-types",
        nargs="+",
        choices=sorted(MOIRE_TYPES),
        default=None,
    )
    parser.add_argument(
        "--group-augment",
        action="store_true",
        help=(
            "additionally corrupt every train image (moire-labeled and clean alike) with random "
            "capture-style augmentation groups; labels never change"
        ),
    )
    parser.add_argument(
        "--augment-groups",
        nargs="+",
        choices=sorted(AUGMENTATION_GROUPS),
        default=None,
        help="subset of augmentation groups to draw from (all groups by default)",
    )
    parser.add_argument(
        "--augment-group-count",
        nargs=2,
        type=int,
        metavar=("LOW", "HIGH"),
        default=None,
        help="inclusive range of augmentation groups applied per train image",
    )
    return parser.parse_args()


class Moire_Detection_DataLoader(DataLoader):
    """torch.utils.data.DataLoader subclass owning the moire-detection loader conventions.

    __init__ forwards every argument to DataLoader with the project defaults
    applied (pin_memory=PIN_MEMORY, batch_size and num_workers from config);
    the three role factories reproduce exactly the loader setups the
    pipeline stages need:

    for_training wires the train loop: a seeded torch.Generator for
    reproducible shuffling, an optional balanced_shuffle_sampler over the
    dataset's num_slots interleaved (clean, moire) index space — every
    even-length batch then holds exactly half clean and half moire items —
    shuffle=TRAIN_SHUFFLE only when no sampler is set, and persistent
    workers guarded by num_workers > 0. for_validation wires the val loop:
    sequential order (shuffle=False), num_workers scaled to
    max(VAL_NUM_WORKERS_MIN, num_workers // VAL_NUM_WORKERS_DIVISOR), and
    VAL_PERSISTENT_WORKERS. for_evaluation wires the test loop:
    EVAL_SHUFFLE order and the config EVAL_* batch / worker defaults.
    Loaders only move (image, label) batches; labels come from the dataset
    alone and never change here.
    """

    def __init__(
        self,
        dataset: moire_dataset,
        batch_size: int = TRAIN_BATCH_SIZE,
        shuffle: bool = False,
        sampler: Sampler[int] | None = None,
        num_workers: int = TRAIN_NUM_WORKERS,
        pin_memory: bool = PIN_MEMORY,
        persistent_workers: bool = False,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            generator=generator,
        )

    @classmethod
    def for_training(
        cls,
        dataset: moire_dataset,
        batch_size: int,
        num_workers: int,
        seed: int,
        balance_batches: bool = False,
    ) -> Moire_Detection_DataLoader:
        if balance_batches and not hasattr(dataset, "num_slots"):
            raise ValueError(
                "balance_batches=True requires a dataset exposing num_slots "
                "(balanced_moire_dataset or augmented_moire_dataset with balanced=True)"
            )
        sampler = None
        if balance_batches:
            sampler = balanced_shuffle_sampler(num_slots=dataset.num_slots, seed=seed)
        return cls(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=TRAIN_SHUFFLE and sampler is None,
            sampler=sampler,
            num_workers=num_workers,
            persistent_workers=num_workers > 0 and TRAIN_PERSISTENT_WORKERS,
            generator=torch.Generator().manual_seed(seed),
        )

    @classmethod
    def for_validation(
        cls,
        dataset: moire_dataset,
        batch_size: int,
        num_workers: int,
    ) -> Moire_Detection_DataLoader:
        return cls(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=max(VAL_NUM_WORKERS_MIN, num_workers // VAL_NUM_WORKERS_DIVISOR),
            persistent_workers=VAL_PERSISTENT_WORKERS,
        )

    @classmethod
    def for_evaluation(
        cls,
        dataset: moire_dataset,
        batch_size: int = EVAL_BATCH_SIZE,
        num_workers: int = EVAL_NUM_WORKERS,
    ) -> Moire_Detection_DataLoader:
        return cls(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=EVAL_SHUFFLE,
            num_workers=num_workers,
        )


def main() -> None:
    args = parse_args()
    seed_everything(seed=args.seed)
    if args.moire_augment_prob is None:
        args.moire_augment_prob = 0.0 if args.patches else MOIRE_AUGMENT_PROB
    if args.patches and (args.moire_augment_prob > 0.0 or args.group_augment):
        raise ValueError(
            "--patches trains on the raw deterministic patch grid — moire / group augmentation is only "
            "available in the full-image default mode; drop --moire-augment-prob / --group-augment or drop --patches"
        )
    if args.output_dir is None:
        args.output_dir = PATCH_OUTPUT_DIR if args.patches else DEFAULT_OUTPUT_DIR
    if args.balance_batches and (args.batch_size < 2 or args.batch_size % 2 != 0):
        raise ValueError(f"balanced train batches require an even batch size of at least 2, got {args.batch_size}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(device=device)}", flush=True)

    train_samples, val_samples, test_samples = split_datasets()
    train_positives = sum(1 for sample in train_samples if sample["label"] == MOIRE_LABEL)
    val_positives = sum(1 for sample in val_samples if sample["label"] == MOIRE_LABEL)
    test_positives = sum(1 for sample in test_samples if sample["label"] == MOIRE_LABEL)
    print(
        f"train: {len(train_samples)} samples ({train_positives} moire / {len(train_samples) - train_positives} clean)",
        flush=True,
    )
    if val_samples:
        print(
            f"val: {len(val_samples)} samples ({val_positives} moire / {len(val_samples) - val_positives} clean)",
            flush=True,
        )
    else:
        print("val: no validation source folders configured — training without validation", flush=True)
    if test_samples:
        print(
            f"test: {len(test_samples)} samples ({test_positives} moire / {len(test_samples) - test_positives} clean) held out by the split",
            flush=True,
        )
    else:
        print("test: no test source folders configured — test evaluation will be skipped", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.patches:
        patches_per_image = len(patch_grid_positions(image_width=PATCH_BASE_SIZE, image_height=PATCH_BASE_SIZE))
        print(
            f"patch mode: {PATCH_SIZE}x{PATCH_SIZE} patches every {PATCH_STRIDE}px over the "
            f"{PATCH_BASE_SIZE}x{PATCH_BASE_SIZE} base image — {patches_per_image} patches per image; "
            "per-image decisions average the per-patch probabilities",
            flush=True,
        )

    train_type_names = list(MOIRE_TYPES) if args.moire_augment_types is None else sorted(args.moire_augment_types)
    if args.patches:
        if args.balance_batches:
            train_set = balanced_moire_dataset(
                samples=train_samples,
                transform=build_patch_train_transform(),
                patch_size=PATCH_SIZE,
            )
        else:
            train_set = patch_moire_dataset(samples=train_samples, transform=build_patch_train_transform())
        print(
            f"patch training set: {len(train_set)} patches per epoch over {len(train_samples)} train images",
            flush=True,
        )
    elif args.moire_augment_prob > 0.0 or args.group_augment:
        train_group_names = list(AUGMENTATION_GROUPS) if args.augment_groups is None else sorted(args.augment_groups)
        group_count_range = (
            GROUP_AUGMENT_COUNT_RANGE if args.augment_group_count is None else tuple(args.augment_group_count)
        )
        train_set = augmented_moire_dataset(
            samples=train_samples,
            transform=build_train_transform(),
            moire_augment_prob=args.moire_augment_prob,
            type_names=train_type_names,
            seed=args.seed,
            group_augment=args.group_augment,
            group_names=train_group_names,
            num_groups_range=group_count_range,
            balanced=args.balance_batches,
        )
        if args.moire_augment_prob > 0.0:
            expected_moire_share = train_positives / len(train_samples)
            type_mix = ", ".join(
                f"{name} {probability:.0%}"
                for name, probability in type_probabilities(type_names=train_type_names).items()
            )
            if args.balance_batches:
                print(
                    f"moire augmentation: a {args.moire_augment_prob:.0%} share of the moire fetches in every balanced "
                    f"train batch receives one additional synthesized moire pattern via weighted moire type draw ({type_mix}); "
                    "the moire half of every batch always comes from real moire images",
                    flush=True,
                )
            else:
                print(
                    f"moire augmentation: a {args.moire_augment_prob:.0%} share of the {train_positives} moire train "
                    f"images receives one additional synthesized moire pattern via weighted moire type draw ({type_mix}); "
                    f"clean images never become moire (expected moire share stays {expected_moire_share:.0%})",
                    flush=True,
                )
        if args.group_augment:
            print(
                f"group augmentation: every train image (moire-labeled and clean alike) receives "
                f"{group_count_range[0]}-{group_count_range[1]} capture-style groups drawn from "
                f"{', '.join(train_group_names)}; labels never change",
                flush=True,
            )
    elif args.balance_batches:
        train_set = balanced_moire_dataset(samples=train_samples, transform=build_train_transform())
    else:
        train_set = moire_dataset(samples=train_samples, transform=build_train_transform())
    if args.balance_batches:
        print(
            f"balanced batches: every train batch of {args.batch_size} holds {args.batch_size // 2} clean + "
            f"{args.batch_size // 2} moire items ({train_set.num_slots} slots per class per epoch)",
            flush=True,
        )
    train_loader = Moire_Detection_DataLoader.for_training(
        dataset=train_set,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        balance_batches=args.balance_batches,
    )
    val_loader: Moire_Detection_DataLoader | None = None
    val_image_index: np.ndarray | None = None
    if val_samples:
        if args.patches:
            val_set = patch_moire_dataset(
                samples=val_samples,
                transform=build_patch_eval_transform(),
                patches_per_image=VAL_PATCHES_PER_IMAGE,
            )
            val_image_index = val_set.image_index
            print(
                f"patch validation set: {len(val_set)} patches — {VAL_PATCHES_PER_IMAGE} evenly spaced patches "
                "per val image (deterministic), aggregated back to per-image metrics",
                flush=True,
            )
        else:
            val_set = moire_dataset(samples=val_samples, transform=build_eval_transform())
        val_loader = Moire_Detection_DataLoader.for_validation(
            dataset=val_set,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

    model = build_resnet18_classifier(pretrained=TRAIN_PRETRAINED).to(device=device)
    history = run_training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        output_dir=args.output_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        progress=not args.no_progress,
        val_image_index=val_image_index,
    )

    history_path = args.output_dir / HISTORY_FILENAME
    history_path.write_text(data=json.dumps(history, indent=JSON_INDENT), encoding=JSON_ENCODING)
    plot_training_history(history=history, output_path=args.output_dir / TRAINING_CURVES_FILENAME)
    if history["best_val_f1"] is None:
        print(
            f"final epoch: {history['best_epoch']} (no validation — the checkpoint is the final training epoch)",
            flush=True,
        )
    else:
        print(f"best epoch: {history['best_epoch']} | best val F1: {history['best_val_f1']:.4f}", flush=True)

    test_metrics: dict | None = None
    if test_samples:
        checkpoint_path = args.output_dir / BEST_MODEL_FILENAME
        checkpoint = load_model_checkpoint(model=model, checkpoint_path=checkpoint_path)
        if checkpoint["val_f1"] is None:
            print(f"loaded checkpoint from epoch {checkpoint['epoch']} (no validation — final training epoch)", flush=True)
        else:
            print(f"loaded checkpoint from epoch {checkpoint['epoch']} (val F1 = {checkpoint['val_f1']:.4f})", flush=True)
        if args.patches:
            test_set = patch_moire_dataset(samples=test_samples, transform=build_patch_eval_transform())
            print(
                f"patch test set: {len(test_set)} patches over {len(test_samples)} test images "
                "(full per-image grid — probabilities average back into per-image decisions)",
                flush=True,
            )
        else:
            test_set = moire_dataset(samples=test_samples, transform=build_eval_transform())
        test_loader = Moire_Detection_DataLoader.for_evaluation(
            dataset=test_set,
            batch_size=EVAL_BATCH_SIZE,
            num_workers=EVAL_NUM_WORKERS,
        )
        criterion = nn.BCEWithLogitsLoss()
        test_stats = evaluate(model=model, loader=test_loader, criterion=criterion, device=device)
        patch_test_accuracy: float | None = None
        patch_stats: dict | None = None
        patch_image_index: np.ndarray | None = None
        if args.patches:
            patch_test_accuracy = test_stats["accuracy"]
            patch_stats = test_stats
            patch_image_index = test_set.image_index
            test_stats = aggregate_group_predictions(stats=test_stats, image_index=patch_image_index)
        metrics = compute_binary_metrics(
            labels=test_stats["labels"],
            probabilities=test_stats["probabilities"],
            threshold=args.threshold,
        )
        metrics["test_loss"] = test_stats["loss"]
        metrics["checkpoint_epoch"] = int(checkpoint["epoch"])
        if args.patches:
            metrics["patch_accuracy"] = patch_test_accuracy
            metrics["num_test_patches"] = int(test_stats["num_patches"])
        if patch_stats is None:
            patch_count_set = patch_moire_dataset(samples=test_samples, transform=build_patch_eval_transform())
            print(
                f"patch-count pass: {len(patch_count_set)} patches over {len(test_samples)} test images "
                f"({PATCH_SIZE}x{PATCH_SIZE} every {PATCH_STRIDE}px over the {PATCH_BASE_SIZE}x{PATCH_BASE_SIZE} base image)",
                flush=True,
            )
            patch_count_loader = Moire_Detection_DataLoader.for_evaluation(
                dataset=patch_count_set,
                batch_size=EVAL_BATCH_SIZE,
                num_workers=EVAL_NUM_WORKERS,
            )
            patch_stats = evaluate(
                model=model,
                loader=patch_count_loader,
                criterion=criterion,
                device=device,
                progress_desc="patch-count criterion",
            )
            patch_image_index = patch_count_set.image_index
        count_stats, patch_count_metrics = whole_image_patch_count_metrics(
            stats=patch_stats,
            image_index=patch_image_index,
            count_threshold=args.patch_count_threshold,
            probability_threshold=args.threshold,
        )
        metrics.update(patch_count_metrics)
        save_metrics_json(metrics=metrics, path=args.output_dir / TEST_METRICS_FILENAME)
        plot_confusion_matrix(
            labels=test_stats["labels"],
            probabilities=test_stats["probabilities"],
            output_path=args.output_dir / CONFUSION_MATRIX_FILENAME,
            threshold=args.threshold,
        )
        print(classification_report_text(labels=test_stats["labels"], probabilities=test_stats["probabilities"], threshold=args.threshold))
        print(
            "test | accuracy {:.4f} | precision {:.4f} | recall {:.4f} | F1 {:.4f} | ROC-AUC {:.4f}".format(
                metrics["accuracy"],
                metrics["precision"],
                metrics["recall"],
                metrics["f1"],
                metrics.get("roc_auc", float("nan")),
            ),
            flush=True,
        )
        if args.patches:
            print(
                f"test | {test_stats['num_patches']} patches over {test_stats['num_images']} images | "
                f"patch accuracy {patch_test_accuracy:.4f} | per-image decisions averaged from patch probabilities",
                flush=True,
            )
        print(
            classification_report_text(
                labels=count_stats["labels"],
                probabilities=count_stats["probabilities"],
                threshold=args.patch_count_threshold,
                strict=True,
            )
        )
        print(
            "test | patch-count criterion | image is moire when more than {} of {} patches are moire | "
            "accuracy {:.4f} | precision {:.4f} | recall {:.4f} | F1 {:.4f}".format(
                args.patch_count_threshold,
                metrics["patch_count_patches_per_image"],
                metrics["patch_count_accuracy"],
                metrics["patch_count_precision"],
                metrics["patch_count_recall"],
                metrics["patch_count_f1"],
            ),
            flush=True,
        )
        test_metrics = metrics
    else:
        print("test evaluation skipped: no test source folders configured", flush=True)

    run_settings: list[tuple[str, Any]] = [
        ("mode", "patch grid (--patches)" if args.patches else "full images"),
        ("device", str(device)),
        ("seed", args.seed),
        ("epochs", args.epochs),
        ("batch size", args.batch_size),
        ("balanced batches", bool(args.balance_batches)),
        ("learning rate", args.learning_rate),
        ("weight decay", args.weight_decay),
        ("train samples", len(train_samples)),
        ("val samples", len(val_samples) if val_samples else "none — trained without validation"),
        ("test samples", len(test_samples) if test_samples else "none — test evaluation skipped"),
        ("patch-count criterion", f"image is moire when more than {args.patch_count_threshold} patches are moire"),
    ]
    if args.patches:
        run_settings += [
            ("patch size", PATCH_SIZE),
            ("patch stride", PATCH_STRIDE),
            ("patch base size", PATCH_BASE_SIZE),
            ("val patches per image", VAL_PATCHES_PER_IMAGE),
            ("train patches per epoch", len(train_set)),
        ]
    notes: list[str] = []
    if args.patches:
        notes.append(
            "patch mode: per-epoch validation and the held-out test evaluation average each image's patch "
            "probabilities into one per-image decision; the reported loss is the mean per-patch BCE and "
            "patch_accuracy is the raw patch-level accuracy of the same pass"
        )
        notes.append(
            "validation walks only the evenly spaced VAL_PATCHES_PER_IMAGE patches per image; the test "
            "evaluation walks every patch of the full per-image grid"
        )
        notes.append(
            "moire / group augmentation is not applied in patch mode; the patch train transform keeps flips "
            "and color jitter"
        )
    else:
        notes.append("full-image mode: validation / test metrics are computed per image directly")
    notes.append(
        "whole-image patch-count criterion: the test evaluation additionally judges every image by its "
        f"moire patch count — an image counts as moire when more than {args.patch_count_threshold} of its "
        f"grid patches are individually predicted moire (per-patch probability at {args.threshold:g}); the "
        "patch_count_* test metrics hold that criterion's accuracy / precision / recall / F1 over whole images"
        + (
            " (reusing the test patch pass)"
            if args.patches
            else " (computed with one extra patch-grid pass of the best checkpoint over the test images)"
        )
    )
    write_training_report(
        output_path=args.output_dir / TRAINING_REPORT_FILENAME,
        history=history,
        run_settings=run_settings,
        test_metrics=test_metrics,
        images=[
            ("training curves", args.output_dir / TRAINING_CURVES_FILENAME),
            ("confusion matrix", args.output_dir / CONFUSION_MATRIX_FILENAME),
        ],
        notes=notes,
    )
    print(f"outputs written to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
