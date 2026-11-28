from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import (
    CLASSIFICATION_LABELS,
    CLASSIFICATION_REPORT_DIGITS,
    CLASSIFICATION_THRESHOLD,
    CLASS_NAMES,
    CONFUSION_MATRIX_ANNOTATION_FONTSIZE,
    CONFUSION_MATRIX_FIGSIZE,
    JSON_ENCODING,
    JSON_INDENT,
    MATPLOTLIB_BACKEND,
    MOIRE_LABEL,
    PATCH_MOIRE_COUNT_THRESHOLD,
    PLOT_GRID_ALPHA,
    REPORT_DPI,
    SCORE_AXIS_YLIM,
    TRAINING_CURVES_FIGSIZE,
)

matplotlib.use(MATPLOTLIB_BACKEND)
import matplotlib.pyplot as plt  # noqa: E402


def compute_binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = CLASSIFICATION_THRESHOLD,
    strict: bool = False,
) -> dict:
    """Binary accuracy / precision / recall / F1 at one decision threshold.

    The decision rule is probability >= threshold, or probability > threshold
    with strict=True — the whole-image patch-count criterion decides "more
    than threshold moire patches" and needs the strict comparison.
    """
    predictions = (probabilities > threshold if strict else probabilities >= threshold).astype(dtype=np.int64)
    matrix = confusion_matrix(y_true=labels, y_pred=predictions, labels=CLASSIFICATION_LABELS)
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    metrics = {
        "threshold": threshold,
        "num_samples": int(labels.size),
        "accuracy": float(accuracy_score(y_true=labels, y_pred=predictions)),
        "precision": float(precision_score(y_true=labels, y_pred=predictions, zero_division=0)),
        "recall": float(recall_score(y_true=labels, y_pred=predictions, zero_division=0)),
        "f1": float(f1_score(y_true=labels, y_pred=predictions, zero_division=0)),
        "confusion_matrix": {
            "rows": "actual (clean, moire)",
            "columns": "predicted (clean, moire)",
            "matrix": [[tn, fp], [fn, tp]],
        },
        "counts": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    if np.unique(ar=labels).size == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true=labels, y_score=probabilities))
    return metrics


def classification_report_text(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = CLASSIFICATION_THRESHOLD,
    strict: bool = False,
) -> str:
    predictions = (probabilities > threshold if strict else probabilities >= threshold).astype(dtype=np.int64)
    return classification_report(
        y_true=labels,
        y_pred=predictions,
        target_names=list(CLASS_NAMES),
        digits=CLASSIFICATION_REPORT_DIGITS,
        zero_division=0,
    )


def plot_confusion_matrix(
    labels: np.ndarray,
    probabilities: np.ndarray,
    output_path: Path,
    threshold: float = CLASSIFICATION_THRESHOLD,
) -> None:
    predictions = (probabilities >= threshold).astype(dtype=np.int64)
    matrix = confusion_matrix(y_true=labels, y_pred=predictions, labels=CLASSIFICATION_LABELS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=CONFUSION_MATRIX_FIGSIZE)
    image = axis.imshow(X=matrix, interpolation="nearest", cmap=plt.cm.Blues)
    figure.colorbar(mappable=image, ax=axis)
    axis.set_xticks(ticks=list(range(len(CLASS_NAMES))))
    axis.set_xticklabels(labels=CLASS_NAMES)
    axis.set_yticks(ticks=list(range(len(CLASS_NAMES))))
    axis.set_yticklabels(labels=CLASS_NAMES)
    axis.set_xlabel(xlabel="predicted label")
    axis.set_ylabel(ylabel="true label")
    axis.set_title(label=f"confusion matrix (threshold = {threshold:.2f})")
    for row in range(len(CLASSIFICATION_LABELS)):
        for col in range(len(CLASSIFICATION_LABELS)):
            value = int(matrix[row, col])
            color = "white" if value > matrix.max() / 2 else "black"
            axis.text(
                x=col,
                y=row,
                s=str(value),
                ha="center",
                va="center",
                color=color,
                fontsize=CONFUSION_MATRIX_ANNOTATION_FONTSIZE,
            )
    figure.savefig(fname=output_path, dpi=REPORT_DPI, bbox_inches="tight")
    plt.close(fig=figure)


def plot_training_history(history: dict, output_path: Path) -> None:
    epochs = history["epoch"]
    has_validation = bool(history.get("val_loss"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, (loss_axis, score_axis) = plt.subplots(nrows=1, ncols=2, figsize=TRAINING_CURVES_FIGSIZE)
    loss_axis.plot(epochs, history["train_loss"], marker="o", label="train loss")
    if has_validation:
        loss_axis.plot(epochs, history["val_loss"], marker="s", label="val loss")
    loss_axis.set_xlabel(xlabel="epoch")
    loss_axis.set_ylabel(ylabel="BCE loss")
    loss_axis.set_title(label="loss")
    loss_axis.legend()
    loss_axis.grid(visible=True, alpha=PLOT_GRID_ALPHA)
    score_axis.plot(epochs, history["train_accuracy"], marker="o", label="train accuracy")
    if has_validation:
        score_axis.plot(epochs, history["val_accuracy"], marker="s", label="val accuracy")
        score_axis.plot(epochs, history["val_f1"], marker="^", label="val F1")
        best_epoch = history.get("best_epoch")
        if best_epoch is not None:
            score_axis.axvline(x=best_epoch, color="gray", linestyle="--", alpha=0.7, label="best epoch")
    score_axis.set_xlabel(xlabel="epoch")
    score_axis.set_ylabel(ylabel="score")
    score_axis.set_ylim(bottom=SCORE_AXIS_YLIM[0], top=SCORE_AXIS_YLIM[1])
    score_axis.set_title(label="accuracy / F1")
    score_axis.legend(loc="lower right")
    score_axis.grid(visible=True, alpha=PLOT_GRID_ALPHA)
    figure.tight_layout()
    figure.savefig(fname=output_path, dpi=REPORT_DPI)
    plt.close(fig=figure)


def save_metrics_json(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data=json.dumps(metrics, indent=JSON_INDENT), encoding=JSON_ENCODING)


def aggregate_group_predictions(stats: dict, image_index: np.ndarray) -> dict:
    """Average one evaluation pass's per-patch predictions into per-image decisions.

    stats is the dict engine.evaluate returns — per-patch "labels" /
    "probabilities" in loader order — and image_index is the patch dataset's
    image_index array aligning entry order with the source samples, so the
    caller must have evaluated in sequential fetch order (shuffle=False, the
    for_validation / for_evaluation wiring). Patches of one image share their
    source label, so the per-image probability is the mean of the image's patch
    probabilities and the per-image label the shared source label: the decision
    moves back onto whole images. The returned dict keeps engine.evaluate's
    shape — "loss" stays the patch-level mean BCE, "accuracy" is recomputed per
    image at the 0.5 probability midline, "labels" / "probabilities" are per
    image — and adds "num_images", "num_patches" and "group_counts". Raises
    ValueError when the arrays disagree in length or when patches of one image
    carry conflicting labels.
    """
    probabilities = np.asarray(stats["probabilities"], dtype=np.float64)
    labels = np.asarray(stats["labels"], dtype=np.int64)
    index = np.asarray(image_index, dtype=np.int64)
    if labels.size != index.size or probabilities.size != index.size:
        raise ValueError(
            f"stats holds {labels.size} labels / {probabilities.size} probabilities but image_index has "
            f"{index.size} entries — every evaluated patch needs all three"
        )
    image_ids, inverse = np.unique(ar=index, return_inverse=True)
    group_counts = np.bincount(inverse).astype(dtype=np.int64)
    image_probabilities = np.asarray(
        np.bincount(inverse, weights=probabilities) / group_counts, dtype=np.float64
    )
    image_labels = np.zeros(shape=image_ids.size, dtype=np.int64)
    image_labels[inverse] = labels
    if np.any(image_labels[inverse] != labels):
        raise ValueError(
            "patches of one image carry conflicting labels — the label must come from the image's class pool"
        )
    predictions = (image_probabilities >= CLASSIFICATION_THRESHOLD).astype(dtype=np.int64)
    return {
        "loss": stats.get("loss"),
        "accuracy": float(np.mean(a=predictions == image_labels)) if image_ids.size else 0.0,
        "labels": image_labels,
        "probabilities": image_probabilities,
        "num_images": int(image_ids.size),
        "num_patches": int(index.size),
        "group_counts": group_counts,
    }


def aggregate_group_patch_counts(
    stats: dict,
    image_index: np.ndarray,
    probability_threshold: float = CLASSIFICATION_THRESHOLD,
) -> dict:
    """Count one evaluation pass's per-patch moire predictions per image.

    stats is the dict engine.evaluate returns — per-patch "labels" /
    "probabilities" in loader order — and image_index is the patch dataset's
    image_index array aligning entry order with the source samples, so the
    caller must have evaluated in sequential fetch order (shuffle=False, the
    for_validation / for_evaluation wiring). A patch counts as moire when its
    probability is at least probability_threshold; patches of one image share
    their source label, so the value under "probabilities" is the image's
    moire patch count and the value under "labels" the shared source label.
    Feed the counts into compute_binary_metrics with strict=True to decide
    whole images by "more than N moire patches". Raises ValueError when the
    arrays disagree in length or when patches of one image carry conflicting
    labels.
    """
    probabilities = np.asarray(stats["probabilities"], dtype=np.float64)
    labels = np.asarray(stats["labels"], dtype=np.int64)
    index = np.asarray(image_index, dtype=np.int64)
    if labels.size != index.size or probabilities.size != index.size:
        raise ValueError(
            f"stats holds {labels.size} labels / {probabilities.size} probabilities but image_index has "
            f"{index.size} entries — every evaluated patch needs all three"
        )
    image_ids, inverse = np.unique(ar=index, return_inverse=True)
    group_counts = np.bincount(inverse).astype(dtype=np.int64)
    moire_patches = (probabilities >= probability_threshold).astype(dtype=np.float64)
    image_counts = np.asarray(np.bincount(inverse, weights=moire_patches), dtype=np.float64)
    image_labels = np.zeros(shape=image_ids.size, dtype=np.int64)
    image_labels[inverse] = labels
    if np.any(image_labels[inverse] != labels):
        raise ValueError(
            "patches of one image carry conflicting labels — the label must come from the image's class pool"
        )
    return {
        "labels": image_labels,
        "probabilities": image_counts,
        "num_images": int(image_ids.size),
        "num_patches": int(index.size),
        "group_counts": group_counts,
        "probability_threshold": float(probability_threshold),
    }


def whole_image_patch_count_metrics(
    stats: dict,
    image_index: np.ndarray,
    count_threshold: int = PATCH_MOIRE_COUNT_THRESHOLD,
    probability_threshold: float = CLASSIFICATION_THRESHOLD,
) -> tuple[dict, dict]:
    """Whole-image patch-count criterion metrics from one patch evaluation pass.

    stats is engine.evaluate's per-patch output in sequential fetch order and
    image_index the patch dataset's alignment array; an image counts as moire
    when MORE THAN count_threshold of its grid patches are individually
    predicted moire (per-patch probability at least probability_threshold).
    Returns (count_stats, metrics): count_stats holds the per-image "labels"
    and moire patch counts ("probabilities") for per-class reporting, metrics
    a flat patch_count_* dict — the criterion's accuracy / precision / recall
    / F1 over whole images, the confusion matrix, both thresholds, the image
    and patch counts, and the mean moire patch count per true class — ready
    to merge into the primary test metrics dict.
    """
    count_stats = aggregate_group_patch_counts(
        stats=stats,
        image_index=image_index,
        probability_threshold=probability_threshold,
    )
    binary_metrics = compute_binary_metrics(
        labels=count_stats["labels"],
        probabilities=count_stats["probabilities"],
        threshold=count_threshold,
        strict=True,
    )
    labels = count_stats["labels"]
    counts = count_stats["probabilities"]
    metrics = {
        "patch_count_threshold": int(count_threshold),
        "patch_count_probability_threshold": float(probability_threshold),
        "patch_count_accuracy": binary_metrics["accuracy"],
        "patch_count_precision": binary_metrics["precision"],
        "patch_count_recall": binary_metrics["recall"],
        "patch_count_f1": binary_metrics["f1"],
        "patch_count_confusion_matrix": binary_metrics["confusion_matrix"],
        "patch_count_num_images": int(count_stats["num_images"]),
        "patch_count_num_patches": int(count_stats["num_patches"]),
        "patch_count_patches_per_image": int(count_stats["num_patches"]) // max(int(count_stats["num_images"]), 1),
    }
    moire_mask = labels == MOIRE_LABEL
    clean_mask = ~moire_mask
    if clean_mask.any():
        metrics["patch_count_mean_moire_patches_clean"] = float(np.mean(a=counts[clean_mask]))
    if moire_mask.any():
        metrics["patch_count_mean_moire_patches_moire"] = float(np.mean(a=counts[moire_mask]))
    return count_stats, metrics
