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
    CLEAN_LABEL,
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


def _binary_metrics_from_predictions(labels: np.ndarray, predictions: np.ndarray) -> dict:
    """Confusion counts (TP / FP / FN / TN) plus accuracy / precision / recall / F1.

    predictions are hard class labels (CLEAN_LABEL / MOIRE_LABEL); the
    confusion matrix follows CLASSIFICATION_LABELS order, so counts["tp"] is
    predicted moire on true moire, counts["fp"] predicted moire on true
    clean, counts["fn"] predicted clean on true moire and counts["tn"]
    predicted clean on true clean.
    """
    matrix = confusion_matrix(y_true=labels, y_pred=predictions, labels=CLASSIFICATION_LABELS)
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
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


def compute_binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = CLASSIFICATION_THRESHOLD,
    strict: bool = False,
) -> dict:
    """Binary accuracy / precision / recall / F1 at one decision threshold.

    The decision rule is probability >= threshold, or probability > threshold
    with strict=True — the whole-image window-count criterion decides "more
    than threshold moire windows" and needs the strict comparison.
    """
    predictions = (probabilities > threshold if strict else probabilities >= threshold).astype(dtype=np.int64)
    metrics = _binary_metrics_from_predictions(labels=labels, predictions=predictions)
    metrics["threshold"] = threshold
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
    strict: bool = False,
) -> None:
    predictions = (probabilities > threshold if strict else probabilities >= threshold).astype(dtype=np.int64)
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
def _group_patches_by_image(stats: dict, image_index: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate one patch pass's alignment and group it by source image.

    stats is the dict engine.evaluate returns — per-patch "labels" /
    "probabilities" in loader order — and image_index the patch dataset's
    alignment array, so the caller must have evaluated in sequential fetch
    order (shuffle=False). Returns (image_labels, inverse, image_ids,
    probabilities): inverse maps every patch position to its image position
    in image_ids order and image_labels holds each image's shared source
    label. Raises ValueError when the arrays disagree in length or when
    patches of one image carry conflicting labels.
    """
    probabilities = np.asarray(a=stats["probabilities"], dtype=np.float64)
    labels = np.asarray(a=stats["labels"], dtype=np.int64)
    index = np.asarray(a=image_index, dtype=np.int64)
    if labels.size != index.size or probabilities.size != index.size:
        raise ValueError(
            f"stats holds {labels.size} labels / {probabilities.size} probabilities but image_index has "
            f"{index.size} entries — every evaluated patch needs all three"
        )
    image_ids, inverse = np.unique(ar=index, return_inverse=True)
    image_labels = np.zeros(shape=image_ids.size, dtype=np.int64)
    image_labels[inverse] = labels
    if np.any(image_labels[inverse] != labels):
        raise ValueError(
            "patches of one image carry conflicting labels — the label must come from the image's class pool"
        )
    return image_labels, inverse, image_ids, probabilities


def aggregate_group_patch_counts(
    stats: dict,
    image_index: np.ndarray,
    probability_threshold: float = CLASSIFICATION_THRESHOLD,
) -> dict:
    """Count one evaluation pass's per-patch moire predictions per image.

    A patch counts as moire when its probability is at least
    probability_threshold; patches of one image share their source label, so
    the value under "probabilities" is the image's moire window count and the
    value under "labels" the shared source label. Feed the counts into
    compute_binary_metrics with strict=True to decide whole images by "more
    than N moire windows".
    """
    image_labels, inverse, image_ids, probabilities = _group_patches_by_image(
        stats=stats,
        image_index=image_index,
    )
    group_counts = np.bincount(inverse).astype(dtype=np.int64)
    moire_patches = (probabilities >= probability_threshold).astype(dtype=np.float64)
    image_counts = np.asarray(a=np.bincount(inverse, weights=moire_patches), dtype=np.float64)
    return {
        "labels": image_labels,
        "probabilities": image_counts,
        "num_images": int(image_ids.size),
        "num_patches": int(inverse.size),
        "group_counts": group_counts,
        "probability_threshold": float(probability_threshold),
    }


def get_image_type(
    patch_probabilities: np.ndarray,
    probability_threshold: float = CLASSIFICATION_THRESHOLD,
    count_threshold: int = PATCH_MOIRE_COUNT_THRESHOLD,
) -> int:
    """Whole-image verdict from one image's sliding-window patch probabilities.

    Implements the design spec's get_image_type: walk the image's sliding
    window patches, count the ones individually predicted moire
    (probability >= probability_threshold) and return MOIRE_LABEL as soon as
    the count exceeds count_threshold (early exit — an image is moire when
    MORE THAN count_threshold of its windows are moire); otherwise return
    CLEAN_LABEL.
    """
    moire_windows = 0
    for probability in np.asarray(a=patch_probabilities, dtype=np.float64):
        if probability >= probability_threshold:
            moire_windows += 1
            if moire_windows > count_threshold:
                return MOIRE_LABEL
    return CLEAN_LABEL


def evaluate_patches(stats: dict, threshold: float = CLASSIFICATION_THRESHOLD) -> dict:
    """Patch-level evaluation over every sliding-window patch of every image.

    Implements the design spec's evaluate_patches — also the per-epoch
    validation protocol: no window or patch selection, every patch of every
    image counts. stats is engine.evaluate's per-patch output; a patch is
    predicted moire when its probability is at least threshold, and the flat
    patch_* dict holds the patch-level TP / FP / FN / TN counts, accuracy /
    precision / recall / F1, the confusion matrix, the mean patch BCE
    ("patch_loss" when stats carries one) and the patch count, ready to merge
    into the test metrics dict.
    """
    labels = np.asarray(a=stats["labels"], dtype=np.int64)
    probabilities = np.asarray(a=stats["probabilities"], dtype=np.float64)
    binary_metrics = compute_binary_metrics(labels=labels, probabilities=probabilities, threshold=threshold)
    metrics = {
        "patch_threshold": binary_metrics["threshold"],
        "patch_num_samples": binary_metrics["num_samples"],
        "patch_accuracy": binary_metrics["accuracy"],
        "patch_precision": binary_metrics["precision"],
        "patch_recall": binary_metrics["recall"],
        "patch_f1": binary_metrics["f1"],
        "patch_confusion_matrix": binary_metrics["confusion_matrix"],
        "patch_counts": binary_metrics["counts"],
    }
    if "roc_auc" in binary_metrics:
        metrics["patch_roc_auc"] = binary_metrics["roc_auc"]
    if stats.get("loss") is not None:
        metrics["patch_loss"] = stats["loss"]
    return metrics


def evaluate_images(
    stats: dict,
    image_index: np.ndarray,
    count_threshold: int = PATCH_MOIRE_COUNT_THRESHOLD,
    probability_threshold: float = CLASSIFICATION_THRESHOLD,
) -> tuple[dict, dict]:
    """Whole-image evaluation: per-image sliding-window decisions via get_image_type.

    Implements the design spec's evaluate_images: every image is judged by
    get_image_type over its own sliding-window patches — moire when more than
    count_threshold of its windows are individually moire (probability >=
    probability_threshold) — and the image-level TP / FP / FN / TN counts and
    accuracy / precision / recall / F1 land in the flat image_* dict ready to
    merge into the test metrics dict. stats is engine.evaluate's per-patch
    output in sequential fetch order, image_index the patch dataset's
    alignment array. Returns (image_stats, metrics): image_stats holds the
    per-image "labels", moire window counts ("probabilities", for the strict
    classification report), hard "predictions" and the image / patch counts.
    """
    image_labels, inverse, image_ids, probabilities = _group_patches_by_image(
        stats=stats,
        image_index=image_index,
    )
    image_predictions = np.zeros(shape=image_ids.size, dtype=np.int64)
    image_counts = np.zeros(shape=image_ids.size, dtype=np.float64)
    for image_position in range(image_ids.size):
        window_probabilities = probabilities[inverse == image_position]
        image_predictions[image_position] = get_image_type(
            patch_probabilities=window_probabilities,
            probability_threshold=probability_threshold,
            count_threshold=count_threshold,
        )
        image_counts[image_position] = float(np.count_nonzero(a=window_probabilities >= probability_threshold))
    prediction_metrics = _binary_metrics_from_predictions(labels=image_labels, predictions=image_predictions)
    metrics = {
        "image_count_threshold": int(count_threshold),
        "image_probability_threshold": float(probability_threshold),
        "image_num_samples": prediction_metrics["num_samples"],
        "image_accuracy": prediction_metrics["accuracy"],
        "image_precision": prediction_metrics["precision"],
        "image_recall": prediction_metrics["recall"],
        "image_f1": prediction_metrics["f1"],
        "image_confusion_matrix": prediction_metrics["confusion_matrix"],
        "image_counts": prediction_metrics["counts"],
        "image_num_patches": int(inverse.size),
        "image_patches_per_image": int(inverse.size) // max(int(image_ids.size), 1),
    }
    moire_mask = image_labels == MOIRE_LABEL
    clean_mask = ~moire_mask
    if clean_mask.any():
        metrics["image_mean_moire_windows_clean"] = float(np.mean(a=image_counts[clean_mask]))
    if moire_mask.any():
        metrics["image_mean_moire_windows_moire"] = float(np.mean(a=image_counts[moire_mask]))
    image_stats = {
        "labels": image_labels,
        "probabilities": image_counts,
        "predictions": image_predictions,
        "num_images": int(image_ids.size),
        "num_patches": int(inverse.size),
        "group_counts": np.bincount(inverse).astype(dtype=np.int64),
    }
    return image_stats, metrics
