"""Sanity checks for the patch-grid (tiled) training / evaluation pipeline."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from config import (  # noqa: E402
    CLASSIFICATION_THRESHOLD,
    CLEAN_LABEL,
    MOIRE_LABEL,
    PATCH_BASE_SIZE,
    PATCH_MOIRE_COUNT_THRESHOLD,
    PATCH_SIZE,
    PATCH_STRIDE,
)
from spatial_moire.baseline.data import (  # noqa: E402
    build_patch_entries,
    build_patch_eval_transform,
    build_patch_train_transform,
    patch_grid_positions,
    patch_moire_dataset,
)
from spatial_moire.baseline.metrics import (  # noqa: E402
    aggregate_group_patch_counts,
    evaluate_images,
    evaluate_patches,
    get_image_type,
)
from spatial_moire.baseline.report import write_training_report  # noqa: E402


def gradient_image(width: int, height: int) -> Image.Image:
    array = np.zeros(shape=(height, width, 3), dtype=np.uint8)
    for row in range(height):
        array[row, :, 0] = int(255 * row / max(height - 1, 1))
    for column in range(width):
        array[:, column, 1] = int(255 * column / max(width - 1, 1))
    array[:, :, 2] = 128
    return Image.fromarray(obj=array, mode="RGB")


def check_patch_grid_positions() -> None:
    default_grid = patch_grid_positions(image_width=PATCH_BASE_SIZE, image_height=PATCH_BASE_SIZE)
    columns = (PATCH_BASE_SIZE - PATCH_SIZE) // PATCH_STRIDE + 1
    assert len(default_grid) == columns * columns, "default base image must yield a square row-major grid"
    assert default_grid[0] == (0, 0), "the grid must start at the top-left corner"
    assert default_grid[1] == (PATCH_STRIDE, 0), "positions must run left-to-right with patch_stride spacing"
    assert default_grid[columns] == (0, PATCH_STRIDE), "rows must follow top-to-bottom with patch_stride spacing"
    small_columns = (512 - PATCH_SIZE) // PATCH_STRIDE + 1
    small_grid = patch_grid_positions(image_width=512, image_height=512)
    assert len(small_grid) == small_columns * small_columns, "512x512 grid size must follow the stride formula"
    assert small_grid[-1] == ((small_columns - 1) * PATCH_STRIDE, (small_columns - 1) * PATCH_STRIDE), (
        "the last position must sit at the final row-major grid corner"
    )
    for attempt in (
        lambda: patch_grid_positions(image_width=PATCH_SIZE - 1, image_height=PATCH_SIZE),
        lambda: patch_grid_positions(image_width=100, image_height=100, patch_size=0),
        lambda: patch_grid_positions(image_width=100, image_height=100, patch_stride=0),
    ):
        try:
            attempt()
        except ValueError:
            continue
        raise AssertionError("smaller-than-patch images and non-positive size/stride must raise ValueError")
    print("ok: patch grid is deterministic, row-major, stride-spaced and rejects invalid geometry")


def check_build_patch_entries() -> None:
    samples = [
        {"path": "nonexistent-a.png", "label": 0},
        {"path": "nonexistent-b.png", "label": 1},
        {"path": "nonexistent-c.png", "label": 0},
    ]
    full_grid = patch_grid_positions(image_width=PATCH_BASE_SIZE, image_height=PATCH_BASE_SIZE)
    entries, image_index = build_patch_entries(samples=samples)
    assert len(entries) == 3 * len(full_grid), "base_size must grid every image without opening any file header"
    assert image_index.tolist() == [0] * len(full_grid) + [1] * len(full_grid) + [2] * len(full_grid), (
        "image_index must align entry order with the source sample (ascending, grouped)"
    )
    for entry, sample in zip(entries[:: len(full_grid)], samples):
        assert entry["path"] == sample["path"] and entry["label"] == sample["label"], "entries must copy path and label"
        assert {"path", "label", "left", "top"} <= set(entry), "every entry must name its patch origin"

    uncapped_entries, _ = build_patch_entries(samples=samples, patches_per_image=0)
    assert len(uncapped_entries) == len(entries), "patches_per_image <= 0 must keep the full grid"

    with tempfile.TemporaryDirectory() as directory:
        image_path = Path(directory) / "native.png"
        gradient_image(width=100, height=64).save(fp=image_path, format="PNG")
        native_entries, native_index = build_patch_entries(
            samples=[{"path": str(image_path), "label": 1}],
            patch_size=32,
            patch_stride=32,
            base_size=None,
        )
        assert len(native_entries) == 3 * 2 and native_index.tolist() == [0] * 6, (
            "base_size None must grid the native 100x64 size as a 3x2 grid"
        )
    print("ok: entries expand per-image grids and image_index groups every patch by its source")


def check_patch_dataset_fetch() -> None:
    with tempfile.TemporaryDirectory() as directory:
        image_path = Path(directory) / "gradient.png"
        gradient_image(width=200, height=150).save(fp=image_path, format="PNG")
        samples = [{"path": str(image_path), "label": 1}, {"path": str(image_path), "label": 0}]
        dataset = patch_moire_dataset(
            samples=samples,
            transform=None,
            patch_size=32,
            patch_stride=32,
            base_size=64,
        )
        assert len(dataset) == 8, "64x64 base with 32px patches / 32px stride must yield 4 patches per image"
        assert dataset.image_index.tolist() == [0, 0, 0, 0, 1, 1, 1, 1], "image_index must align with the entry order"
        for index in range(len(dataset)):
            patch, label = dataset[index]
            assert isinstance(patch, Image.Image) and patch.size == (32, 32), f"entry {index} must be a 32x32 patch image"
            expected_label = 0 if index >= 4 else 1
            assert label == expected_label, f"entry {index} must carry its source image's label"
        first_again, _ = dataset[0]
        assert first_again.tobytes() == dataset[0][0].tobytes(), (
            "fetching the same entry twice must be pixel-identical (deterministic)"
        )
        patches = [dataset[index][0] for index in range(4)]
        assert patches[0].tobytes() != patches[3].tobytes(), "different grid positions must crop different pixels"
    print("ok: patch dataset crops deterministic patch_size patches and keeps source labels")


def check_patch_base_cache() -> None:
    with tempfile.TemporaryDirectory() as directory:
        paths = []
        for name in ("a.png", "b.png", "c.png"):
            image_path = Path(directory) / name
            gradient_image(width=200, height=150).save(fp=image_path, format="PNG")
            paths.append(str(image_path))
        samples = [{"path": path, "label": index % 2} for index, path in enumerate(paths)]
        cached = patch_moire_dataset(
            samples=samples,
            transform=None,
            patch_size=32,
            patch_stride=32,
            base_size=64,
        )
        uncached = patch_moire_dataset(
            samples=samples,
            transform=None,
            patch_size=32,
            patch_stride=32,
            base_size=64,
            base_cache_size=0,
        )
        assert len(cached) == len(uncached), "the cache must not change the entry count"
        for index in range(len(cached)):
            cached_patch, cached_label = cached[index]
            uncached_patch, uncached_label = uncached[index]
            assert cached_patch.tobytes() == uncached_patch.tobytes(), (
                "cached fetch must be pixel-identical to re-decoding"
            )
            assert cached_label == uncached_label, "labels must be unaffected by the cache"
        assert len(cached._cache_bases) <= 2, "the cache must stay bounded at base_cache_size entries"
        assert paths[0] not in cached._cache_bases, "the oldest base must be evicted (FIFO)"
        assert paths[2] in cached._cache_bases, "the newest base must still be cached"
        first_patch = cached[0][0]
        assert first_patch.tobytes() == cached[0][0].tobytes(), (
            "repeated fetches must stay deterministic (re-decoded after eviction)"
        )
    print("ok: base cache yields pixel-identical patches and stays bounded at 2 decoded bases")


def check_get_image_type() -> None:
    assert get_image_type(patch_probabilities=[0.1, 0.2, 0.3], probability_threshold=0.5, count_threshold=2) == CLEAN_LABEL, (
        "no moire window must decide clean"
    )
    assert get_image_type(patch_probabilities=[0.9, 0.9], probability_threshold=0.5, count_threshold=2) == CLEAN_LABEL, (
        "the criterion is strict: exactly N moire windows still decide clean"
    )
    assert get_image_type(patch_probabilities=[0.9, 0.9, 0.9], probability_threshold=0.5, count_threshold=2) == MOIRE_LABEL, (
        "N + 1 moire windows must decide moire (the early-exit point)"
    )
    long_stream = [0.9, 0.9, 0.9] + [0.0] * 997
    assert get_image_type(patch_probabilities=long_stream, probability_threshold=0.5, count_threshold=2) == MOIRE_LABEL, (
        "the verdict must hold over a long window stream (early exit stops the walk at moire window N + 1)"
    )
    assert get_image_type(patch_probabilities=[0.9] * 23, probability_threshold=0.5) == MOIRE_LABEL, (
        "the default count threshold must be PATCH_MOIRE_COUNT_THRESHOLD (more than 20 of 81)"
    )
    assert get_image_type(patch_probabilities=[0.9] * 20, probability_threshold=0.5) == CLEAN_LABEL, (
        "exactly PATCH_MOIRE_COUNT_THRESHOLD moire windows must stay clean at the defaults"
    )
    assert get_image_type(patch_probabilities=[0.5, 0.5, 0.5], probability_threshold=0.5, count_threshold=2) == MOIRE_LABEL, (
        "a window is moire at probability >= threshold (the boundary probability counts)"
    )
    assert get_image_type(patch_probabilities=[0.4999, 0.4999, 0.4999], probability_threshold=0.5, count_threshold=2) == CLEAN_LABEL, (
        "a window below the probability threshold never counts as moire"
    )
    print("ok: get_image_type decides moire only when MORE THAN count_threshold windows hit the probability threshold")


def check_evaluate_patches() -> None:
    stats = {
        "loss": 0.25,
        "accuracy": 0.25,
        "labels": np.asarray(a=[1, 0, 0, 1], dtype=np.int64),
        "probabilities": np.asarray(a=[0.4, 0.6, 0.1, 0.3], dtype=np.float64),
    }
    metrics = evaluate_patches(stats=stats, threshold=CLASSIFICATION_THRESHOLD)
    assert metrics["patch_threshold"] == CLASSIFICATION_THRESHOLD, "the used patch threshold must be reported"
    assert metrics["patch_num_samples"] == 4, "every patch of the pass must be scored"
    assert metrics["patch_loss"] == 0.25, "the pass's mean patch BCE must pass through"
    assert metrics["patch_counts"] == {"tn": 1, "fp": 1, "fn": 2, "tp": 0}, (
        "standard counts: true moire predicted clean is fn, true clean predicted moire is fp"
    )
    assert metrics["patch_confusion_matrix"]["matrix"] == [[1, 1], [2, 0]], "rows actual / columns predicted in class order"
    assert metrics["patch_accuracy"] == 0.25, "patch accuracy must follow the shared-threshold decisions"
    assert metrics["patch_precision"] == 0.0 and metrics["patch_recall"] == 0.0 and metrics["patch_f1"] == 0.0, (
        "zero tp must degrade precision / recall / F1 to 0"
    )
    assert "patch_roc_auc" in metrics, "two classes present must yield a ROC-AUC"

    shifted = evaluate_patches(stats=stats, threshold=0.35)
    assert shifted["patch_counts"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1} and shifted["patch_accuracy"] == 0.5, (
        "lowering the threshold must rescore every patch decision"
    )

    lossless = evaluate_patches(
        stats={
            "loss": None,
            "accuracy": 0.0,
            "labels": np.asarray(a=[1, 0], dtype=np.int64),
            "probabilities": np.asarray(a=[0.9, 0.1], dtype=np.float64),
        }
    )
    assert "patch_loss" not in lossless, "a missing loss must not fake a patch_loss entry"
    print("ok: evaluate_patches scores every patch of the pass with standard TP/FP/FN/TN counting")


def check_aggregate_group_patch_counts() -> None:
    stats = {
        "loss": 0.25,
        "accuracy": 0.25,
        "labels": np.asarray(a=[1, 1, 0, 0], dtype=np.int64),
        "probabilities": np.asarray(a=[0.8, 0.6, 0.1, 0.3], dtype=np.float64),
    }
    index = np.asarray(a=[0, 0, 5, 5], dtype=np.int64)
    count_stats = aggregate_group_patch_counts(stats=stats, image_index=index)
    assert count_stats["num_images"] == 2 and count_stats["num_patches"] == 4, "counts must reflect images vs patches"
    assert count_stats["group_counts"].tolist() == [2, 2], "group_counts must count patches per image"
    np.testing.assert_allclose(
        actual=count_stats["probabilities"],
        desired=[2.0, 0.0],
        err_msg="per-image values must be the moire patch counts at the 0.5 probability threshold",
    )
    assert count_stats["labels"].tolist() == [1, 0], "patches of one image must share their source label"
    assert count_stats["probability_threshold"] == CLASSIFICATION_THRESHOLD, "the used probability threshold must be reported"

    stricter = aggregate_group_patch_counts(stats=stats, image_index=index, probability_threshold=0.65)
    np.testing.assert_allclose(
        actual=stricter["probabilities"],
        desired=[1.0, 0.0],
        err_msg="raising the per-patch probability threshold must shrink the moire patch counts",
    )

    for bad_index in (
        np.asarray(a=[0, 0, 5], dtype=np.int64),
        np.asarray(a=[0, 0, 5, 5, 5], dtype=np.int64),
    ):
        try:
            aggregate_group_patch_counts(stats=stats, image_index=bad_index)
        except ValueError:
            continue
        raise AssertionError("length mismatches between stats and image_index must raise ValueError")
    conflicting = {
        "loss": 0.0,
        "accuracy": 0.0,
        "labels": np.asarray(a=[1, 0], dtype=np.int64),
        "probabilities": np.asarray(a=[0.6, 0.4], dtype=np.float64),
    }
    try:
        aggregate_group_patch_counts(stats=conflicting, image_index=np.asarray(a=[7, 7], dtype=np.int64))
    except ValueError:
        pass
    else:
        raise AssertionError("conflicting labels inside one image must raise ValueError")
    print("ok: per-patch moire predictions count into per-image moire-window counts with validation of lengths and labels")


def check_evaluate_images() -> None:
    stats = {
        "loss": 0.25,
        "accuracy": 0.25,
        "labels": np.asarray(a=[1, 1, 0, 0], dtype=np.int64),
        "probabilities": np.asarray(a=[0.8, 0.6, 0.1, 0.3], dtype=np.float64),
    }
    index = np.asarray(a=[0, 0, 5, 5], dtype=np.int64)
    image_stats, metrics = evaluate_images(stats=stats, image_index=index, count_threshold=1)
    assert image_stats["num_images"] == 2 and image_stats["num_patches"] == 4, "counts must reflect images vs patches"
    assert image_stats["group_counts"].tolist() == [2, 2], "group_counts must count patches per image"
    assert image_stats["labels"].tolist() == [1, 0], "patches of one image must share their source label"
    np.testing.assert_allclose(
        actual=image_stats["probabilities"],
        desired=[2.0, 0.0],
        err_msg="per-image values must be the moire-window counts (2 and 0 at the 0.5 probability threshold)",
    )
    assert image_stats["predictions"].tolist() == [1, 0], "2 > 1 moire windows must decide moire, 0 windows clean"
    assert metrics["image_count_threshold"] == 1, "the used count threshold must be reported"
    assert metrics["image_probability_threshold"] == CLASSIFICATION_THRESHOLD, "the used probability threshold must be reported"
    assert metrics["image_num_samples"] == 2, "one decision per image"
    assert metrics["image_num_patches"] == 4 and metrics["image_patches_per_image"] == 2, "patch coverage must be reported"
    assert metrics["image_counts"] == {"tn": 1, "fp": 0, "fn": 0, "tp": 1}, "standard image-level counts"
    assert metrics["image_confusion_matrix"]["matrix"] == [[1, 0], [0, 1]], "the image confusion matrix must hold the whole-image decisions"
    assert metrics["image_accuracy"] == 1.0 and metrics["image_f1"] == 1.0, "both images decide correctly at N=1"
    np.testing.assert_allclose(
        actual=[metrics["image_mean_moire_windows_moire"], metrics["image_mean_moire_windows_clean"]],
        desired=[2.0, 0.0],
        err_msg="mean moire-window counts must average per true class",
    )

    default_image_stats, default_metrics = evaluate_images(stats=stats, image_index=index)
    assert default_metrics["image_count_threshold"] == PATCH_MOIRE_COUNT_THRESHOLD, (
        "omitting count_threshold must fall back to the config default"
    )
    assert default_image_stats["predictions"].tolist() == [0, 0], "2 moire windows must stay clean under the default N=20"

    boundary_stats, boundary_metrics = evaluate_images(stats=stats, image_index=index, count_threshold=2)
    assert boundary_stats["predictions"].tolist() == [0, 0], (
        "the criterion is strict: exactly N moire windows still decide clean"
    )
    assert boundary_metrics["image_counts"] == {"tn": 1, "fp": 0, "fn": 1, "tp": 0}, "the moire image is missed at the boundary"
    assert boundary_metrics["image_recall"] == 0.0, "the missed moire image must zero the image recall"

    false_positive_stats = {
        "loss": 0.0,
        "accuracy": 0.0,
        "labels": np.asarray(a=[0, 0, 0, 0], dtype=np.int64),
        "probabilities": np.asarray(a=[0.9, 0.9, 0.9, 0.1], dtype=np.float64),
    }
    _, false_positive_metrics = evaluate_images(
        stats=false_positive_stats,
        image_index=np.asarray(a=[0, 0, 0, 0], dtype=np.int64),
        count_threshold=1,
    )
    assert false_positive_metrics["image_counts"]["fp"] == 1 and false_positive_metrics["image_counts"]["fn"] == 0, (
        "true clean decided moire is a false positive, not a false negative"
    )
    assert false_positive_metrics["image_precision"] == 0.0, "a moire verdict on clean-only data must zero the precision"

    _, strict_probability_metrics = evaluate_images(
        stats=stats,
        image_index=index,
        count_threshold=1,
        probability_threshold=0.65,
    )
    assert strict_probability_metrics["image_counts"] == {"tn": 1, "fp": 0, "fn": 1, "tp": 0}, (
        "raising the per-window probability threshold must shrink the moire-window counts (1 > 1 fails)"
    )

    for bad_index in (
        np.asarray(a=[0, 0, 5], dtype=np.int64),
        np.asarray(a=[0, 0, 5, 5, 5], dtype=np.int64),
    ):
        try:
            evaluate_images(stats=stats, image_index=bad_index, count_threshold=1)
        except ValueError:
            continue
        raise AssertionError("length mismatches between stats and image_index must raise ValueError")
    conflicting = {
        "loss": 0.0,
        "accuracy": 0.0,
        "labels": np.asarray(a=[1, 0], dtype=np.int64),
        "probabilities": np.asarray(a=[0.6, 0.4], dtype=np.float64),
    }
    try:
        evaluate_images(stats=conflicting, image_index=np.asarray(a=[7, 7], dtype=np.int64), count_threshold=1)
    except ValueError:
        pass
    else:
        raise AssertionError("conflicting labels inside one image must raise ValueError")
    print("ok: evaluate_images groups the patch pass and decides whole images by the strict more-than-N criterion")


def check_patch_transforms() -> None:
    train_names = [type(step).__name__ for step in build_patch_train_transform().transforms]
    assert "RandomResizedCrop" not in train_names and "Resize" not in train_names and "CenterCrop" not in train_names, (
        "the patch train transform must not re-crop or resize (the grid crop fixes the field of view)"
    )
    assert "RandomHorizontalFlip" in train_names and "RandomVerticalFlip" in train_names, "flips must stay"
    assert "ColorJitter" in train_names and "ToTensor" in train_names and "Normalize" in train_names, (
        "photometric augmentation and normalization must stay"
    )
    eval_names = [type(step).__name__ for step in build_patch_eval_transform().transforms]
    assert eval_names == ["ToTensor", "Normalize"], "the patch eval transform must be tensor + normalize only"
    print("ok: patch transforms drop geometric randomness and keep photometric augmentation / normalization")


def check_report_writes_self_contained_html() -> None:
    with tempfile.TemporaryDirectory() as directory:
        output_root = Path(directory)
        figure_path = output_root / "curves.png"
        gradient_image(width=64, height=48).save(fp=figure_path, format="PNG")
        history = {
            "epoch": [1, 2],
            "train_loss": [0.5, 0.4],
            "train_accuracy": [0.7, 0.8],
            "val_loss": [0.45, 0.42],
            "val_accuracy": [0.75, 0.8],
            "val_f1": [0.7, 0.78],
            "learning_rate": [1e-4, 1e-4],
            "best_epoch": 2,
            "best_val_f1": 0.78,
        }
        test_metrics = {
            "patch_threshold": 0.5,
            "patch_num_samples": 324,
            "patch_loss": 0.31,
            "patch_accuracy": 0.71,
            "patch_precision": 0.8,
            "patch_recall": 0.7,
            "patch_f1": 0.74,
            "patch_roc_auc": 0.91,
            "patch_confusion_matrix": {"matrix": [[3, 1], [0, 4]]},
            "patch_counts": {"tn": 3, "fp": 1, "fn": 0, "tp": 4},
            "checkpoint_epoch": 2,
            "image_count_threshold": 20,
            "image_probability_threshold": 0.5,
            "image_num_samples": 4,
            "image_num_patches": 324,
            "image_patches_per_image": 81,
            "image_accuracy": 0.9,
            "image_precision": 0.85,
            "image_recall": 0.88,
            "image_f1": 0.86,
            "image_mean_moire_windows_clean": 1.2,
            "image_mean_moire_windows_moire": 77.5,
            "image_confusion_matrix": {"matrix": [[3, 1], [2, 2]]},
            "image_counts": {"tn": 3, "fp": 1, "fn": 2, "tp": 2},
        }
        report_path = output_root / "report.html"
        write_training_report(
            output_path=report_path,
            history=history,
            run_settings=[("mode", "patch grid (--patches)"), ("patch size", PATCH_SIZE), ("missing value", None)],
            test_metrics=test_metrics,
            images=[
                ("training curves", figure_path),
                ("patch confusion matrix", output_root / "patch_confusion_matrix.png"),
                ("image confusion matrix", output_root / "image_confusion_matrix.png"),
            ],
            notes=["the sliding-window evaluation reports patch-level and image-level metrics"],
        )
        html = report_path.read_text(encoding="utf-8")
        assert report_path.is_file() and html.startswith("<!DOCTYPE html>"), "the report must be a standalone HTML document"
        assert "data:image/png;base64," in html, "existing figures must be embedded as base64 data URIs"
        assert "not written (missing patch_confusion_matrix.png)" in html and (
            "not written (missing image_confusion_matrix.png)" in html
        ), "missing figures must degrade to a caption note"
        assert "Held-out test evaluation — patch level (evaluate_patches)" in html and (
            "Held-out test evaluation — image level (evaluate_images)" in html
        ), "the test evaluation must split into the patch-level and image-level sections"
        assert "patch grid (--patches)" in html and "324" in html and "patch accuracy" in html, (
            "run settings and patch-level test metrics must be rendered"
        )
        assert "0.7100" in html and "0.8600" in html, "float metrics must be formatted to four decimals"
        assert "image criterion threshold" in html and "image accuracy" in html, (
            "the image-level rows must render in the image metrics table"
        )
        assert "{\'tn\':" not in html and "counts" not in html.replace("counts must", ""), "raw count dicts must not leak into the tables"
        assert "image is moire when more than 20 windows are moire" in html, (
            "the image-level confusion matrix heading must state the criterion"
        )
        assert html.count("<h3>") == 2, (
            "both the per-window and the whole-image confusion matrix must carry a heading"
        )
        assert 'src="http' not in html and 'href="http' not in html, "the report must not reference external resources"
        assert "test evaluation skipped" not in html, "test metrics were given, so the test section must render"
    print("ok: write_training_report renders patch-level and image-level test sections with both confusion matrices")


def main() -> None:
    check_patch_grid_positions()
    check_build_patch_entries()
    check_patch_dataset_fetch()
    check_patch_base_cache()
    check_get_image_type()
    check_evaluate_patches()
    check_aggregate_group_patch_counts()
    check_evaluate_images()
    check_patch_transforms()
    check_report_writes_self_contained_html()
    print("all patch-grid sanity checks passed")


if __name__ == "__main__":
    main()