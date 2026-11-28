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
    PATCH_BASE_SIZE,
    PATCH_MOIRE_COUNT_THRESHOLD,
    PATCH_SIZE,
    PATCH_STRIDE,
    VAL_PATCHES_PER_IMAGE,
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
    aggregate_group_predictions,
    whole_image_patch_count_metrics,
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

    capped_entries, capped_index = build_patch_entries(samples=samples, patches_per_image=10)
    assert len(capped_entries) == 30 and capped_index.tolist() == [0] * 10 + [1] * 10 + [2] * 10, (
        "patches_per_image must cap every image to the same deterministic count"
    )
    first_image = capped_entries[:10]
    assert first_image[0]["left"] == 0 and first_image[0]["top"] == 0, "the capped subset must keep the first grid patch"
    assert (first_image[-1]["left"], first_image[-1]["top"]) == full_grid[-1], "the capped subset must keep the last grid patch"
    origins = [(entry["left"], entry["top"]) for entry in first_image]
    assert origins == sorted(origins) and len(set(origins)) == 10, "capped origins must be evenly spaced, unique and row-major"
    assert all(origin in full_grid for origin in origins), "capped origins must be a subset of the full grid"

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
    print("ok: entries expand per-image grids, image_index groups by source, caps keep evenly spaced positions")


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


def check_aggregate_group_predictions() -> None:
    stats = {
        "loss": 0.25,
        "accuracy": 0.25,
        "labels": np.asarray(a=[1, 1, 0, 0], dtype=np.int64),
        "probabilities": np.asarray(a=[0.8, 0.6, 0.1, 0.3], dtype=np.float64),
    }
    image_stats = aggregate_group_predictions(stats=stats, image_index=np.asarray(a=[0, 0, 5, 5], dtype=np.int64))
    assert image_stats["num_images"] == 2 and image_stats["num_patches"] == 4, "counts must reflect images vs patches"
    assert image_stats["group_counts"].tolist() == [2, 2], "group_counts must count patches per image"
    np.testing.assert_allclose(actual=image_stats["probabilities"], desired=[0.7, 0.2])
    assert image_stats["labels"].tolist() == [1, 0], "patches of one image must share their source label"
    expected_predictions = (np.asarray(a=[0.7, 0.2]) >= CLASSIFICATION_THRESHOLD).astype(dtype=np.int64)
    assert image_stats["accuracy"] == float(np.mean(a=expected_predictions == [1, 0])), (
        "accuracy must be recomputed per image at the shared threshold"
    )
    assert image_stats["loss"] == 0.25, "loss must pass through unchanged (patch-level mean BCE)"

    empty = aggregate_group_predictions(
        stats={"loss": None, "accuracy": 0.0, "labels": [], "probabilities": []},
        image_index=np.asarray(a=[], dtype=np.int64),
    )
    assert empty["num_images"] == 0 and empty["accuracy"] == 0.0, "zero patches must aggregate to an empty, well-defined result"

    for bad_index in (
        np.asarray(a=[0, 0, 5], dtype=np.int64),
        np.asarray(a=[0, 0, 5, 5, 5], dtype=np.int64),
    ):
        try:
            aggregate_group_predictions(stats=stats, image_index=bad_index)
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
        aggregate_group_predictions(stats=conflicting, image_index=np.asarray(a=[7, 7], dtype=np.int64))
    except ValueError:
        pass
    else:
        raise AssertionError("conflicting labels inside one image must raise ValueError")
    print("ok: per-patch predictions average into per-image decisions with validation of lengths and labels")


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

    default_count_stats, default_flat = whole_image_patch_count_metrics(stats=stats, image_index=index)
    assert default_flat["patch_count_threshold"] == PATCH_MOIRE_COUNT_THRESHOLD, (
        "omitting count_threshold must fall back to the config default"
    )

    count_stats, flat = whole_image_patch_count_metrics(stats=stats, image_index=index, count_threshold=1)
    assert flat["patch_count_threshold"] == 1 and flat["patch_count_probability_threshold"] == CLASSIFICATION_THRESHOLD, (
        "both criterion thresholds must be reported in the flat metrics"
    )
    assert flat["patch_count_accuracy"] == 1.0, "2-of-2 moire patches and 0-of-2 must both decide correctly at N=1"
    assert flat["patch_count_confusion_matrix"]["matrix"] == [[1, 0], [0, 1]], (
        "the patch-count confusion matrix must hold the whole-image decisions"
    )
    np.testing.assert_allclose(
        actual=[flat["patch_count_mean_moire_patches_moire"], flat["patch_count_mean_moire_patches_clean"]],
        desired=[2.0, 0.0],
        err_msg="mean moire patch counts must average per true class",
    )
    assert flat["patch_count_patches_per_image"] == 2, "patches per image must divide evenly"

    boundary, boundary_flat = whole_image_patch_count_metrics(stats=stats, image_index=index, count_threshold=2)
    assert boundary_flat["patch_count_accuracy"] == 0.5 and boundary_flat["patch_count_recall"] == 0.0, (
        "the criterion must be strict: exactly N moire patches still decide clean, so the moire image is missed"
    )
    assert boundary["probabilities"].tolist() == [2.0, 0.0], "the boundary check must reuse the same per-image counts"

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
    print("ok: per-patch moire predictions count into strict more-than-N whole-image decisions")


def check_val_patches_per_image() -> None:
    full_grid_count = len(patch_grid_positions(image_width=PATCH_BASE_SIZE, image_height=PATCH_BASE_SIZE))
    assert 0 < VAL_PATCHES_PER_IMAGE <= full_grid_count, (
        f"VAL_PATCHES_PER_IMAGE ({VAL_PATCHES_PER_IMAGE}) must be a deterministic subset of the "
        f"{full_grid_count}-patch full grid"
    )
    print(f"ok: VAL_PATCHES_PER_IMAGE={VAL_PATCHES_PER_IMAGE} is a valid subset of the {full_grid_count}-patch grid")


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
            "threshold": 0.5,
            "num_samples": 4,
            "accuracy": 0.75,
            "precision": 0.8,
            "recall": 0.7,
            "f1": 0.74,
            "test_loss": 0.31,
            "checkpoint_epoch": 2,
            "num_test_patches": 324,
            "patch_accuracy": 0.71,
            "confusion_matrix": {"matrix": [[3, 1], [0, 4]], "counts": {"tn": 3, "fp": 1, "fn": 0, "tp": 4}},
            "patch_count_threshold": 20,
            "patch_count_probability_threshold": 0.5,
            "patch_count_accuracy": 0.9,
            "patch_count_precision": 0.85,
            "patch_count_recall": 0.88,
            "patch_count_f1": 0.86,
            "patch_count_num_images": 4,
            "patch_count_num_patches": 324,
            "patch_count_patches_per_image": 81,
            "patch_count_mean_moire_patches_clean": 1.2,
            "patch_count_mean_moire_patches_moire": 77.5,
            "patch_count_confusion_matrix": {"matrix": [[3, 1], [2, 2]]},
        }
        report_path = output_root / "report.html"
        write_training_report(
            output_path=report_path,
            history=history,
            run_settings=[("mode", "patch grid (--patches)"), ("patch size", PATCH_SIZE), ("missing value", None)],
            test_metrics=test_metrics,
            images=[
                ("training curves", figure_path),
                ("confusion matrix", output_root / "confusion.png"),
            ],
            notes=["patch mode averages per-patch probabilities into per-image decisions"],
        )
        html = report_path.read_text(encoding="utf-8")
        assert report_path.is_file() and html.startswith("<!DOCTYPE html>"), "the report must be a standalone HTML document"
        assert "data:image/png;base64," in html, "existing figures must be embedded as base64 data URIs"
        assert "not written (missing confusion.png)" in html, "missing figures must degrade to a caption note"
        assert "patch grid (--patches)" in html and "324" in html and "patch-level accuracy" in html, (
            "run settings and patch-aware test metrics must be rendered"
        )
        assert "0.7800" in html, "float metrics must be formatted to four decimals"
        assert "patch-count threshold" in html and "patch-count accuracy" in html, (
            "the patch-count criterion rows must be rendered in the test metrics table"
        )
        assert "image is moire when more than 20 patches are moire" in html, (
            "the patch-count confusion matrix heading must state the criterion"
        )
        assert html.count("<h3>") == 2, (
            "both the probability-threshold and the patch-count confusion matrix must carry a heading"
        )
        assert 'src="http' not in html and 'href="http' not in html, "the report must not reference external resources"
        assert "test evaluation skipped" not in html, "test metrics were given, so the test section must render"
    print("ok: write_training_report renders a self-contained HTML report with embedded figures and graceful gaps")


def main() -> None:
    check_patch_grid_positions()
    check_build_patch_entries()
    check_patch_dataset_fetch()
    check_patch_base_cache()
    check_aggregate_group_predictions()
    check_aggregate_group_patch_counts()
    check_val_patches_per_image()
    check_patch_transforms()
    check_report_writes_self_contained_html()
    print("all patch-grid sanity checks passed")


if __name__ == "__main__":
    main()