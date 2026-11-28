from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms

from config import (
    CLEAN_IMAGE_FOLDERS_TEST,
    CLEAN_IMAGE_FOLDERS_TRAIN,
    CLEAN_IMAGE_FOLDERS_VAL,
    CLEAN_LABEL,
    COLOR_JITTER_BRIGHTNESS,
    COLOR_JITTER_CONTRAST,
    COLOR_JITTER_HUE,
    COLOR_JITTER_SATURATION,
    DEFAULT_SEED,
    EVAL_CROP_SIZE,
    EVAL_RESIZE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_COLOR_MODE,
    IMAGE_EXTENSIONS,
    MOIRE_IMAGE_FOLDERS_TEST,
    MOIRE_IMAGE_FOLDERS_TRAIN,
    MOIRE_IMAGE_FOLDERS_VAL,
    MOIRE_LABEL,
    PATCH_BASE_CACHE_SIZE,
    PATCH_BASE_SIZE,
    PATCH_SIZE,
    PATCH_STRIDE,
    RANDOM_RESIZED_CROP_SCALE,
    TRAIN_CROP_SIZE,
)

# Class-label constants are re-exported from config for backward compatibility
# with existing imports of this module.


def list_image_files(directory: Path) -> list[Path]:
    files = [path for path in directory.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files, key=lambda path: path.name)


def collect_class_samples(folders: list[Path], label: int) -> list[dict[str, Any]]:
    """Walk one per-class folder pool and emit {"path", "label"} dicts.

    Every folder must exist and hold at least one supported image — the loud
    ValueErrors stay. Files are listed in filename order via list_image_files
    and the label comes from the pool alone, never from image content or
    augmentation.
    """
    samples: list[dict[str, Any]] = []
    for directory in folders:
        if not directory.is_dir():
            raise ValueError(f"configured image folder does not exist: {directory}")
        files = list_image_files(directory=directory)
        if not files:
            raise ValueError(f"configured image folder holds no supported images: {directory}")
        samples.extend({"path": str(path), "label": label} for path in files)
    return samples


def split_datasets(
    clean_train_folders: list[Path] | None = None,
    moire_train_folders: list[Path] | None = None,
    clean_val_folders: list[Path] | None = None,
    moire_val_folders: list[Path] | None = None,
    clean_test_folders: list[Path] | None = None,
    moire_test_folders: list[Path] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect the train / val / test splits from the six per-class folder lists.

    Each argument defaults to its config counterpart. A split's sample list is
    the clean list's samples followed by the moire list's samples, both in
    (folder, filename) order. The train lists must be non-empty. The val and
    test lists are optional: both class lists of one split empty means the
    split has no source, so its sample list is empty and its stage (per-epoch
    validation, test evaluation) is skipped by the consumers; exactly one
    non-empty list of a split raises ValueError, because a single-class split
    can be neither validated nor evaluated. No folder may appear in two of a
    class's three lists, so a source folder never feeds two splits;
    collect_class_samples raises for missing or empty folders. There is no
    pairing between the classes and a sample's label comes from its list
    alone.
    """
    clean_train = CLEAN_IMAGE_FOLDERS_TRAIN if clean_train_folders is None else clean_train_folders
    moire_train = MOIRE_IMAGE_FOLDERS_TRAIN if moire_train_folders is None else moire_train_folders
    clean_val = CLEAN_IMAGE_FOLDERS_VAL if clean_val_folders is None else clean_val_folders
    moire_val = MOIRE_IMAGE_FOLDERS_VAL if moire_val_folders is None else moire_val_folders
    clean_test = CLEAN_IMAGE_FOLDERS_TEST if clean_test_folders is None else clean_test_folders
    moire_test = MOIRE_IMAGE_FOLDERS_TEST if moire_test_folders is None else moire_test_folders
    for class_name, train_folders in (("clean", clean_train), ("moire", moire_train)):
        if not train_folders:
            raise ValueError(f"the {class_name} train image folder list must not be empty")
    for split_name, clean_folders, moire_folders in (
        ("validation", clean_val, moire_val),
        ("test", clean_test, moire_test),
    ):
        if bool(clean_folders) != bool(moire_folders):
            raise ValueError(
                f"the {split_name} split needs both class folder lists configured together: "
                f"{len(clean_folders)} clean and {len(moire_folders)} moire folders; "
                "leave both lists empty to skip the stage"
            )
    for class_name, lists in (
        ("clean", (clean_train, clean_val, clean_test)),
        ("moire", (moire_train, moire_val, moire_test)),
    ):
        seen: set[Path] = set()
        for folders in lists:
            for folder in folders:
                if folder in seen:
                    raise ValueError(
                        f"{class_name} image folder {folder} is listed for more than one split; "
                        "a source folder may feed at most one split"
                    )
                seen.add(folder)
    train_samples = collect_class_samples(folders=clean_train, label=CLEAN_LABEL)
    train_samples += collect_class_samples(folders=moire_train, label=MOIRE_LABEL)
    val_samples = collect_class_samples(folders=clean_val, label=CLEAN_LABEL)
    val_samples += collect_class_samples(folders=moire_val, label=MOIRE_LABEL)
    test_samples = collect_class_samples(folders=clean_test, label=CLEAN_LABEL)
    test_samples += collect_class_samples(folders=moire_test, label=MOIRE_LABEL)
    return train_samples, val_samples, test_samples


def patch_grid_positions(
    image_width: int,
    image_height: int,
    patch_size: int = PATCH_SIZE,
    patch_stride: int = PATCH_STRIDE,
) -> list[tuple[int, int]]:
    """Row-major (left, top) origins of the deterministic patch grid over one image.

    Positions run left-to-right, then top-to-bottom, starting at (0, 0) with
    patch_stride spacing; the trailing margin that a non-multiple grid leaves
    at the right / bottom edge is simply not covered. With the config defaults
    (patch_size 224, patch_stride 96) a 1024x1024 image yields a 9x9 grid of
    81 patches. Raises ValueError for a non-positive size / stride or an
    image smaller than patch_size.
    """
    if patch_size < 1:
        raise ValueError(f"patch_size must be at least 1, got {patch_size}")
    if patch_stride < 1:
        raise ValueError(f"patch_stride must be at least 1, got {patch_stride}")
    if image_width < patch_size or image_height < patch_size:
        raise ValueError(
            f"image {image_width}x{image_height} is smaller than patch_size {patch_size}; "
            "pass base_size to build_patch_entries to normalize the image first"
        )
    columns = (image_width - patch_size) // patch_stride + 1
    rows = (image_height - patch_size) // patch_stride + 1
    return [(column * patch_stride, row * patch_stride) for row in range(rows) for column in range(columns)]


def build_patch_entries(
    samples: list[dict[str, Any]],
    patch_size: int = PATCH_SIZE,
    patch_stride: int = PATCH_STRIDE,
    patches_per_image: int | None = None,
    base_size: int | None = PATCH_BASE_SIZE,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Expand {"path", "label"} samples into one entry per extracted patch.

    Returns (entries, image_index): every entry is a fresh dict holding
    "path", "label", "left" and "top" of one grid patch, and image_index is the
    int64 array aligning every entry position with the index of its source
    sample in samples (ascending, grouped by source) — consumers use it to
    aggregate per-patch predictions back to per-image decisions. With
    base_size set (the default) every image is treated as resized to
    (base_size, base_size) before gridding, so the grid is uniform and no
    image headers are opened here; with base_size None each image's native
    size is read once and must be at least patch_size in both dimensions.
    patches_per_image caps the grid per image by keeping evenly spaced
    row-major positions (deterministic); None or a value <= 0 keeps every
    grid patch.
    """
    if patches_per_image is not None and patches_per_image <= 0:
        patches_per_image = None
    entries: list[dict[str, Any]] = []
    image_index: list[int] = []
    for sample_index, sample in enumerate(samples):
        if base_size is not None:
            width = height = base_size
        else:
            with Image.open(sample["path"]) as image:
                width, height = image.size
        positions = patch_grid_positions(
            image_width=width,
            image_height=height,
            patch_size=patch_size,
            patch_stride=patch_stride,
        )
        if patches_per_image is not None and len(positions) > patches_per_image:
            chosen = np.round(np.linspace(0, len(positions) - 1, patches_per_image)).astype(dtype=np.int64)
            positions = [positions[int(position)] for position in chosen]
        for left, top in positions:
            entries.append({"path": sample["path"], "label": sample["label"], "left": left, "top": top})
            image_index.append(sample_index)
    return entries, np.asarray(image_index, dtype=np.int64)


def decode_base_image(path: str, base_size: int | None) -> Image.Image:
    """Decode one image file and normalize it to its base form.

    Same operations and order the per-patch path always used (convert, then
    the optional bilinear base_size resize), so a base cached by
    patch_moire_dataset is byte-for-byte what re-decoding would produce.
    """
    image = Image.open(path).convert(mode=IMAGE_COLOR_MODE)
    if base_size is not None and image.size != (base_size, base_size):
        image = image.resize(size=(base_size, base_size), resample=Image.Resampling.BILINEAR)
    return image


def load_patch_image(sample: dict[str, Any], patch_size: int, base_size: int | None) -> Image.Image:
    """Open one sample's image, normalize it and crop the patch its entry names.

    base_size resizes the image to (base_size, base_size) first (bilinear,
    skipped when the size already matches) so the patch grid's field of view
    matches the training normalization; base_size None keeps the native
    resolution. "left" / "top" come from the entry dict built by
    build_patch_entries.
    """
    image = decode_base_image(path=sample["path"], base_size=base_size)
    left = int(sample["left"])
    top = int(sample["top"])
    return image.crop(box=(left, top, left + patch_size, top + patch_size))

class moire_dataset(Dataset):
    def __init__(self, samples: list[dict[str, Any]], transform: transforms.Compose | None = None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        sample = self.samples[index]
        image = Image.open(sample["path"]).convert(mode=IMAGE_COLOR_MODE)
        if self.transform is not None:
            image = self.transform(image)
        return image, int(sample["label"])


class patch_moire_dataset(moire_dataset):
    """moire_dataset over the deterministic per-image patch grid (no augmentation).

    __init__ expands the samples via build_patch_entries — every image becomes
    its grid of "path" / "label" / "left" / "top" entries, optionally capped per
    image — and __getitem__ returns one (patch, label) pair (base_size resize +
    grid crop, fully deterministic: no random crops, flips or moire
    synthesis). image_index aligns every entry with its source sample, so
    per-patch probabilities can be averaged back into per-image decisions
    (aggregate_group_predictions in baseline/metrics.py).

    Every fetch crops its patch from a bounded per-worker cache of decoded
    base images (base_cache_size entries, FIFO; 0 disables the cache and
    restores per-patch decoding) — pixel-identical to re-decoding the source
    image per patch, but one decode per image instead of one per patch.
    """

    def __init__(
        self,
        samples: list[dict[str, Any]],
        transform: transforms.Compose | None = None,
        patch_size: int = PATCH_SIZE,
        patch_stride: int = PATCH_STRIDE,
        patches_per_image: int | None = None,
        base_size: int | None = PATCH_BASE_SIZE,
        base_cache_size: int = PATCH_BASE_CACHE_SIZE,
    ) -> None:
        entries, image_index = build_patch_entries(
            samples=samples,
            patch_size=patch_size,
            patch_stride=patch_stride,
            patches_per_image=patches_per_image,
            base_size=base_size,
        )
        super().__init__(samples=entries, transform=transform)
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.base_size = base_size
        self.image_index = image_index
        self.base_cache_size = max(0, int(base_cache_size))
        self._cache_order: list[str] = []
        self._cache_bases: dict[str, Image.Image] = {}

    def _cached_base(self, path: str) -> Image.Image:
        """Return the decoded base image for path, filling the bounded cache on miss."""
        base = self._cache_bases.get(path)
        if base is None:
            base = decode_base_image(path=path, base_size=self.base_size)
            if self.base_cache_size:
                self._cache_bases[path] = base
                self._cache_order.append(path)
                if len(self._cache_order) > self.base_cache_size:
                    self._cache_bases.pop(self._cache_order.pop(0), None)
        return base

    def __getitem__(self, index: int) -> tuple[Any, int]:
        sample = self.samples[index]
        left = int(sample["left"])
        top = int(sample["top"])
        image = self._cached_base(path=sample["path"]).crop(
            box=(left, top, left + self.patch_size, top + self.patch_size)
        )
        if self.transform is not None:
            image = self.transform(image)
        return image, int(sample["label"])


class balanced_moire_dataset(moire_dataset):
    """moire_dataset whose virtual index space interleaves clean and moire slots.

    Even indices address the clean pool and odd indices the moire pool, both
    cycling modulo their pool size, so every contiguous even-length window of
    range(len(dataset)) — exactly what a DataLoader forms from sequential or
    balanced_shuffle_sampler order — holds half clean and half moire items,
    however unbalanced the source samples are. The smaller pool is
    oversampled (it repeats within one epoch); __len__ is 2 * max(n_clean, n_moire).
    Raises ValueError when either class pool is empty.

    With patch_size set, the samples are expanded into their full per-image
    patch grids first (build_patch_entries), so the pools hold patches and one
    epoch walks every patch; the fetch then crops the patch via
    load_patch_image instead of opening the whole image. patches_per_image is
    not offered here — patch grids are capped for validation / evaluation, not
    for training.
    """

    def __init__(
        self,
        samples: list[dict[str, Any]],
        transform: transforms.Compose | None = None,
        patch_size: int | None = None,
        patch_stride: int = PATCH_STRIDE,
        base_size: int | None = PATCH_BASE_SIZE,
    ) -> None:
        if patch_size is not None:
            samples, _image_index = build_patch_entries(
                samples=samples,
                patch_size=patch_size,
                patch_stride=patch_stride,
                base_size=base_size,
            )
        super().__init__(samples=samples, transform=transform)
        self.patch_size = patch_size
        self.base_size = base_size if patch_size is not None else None
        self.clean_pool = [sample for sample in samples if int(sample["label"]) == CLEAN_LABEL]
        self.moire_pool = [sample for sample in samples if int(sample["label"]) == MOIRE_LABEL]
        if not self.clean_pool or not self.moire_pool:
            raise ValueError(
                "balanced_moire_dataset requires at least one clean and one moire sample, "
                f"got {len(self.clean_pool)} clean / {len(self.moire_pool)} moire"
            )
        self.num_slots = max(len(self.clean_pool), len(self.moire_pool))

    def __len__(self) -> int:
        return 2 * self.num_slots

    def __getitem__(self, index: int) -> tuple[Any, int]:
        slot, want_moire = divmod(index, 2)
        pool = self.moire_pool if want_moire else self.clean_pool
        sample = pool[slot % len(pool)]
        if self.patch_size is not None:
            image = load_patch_image(sample=sample, patch_size=self.patch_size, base_size=self.base_size)
        else:
            image = Image.open(sample["path"]).convert(mode=IMAGE_COLOR_MODE)
        if self.transform is not None:
            image = self.transform(image)
        return image, int(sample["label"])


class balanced_shuffle_sampler(Sampler[int]):
    """Shuffles balanced_moire_dataset slots while keeping (clean, moire) pairs adjacent.

    __iter__ yields the dataset's interleaved index space (2k, 2k + 1) over a
    seeded permutation of the slot order, so every epoch visits the slots in a
    fresh random order while every batch of even size drawn from the produced
    sequence stays exactly half clean and half moire. The first iteration uses
    seed, each following iteration (epoch) uses seed + epoch, so training stays
    reproducible yet reshuffles per epoch.
    """

    def __init__(self, num_slots: int, seed: int = DEFAULT_SEED) -> None:
        if num_slots < 1:
            raise ValueError(f"num_slots must be at least 1, got {num_slots}")
        self.num_slots = num_slots
        self.seed = seed
        self._epoch = 0

    def __iter__(self) -> Iterator[int]:
        order = np.random.default_rng(seed=self.seed + self._epoch).permutation(self.num_slots)
        self._epoch += 1
        for slot in order:
            yield 2 * int(slot)
            yield 2 * int(slot) + 1

    def __len__(self) -> int:
        return 2 * self.num_slots


def build_train_transform(crop_size: int = TRAIN_CROP_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(size=crop_size, scale=RANDOM_RESIZED_CROP_SCALE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(
                brightness=COLOR_JITTER_BRIGHTNESS,
                contrast=COLOR_JITTER_CONTRAST,
                saturation=COLOR_JITTER_SATURATION,
                hue=COLOR_JITTER_HUE,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_patch_train_transform() -> transforms.Compose:
    """Train transform for already-positioned patches: no random re-cropping.

    The patch itself is the model input, so RandomResizedCrop is replaced by
    nothing (the dataset's grid crop fixes the field of view); the photometric
    train augmentations stay.
    """
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(
                brightness=COLOR_JITTER_BRIGHTNESS,
                contrast=COLOR_JITTER_CONTRAST,
                saturation=COLOR_JITTER_SATURATION,
                hue=COLOR_JITTER_HUE,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transform(
    resize_size: int = EVAL_RESIZE_SIZE,
    crop_size: int = EVAL_CROP_SIZE,
) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(size=(resize_size, resize_size)),
            transforms.CenterCrop(size=crop_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_patch_eval_transform() -> transforms.Compose:
    """Deterministic eval transform for patches: tensor + normalize only.

    The patch dataset already fixed the geometry (base_size resize + grid
    crop), so evaluation adds no resizing or cropping.
    """
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )