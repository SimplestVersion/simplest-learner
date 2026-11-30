"""The doodles: download them, check them, split them, shrink them.

Quick, Draw! (by Google, CC BY 4.0) publishes every doodle of a class as one
numpy file: one row per doodle, 784 numbers per row (a 28x28 picture, 0 = blank,
255 = ink).
"""

import hashlib
import urllib.request
import zlib
from pathlib import Path

import numpy as np

import config

PIXELS = 28 * 28  # every Quick, Draw! bitmap is 28x28


def sha256_of(path: Path) -> str:
    """A fingerprint of the file's exact bytes. Change one byte and it changes completely."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_file(path: Path, name: str) -> dict:
    """Open the file and make sure it really is a pile of 28x28 doodles.

    Why: a web server can answer "200 OK" and still hand you an error page. The
    only proof is to load it and look at its shape and type.
    """
    images = np.load(path, mmap_mode="r")
    if images.ndim != 2 or images.shape[1] != PIXELS or images.dtype != np.uint8:
        raise ValueError(f"{path} is not a pile of 28x28 uint8 doodles: {images.shape}, {images.dtype}")
    needed = config.TRAIN_PER_CLASS + config.VALIDATION_PER_CLASS + config.TEST_PER_CLASS
    if len(images) < needed:
        raise ValueError(f"{path} has only {len(images)} doodles, we need {needed}")
    fingerprint = sha256_of(path)
    expected = config.EXPECTED_SHA256.get(name)
    if config.REQUIRE_EPISODE_DATA and fingerprint != expected:
        raise ValueError(
            f"{path} is not the file the episode used (sha256 {fingerprint}, expected {expected}). "
            "Set REQUIRE_EPISODE_DATA = False in config.py to use it anyway."
        )
    return {
        "file": path.name,
        "doodles": len(images),
        "sha256": fingerprint,
        "matches_episode": fingerprint == expected,
    }


def download(name: str, folder: Path = config.DATA_DIR) -> dict:
    """Make sure `folder/<name>.npy` exists and is right; download it if it's missing.

    The download goes to a `.part` file first and is only renamed once it passes
    `check_file`, so a broken download never looks like a finished one.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.npy"
    if not path.exists():
        url = config.DOODLE_URL.format(name=name)
        partial = folder / f"{name}.npy.part"
        print(f"downloading {url} (about 100 MB)")
        urllib.request.urlretrieve(url, partial)
        check_file(partial, name)
        partial.rename(path)
    return check_file(path, name)


def load_class(name: str, folder: Path = config.DATA_DIR) -> np.ndarray:
    """Every doodle of one class, as uint8 rows. Memory-mapped: only the rows we use get read."""
    return np.load(folder / f"{name}.npy", mmap_mode="r")


def split_rows(n_doodles: int, name: str, seed: int = config.SPLIT_SEED) -> dict[str, np.ndarray]:
    """Shuffle one class's row numbers with a fixed seed and deal them into three piles.

    Each class gets its own shuffle (seeded by the class name too), so the cat
    piles stay the same whichever other classes you load alongside them.
    The piles never share a row: they're consecutive slices of one shuffle.
    """
    shuffle = np.random.default_rng([seed, zlib.crc32(name.encode())]).permutation(n_doodles)
    n_train, n_val, n_test = config.TRAIN_PER_CLASS, config.VALIDATION_PER_CLASS, config.TEST_PER_CLASS
    piles = {
        "train": shuffle[:n_train],
        "validation": shuffle[n_train : n_train + n_val],
        "test": shuffle[n_train + n_val : n_train + n_val + n_test],
    }
    # Sorted row numbers read faster from disk; each pile still holds the same doodles.
    return {pile: np.sort(rows) for pile, rows in piles.items()}


def split_class(name: str, seed: int = config.SPLIT_SEED, folder: Path = config.DATA_DIR) -> dict[str, np.ndarray]:
    """One class's doodles, dealt into "train", "validation" and "test" piles (uint8 rows)."""
    images = load_class(name, folder)
    return {pile: np.asarray(images[rows]) for pile, rows in split_rows(len(images), name, seed).items()}


def shrink(images: np.ndarray, side: int) -> np.ndarray:
    """Shrink 28x28 pictures to side x side by averaging square blocks of pixels.

    28 -> 7 averages each 4x4 block into one pixel. Works for any side that divides 28.
    """
    block = 28 // side
    if block * side != 28:
        raise ValueError(f"side must divide 28, got {side}")
    pictures = images.reshape(len(images), side, block, side, block)
    return pictures.mean(axis=(2, 4)).reshape(len(images), side * side)


def load_doodles(classes: list[str], side: int = 28) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Pictures and labels for each pile: {"train": (images, labels), "validation": ..., "test": ...}.

    Pixels are scaled to 0..1 (0 = blank, 1 = ink). Label k means classes[k].
    """
    piles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    per_class = [split_class(name) for name in classes]
    for pile in ("train", "validation", "test"):
        images = np.concatenate([split[pile] for split in per_class]).astype(np.float64) / 255.0
        labels = np.concatenate([np.full(len(split[pile]), k) for k, split in enumerate(per_class)])
        piles[pile] = (shrink(images, side) if side != 28 else images, labels)
    return piles


def paint_target(side: int) -> np.ndarray:
    """The cat we try to paint (config.PAINT_TARGET_INDEX in the cat training pile), shrunk to side x side."""
    cat = split_class("cat")["train"][config.PAINT_TARGET_INDEX].astype(np.float64) / 255.0
    return shrink(cat[None, :], side)[0]
