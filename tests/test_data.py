"""Are the doodle piles disjoint and the same every time?"""

import numpy as np
import pytest

import config
from learner import data


@pytest.mark.parametrize("name", config.DOODLE_CLASSES)
def test_piles_are_disjoint_and_deterministic(name):
    first = data.split_rows(120_000, name)
    again = data.split_rows(120_000, name)
    for pile in first:
        np.testing.assert_array_equal(first[pile], again[pile])
    train, validation, test = (set(first[p].tolist()) for p in ("train", "validation", "test"))
    assert len(train) == config.TRAIN_PER_CLASS
    assert len(validation) == config.VALIDATION_PER_CLASS
    assert len(test) == config.TEST_PER_CLASS
    assert not (train & validation) and not (train & test) and not (validation & test)


def test_different_seed_different_piles():
    assert not np.array_equal(
        data.split_rows(120_000, "cat", seed=0)["train"], data.split_rows(120_000, "cat", seed=1)["train"]
    )


def test_classes_get_different_shuffles():
    assert not np.array_equal(data.split_rows(120_000, "cat")["train"], data.split_rows(120_000, "fish")["train"])


def test_shrink_averages_blocks():
    picture = np.zeros((1, 784))
    picture[0, :14] = 1.0  # top row, left half
    small = data.shrink(picture, 2)
    np.testing.assert_allclose(small, [[14 / 196, 0, 0, 0]])
    assert data.shrink(np.ones((3, 784)), 7).shape == (3, 49)


@pytest.mark.skipif(not (config.DATA_DIR / "cat.npy").exists(), reason="doodles not downloaded")
def test_real_piles_are_deterministic():
    first, again = data.split_class("cat"), data.split_class("cat")
    for pile in first:
        np.testing.assert_array_equal(first[pile], again[pile])


def test_check_file_rejects_things_that_are_not_doodles(tmp_path):
    """An HTTP 200 proves nothing: the file has to load as N x 784 uint8 doodles."""
    wrong_shape = tmp_path / "cat.npy"
    np.save(wrong_shape, np.zeros((5000, 100), dtype=np.uint8))
    with pytest.raises(ValueError, match="not a pile"):
        data.check_file(wrong_shape, "cat")
    wrong_type = tmp_path / "fish.npy"
    np.save(wrong_type, np.zeros((5000, 784), dtype=np.float32))
    with pytest.raises(ValueError, match="not a pile"):
        data.check_file(wrong_type, "fish")


def test_check_file_rejects_a_different_file(tmp_path, monkeypatch):
    """Right shape, wrong bytes: the fingerprint catches it."""
    fake = tmp_path / "cat.npy"
    np.save(fake, np.zeros((5000, 784), dtype=np.uint8))
    monkeypatch.setattr(config, "REQUIRE_EPISODE_DATA", True)
    with pytest.raises(ValueError, match="not the file the episode used"):
        data.check_file(fake, "cat")
    monkeypatch.setattr(config, "REQUIRE_EPISODE_DATA", False)
    assert data.check_file(fake, "cat")["matches_episode"] is False
