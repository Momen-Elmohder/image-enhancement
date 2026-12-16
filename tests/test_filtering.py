import numpy as np
import pytest
from filters.filtering import average_filter, median_filter, low_pass_filter

ALL = [average_filter, median_filter, low_pass_filter]


def flat_image(value=128, size=20):
    return np.full((size, size, 3), value, dtype=np.uint8)


@pytest.mark.parametrize("func", ALL)
def test_output_keeps_shape_and_dtype(func):
    img = flat_image()
    out = func(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


@pytest.mark.parametrize("func", ALL)
def test_flat_image_is_unchanged(func):
    img = flat_image(100)
    assert np.array_equal(func(img), img)


@pytest.mark.parametrize("func", ALL)
def test_input_is_not_modified(func):
    img = flat_image(50)
    img[5, 5] = 255
    before = img.copy()
    func(img)
    assert np.array_equal(img, before)


def test_median_removes_isolated_noise_pixel():
    img = flat_image(128)
    img[10, 10] = 255  # salt noise
    out = median_filter(img)
    assert np.all(out == 128)


def test_average_spreads_a_bright_pixel():
    img = flat_image(0)
    img[10, 10] = 255
    out = average_filter(img)
    assert out[10, 10].max() < 255
    assert out[10, 11].max() > 0


def test_low_pass_reduces_variation():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
    assert low_pass_filter(img).std() < img.std()
