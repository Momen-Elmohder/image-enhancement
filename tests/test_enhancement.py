import numpy as np
import matplotlib.pyplot as plt
from filters.enhancement import high_pass_filter, histogram_equalization, show_histogram


def flat_image(value=128, size=20):
    return np.full((size, size, 3), value, dtype=np.uint8)


def low_contrast_image():
    rng = np.random.default_rng(1)
    return rng.integers(100, 120, (40, 40, 3), dtype=np.uint8)


def test_high_pass_flat_image_is_black():
    assert np.all(high_pass_filter(flat_image(128)) == 0)


def test_high_pass_keeps_shape_and_dtype():
    out = high_pass_filter(low_contrast_image())
    assert out.shape == (40, 40, 3)
    assert out.dtype == np.uint8


def test_high_pass_highlights_an_edge():
    img = flat_image(0)
    img[:, 10:] = 255
    out = high_pass_filter(img)
    assert out[:, 9:11].max() > 0
    assert out[:, 3].max() == 0


def test_equalization_increases_contrast():
    img = low_contrast_image()
    assert histogram_equalization(img).std() > img.std()


def test_equalization_keeps_shape_and_does_not_modify_input():
    img = low_contrast_image()
    before = img.copy()
    out = histogram_equalization(img)
    assert out.shape == img.shape
    assert np.array_equal(img, before)


def test_show_histogram_returns_figure_with_two_plots():
    img = low_contrast_image()
    fig = show_histogram(img, histogram_equalization(img))
    assert len(fig.axes) == 2
    plt.close(fig)
