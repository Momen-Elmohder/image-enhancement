import os
import cv2
import numpy as np
import pytest
from filters.filtering import median_filter, average_filter

PATH = os.path.join(os.path.dirname(__file__), "..", "samples", "test.jpg")


@pytest.mark.skipif(not os.path.exists(PATH), reason="sample image missing")
def test_median_reduces_noise_on_sample_image():
    img = cv2.imread(PATH)
    assert img is not None
    gray_in = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_out = cv2.cvtColor(median_filter(img), cv2.COLOR_BGR2GRAY)
    dark_in = np.count_nonzero(gray_in < 60)
    dark_out = np.count_nonzero(gray_out < 60)
    assert dark_out < dark_in  # salt-and-pepper dots are removed
