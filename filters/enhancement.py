import cv2
import numpy as np
import matplotlib.pyplot as plt


def high_pass_filter(image):

    kernel = np.array([
        [-1, -1, -1],
        [-1,  8, -1],
        [-1, -1, -1]
    ], dtype=np.float32)

    result = cv2.filter2D(
        image, cv2.CV_32F, kernel
    )

    result = cv2.convertScaleAbs(result)

    return result


def histogram_equalization(image):

    ycrcb = cv2.cvtColor(
        image, cv2.COLOR_BGR2YCrCb
    )

    ycrcb[:, :, 0] = cv2.equalizeHist(
        ycrcb[:, :, 0]
    )

    result = cv2.cvtColor(
        ycrcb, cv2.COLOR_YCrCb2BGR
    )

    return result


def show_histogram(original, enhanced):

    original_gray = cv2.cvtColor(
        original, cv2.COLOR_BGR2GRAY
    )

    enhanced_gray = cv2.cvtColor(
        enhanced, cv2.COLOR_BGR2GRAY
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Original Histogram
    axes[0].hist(
        original_gray.ravel(),
        bins=256,
        range=[0, 256],
        color='blue'
    )

    axes[0].set_title("Original Histogram")
    axes[0].set_xlabel("Pixel Intensity")
    axes[0].set_ylabel("Frequency")
    axes[0].set_xlim([0, 256])
    axes[0].grid()

    # Enhanced Histogram
    axes[1].hist(
        enhanced_gray.ravel(),
        bins=256,
        range=[0, 256],
        color='green'
    )

    axes[1].set_title("Enhanced Histogram")
    axes[1].set_xlabel("Pixel Intensity")
    axes[1].set_ylabel("Frequency")
    axes[1].set_xlim([0, 256])
    axes[1].grid()

    fig.tight_layout()

    return fig
