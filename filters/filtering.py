# Ahmed Maher Part
import cv2
import numpy as np


# 1. Average Filter
def average_filter(image):
    result = cv2.blur(image, (9, 9))
    return result


# 2. Median Filter
def median_filter(image):
    result = cv2.medianBlur(image, 5)
    return result


# 3. Low-Pass Filter
def low_pass_filter(image):
    result = cv2.GaussianBlur(
        image,
        (5, 5),
        0
    )
    return result
