
import os


def get_extension(path, default="png"):
    ext = os.path.splitext(path)[1].lstrip(".")
    return ext if ext else default
