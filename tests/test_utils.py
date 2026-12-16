
import pytest
from utils import get_extension


@pytest.mark.parametrize("path, expected", [
    ("out.png", "png"),
    ("photo.jpg", "jpg"),
    ("out", "png"),
    ("/my.folder/out", "png"),
])
def test_get_extension(path, expected):
    assert get_extension(path) == expected
