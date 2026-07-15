import pytest
from src.utils.hashing import generate_id


def test_generate_id_deterministic():
    id1 = generate_id("1904.09751")
    id2 = generate_id("1904.09751")
    assert id1 == id2


def test_generate_id_different():
    id1 = generate_id("1904.09751")
    id2 = generate_id("1706.03762")
    assert id1 != id2
