"""Tests for the stable chunk-id helper (build invariant)."""
import re

from src.knowledge_graph.main import _chunk_id


def test_chunk_id_is_deterministic():
    a = _chunk_id('Resources/Knowledge/foo.md', 0)
    b = _chunk_id('Resources/Knowledge/foo.md', 0)
    assert a == b


def test_chunk_id_differs_across_index():
    a = _chunk_id('Resources/Knowledge/foo.md', 0)
    b = _chunk_id('Resources/Knowledge/foo.md', 1)
    assert a != b


def test_chunk_id_differs_across_rel():
    a = _chunk_id('Resources/Knowledge/foo.md', 0)
    b = _chunk_id('Resources/Knowledge/bar.md', 0)
    assert a != b


def test_chunk_id_format():
    cid = _chunk_id('Resources/Knowledge/foo.md', 3)
    assert re.fullmatch(r'chunk_[0-9a-f]{12}', cid)


def test_chunk_id_independent_of_global_position():
    # Same (rel, i) must yield the same id regardless of how many other
    # files/chunks precede it — this is the property the old positional
    # scheme lacked.
    first = _chunk_id('Resources/Knowledge/z.md', 2)
    again = _chunk_id('Resources/Knowledge/z.md', 2)
    assert first == again
