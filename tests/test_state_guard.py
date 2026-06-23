"""Tests for the fail-closed graph-state guards in main.py.

- assert_chunk_spo_parity: SystemExit when the .spo chunk set != the
  .chunks.json chunk set; passes silently when they match exactly.
- load_clean_graph_state: SystemExit when any triplet's _source_file is an
  excluded/kg_exclude source; returns the triplet list when all are clean.

Uses pytest tmp dirs and the on-disk mini_vault fixture (its Hiring/ note is a
known privacy-excluded source).
"""
import json
import os

import pytest

from src.knowledge_graph.main import (
    assert_chunk_spo_parity,
    load_clean_graph_state,
)

FIXTURES = os.path.join(os.path.dirname(__file__), 'fixtures', 'mini_vault')


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _write_chunks(output_dir, chunk_ids):
    chunks = [
        {'chunk_id': cid, 'source_file': 'Resources/Knowledge/normal-note.md',
         'chunk_index': i, 'text': 'x'}
        for i, cid in enumerate(chunk_ids)
    ]
    (output_dir / '.chunks.json').write_text(
        json.dumps({'chunks': chunks, 'deleted_files': []}, ensure_ascii=False)
    )


def _write_spo(output_dir, chunk_ids):
    spo = output_dir / '.spo'
    spo.mkdir(exist_ok=True)
    for cid in chunk_ids:
        (spo / f'{cid}.json').write_text(
            json.dumps({'source_file': 'Resources/Knowledge/normal-note.md',
                        'triplets': []})
        )


def _write_triplets(output_dir, triplets):
    (output_dir / '.all_triplets.json').write_text(
        json.dumps(triplets, ensure_ascii=False)
    )


# ---------------------------------------------------------------------------
# assert_chunk_spo_parity
# ---------------------------------------------------------------------------

def test_parity_passes_when_equal(tmp_path):
    ids = ['chunk_aaa', 'chunk_bbb', 'chunk_ccc']
    _write_chunks(tmp_path, ids)
    _write_spo(tmp_path, ids)
    # Should not raise.
    assert assert_chunk_spo_parity(tmp_path) is None


def test_parity_raises_on_missing_spo(tmp_path):
    _write_chunks(tmp_path, ['chunk_aaa', 'chunk_bbb', 'chunk_ccc'])
    _write_spo(tmp_path, ['chunk_aaa'])  # 2 missing
    with pytest.raises(SystemExit) as exc:
        assert_chunk_spo_parity(tmp_path)
    assert 'invariant' in str(exc.value)
    assert 'missing=2' in str(exc.value)


def test_parity_raises_on_extra_spo(tmp_path):
    _write_chunks(tmp_path, ['chunk_aaa'])
    _write_spo(tmp_path, ['chunk_aaa', 'chunk_zzz'])  # 1 extra
    with pytest.raises(SystemExit) as exc:
        assert_chunk_spo_parity(tmp_path)
    assert 'extra=1' in str(exc.value)


def test_parity_raises_on_empty_spo_against_chunks(tmp_path):
    # Mirrors the CURRENT vault state after Phase-1 prep: chunks exist, .spo
    # is empty → mismatch is EXPECTED and must fail closed.
    _write_chunks(tmp_path, ['chunk_aaa', 'chunk_bbb'])
    (tmp_path / '.spo').mkdir()
    with pytest.raises(SystemExit) as exc:
        assert_chunk_spo_parity(tmp_path)
    assert 'missing=2' in str(exc.value)


# ---------------------------------------------------------------------------
# load_clean_graph_state
# ---------------------------------------------------------------------------

def test_load_clean_returns_list_when_clean(tmp_path):
    trips = [
        {'subject': 'A', 'predicate': 'rel', 'object': 'B',
         '_source_file': 'Resources/Knowledge/normal-note.md'},
        {'subject': 'C', 'predicate': 'rel', 'object': 'D',
         '_source_file': 'inferred'},
    ]
    _write_triplets(tmp_path, trips)
    out = load_clean_graph_state(tmp_path, FIXTURES)
    assert isinstance(out, list)
    assert len(out) == 2


def test_load_clean_raises_on_excluded_prefix_source(tmp_path):
    # Hiring/ is a privacy-excluded prefix (is_excluded_source).
    trips = [
        {'subject': 'A', 'predicate': 'rel', 'object': 'B',
         '_source_file': 'Areas/Team Management/Hiring/candidate-interview.md'},
    ]
    _write_triplets(tmp_path, trips)
    with pytest.raises(SystemExit) as exc:
        load_clean_graph_state(tmp_path, FIXTURES)
    assert 'privacy' in str(exc.value)
    assert '1 triplets' in str(exc.value)


def test_load_clean_raises_on_kg_exclude_frontmatter_source(tmp_path):
    # excluded-note.md carries kg_exclude: true in frontmatter
    # (note_has_kg_exclude) but is NOT under an excluded prefix.
    trips = [
        {'subject': 'A', 'predicate': 'rel', 'object': 'B',
         '_source_file': 'Resources/Knowledge/excluded-note.md'},
    ]
    _write_triplets(tmp_path, trips)
    with pytest.raises(SystemExit) as exc:
        load_clean_graph_state(tmp_path, FIXTURES)
    assert 'privacy' in str(exc.value)


def test_load_clean_mixed_clean_and_bad_still_raises(tmp_path):
    trips = [
        {'subject': 'A', 'predicate': 'rel', 'object': 'B',
         '_source_file': 'Resources/Knowledge/normal-note.md'},
        {'subject': 'X', 'predicate': 'rel', 'object': 'Y',
         '_source_file': 'Areas/Team Management/Hiring/candidate-interview.md'},
    ]
    _write_triplets(tmp_path, trips)
    with pytest.raises(SystemExit):
        load_clean_graph_state(tmp_path, FIXTURES)
