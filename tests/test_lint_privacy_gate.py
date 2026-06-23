"""Tests for run_lint Check 6 — the privacy-leak regression gate.

A .kg whose .chunks.json references an excluded source (e.g. a
`Areas/Team Management/Hiring/...` note) must make lint emit an ERROR and
exit 1. A clean .kg must pass (exit 0).

run_lint is exercised end-to-end via a tiny args shim. With no entities/ dir
present, lint runs Check 3 (EXCLUDE_DIRS, passes via the real module constant),
Check 6 (privacy gate, under test), Check 1 (noise, warning-only), then early-
exits with `1 if errors else 0` — so Check 6 is the sole determinant of the
exit code here.
"""
import json
import types

import pytest

from src.knowledge_graph.main import run_lint


def _args(vault, output_dir):
    return types.SimpleNamespace(input=str(vault), output_dir=str(output_dir))


def _setup_kg(tmp_path, chunk_sources, triplet_sources=None):
    """Create <tmp>/vault/.kg with a .chunks.json (and optional .all_triplets)."""
    vault = tmp_path / 'vault'
    kg = vault / '.kg'
    kg.mkdir(parents=True)
    chunks = [
        {'chunk_id': f'chunk_{i}', 'source_file': src, 'chunk_index': 0, 'text': 'x'}
        for i, src in enumerate(chunk_sources)
    ]
    (kg / '.chunks.json').write_text(
        json.dumps({'chunks': chunks, 'deleted_files': []}, ensure_ascii=False)
    )
    if triplet_sources is not None:
        trips = [
            {'subject': 'A', 'predicate': 'rel', 'object': 'B', '_source_file': src}
            for src in triplet_sources
        ]
        (kg / '.all_triplets.json').write_text(json.dumps(trips, ensure_ascii=False))
    return vault, kg


def test_lint_flags_hiring_source_in_chunks(tmp_path, capsys):
    # .chunks.json references a privacy-excluded Hiring note → ERROR, exit 1.
    vault, kg = _setup_kg(
        tmp_path,
        chunk_sources=[
            'Resources/Knowledge/normal-note.md',
            'Areas/Team Management/Hiring/candidate-interview.md',
        ],
    )
    with pytest.raises(SystemExit) as exc:
        run_lint(_args(vault, kg), {})
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert 'privacy leak in .chunks.json' in out
    assert 'Hiring' in out


def test_lint_flags_excluded_source_in_triplets(tmp_path, capsys):
    # Clean chunks, but a triplet _source_file is excluded → still ERROR, exit 1.
    vault, kg = _setup_kg(
        tmp_path,
        chunk_sources=['Resources/Knowledge/normal-note.md'],
        triplet_sources=['Areas/Team Management/Performance/2026-Q1-review.md'],
    )
    with pytest.raises(SystemExit) as exc:
        run_lint(_args(vault, kg), {})
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert 'privacy leak in .all_triplets.json' in out


def test_lint_passes_on_clean_kg(tmp_path, capsys):
    # All sources are non-excluded → privacy gate OK, exit 0.
    vault, kg = _setup_kg(
        tmp_path,
        chunk_sources=[
            'Resources/Knowledge/normal-note.md',
            'Resources/Ideas/some-idea.md',
        ],
        triplet_sources=[
            'Resources/Knowledge/normal-note.md',
            'inferred',
        ],
    )
    with pytest.raises(SystemExit) as exc:
        run_lint(_args(vault, kg), {})
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert 'privacy leak gate (no excluded sources' in out
