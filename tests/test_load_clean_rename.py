"""Tests for the approved-standardization rename applied inside
load_clean_graph_state (the single trusted graph-read point in main.py).

The integration bug these guard against: run_finalize applied the
.standardize_approved.json rename map only when building graph.json, so
run_synthesize / expand-nodes / absorb-query (which read triplets via
load_clean_graph_state) iterated RAW subject/object and never saw hub
consolidation — hubs stayed fragmented and too few entities qualified.

load_clean_graph_state now applies the rename map AFTER its fail-closed privacy
check, so every consumer reads consolidated + clean triplets. These tests pin:
- variant subject/object are rewritten to their canonical surface form;
- the rename is transitive (c->b, b->a  =>  c->a) via _resolve_rename_map;
- the privacy gate still fail-closes (SystemExit) EVEN with a rename file
  present, and renaming subject/object does not perturb the _source_file-based
  privacy decision;
- with NO .standardize_approved.json, triplets come back unchanged.

Uses pytest tmp dirs and the on-disk mini_vault fixture (its Hiring/ note is a
known privacy-excluded source) — same conventions as test_state_guard.py.
"""
import json
import os

import pytest

from src.knowledge_graph.main import load_clean_graph_state

FIXTURES = os.path.join(os.path.dirname(__file__), 'fixtures', 'mini_vault')


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _write_triplets(output_dir, triplets):
    (output_dir / '.all_triplets.json').write_text(
        json.dumps(triplets, ensure_ascii=False)
    )


def _write_approved(output_dir, merged):
    (output_dir / '.standardize_approved.json').write_text(
        json.dumps({'merged': merged}, ensure_ascii=False)
    )


# ---------------------------------------------------------------------------
# rename application
# ---------------------------------------------------------------------------
def test_rename_applied_to_subject_and_object(tmp_path):
    # variant appears once as a subject and once as an object; both rewrite.
    trips = [
        {'subject': 'ods_* 인제스천 DAG', 'predicate': 'runs_on', 'object': 'Composer',
         '_source_file': 'Resources/Knowledge/note-a.md'},
        {'subject': 'Airflow', 'predicate': 'schedules', 'object': 'ods_* 인제스천 DAG',
         '_source_file': 'Resources/Knowledge/note-b.md'},
    ]
    _write_triplets(tmp_path, trips)
    _write_approved(tmp_path, [{'a': 'ODS', 'b': 'ods_* 인제스천 DAG'}])

    out = load_clean_graph_state(tmp_path, FIXTURES)

    assert out[0]['subject'] == 'ODS'        # variant subject -> canonical
    assert out[1]['object'] == 'ODS'         # variant object  -> canonical
    assert out[0]['object'] == 'Composer'    # untouched terms stay as-is
    assert out[1]['subject'] == 'Airflow'
    # predicate is never rewritten
    assert out[0]['predicate'] == 'runs_on'


def test_rename_is_case_insensitive_on_lookup(tmp_path):
    # rename map keys are lowercased (b.lower()); a differently-cased variant
    # surface form must still resolve to the canonical.
    trips = [
        {'subject': 'HERMES Deployment', 'predicate': 'rel', 'object': 'X',
         '_source_file': 'Resources/Knowledge/note-a.md'},
    ]
    _write_triplets(tmp_path, trips)
    _write_approved(tmp_path, [{'a': 'Hermes', 'b': 'hermes deployment'}])

    out = load_clean_graph_state(tmp_path, FIXTURES)
    assert out[0]['subject'] == 'Hermes'


def test_rename_transitive_chain_c_to_b_to_a(tmp_path):
    # c -> b and b -> a must collapse c all the way to a in a single pass
    # (transitive closure via _resolve_rename_map).
    trips = [
        {'subject': 'variant_c', 'predicate': 'rel', 'object': 'variant_c',
         '_source_file': 'Resources/Knowledge/note-a.md'},
    ]
    _write_triplets(tmp_path, trips)
    _write_approved(tmp_path, [
        {'a': 'variant_b', 'b': 'variant_c'},   # c -> b
        {'a': 'Canonical_A', 'b': 'variant_b'},  # b -> a
    ])

    out = load_clean_graph_state(tmp_path, FIXTURES)
    # NOT the intermediate 'variant_b' — the terminal canonical.
    assert out[0]['subject'] == 'Canonical_A'
    assert out[0]['object'] == 'Canonical_A'


def test_rename_idempotent_already_canonical_unchanged(tmp_path):
    # A triplet already on the canonical surface form is left untouched.
    trips = [
        {'subject': 'ODS', 'predicate': 'rel', 'object': 'Composer',
         '_source_file': 'Resources/Knowledge/note-a.md'},
    ]
    _write_triplets(tmp_path, trips)
    _write_approved(tmp_path, [{'a': 'ODS', 'b': 'ods_* 인제스천 DAG'}])

    out = load_clean_graph_state(tmp_path, FIXTURES)
    assert out[0]['subject'] == 'ODS'
    assert out[0]['object'] == 'Composer'


# ---------------------------------------------------------------------------
# no approved file => unchanged
# ---------------------------------------------------------------------------
def test_no_approved_file_returns_triplets_unchanged(tmp_path):
    trips = [
        {'subject': 'ods_* 인제스천 DAG', 'predicate': 'rel', 'object': 'foo',
         '_source_file': 'Resources/Knowledge/note-a.md'},
    ]
    _write_triplets(tmp_path, trips)
    # NO .standardize_approved.json written.

    out = load_clean_graph_state(tmp_path, FIXTURES)
    assert out[0]['subject'] == 'ods_* 인제스천 DAG'  # verbatim, no rename
    assert out[0]['object'] == 'foo'
    assert len(out) == 1


# ---------------------------------------------------------------------------
# privacy gate stays first — EVEN with a rename file present
# ---------------------------------------------------------------------------
def test_privacy_failcloses_even_with_rename_file_present(tmp_path):
    # Hiring/ is a privacy-excluded prefix. A rename file existing must NOT
    # let an excluded-source triplet through — the privacy check runs FIRST.
    trips = [
        {'subject': 'ods_* 인제스천 DAG', 'predicate': 'rel', 'object': 'B',
         '_source_file': 'Areas/Team Management/Hiring/candidate-interview.md'},
    ]
    _write_triplets(tmp_path, trips)
    _write_approved(tmp_path, [{'a': 'ODS', 'b': 'ods_* 인제스천 DAG'}])

    with pytest.raises(SystemExit) as exc:
        load_clean_graph_state(tmp_path, FIXTURES)
    assert 'privacy' in str(exc.value)
    assert '1 triplets' in str(exc.value)


def test_rename_does_not_perturb_privacy_decision(tmp_path):
    # The variant we rename also happens to be the subject of an excluded
    # triplet; renaming subject/object must not change the _source_file-based
    # privacy verdict (still fail-closed on the excluded source).
    trips = [
        {'subject': 'clean', 'predicate': 'rel', 'object': 'clean2',
         '_source_file': 'Resources/Knowledge/normal-note.md'},
        {'subject': 'ods_* 인제스천 DAG', 'predicate': 'rel', 'object': 'Y',
         '_source_file': 'Areas/Team Management/Hiring/candidate-interview.md'},
    ]
    _write_triplets(tmp_path, trips)
    _write_approved(tmp_path, [{'a': 'ODS', 'b': 'ods_* 인제스천 DAG'}])

    with pytest.raises(SystemExit):
        load_clean_graph_state(tmp_path, FIXTURES)
