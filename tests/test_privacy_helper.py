"""Tests for the shared privacy/exclusion helpers in entity_filter."""
import os

from src.knowledge_graph.entity_filter import (
    is_excluded_source,
    note_has_kg_exclude,
)

FIXTURES = os.path.join(os.path.dirname(__file__), 'fixtures', 'mini_vault')


# ---------------------------------------------------------------------------
# is_excluded_source — path prefix gate
# ---------------------------------------------------------------------------

def test_hiring_is_excluded():
    assert is_excluded_source('Areas/Team Management/Hiring/x.md') is True


def test_performance_is_excluded():
    assert is_excluded_source('Areas/Team Management/Performance/2026-Q1-x.md') is True


def test_1on1_is_excluded():
    assert is_excluded_source('Areas/Team Management/1on1/x.md') is True


def test_members_is_not_excluded():
    # User decision: Members are kept in the graph.
    assert is_excluded_source('Areas/Team Management/Members/x.md') is False


def test_plain_knowledge_is_not_excluded():
    assert is_excluded_source('Resources/Knowledge/x.md') is False


def test_entities_synthesis_codekg_excluded():
    assert is_excluded_source('Resources/Knowledge/entities/x.md') is True
    assert is_excluded_source('Resources/Knowledge/synthesis/x.md') is True
    assert is_excluded_source('Resources/Knowledge/code-kg/x.md') is True


def test_empty_path_not_excluded():
    assert is_excluded_source('') is False


# ---------------------------------------------------------------------------
# note_has_kg_exclude — frontmatter-scoped, body-safe
# ---------------------------------------------------------------------------

def test_kg_exclude_true_in_frontmatter():
    p = os.path.join(FIXTURES, 'Resources/Knowledge/excluded-note.md')
    assert note_has_kg_exclude(p) is True


def test_normal_note_no_kg_exclude():
    p = os.path.join(FIXTURES, 'Resources/Knowledge/normal-note.md')
    assert note_has_kg_exclude(p) is False


def test_body_only_mention_does_not_trigger():
    # 'kg_exclude: true' appears only in the BODY, never in frontmatter.
    p = os.path.join(FIXTURES, 'Resources/Knowledge/body-mention-note.md')
    assert note_has_kg_exclude(p) is False


def test_missing_file_returns_false():
    p = os.path.join(FIXTURES, 'Resources/Knowledge/does-not-exist.md')
    assert note_has_kg_exclude(p) is False


def test_none_path_returns_false():
    assert note_has_kg_exclude(None) is False
