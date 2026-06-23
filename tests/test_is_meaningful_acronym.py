"""Tests for is_meaningful short-acronym relaxation in entity_filter.

Covers the relaxed `len < 4` floor: genuine all-caps acronyms and curated
SHORT_ENTITY_ALLOWLIST members now survive, while short noise (lowercase
fragments, Korean stopword-length words) stays filtered. Also asserts no
regression for a pre-existing long meaningful entity and a slash-path noise
case.
"""
from src.knowledge_graph.entity_filter import (
    is_meaningful,
    SHORT_ENTITY_ALLOWLIST,
)


# ---------------------------------------------------------------------------
# Short acronyms now pass (the relaxation)
# ---------------------------------------------------------------------------
def test_acronym_ods_passes():
    assert is_meaningful('ODS') is True


def test_acronym_om_passes():
    assert is_meaningful('OM') is True


def test_acronym_bq_passes():
    assert is_meaningful('BQ') is True


def test_acronym_s3_passes():
    # all-caps alphanumeric pattern (not in allowlist, rescued by regex)
    assert is_meaningful('S3') is True


def test_acronym_gx_passes():
    assert is_meaningful('GX') is True


def test_every_allowlist_member_passes():
    # Defensive: each curated short acronym must survive the floor.
    for token in SHORT_ENTITY_ALLOWLIST:
        assert is_meaningful(token) is True, f"{token!r} should be meaningful"


# ---------------------------------------------------------------------------
# Short noise still rejected (the guardrail)
# ---------------------------------------------------------------------------
def test_lowercase_me_rejected():
    # lowercase, not an acronym, not in allowlist
    assert is_meaningful('me') is False


def test_single_char_rejected():
    assert is_meaningful('a') is False


def test_korean_jeonche_rejected():
    # '전체' — len 2, not all-caps Latin, not in allowlist
    assert is_meaningful('전체') is False


def test_korean_wonin_rejected():
    # '원인' — Korean stopword-length, must stay filtered
    assert is_meaningful('원인') is False


def test_lowercase_acronym_shape_rejected():
    # mixed/lowercase does NOT match the all-caps acronym pattern
    assert is_meaningful('ods') is False


def test_four_char_uppercase_not_via_acronym_path():
    # 4-char token bypasses the short-acronym branch entirely; it passes the
    # normal floor (sanity: relaxation did not break the >=4 path).
    assert is_meaningful('HTTP') is True


# ---------------------------------------------------------------------------
# No regression: pre-existing long meaningful entity + slash-path noise
# ---------------------------------------------------------------------------
def test_long_meaningful_entity_still_true():
    # A normal multi-word domain entity must remain meaningful.
    assert is_meaningful('OpenMetadata') is True
    assert is_meaningful('dp-lakehouse') is True


def test_slash_path_still_false():
    # slash rule → path-like noise stays rejected (documented BLOCK_PATTERNS).
    assert is_meaningful('Resources/Knowledge') is False
    assert is_meaningful('src/knowledge_graph') is False


def test_compound_with_acronym_not_loosened():
    # The relaxation only rescues the BARE acronym. A long noisy string that
    # merely contains an acronym must NOT slip through via the short-token path
    # (it is >=4 chars, so it takes the normal path; slash makes it noise).
    assert is_meaningful('ODS/grp_6') is False
