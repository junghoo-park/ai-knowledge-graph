"""Tests for the Phase 3 coverage-lever standardizer.

build_standardization_candidates(entities, triplets, config) -> {auto, review, hidden}
performs member->canonical PROJECTION (config-driven), NOT pairwise fuzzy merge.

Guards under test:
- Discriminator guard HARD-BLOCKS cross-version/ticket/step/trailing-int merges
  in BOTH the REVIEW band (never contains such a pair) and family projection
  (version_split families never project a discriminator-bearing member onto the
  bare canonical).
- AUTO exact-normalized equality collapses NFKC/case/whitespace variants.
- Family projection pulls surface forms onto a canonical; version variants are
  held back.
- Multi-family ambiguity is skipped.
- _resolve_rename_map computes the transitive closure (c->b->a resolves c->a).
"""
import re

import pytest

from src.knowledge_graph.entity_standardization import (
    build_standardization_candidates,
    _discriminators,
    _std_equality_key,
)
from src.knowledge_graph.main import _resolve_rename_map


# --- config fixture (mirrors config.toml [standardization]) -----------------

FAMILY_CONFIG = {
    "standardization": {
        "review_threshold": 88,
        "families": [
            {"canonical": "Composer", "match": r"(?i)\bcomposer\b", "version_split": True},
            {"canonical": "ODS", "match": r"(?i)\bods\b|ods_", "version_split": True},
            {"canonical": "OpenMetadata", "match": r"(?i)openmetadata|\bOM\b", "version_split": True},
            {"canonical": "Airflow", "match": r"(?i)\bairflow\b", "version_split": True},
            {"canonical": "Iceberg", "match": r"(?i)\biceberg\b", "version_split": True},
            {"canonical": "BigQuery", "match": r"(?i)\bbigquery\b|\bBQ\b", "version_split": True},
            {"canonical": "Flink", "match": r"(?i)\bflink\b", "version_split": True},
            {"canonical": "Hermes", "match": r"(?i)\bhermes\b", "version_split": True},
        ],
    }
}


def _triplets_for(entities):
    """Build minimal SPO triplets so each entity appears with a source file.

    Each entity gets its own source file so source-count style downstream logic
    has something to chew on; the standardizer itself only needs subject/object.
    """
    trips = []
    for i, e in enumerate(entities):
        trips.append({
            "subject": e,
            "predicate": "rel",
            "object": f"obj-{i}-xyz",   # >=4 chars, unique, non-colliding
            "_source_file": f"Resources/Knowledge/note-{i}.md",
        })
    return trips


def _auto_pairs(result):
    return {(p["a"], p["b"]) for p in result["auto"]}


def _review_pairs(result):
    out = set()
    for p in result["review"]:
        out.add((p["a"], p["b"]))
        out.add((p["b"], p["a"]))  # order-insensitive membership check
    return out


# --- discriminator extractor -------------------------------------------------

def test_discriminators_extracts_each_kind():
    assert "DPD-12341" in _discriminators("DPD-12341 ods parse defer")
    assert "1.12.8" in _discriminators("OpenMetadata 1.12.8")
    assert any(d.startswith("step") for d in _discriminators("step 3 deploy"))
    assert "2" in _discriminators("Composer 2")


def test_discriminators_empty_for_bare_word():
    assert _discriminators("Composer") == frozenset()
    assert _discriminators("BigQuery") == frozenset()


# --- discriminator guard HARD-BLOCKS ----------------------------------------

@pytest.mark.parametrize("a,b", [
    ("DPD-12341 ods defer", "DPD-12345 langfuse upgrade"),
    ("OpenMetadata 1.12.8", "OpenMetadata 1.12.9"),
    ("ingestion step3", "ingestion step5"),
    ("Composer 1", "Composer 2"),
])
def test_discriminator_guard_blocks_review_and_family(a, b):
    """Differing discriminators must NEVER appear as a REVIEW pair, and a
    version_split family must NOT project either onto the bare canonical."""
    ents = [a, b]
    res = build_standardization_candidates(ents, _triplets_for(ents), FAMILY_CONFIG)
    rp = _review_pairs(res)
    assert (a, b) not in rp and (b, a) not in rp, f"REVIEW leaked cross-discriminator pair {a!r}/{b!r}"

    # family projection: neither side collapses to a bare canonical because both
    # carry a discriminator and the matching family is version_split=True.
    ap = _auto_pairs(res)
    for variant in (a, b):
        for canonical in ("Composer", "OpenMetadata", "ODS"):
            assert (canonical, variant) not in ap, (
                f"family projected discriminator-bearing {variant!r} -> {canonical!r}"
            )


def test_version_pair_not_in_same_group_even_if_fuzzy_close():
    # 1.12.8 vs 1.12.9 are 1 char apart -> would pass a naive fuzzy gate.
    ents = ["OpenMetadata 1.12.8", "OpenMetadata 1.12.9"]
    res = build_standardization_candidates(ents, _triplets_for(ents), FAMILY_CONFIG)
    assert all(
        not (p["a"].endswith("1.12.8") and p["b"].endswith("1.12.9"))
        and not (p["a"].endswith("1.12.9") and p["b"].endswith("1.12.8"))
        for p in res["review"]
    )


# --- AUTO exact-normalized equality -----------------------------------------

def test_auto_exact_normalized_equality_collapses_case_and_space():
    ents = ["BigQuery", "big query", "BIGQUERY"]
    res = build_standardization_candidates(ents, _triplets_for(ents), FAMILY_CONFIG)
    # All three normalize identically under the equality key -> one canonical.
    norms = {_std_equality_key(e) for e in ents}
    assert len(norms) == 1, "fixture broken: variants must share equality key"

    # Collect the canonical that the exact-equality band chose.
    eq_pairs = [p for p in res["auto"] if p["reason"] == "exact-normalized-equality"]
    canonicals = {p["a"] for p in eq_pairs}
    assert len(canonicals) == 1, f"expected single canonical, got {canonicals}"
    canonical = canonicals.pop()
    variants = {p["b"] for p in eq_pairs}
    # canonical never appears as its own variant; the other two are variants.
    assert canonical not in variants
    assert variants == (set(ents) - {canonical})


# --- family projection -------------------------------------------------------

def test_family_projection_basic():
    ents = ["dp-dev-composer"]
    res = build_standardization_candidates(ents, _triplets_for(ents), FAMILY_CONFIG)
    assert ("Composer", "dp-dev-composer") in _auto_pairs(res)


def test_family_projection_om_embedded_airflow_single_family_wins_or_skips():
    """'OpenMetadata 내장 Airflow' matches BOTH OpenMetadata and Airflow regexes
    -> ambiguous -> skipped (not projected to either)."""
    ent = "OpenMetadata 내장 Airflow KubernetesExecutor worker"
    res = build_standardization_candidates([ent], _triplets_for([ent]), FAMILY_CONFIG)
    ap = _auto_pairs(res)
    assert ("OpenMetadata", ent) not in ap
    assert ("Airflow", ent) not in ap


def test_family_version_not_projected_to_bare_canonical():
    # composer-1.20.8 carries a semver discriminator -> version_split holds it back.
    ent = "composer-1.20.8"
    res = build_standardization_candidates([ent], _triplets_for([ent]), FAMILY_CONFIG)
    assert ("Composer", ent) not in _auto_pairs(res)


def test_family_canonical_not_emitted_as_self_variant():
    ents = ["Composer", "dp-dev-composer"]
    res = build_standardization_candidates(ents, _triplets_for(ents), FAMILY_CONFIG)
    ap = _auto_pairs(res)
    assert ("Composer", "Composer") not in ap
    assert ("Composer", "dp-dev-composer") in ap


# --- multi-family ambiguity --------------------------------------------------

def test_multi_family_ambiguity_skipped():
    # contains both 'airflow' and 'bigquery' -> matches 2 families -> skipped.
    ent = "BigQuery, PostgreSQL, Airflow"
    res = build_standardization_candidates([ent], _triplets_for([ent]), FAMILY_CONFIG)
    ap = _auto_pairs(res)
    assert ("Airflow", ent) not in ap
    assert ("BigQuery", ent) not in ap


# --- transitive closure ------------------------------------------------------

def test_resolve_rename_map_transitive_chain():
    # keys are lowercased variants; values are canonical surface forms.
    raw = {"c": "b", "b": "a"}
    resolved = _resolve_rename_map(raw)
    assert resolved["c"] == "a"
    assert resolved["b"] == "a"


def test_resolve_rename_map_cycle_safe():
    # a->b->a cycle must terminate without infinite loop.
    raw = {"a": "B", "b": "A"}
    resolved = _resolve_rename_map(raw)
    # both keys resolve to *some* terminal without hanging; just assert it returns.
    assert set(resolved.keys()) == {"a", "b"}


def test_resolve_rename_map_realistic_three_hop():
    raw = {
        "dp-dev-composer": "Composer",
        "운영계 composer": "dp-dev-composer",
        "x-composer": "운영계 composer",
    }
    resolved = _resolve_rename_map(raw)
    assert resolved["x-composer"] == "Composer"
    assert resolved["운영계 composer"] == "Composer"


# --- no-garbage smoke --------------------------------------------------------

def test_generic_stopword_entities_dropped():
    ents = ["전체", "원인", "결정", "단계", "Composer", "dp-dev-composer"]
    res = build_standardization_candidates(ents, _triplets_for(ents), FAMILY_CONFIG)
    all_surface = {p["a"] for p in res["auto"]} | {p["b"] for p in res["auto"]}
    all_surface |= {p["a"] for p in res["review"]} | {p["b"] for p in res["review"]}
    assert not ({"전체", "원인", "결정", "단계"} & all_surface), (
        "generic stopword leaked into candidates"
    )
