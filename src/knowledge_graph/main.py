"""
Knowledge Graph Generator and Visualizer main module.
"""
import argparse
import json
import os
import sys

# Add the parent directory to the Python path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.knowledge_graph.config import load_config
from src.knowledge_graph.llm import extract_json_from_text
from src.knowledge_graph.visualization import visualize_knowledge_graph, sample_data_visualization
from src.knowledge_graph.text_utils import chunk_text
from src.knowledge_graph.entity_standardization import infer_relationships, limit_predicate_length
from src.knowledge_graph.entity_filter import (
    is_meaningful,
    passes_synthesize_filter,
    _is_user_edited,
    compute_trust_score,
    extract_latest_source_date,
    detect_superseded,
    is_excluded_source,
    note_has_kg_exclude,
    EXCLUDE_DIR_PREFIXES,
)
from src.knowledge_graph.graphify_bridge import GraphifyBridge
from src.knowledge_graph.canonical_id import slugify, AliasIndex
from src.knowledge_graph.prompts import prompt_factory


# ---------------------------------------------------------------------------
# Vault scan scope (module-level so prep / post-extract / synthesize share it)
# ---------------------------------------------------------------------------
WATCH_DIRS = ['Resources/Knowledge', 'Resources/Ideas', 'Areas/Team Management']
# Single source of truth lives in entity_filter.EXCLUDE_DIR_PREFIXES. EXCLUDE_DIRS
# is kept as a module alias so existing consumers (e.g. run_lint coverage check)
# keep working without duplicating the prefix list.
EXCLUDE_DIRS = set(EXCLUDE_DIR_PREFIXES)


def _chunk_id(rel: str, i: int) -> str:
    """Stable, content-addressed chunk id for source-relative path + per-file index.

    Deterministic for a given (rel, i); changes if either differs. Replaces the
    old positional `chunk_{global_idx:04d}` scheme so chunk ids do not drift when
    unrelated files are added/removed/reordered.
    """
    import hashlib
    return 'chunk_' + hashlib.md5(f"{rel}\x00{i}".encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Fail-closed graph-state invariants (code-level preconditions, not SKILL docs)
# ---------------------------------------------------------------------------
# Codex HIGH: post-extract/finalize/synthesize/inject-links/suggest-links/
# absorb-query/expand-nodes used to trust whatever .all_triplets.json / .spo/
# happened to be on disk. A partial extract (.spo subset of .chunks) silently
# finalized an incomplete graph, and a triplet sourced from an excluded/
# kg_exclude note silently leaked into user-facing entity pages. These two
# guards turn both into hard refusals before any consumer proceeds.

def assert_chunk_spo_parity(output_dir):
    """Refuse to proceed unless .spo chunk set == .chunks.json chunk set.

    A mismatch means the extraction step did not produce exactly one SPO file
    per planned chunk (partial / stale extract). Finalizing on top of that mints
    an incomplete graph, so we exit rather than silently emit it.
    """
    from pathlib import Path
    output_dir = Path(output_dir)
    chunks = json.loads((output_dir / '.chunks.json').read_text())['chunks']
    chunk_ids = {c['chunk_id'] for c in chunks}
    spo_ids = {f.stem for f in (output_dir / '.spo').glob('chunk_*.json')}
    missing, extra = chunk_ids - spo_ids, spo_ids - chunk_ids
    if missing or extra:
        sys.exit(
            f"[invariant] .spo != .chunks (missing={len(missing)} extra={len(extra)}). "
            "Re-run EXTRACT; do not finalize a partial graph."
        )


def load_clean_graph_state(output_dir, vault):
    """Load .all_triplets.json, FAIL CLOSED if any triplet comes from an
    excluded/kg_exclude source.

    This is the single trusted entry point for reading the graph triplets in
    every user-facing consumer (finalize/synthesize/expand-nodes/absorb-query).
    prep already excludes these sources, so a hit here is a REGRESSION, not a
    routine condition — we exit instead of silently filtering, so the leak is
    surfaced and fixed at its source rather than papered over downstream.
    """
    from pathlib import Path
    output_dir = Path(output_dir)
    vault = Path(vault)
    trips = json.loads((output_dir / '.all_triplets.json').read_text())
    bad = [
        t for t in trips
        if is_excluded_source(t.get('_source_file', ''))
        or note_has_kg_exclude(vault / (t.get('_source_file') or 'x'))
    ]
    if bad:
        srcs = sorted({t.get('_source_file', '') for t in bad})[:5]
        sys.exit(
            f"[privacy] {len(bad)} triplets from EXCLUDED sources in graph "
            f"(e.g. {srcs}). Rebuild from prep — do not emit."
        )

    # Apply the approved standardization rename map (transitive-closure-safe) so
    # every consumer reads CONSOLIDATED triplets from this single trusted point.
    # Without this, hub consolidation (e.g. "ods_* 인제스천 DAG" -> "ODS") only
    # reached graph.json (finalize) and never the synthesize/expand/absorb
    # eligibility gates, leaving hubs fragmented. Renaming subject/object does
    # NOT touch _source_file, so it cannot affect the privacy check above — that
    # is why the privacy gate stays FIRST and unchanged.
    approved_path = output_dir / '.standardize_approved.json'
    if approved_path.exists():
        approved = json.loads(approved_path.read_text())
        rename_map = {}
        for pair in approved.get('merged', []):
            rename_map[pair['b'].lower()] = pair['a']
        rename_map = _resolve_rename_map(rename_map)
        for t in trips:
            t['subject'] = rename_map.get(t['subject'].lower(), t['subject'])
            t['object'] = rename_map.get(t['object'].lower(), t['object'])

    return trips


def _resolve_rename_map(raw_map, max_iters=10):
    """Resolve a {variant_lower: canonical} map to its transitive closure.

    The standardization auto band can chain (b->a, c->b); applying the map once
    would leave c pointing at b instead of the terminal canonical a. Follow each
    value to a fixpoint (cycle-capped) so every key maps to its terminal
    canonical in a single pass.

    Keys are lowercased variant surface forms; values are canonical surface
    forms (original case). Lookups chain on value.lower().
    """
    resolved = {}
    for key, val in raw_map.items():
        seen = {key}
        terminal = val
        for _ in range(max_iters):
            nxt = raw_map.get(terminal.lower())
            if nxt is None or nxt == terminal:
                break
            if nxt.lower() in seen:
                print(f"[standardize] rename cycle detected at '{terminal}' -> '{nxt}'; stopping")
                break
            seen.add(nxt.lower())
            terminal = nxt
        else:
            print(f"[standardize] rename chain exceeded {max_iters} hops from '{key}'; using '{terminal}'")
        resolved[key] = terminal
    return resolved


def process_with_llm(config, input_text, debug=False):
    """
    Process input text with LLM to extract triples.
    Disabled in harness-integration branch — use --mode prep/post-extract/finalize instead.
    """
    from src.knowledge_graph.llm import call_llm  # will raise RuntimeError
    call_llm()


def process_text_in_chunks(config, full_text, debug=False):
    """
    Process a large text by breaking it into chunks with overlap,
    and then processing each chunk separately.
    DISABLED in harness-integration branch.
    """
    raise RuntimeError(
        "process_text_in_chunks() is disabled in harness-integration. "
        "Use '--mode prep/post-extract/finalize' instead."
    )


def get_unique_entities(triples):
    """Get the set of unique entities from the triples."""
    entities = set()
    for triple in triples:
        if not isinstance(triple, dict):
            continue
        if "subject" in triple:
            entities.add(triple["subject"])
        if "object" in triple:
            entities.add(triple["object"])
    return entities


# ---------------------------------------------------------------------------
# Harness mode: prep
# ---------------------------------------------------------------------------

def run_prep(args, config):
    """청킹 + manifest 생성. LLM 호출 없음."""
    import hashlib
    from pathlib import Path

    import shutil

    input_path = Path(args.input)
    output_dir = Path(args.output_dir or (str(input_path) + '/.kg'))
    output_dir.mkdir(parents=True, exist_ok=True)
    spo_dir = output_dir / '.spo'
    spo_dir.mkdir(exist_ok=True)

    # Clear stale per-chunk SPO state so a previous run's extractions cannot
    # survive into this build (the chunk-id scheme changed and incremental
    # drift was the root bug — always start from a clean .spo/).
    cleared_spo = 0
    for old in spo_dir.glob('chunk_*.json'):
        try:
            old.unlink()
            cleared_spo += 1
        except OSError:
            pass

    # Delete the orphan .spo_input/ dir entirely if present (verified: zero
    # source references anywhere — leftover state from an earlier pipeline).
    spo_input_dir = output_dir / '.spo_input'
    if spo_input_dir.is_dir():
        shutil.rmtree(spo_input_dir, ignore_errors=True)
        print("[prep] removed orphan .spo_input/")
    if cleared_spo:
        print(f"[prep] cleared {cleared_spo} stale .spo/chunk_*.json")

    # DEFER --update: incremental drift was the root bug; a full build over ~65
    # notes is cheap. Keep the flag accepted but always do a FULL build.
    if args.update:
        print("[prep] NOTE: --update (incremental) is deferred — doing a FULL build anyway.")
    force_full = True

    manifest_path = output_dir / '.source_manifest.json'
    old_manifest = {}
    if args.update and not force_full and manifest_path.exists():
        old_manifest = json.loads(manifest_path.read_text())

    # vault prose 전용: Resources/Knowledge/, Resources/Ideas/, Areas/Team Management/ 하위 .md만
    # 제외 규칙(단일 진실): entity_filter.is_excluded_source (경로 prefix, privacy 포함)
    #                    + note_has_kg_exclude (frontmatter kg_exclude: true).
    # Privacy dir(Hiring/Performance/1on1)는 kg_exclude가 없으므로 prefix 게이트가 유일한 차단선 → fail-closed.
    md_files = []
    excluded_count = 0
    for d in WATCH_DIRS:
        p = input_path / d
        if not p.exists():
            continue
        for f in p.rglob('*.md'):
            rel = f.relative_to(input_path).as_posix()
            if is_excluded_source(rel) or note_has_kg_exclude(input_path / rel):
                excluded_count += 1
                continue
            md_files.append(f)
    if excluded_count:
        print(f"[prep] excluded {excluded_count} files (privacy prefix or kg_exclude: true)")

    # manifest 생성
    new_manifest = {}
    for f in md_files:
        rel = f.relative_to(input_path).as_posix()
        sha = hashlib.md5(f.read_bytes()).hexdigest()[:8]
        new_manifest[rel] = {'mtime': f.stat().st_mtime, 'sha': sha}

    # diff 계산
    added = [k for k in new_manifest if k not in old_manifest]
    modified = [k for k in new_manifest if k in old_manifest and new_manifest[k]['sha'] != old_manifest[k]['sha']]
    deleted = [k for k in old_manifest if k not in new_manifest]

    if args.update and not force_full:
        to_process = added + modified
        print(f"[prep] added={len(added)} modified={len(modified)} deleted={len(deleted)}")
    else:
        # Always-full build (incremental deferred).
        to_process = list(new_manifest.keys())
        deleted = []
        print(f"[prep] full build: {len(to_process)} files")

    if not to_process:
        print("[prep] 변경 파일 없음. 종료.")
        manifest_path.write_text(json.dumps(new_manifest, ensure_ascii=False, indent=2))
        return

    chunk_size = config.get('chunking', {}).get('chunk_size', 1500)
    overlap = config.get('chunking', {}).get('overlap', 150)

    all_chunks = []
    for rel in to_process:
        f = input_path / rel
        text = f.read_text(encoding='utf-8', errors='ignore')
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                'chunk_id': _chunk_id(rel, i),
                'source_file': rel,
                'chunk_index': i,
                'text': chunk
            })

    chunks_out = {'chunks': all_chunks, 'deleted_files': deleted}
    (output_dir / '.chunks.json').write_text(json.dumps(chunks_out, ensure_ascii=False, indent=2))
    manifest_path.write_text(json.dumps(new_manifest, ensure_ascii=False, indent=2))
    (output_dir / '.last_started').touch()
    print(f"[prep] {len(all_chunks)}개 청크 생성 → {output_dir}/.chunks.json")


# ---------------------------------------------------------------------------
# Harness mode: post-extract
# ---------------------------------------------------------------------------

def run_post_extract(args, config):
    """SPO chunk 결과 수집 + rapidfuzz standardize + infer_input 생성."""
    from pathlib import Path
    output_dir = Path(args.output_dir)
    spo_dir = output_dir / '.spo'

    # Fail-closed: refuse to assemble triplets unless EXTRACT produced exactly
    # one SPO file per planned chunk. A partial .spo set would silently yield a
    # truncated graph downstream.
    assert_chunk_spo_parity(output_dir)

    # chunk_*.json 수집
    spo_files = sorted(spo_dir.glob('chunk_*.json'))
    all_triplets = []
    failed = []
    for f in spo_files:
        try:
            data = json.loads(f.read_text())
            triplets = data.get('triplets', [])
            for t in triplets:
                t['_source_file'] = data.get('source_file', '')
            all_triplets.extend(triplets)
        except Exception:
            failed.append(f.name)

    total = len(spo_files)
    if total > 0 and len(failed) / total > 0.5:
        print(f"[post-extract] ERROR: 실패율 {len(failed)}/{total} > 50%. 재실행 필요.")
        return
    if failed:
        print(f"[post-extract] 경고: {len(failed)}개 chunk 실패 (partial 그래프)")

    # Standardization (coverage lever): member->canonical PROJECTION.
    # Replaces the old fuzz.partial_ratio O(n^2) pairwise scan (garbage-producing
    # AND inert). build_standardization_candidates returns auto/review/hidden:
    #   - auto   -> .standardize_approved.json {"merged":[...]}  (APPLIED on finalize)
    #   - all 3  -> .standardize_candidates.json                 (audit + human review)
    # Deferred --update means every run is a full rebuild with backups, so
    # auto-applying the auto band is safe; the candidates file records all bands
    # (incl. provenance reasons) for audit and SKILL human-review of `review`.
    try:
        from src.knowledge_graph.entity_standardization import build_standardization_candidates

        entities = list(set(
            [t['subject'] for t in all_triplets] + [t['object'] for t in all_triplets]
        ))
        bands = build_standardization_candidates(entities, all_triplets, config)

        approved = {'merged': [{'a': p['a'], 'b': p['b']} for p in bands['auto']]}
        (output_dir / '.standardize_approved.json').write_text(
            json.dumps(approved, ensure_ascii=False, indent=2)
        )
        (output_dir / '.standardize_candidates.json').write_text(
            json.dumps(bands, ensure_ascii=False, indent=2)
        )
        print(
            f"[post-extract] standardize: auto={len(bands['auto'])} "
            f"review={len(bands['review'])} (auto applied on finalize)"
        )
    except ImportError:
        print("[post-extract] rapidfuzz 미설치. standardization 건너뜀.")

    # infer_input.json 생성 (inference subagent용)
    nodes = list(set(
        [t['subject'] for t in all_triplets] + [t['object'] for t in all_triplets]
    ))
    edges = [{'source': t['subject'], 'target': t['object'], 'predicate': t['predicate']}
             for t in all_triplets]
    infer_input = {'nodes': nodes, 'edges': edges[:500]}  # 500 edge limit for context
    (output_dir / '.infer_input.json').write_text(
        json.dumps(infer_input, ensure_ascii=False, indent=2)
    )
    print(f"[post-extract] infer_input: {len(nodes)} nodes, {len(edges)} edges")

    # Belt-and-suspenders privacy gate: prep should already exclude these
    # sources, so if any triplet here is from an excluded/kg_exclude note it is
    # a REGRESSION — fail closed before persisting a leaky .all_triplets.json.
    # (vault path needed for the frontmatter kg_exclude check; prefix check works
    # even without it.)
    vault = Path(args.input) if getattr(args, 'input', None) else None
    bad = [
        t for t in all_triplets
        if is_excluded_source(t.get('_source_file', ''))
        or (vault is not None and note_has_kg_exclude(vault / (t.get('_source_file') or 'x')))
    ]
    if bad:
        srcs = sorted({t.get('_source_file', '') for t in bad})[:5]
        sys.exit(
            f"[privacy] post-extract: {len(bad)} triplets from EXCLUDED sources "
            f"(e.g. {srcs}). prep should have excluded these — regression. "
            "Re-run prep; do not persist a leaky graph."
        )

    # triplets 임시 저장
    (output_dir / '.all_triplets.json').write_text(
        json.dumps(all_triplets, ensure_ascii=False, indent=2)
    )
    (output_dir / '.failed_chunks.json').write_text(json.dumps(failed))


# ---------------------------------------------------------------------------
# Harness mode: finalize
# ---------------------------------------------------------------------------

def _write_graphify_sidecar(kg_dir, all_triplets, config):
    """ai-kg 트리플 중 graphify 노드 레이블과 매칭되는 것을 sidecar로 저장."""
    from pathlib import Path
    graphify_graph_paths = config.get("graphify", {}).get("graph_json_paths", [])
    if not graphify_graph_paths:
        return

    sidecar = []
    for gpath in graphify_graph_paths:
        p = Path(gpath)
        if not p.exists():
            continue
        try:
            gdata = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        node_labels = {n.get("label", "").lower() for n in gdata.get("nodes", [])}
        matched = [
            t for t in all_triplets
            if t.get("subject", "").lower() in node_labels
            or t.get("object", "").lower() in node_labels
        ]
        sidecar.append({"graphify_graph": str(p), "matched_triplets": matched})

    if sidecar:
        out = Path(kg_dir) / "graphify_sidecar.json"
        out.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[finalize] graphify sidecar: {sum(len(s['matched_triplets']) for s in sidecar)}개 트리플 → {out}")


def run_finalize(args, config):
    """inferred_edges 머지 + deleted 노드 제거 + 시각화."""
    from pathlib import Path
    output_dir = Path(args.output_dir)

    # Fail-closed privacy precondition: never finalize a graph that contains a
    # triplet from an excluded/kg_exclude source. (post-extract already asserts
    # .spo/.chunks parity, so the privacy load is the load-bearing guard here.)
    vault = Path(args.input) if getattr(args, 'input', None) else output_dir.parent
    # load_clean_graph_state now applies the approved standardization rename map
    # (transitive-closure-safe) at the single trusted read point, so the
    # triplets returned here are ALREADY consolidated. The previously separate
    # rename block here was removed to avoid a redundant second pass; graph.json
    # node/edge counts are unchanged (renames applied exactly once).
    all_triplets = load_clean_graph_state(output_dir, vault)

    # inferred edges 추가
    inferred_path = output_dir / '.inferred_edges.json'
    if inferred_path.exists():
        inferred = json.loads(inferred_path.read_text())
        for e in inferred.get('inferred_edges', []):
            all_triplets.append({
                'subject': e['source'], 'predicate': e['predicate'],
                'object': e['target'], 'confidence': 'INFERRED',
                '_source_file': 'inferred'
            })

    # deleted 파일 노드 제거
    chunks_path = output_dir / '.chunks.json'
    if chunks_path.exists():
        chunks_data = json.loads(chunks_path.read_text())
        deleted_files = set(chunks_data.get('deleted_files', []))
        if deleted_files:
            before = len(all_triplets)
            all_triplets = [t for t in all_triplets if t.get('_source_file') not in deleted_files]
            print(f"[finalize] deleted {before - len(all_triplets)} triplets from {len(deleted_files)} deleted files")

    failed_chunks_path = output_dir / '.failed_chunks.json'
    failed_chunks = json.loads(failed_chunks_path.read_text()) if failed_chunks_path.exists() else []
    partial = len(failed_chunks) > 0

    # 시각화 (기존 visualize_knowledge_graph 활용)
    output_html = str(output_dir / 'graph.html')
    graph_json_path = output_dir / 'graph.json'

    # triples를 기존 포맷으로 변환
    triples_clean = [{'subject': t['subject'], 'predicate': t['predicate'], 'object': t['object']}
                     for t in all_triplets]

    visualize_knowledge_graph(triples_clean, output_html)
    graph_json_path.write_text(json.dumps({'triplets': triples_clean}, ensure_ascii=False, indent=2))

    # KG_REPORT.md 생성
    nodes = set([t['subject'] for t in all_triplets] + [t['object'] for t in all_triplets])
    report_lines = [
        '# KG_REPORT',
        f'- nodes: {len(nodes)}',
        f'- triplets: {len(all_triplets)}',
        f'- partial: {partial}',
    ]
    if failed_chunks:
        report_lines.append(f'- failed_chunks: {failed_chunks}')
    (output_dir / 'KG_REPORT.md').write_text('\n'.join(report_lines))

    # last_success 마킹
    (output_dir / '.last_success').touch()

    print(f"[finalize] 완료: {len(nodes)} nodes, {len(all_triplets)} triplets")
    print(f"  → {output_html}")
    if partial:
        print(f"  ⚠ partial graph: {len(failed_chunks)} chunks failed")

    # graphify sidecar 작성 (config에 graph_json_paths 설정 시)
    _write_graphify_sidecar(output_dir, all_triplets, config)


# ---------------------------------------------------------------------------
# Harness mode: inject-links
# ---------------------------------------------------------------------------

def run_inject_links(args, config):
    """all_triplets 기반 Obsidian wikilink 역주입.

    공유 엔티티 수 >= threshold인 노트 쌍에 대해 각 노트 하단에
    <!-- ai-kg-links-start/end --> 마커로 묶인 ## Related (ai-kg) 섹션을 추가/갱신.
    """
    from pathlib import Path
    from collections import defaultdict

    vault = Path(args.input)
    output_dir = Path(args.output_dir)

    # Fail-closed: an excluded/kg_exclude source must never surface as a shared
    # entity in an injected note's "Related" section either.
    all_triplets = load_clean_graph_state(output_dir, vault)

    # 파일별 엔티티 집합
    file_entities = defaultdict(set)
    for t in all_triplets:
        src = t.get('_source_file', '')
        if not src or src == 'inferred':
            continue
        subj = t.get('subject', '').strip()
        obj = t.get('object', '').strip()
        if subj:
            file_entities[src].add(subj)
        if obj:
            file_entities[src].add(obj)

    THRESHOLD = config.get('inject_links', {}).get('min_shared_entities', 5)
    MAX_LINKS = config.get('inject_links', {}).get('max_links_per_note', 10)
    INJECT_SCOPE = tuple(config.get('inject_links', {}).get('scope', [
        'Resources/Knowledge',
        'Areas/Team Management/Decisions', 'Resources/Ideas',
    ]))
    EXCLUDE_PREFIXES = tuple(config.get('inject_links', {}).get('exclude_prefixes', [
        '_ai-drafts/_generated', '.graphify', '.harness/knowledge',
    ]))

    def _read_note(rel_path: str) -> str:
        p = vault / rel_path
        if not p.exists():
            return ''
        try:
            return p.read_text(encoding='utf-8', errors='ignore')
        except Exception:
            return ''

    def _is_generated_or_excluded(rel_path: str) -> bool:
        # Privacy/exclusion via single source of truth: path-prefix gate (incl.
        # Hiring/Performance/1on1) + frontmatter-scoped kg_exclude. Replaces the
        # old body-substring 'kg_exclude: true' check (body false positives).
        if is_excluded_source(rel_path) or note_has_kg_exclude(vault / rel_path):
            return True
        # Generated-stub locations (config-driven) stay excluded from visible
        # graph side effects.
        if any(rel_path.startswith(prefix) for prefix in EXCLUDE_PREFIXES):
            return True
        # Keep the generated-stub session_source checks (these stubs may not sit
        # under EXCLUDE_PREFIXES but must never receive injected links).
        content = _read_note(rel_path)
        return (
            'session_source: "ai-kg expand-nodes"' in content
            or 'session_source: "graphify expand-nodes"' in content
        )

    # kg_entity_id frontmatter 여부 확인 (curated entity note 판별용; generated stubs are excluded above)
    def _has_kg_entity_id(rel_path: str) -> bool:
        return 'kg_entity_id:' in _read_note(rel_path)

    # scope 내 curated 파일만 포함; generated stubs are hidden from visible graph side effects
    files = sorted(
        f for f in file_entities.keys()
        if any(f.startswith(s) for s in INJECT_SCOPE)
        and not _is_generated_or_excluded(f)
    )
    related = defaultdict(list)

    for i, fa in enumerate(files):
        for fb in files[i + 1:]:
            shared = file_entities[fa] & file_entities[fb]
            if len(shared) >= THRESHOLD:
                related[fa].append((fb, len(shared), shared))
                related[fb].append((fa, len(shared), shared))

    MARKER_START = '<!-- ai-kg-links-start -->'
    MARKER_END = '<!-- ai-kg-links-end -->'

    injected = 0
    for rel_path, rels in sorted(related.items()):
        note_path = vault / rel_path
        if not note_path.exists():
            continue

        # kg_entity_id 있는 노트(graphify stub) 우선 — +1 보너스 스코어
        rels_sorted = sorted(
            rels,
            key=lambda x: (x[1] + (1 if _has_kg_entity_id(x[0]) else 0)),
            reverse=True
        )[:MAX_LINKS]

        link_lines = ['', MARKER_START, '## Related (ai-kg)', '']
        for related_file, count, shared in rels_sorted:
            note_name = Path(related_file).stem
            top_shared = sorted(shared, key=len)[:3]
            tags_str = ', '.join(f'`{e}`' for e in top_shared)
            link_lines.append(f'- [[{note_name}]] — {tags_str} ({count}개 공유)')
        link_lines += ['', MARKER_END]
        new_section = '\n'.join(link_lines)

        content = note_path.read_text(encoding='utf-8')

        if MARKER_START in content and MARKER_END in content:
            start_idx = content.index(MARKER_START)
            end_idx = content.index(MARKER_END) + len(MARKER_END)
            while start_idx > 0 and content[start_idx - 1] == '\n':
                start_idx -= 1
            content = content[:start_idx] + new_section
        else:
            content = content.rstrip('\n') + new_section

        note_path.write_text(content, encoding='utf-8')
        injected += 1

    total_pairs = sum(len(v) for v in related.values()) // 2
    print(f"[inject-links] {injected}개 노트에 wikilink 주입 완료")
    print(f"  공유 엔티티 threshold: {THRESHOLD}, 총 관계 쌍: {total_pairs}")


# ---------------------------------------------------------------------------
# Harness mode: expand-nodes
# ---------------------------------------------------------------------------

def run_expand_nodes(args, config):
    """Create generated stubs for leaf entities without corresponding notes.

    Default output is _ai-drafts/_generated/ai-kg/YYYY-MM-DD-{slug}.md with
    kg_exclude: true so generated nodes do not pollute the visible Obsidian
    graph. Related triplets(≥min_triplets) and source-note links are included.
    """
    import re
    from pathlib import Path
    from collections import defaultdict
    from datetime import date

    vault = Path(args.input)
    output_dir = Path(args.output_dir)
    draft_root = vault / '_ai-drafts'
    output_subdir = config.get('expand_nodes', {}).get('output_subdir', '_generated/ai-kg').strip('/')
    draft_dir = draft_root if output_subdir in ('', '.') else draft_root / output_subdir
    draft_dir.mkdir(parents=True, exist_ok=True)

    MARKER_START = '<!-- ai-kg-links-start -->'
    MARKER_END = '<!-- ai-kg-links-end -->'
    MIN_TRIPLETS = config.get('expand_nodes', {}).get('min_triplets', 2)
    today = date.today().strftime('%Y-%m-%d')

    # is_meaningful은 src.knowledge_graph.entity_filter에서 import (모듈 레벨)

    # 1. vault 전체 기존 노트 파일명 집합 (stem 기준, lower)
    existing_stems = {f.stem.lower() for f in vault.rglob('*.md')}

    # 2. all_triplets에서 entity 목록 + 출처 파일 수집 (fail-closed: 제외 소스 차단)
    all_triplets = load_clean_graph_state(output_dir, vault)

    entity_sources: dict[str, set[str]] = defaultdict(set)
    entity_triplets: dict[str, list[dict]] = defaultdict(list)
    for t in all_triplets:
        subj, obj = t.get('subject', '').strip(), t.get('object', '').strip()
        src = t.get('_source_file', '')
        if src and src != 'inferred':
            for e in [subj, obj]:
                if e:
                    entity_sources[e].add(src)
                    entity_triplets[e].append(t)

    # 3. 대응 노트 없는 의미 있는 entity = leaf
    leaf_refs: dict[str, set[str]] = {
        e: srcs for e, srcs in entity_sources.items()
        if is_meaningful(e)
        and e.lower() not in existing_stems
        and len(entity_triplets[e]) >= MIN_TRIPLETS
    }

    if not leaf_refs:
        print('[expand-nodes] 생성할 leaf 노트 없음.')
        return

    # 4. chunks.json에서 entity 언급 발췌 (원문 컨텍스트)
    chunk_entity_texts: dict[str, list[str]] = defaultdict(list)
    chunks_path = output_dir / '.chunks.json'
    if chunks_path.exists():
        chunks_data = json.loads(chunks_path.read_text())
        for chunk in chunks_data.get('chunks', []):
            text = chunk.get('text', '')
            for entity in leaf_refs:
                if entity in text:
                    # entity가 포함된 문장만 추출 (최대 2문장)
                    sentences = [s.strip() for s in re.split(r'[.。\n]+', text) if entity in s and len(s.strip()) > 10]
                    if sentences:
                        chunk_entity_texts[entity].extend(sentences[:2])

    def _slugify(name: str) -> str:
        slug = re.sub(r'[^\w\s\-가-힣]', '', name.lower())
        slug = re.sub(r'[\s]+', '-', slug.strip())
        return slug[:60]

    created = 0
    skipped = 0
    for entity, source_notes in sorted(leaf_refs.items()):
        triplets = entity_triplets.get(entity, [])
        if len(triplets) < MIN_TRIPLETS:
            skipped += 1
            continue

        slug = _slugify(entity)
        filepath = draft_dir / f'{today}-{slug}.md'
        if filepath.exists():
            skipped += 1
            continue

        # 관계 목록 + 출처 파일
        rel_lines = []
        source_files = set()
        for t in triplets[:20]:
            subj, pred, obj = t.get('subject', ''), t.get('predicate', ''), t.get('object', '')
            quote = t.get('source_quote', '')
            note_part = f' _(원문: "{quote[:80]}")_' if quote else ''
            if subj == entity:
                rel_lines.append(f'- `{entity}` → **{pred}** → [[{obj}]]{note_part}')
            else:
                rel_lines.append(f'- [[{subj}]] → **{pred}** → `{entity}`{note_part}')
            src = t.get('_source_file', '')
            if src and src != 'inferred':
                source_files.add(src)

        # 원문 발췌 (chunks 기반)
        excerpts = list(dict.fromkeys(chunk_entity_texts.get(entity, [])))[:3]  # 중복 제거, 최대 3
        excerpt_section = ''
        if excerpts:
            excerpt_lines = '\n'.join(f'> {s}' for s in excerpts)
            excerpt_section = f'\n## 원문 발췌\n\n{excerpt_lines}\n'

        # 출처 노트 (fail-closed: 제외 prefix 소스는 링크에서도 배제)
        all_sources = {s for s in (source_notes | source_files) if not is_excluded_source(s)}
        source_links = '\n'.join(f'- [[{Path(s).stem}]]' for s in sorted(all_sources)[:10])

        frontmatter = f"""---
title: {entity}
status: draft
category: architecture
date: {today}
session_source: "ai-kg expand-nodes"
tags: [ai-kg-generated]
kg_exclude: true
---"""
        body = f"""{excerpt_section}
## 관련 관계 (ai-kg 추출)

{chr(10).join(rel_lines)}

## 출처 노트

{source_links}
"""
        filepath.write_text(frontmatter + body, encoding='utf-8')
        created += 1

    print(f'[expand-nodes] {created}개 leaf 노트 생성 → {draft_dir.relative_to(vault)}')
    print(f'  min_triplets={MIN_TRIPLETS} 미달 또는 이미 존재: {skipped}개 건너뜀')
    if created > 0:
        print(f'\n[expand-nodes] 💡 LLM prose 요약 제안: --mode enrich-stubs-prep 후 /ai-kg --enrich-stubs 로 {created}개 stub에 ## 개요 추가 가능')


def run_enrich_stubs_prep(args, config):
    """expand-nodes 생성 stub 중 ## 개요 없는 항목을 .enrich_queue.json으로 추출.
    SKILL.md Step 9에서 이 파일을 읽어 subagent를 병렬 dispatch한다.
    """
    from pathlib import Path

    vault = Path(args.input)
    output_dir = Path(args.output_dir)
    draft_root = vault / '_ai-drafts'
    output_subdir = config.get('expand_nodes', {}).get('output_subdir', '_generated/ai-kg').strip('/')
    primary = draft_root if output_subdir in ('', '.') else draft_root / output_subdir
    stubs = []
    if primary.exists():
        stubs.extend(primary.rglob('*.md'))
    # legacy compatibility: old ai-kg stubs may live directly under _ai-drafts
    if draft_root.exists():
        stubs.extend(draft_root.glob('*.md'))

    queue = []
    for stub in sorted(set(stubs)):
        text = stub.read_text(encoding='utf-8')
        if 'session_source: "ai-kg expand-nodes"' not in text:
            continue
        if '## 개요' in text:
            continue  # 이미 enriched

        # title 추출
        title = stub.stem
        for line in text.split('\n'):
            if line.startswith('title:'):
                title = line.replace('title:', '').strip()
                break

        # 관련 관계 섹션 추출 (subagent context용)
        relations_section = ''
        if '## 관련 관계' in text:
            start = text.find('## 관련 관계')
            end = text.find('\n## ', start + 1)
            relations_section = (text[start:end] if end != -1 else text[start:]).strip()

        queue.append({
            'file': str(stub),
            'title': title,
            'relations': relations_section,
        })

    queue_path = output_dir / '.enrich_queue.json'
    queue_path.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[enrich-stubs-prep] {len(queue)}개 stub → {queue_path}')
    if not queue:
        print('  (모든 stub에 이미 ## 개요 있음)')


# ---------------------------------------------------------------------------
# Harness mode: suggest-links
# ---------------------------------------------------------------------------

def run_suggest_links(args, config):
    """Ideas 파일의 linked_to 필드에 KG 기반 후보 노트를 추천/적용한다."""
    import re
    import yaml
    from pathlib import Path
    from datetime import datetime, timezone
    from collections import defaultdict

    vault = Path(args.input)
    output_dir = Path(args.output_dir)

    # 가드: .all_triplets.json 없으면 종료
    triplets_path = output_dir / '.all_triplets.json'
    if not triplets_path.exists():
        print("KG가 빌드되지 않았습니다. 먼저 /ai-kg를 실행하세요.")
        sys.exit(1)

    all_triplets = json.loads(triplets_path.read_text(encoding='utf-8'))

    # approved standardization rename_map 로드 (있으면 동의어 정규화, transitive-closure-safe)
    rename_map = {}
    approved_path = output_dir / '.standardize_approved.json'
    if approved_path.exists():
        approved = json.loads(approved_path.read_text())
        for pair in approved.get('merged', []):
            rename_map[pair['b'].lower()] = pair['a']
        rename_map = _resolve_rename_map(rename_map)

    # --- 내부 헬퍼 ---

    def _read_frontmatter(text):
        """YAML frontmatter 파싱. (dict, body_str) 반환.
        닫힘 누락·파싱 실패·비-dict·주석만 있는 블록이면 (None, text) — 쓰면 원 frontmatter 가 사라진다."""
        if not text.startswith('---'):
            return {}, '\n' + text  # 새 블록의 닫는 '---' 와 본문 첫 줄이 붙지 않게
        end = text.find('\n---', 3)
        if end == -1:
            return None, text
        fm_raw = text[3:end].strip()
        body = text[end + 4:]  # '\n---' 이후
        try:
            fm = yaml.safe_load(fm_raw)
        except Exception:
            return None, text
        if fm is None and not fm_raw:
            fm = {}
        if not isinstance(fm, dict):
            return None, text
        return fm, body

    def _write_frontmatter(fm_dict, body):
        """frontmatter dict + body를 하나의 문자열로 직렬화."""
        fm_str = yaml.dump(fm_dict, allow_unicode=True, default_flow_style=False, sort_keys=False)
        return f'---\n{fm_str}---{body}'

    def _build_file_entity_index(triplets, rmap):
        """source_file → set of entities 인덱스 생성. rename_map으로 동의어 정규화."""
        idx = defaultdict(set)
        for t in triplets:
            src = t.get('_source_file', '')
            if not src or src == 'inferred':
                continue
            for field in ('subject', 'object'):
                raw = t.get(field, '').strip()
                if raw:
                    canonical = rmap.get(raw.lower(), raw)
                    idx[src].add(canonical)
        return dict(idx)

    def _collect_targets(target_path, vault_root):
        """target_path가 파일이면 [파일], 디렉토리면 하위 .md 전체."""
        p = Path(target_path)
        if not p.is_absolute():
            p = vault_root / p
        if p.is_file():
            return [p]
        if p.is_dir():
            return sorted(p.rglob('*.md'))
        # 상대경로 폴백
        rel = vault_root / target_path
        if rel.is_file():
            return [rel]
        if rel.is_dir():
            return sorted(rel.rglob('*.md'))
        return []

    def _kind_bonus(rel_path, suggest_links_cfg):
        """파일 경로 기반 kind bonus 반환."""
        kb = suggest_links_cfg.get('kind_bonus', {})
        if rel_path.startswith('Resources/Knowledge'):
            return kb.get('wiki_vault', 0.20)
        if rel_path.startswith('Resources/AI'):
            return kb.get('wiki_draft', 0.10)
        if rel_path.startswith('Areas/Team Management/Decisions'):
            return kb.get('decisions', 0.15)
        if rel_path.startswith('Resources/Ideas'):
            return kb.get('ideas', 0.00)
        return 0.0

    def _score_candidates(target_entities, file_entity_idx, vault_root, suggest_links_cfg, target_rel):
        """후보 노트를 점수화하여 상위 top_n 반환."""
        min_score = suggest_links_cfg.get('min_score', 0.15)
        top_n = suggest_links_cfg.get('top_n', 5)
        freshness_days = suggest_links_cfg.get('freshness_days', 90)
        include_ideas = suggest_links_cfg.get('include_ideas_as_candidates', False)
        now = datetime.now(timezone.utc).timestamp()

        results = []
        for rel_path, cand_entities in file_entity_idx.items():
            # 자기 자신 제외
            if rel_path == target_rel:
                continue
            # _generated/ · 제외 prefix(privacy 포함) · kg_exclude 제외
            if '_generated' in rel_path:
                continue
            if is_excluded_source(rel_path):
                continue
            cand_file = vault_root / rel_path
            # frontmatter-scoped kg_exclude (body false positives 방지)
            if note_has_kg_exclude(cand_file):
                continue
            # Ideas 후보 포함 여부
            if rel_path.startswith('Resources/Ideas') and not include_ideas:
                continue

            shared = target_entities & cand_entities
            union = target_entities | cand_entities
            if not union:
                continue

            jaccard = len(shared) / len(union)
            score = jaccard
            score += min(len(shared), 10) * 0.05
            score += _kind_bonus(rel_path, suggest_links_cfg)

            # freshness bonus
            if cand_file.exists():
                mtime = cand_file.stat().st_mtime
                age_days = (now - mtime) / 86400
                if age_days <= freshness_days:
                    score += 0.05

            if score < min_score:
                continue

            # title 추출
            title = cand_file.stem if cand_file.exists() else Path(rel_path).stem
            if cand_file.exists():
                try:
                    first_lines = cand_file.read_text(encoding='utf-8', errors='ignore')[:500]
                    for line in first_lines.split('\n'):
                        if line.startswith('title:'):
                            title = line.replace('title:', '').strip().strip('"\'')
                            break
                except Exception:
                    pass

            reason_parts = []
            if shared:
                reason_parts.append(f"공유 엔티티 {len(shared)}개")
            kb_val = _kind_bonus(rel_path, suggest_links_cfg)
            if kb_val > 0:
                reason_parts.append(f"{'Resources/Knowledge' if rel_path.startswith('Resources/Knowledge') else 'Resources/AI' if rel_path.startswith('Resources/AI') else 'Decisions'} 보너스")
            results.append((rel_path, score, shared, title, ', '.join(reason_parts)))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_n]

    def _fallback_target_entities(idea_path, triplets, fuzzy_threshold=80):
        """KG에 없는 신규 파일용: 본문 단어 vs triplet entity rapidfuzz 매칭."""
        try:
            from rapidfuzz import fuzz
        except ImportError:
            return set()
        try:
            text = idea_path.read_text(encoding='utf-8', errors='ignore')
        except Exception:
            return set()
        # frontmatter 제거 후 본문 단어 추출
        if text.startswith('---'):
            end = text.find('\n---', 3)
            if end != -1:
                text = text[end + 4:]
        words = set(re.findall(r'[\w가-힣]{3,}', text))
        all_entities = set()
        for t in triplets:
            for f in ('subject', 'object'):
                e = t.get(f, '').strip()
                if e:
                    all_entities.add(e)
        matched = set()
        for entity in all_entities:
            for word in words:
                if fuzz.partial_ratio(entity.lower(), word.lower()) >= fuzzy_threshold:
                    matched.add(entity)
                    break
        return matched

    def _update_linked_to(idea_path, suggestions, merge_mode, yes_mode):
        """frontmatter의 linked_to를 suggestions로 업데이트."""
        try:
            text = idea_path.read_text(encoding='utf-8', errors='ignore')
        except Exception as e:
            print(f"  [오류] {idea_path}: {e}")
            return False

        fm, body = _read_frontmatter(text)
        if fm is None:
            print(f"  [경고] {idea_path}: frontmatter 파싱 실패 — 데이터 손실 방지로 쓰지 않음", file=sys.stderr)
            return False
        existing = fm.get('linked_to', '')

        # 기존값 정규화
        if isinstance(existing, list):
            existing_list = [str(v) for v in existing if v]
        elif isinstance(existing, str) and existing.strip():
            existing_list = [existing.strip()]
        else:
            existing_list = []

        new_links = [f'[[{Path(s[0]).stem}]]' for s in suggestions]

        if existing_list and not merge_mode:
            print(f"  [skip] {idea_path.name}: linked_to에 값이 있습니다. --merge 플래그로 병합 가능.")
            return False

        if merge_mode:
            merged = list(dict.fromkeys(existing_list + new_links))
        else:
            merged = new_links

        # 확인 없이 적용하지 않을 때
        if not yes_mode:
            print(f"\n  변경 대상: {idea_path.relative_to(vault)}")
            print(f"  현재 linked_to: {existing_list or '(없음)'}")
            print(f"  새 linked_to: {merged}")
            answer = input("  적용하시겠습니까? (y/n): ").strip().lower()
            if answer != 'y':
                print("  건너뜀.")
                return False

        fm['linked_to'] = merged
        new_text = _write_frontmatter(fm, body)
        idea_path.write_text(new_text, encoding='utf-8')
        print(f"  [적용] {idea_path.relative_to(vault)}: linked_to = {merged}")
        return True

    # --- 메인 로직 ---

    suggest_links_cfg = config.get('suggest_links', {})

    # 파일 엔티티 인덱스 구성
    file_entity_idx = _build_file_entity_index(all_triplets, rename_map)

    # 대상 파일 수집
    targets = _collect_targets(args.target, vault)
    if not targets:
        print(f"[suggest-links] 대상 파일을 찾을 수 없습니다: {args.target}")
        sys.exit(1)

    results = []
    applied_count = 0

    for idea_path in targets:
        try:
            rel = idea_path.relative_to(vault).as_posix()
        except ValueError:
            rel = str(idea_path)

        # 이 파일의 엔티티 집합
        target_entities = file_entity_idx.get(rel)
        if not target_entities:
            # KG에 없는 신규 파일: fallback fuzzy 매칭
            target_entities = _fallback_target_entities(idea_path, all_triplets)

        if not target_entities:
            print(f"[suggest-links] {rel}: 엔티티 없음 (건너뜀)")
            results.append({
                'idea_path': rel,
                'target_entities': [],
                'suggestions': [],
                'applied': False,
            })
            continue

        # rename_map 적용
        target_entities = {rename_map.get(e.lower(), e) for e in target_entities}

        suggestions = _score_candidates(target_entities, file_entity_idx, vault, suggest_links_cfg, rel)

        if not suggestions:
            print(f"[suggest-links] {rel}: 후보 없음")
            results.append({
                'idea_path': rel,
                'target_entities': sorted(target_entities),
                'suggestions': [],
                'applied': False,
            })
            continue

        # 콘솔 출력
        print(f"\n[suggest-links] {rel}")
        print(f"  엔티티: {sorted(target_entities)[:5]}{'...' if len(target_entities) > 5 else ''}")
        print(f"  top-{len(suggestions)} 후보:")
        for i, (cand_rel, score, shared, title, reason) in enumerate(suggestions, 1):
            stem = Path(cand_rel).stem
            print(f"    {i}. [[{stem}]] ({title}) — score={score:.3f} | {reason}")
            print(f"       공유: {sorted(shared)[:3]}{'...' if len(shared) > 3 else ''}")

        applied = False
        if args.apply:
            applied = _update_linked_to(idea_path, suggestions, args.merge, args.yes)
            if applied:
                applied_count += 1

        results.append({
            'idea_path': rel,
            'target_entities': sorted(target_entities),
            'suggestions': [
                {
                    'rel_path': s[0],
                    'title': s[3],
                    'score': round(s[1], 4),
                    'shared_entities': sorted(s[2]),
                    'reason': s[4],
                }
                for s in suggestions
            ],
            'applied': applied,
        })

    # .suggested_links.json 저장
    output = {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'results': results,
    }
    out_path = output_dir / '.suggested_links.json'
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"\n[suggest-links] 완료: {len(results)}개 파일 처리, {applied_count}개 frontmatter 적용")
    print(f"  → {out_path}")


# ---------------------------------------------------------------------------
# Harness mode: synthesize
# ---------------------------------------------------------------------------

def run_synthesize(args, config):
    """all_triplets.json → Resources/Knowledge/entities/{slug}.md 생성 (SYNTHESIZE 스텝).

    - passes_synthesize_filter (min_sources=2, min_freq=3) 통과 엔티티만 처리
    - user_edited: true frontmatter 가진 파일은 skip
    - canary > 0: triplet_count desc 정렬 후 top-N만 처리
    - dry_run: 후보 목록만 출력, 파일 쓰기 없음
    """
    from pathlib import Path
    from collections import defaultdict
    from datetime import datetime, date

    vault = Path(args.input)
    output_dir = Path(args.output_dir)
    dry_run = bool(getattr(args, 'dry_run', False))
    canary = int(getattr(args, 'canary', 0) or 0)

    triplets_path = output_dir / '.all_triplets.json'
    if not triplets_path.exists():
        print(f"[synthesize] {triplets_path} 없음. 먼저 /ai-kg를 실행하세요.")
        return

    # Defense-in-depth: load via the fail-closed guard so no entity page is ever
    # minted from an excluded/kg_exclude source.
    all_triplets = load_clean_graph_state(output_dir, vault)

    # 1. entity_sources / entity_triplets 수집 (run_expand_nodes와 동일 패턴)
    entity_sources: dict[str, set[str]] = defaultdict(set)
    entity_triplets: dict[str, list[dict]] = defaultdict(list)
    for t in all_triplets:
        subj = (t.get('subject') or '').strip()
        obj = (t.get('object') or '').strip()
        src = t.get('_source_file', '')
        if src and src != 'inferred':
            for e in (subj, obj):
                if e:
                    entity_sources[e].add(src)
                    entity_triplets[e].append(t)

    synth_cfg = config.get('synthesize', {}) if isinstance(config, dict) else {}
    min_sources = synth_cfg.get('min_sources', 2)
    min_freq = synth_cfg.get('min_freq', 3)

    qualified = [
        e for e in entity_sources
        if passes_synthesize_filter(
            e,
            entity_sources[e],
            len(entity_triplets[e]),
            min_sources=min_sources,
            min_freq=min_freq,
        )
    ]

    qualified.sort(key=lambda e: len(entity_triplets[e]), reverse=True)
    if canary > 0:
        qualified = qualified[:canary]

    print(f"[synthesize] 후보 entity: {len(qualified)}개"
          f" (min_sources={min_sources}, min_freq={min_freq}, canary={canary}, dry_run={dry_run})")

    if dry_run:
        for i, e in enumerate(qualified, 1):
            n_src = len(entity_sources[e])
            n_trip = len(entity_triplets[e])
            print(f"  {i:3d}. {e}  (sources={n_src}, triplets={n_trip})")
        return

    entities_dir = vault / 'Resources' / 'Knowledge' / 'entities'
    entities_dir.mkdir(parents=True, exist_ok=True)

    registry_path = vault / '.harness' / 'repo-registry.json'
    bridge = GraphifyBridge(registry_path)

    alias_index = AliasIndex(output_dir / '.alias_index.json')

    today_str = date.today().strftime('%Y-%m-%d')
    created, updated, skipped = 0, 0, 0

    for entity in qualified:
        slug = slugify(entity)
        if not slug:
            skipped += 1
            continue
        page_path = entities_dir / f'{slug}.md'

        if _is_user_edited(page_path):
            skipped += 1
            print(f"  [skip user_edited] {slug}")
            continue

        triplets = entity_triplets[entity]
        sources = entity_sources[entity]

        # AliasIndex 등록 (canonical_id 추적)
        canonical_id = alias_index.register(entity)

        # 상위 3개 predicate+object → ## 개요 (템플릿 기반, LLM 호출 없음)
        subject_triplets = [t for t in triplets if (t.get('subject') or '').strip() == entity]
        top_for_summary = subject_triplets[:3] if subject_triplets else triplets[:3]
        if top_for_summary:
            summary_bullets = []
            for t in top_for_summary:
                pred = (t.get('predicate') or '').strip()
                obj = (t.get('object') or '').strip()
                subj = (t.get('subject') or '').strip()
                if subj == entity:
                    summary_bullets.append(f"- **{pred}** → {obj}")
                else:
                    summary_bullets.append(f"- {subj} → **{pred}** → (this)")
            overview = '\n'.join(summary_bullets)
        else:
            overview = "_관련 컨텍스트 부족 — 직접 보완 필요_"

        # Vault 참조: source_files에서 [[노트명]]
        source_files_sorted = sorted(sources)
        vault_refs = '\n'.join(f"- [[{Path(s).stem}]]" for s in source_files_sorted[:20])
        if not vault_refs:
            vault_refs = "_없음_"

        # 관계: subject=entity 트리플의 predicate+object (상위 5개)
        rel_lines = []
        for t in subject_triplets[:5]:
            pred = (t.get('predicate') or '').strip()
            obj = (t.get('object') or '').strip()
            rel_lines.append(f"- **{pred}** → [[{obj}]]")
        relations = '\n'.join(rel_lines) if rel_lines else "_없음_"

        # Code Repos (graphify bridge)
        code_repos_section = bridge.format_code_repos_section(entity)

        # Phase 3: trust + temporal tagging
        trust_score = compute_trust_score(sources, vault)
        latest_src_date = extract_latest_source_date(sources, vault)
        superseded = detect_superseded(entity, triplets)
        superseded_yaml = (
            "[" + ", ".join(f'"{s}"' for s in superseded) + "]"
            if superseded else "[]"
        )

        frontmatter = (
            "---\n"
            f"title: {entity}\n"
            "type: entity\n"
            "status: active\n"
            "generated_by: ai-kg\n"
            f"updated: {today_str}\n"
            f"source_count: {len(sources)}\n"
            f"trust_score: {trust_score}\n"
            f"latest_source_date: {latest_src_date or 'unknown'}\n"
            f"superseded_by: {superseded_yaml}\n"
            f"canonical_id: {canonical_id or slug}\n"
            "aliases: []\n"
            "user_edited: false\n"
            "kg_exclude: true\n"
            "---\n"
        )
        body = (
            f"\n# {entity}\n"
            "\n## 개요\n\n"
            f"{overview}\n"
            "\n## Vault 참조\n\n"
            f"{vault_refs}\n"
            "\n## 관계\n\n"
            f"{relations}\n"
        )
        if code_repos_section:
            body += "\n" + code_repos_section
        body += (
            "\n## 모순·미해결\n\n"
            "_없음_\n"
            "\n## Query 축적\n\n"
            "<!-- 사용자 query 히스토리가 여기에 축적됩니다 -->\n"
        )

        page_text = frontmatter + body
        already_exists = page_path.exists()
        page_path.write_text(page_text, encoding='utf-8')
        if already_exists:
            updated += 1
        else:
            created += 1

    # 2. index.md 갱신
    index_path = entities_dir / 'index.md'
    index_text = (
        "---\n"
        "title: Entities Index\n"
        "type: entity-index\n"
        "status: active\n"
        "generated_by: ai-kg\n"
        f"updated: {today_str}\n"
        "kg_exclude: true\n"
        "---\n"
        "\n# Entities Index\n"
        "\nai-kg SYNTHESIZE가 생성한 entity 페이지 목록입니다.\n"
        "\n```dataview\n"
        "TABLE source_count AS \"sources\", updated\n"
        "FROM \"Resources/Knowledge/entities\"\n"
        "WHERE type = \"entity\"\n"
        "SORT source_count DESC\n"
        "```\n"
    )
    index_path.write_text(index_text, encoding='utf-8')

    # 3. log.md append
    log_path = entities_dir / 'log.md'
    now_str = datetime.now().strftime('%Y-%m-%d %H:%M')
    log_line = (
        f"{now_str} | synthesize | "
        f"{created} created / {updated} updated / {skipped} skipped"
        f" (canary={canary}, total_candidates={len(qualified)})\n"
    )
    if log_path.exists():
        with log_path.open('a', encoding='utf-8') as fp:
            fp.write(log_line)
    else:
        header = (
            "---\n"
            "title: Entities Synthesis Log\n"
            "type: entity-log\n"
            "status: active\n"
            "generated_by: ai-kg\n"
            "kg_exclude: true\n"
            "---\n"
            "\n# Entities Synthesis Log\n"
            "\nai-kg SYNTHESIZE 실행 기록 (append-only).\n\n"
        )
        log_path.write_text(header + log_line, encoding='utf-8')

    print(f"[synthesize] {created} created / {updated} updated / {skipped} skipped"
          f" → {entities_dir.relative_to(vault)}")


# ---------------------------------------------------------------------------
# Harness mode: absorb-query (Phase 3)
# ---------------------------------------------------------------------------

def run_absorb_query(args, config):
    """Generate a delta note answering a user query, gated by human approval.

    Flow:
    1. Resolve --entity slug → Resources/Knowledge/entities/{slug}.md (must exist).
    2. Build a triplet-based (LLM-free) answer for --query.
    3. Write delta note: Resources/Knowledge/entities/.delta/{slug}-{timestamp}.md.
    4. Approval gate (unless --auto-approve). On non-interactive stdin → reject.
    5. On approval: append a Query entry under `## Query 축적` in the entity page.
    6. Append a line to Resources/Knowledge/entities/log.md.
    """
    from pathlib import Path
    from datetime import datetime

    if not args.query:
        print("Error: --query is required for --mode absorb-query")
        sys.exit(1)
    if not args.entity:
        print("Error: --entity is required for --mode absorb-query")
        sys.exit(1)

    vault = Path(args.input)
    output_dir = Path(args.output_dir)
    entities_dir = vault / 'Resources' / 'Knowledge' / 'entities'
    if not entities_dir.exists():
        print(f"[absorb-query] {entities_dir} 없음. 먼저 --mode synthesize 실행 필요.")
        sys.exit(1)

    slug = slugify(args.entity)
    if not slug:
        print(f"[absorb-query] 잘못된 entity 이름: {args.entity!r}")
        sys.exit(1)
    page_path = entities_dir / f'{slug}.md'
    if not page_path.exists():
        print(f"[absorb-query] entity page 없음: {page_path.relative_to(vault)}")
        print(f"  사용 가능한 slug 예시: ls Resources/Knowledge/entities/*.md")
        sys.exit(1)

    triplets_path = output_dir / '.all_triplets.json'
    if not triplets_path.exists():
        print(f"[absorb-query] {triplets_path} 없음. 먼저 /ai-kg 실행 필요.")
        sys.exit(1)
    # Fail-closed: absorb-query writes answers into user-facing entity pages, so
    # refuse to read a graph that contains excluded/kg_exclude sources.
    all_triplets = load_clean_graph_state(output_dir, vault)

    # 1. Triplet-based answer (no LLM).
    target_lc = args.entity.strip().lower()
    matched = []
    for t in all_triplets:
        if not isinstance(t, dict):
            continue
        subj = (t.get('subject') or '').strip()
        obj = (t.get('object') or '').strip()
        if subj.lower() == target_lc or obj.lower() == target_lc:
            matched.append(t)
    matched = matched[:10]

    answer_lines = []
    if matched:
        for t in matched:
            subj = (t.get('subject') or '').strip()
            pred = (t.get('predicate') or '').strip()
            obj = (t.get('object') or '').strip()
            answer_lines.append(f"- {subj} → **{pred}** → {obj}")
    else:
        answer_lines.append("_관련 triplet 없음 — 답변 부족_")
    answer_block = '\n'.join(answer_lines)

    # 2. Delta note
    delta_dir = entities_dir / '.delta'
    delta_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d-%H%M%S')
    delta_path = delta_dir / f'{slug}-{ts}.md'
    delta_text = (
        "---\n"
        "type: entity-delta\n"
        f"entity: {args.entity}\n"
        f"slug: {slug}\n"
        f"created: {datetime.now().isoformat(timespec='seconds')}\n"
        "kg_exclude: true\n"
        "---\n"
        f"\n# Delta: {args.entity}\n"
        f"\n## Query\n\n{args.query}\n"
        f"\n## Answer (triplet-based)\n\n{answer_block}\n"
        "\n## Merge Suggestion\n\n"
        f"`{page_path.relative_to(vault)}` 의 `## Query 축적` 섹션에 위 Q&A를 추가합니다.\n"
    )
    delta_path.write_text(delta_text, encoding='utf-8')
    print(f"[absorb-query] delta note 작성: {delta_path.relative_to(vault)}")

    # 3. Approval gate
    approved = bool(args.auto_approve)
    if not approved:
        try:
            ans = input("이 delta를 entity page에 병합하시겠습니까? (y/N): ").strip().lower()
        except EOFError:
            print("[absorb-query] non-interactive stdin → 자동 거부. --auto-approve 사용하세요.")
            sys.exit(2)
        approved = ans == 'y'
    if not approved:
        print("[absorb-query] 사용자 거부. delta만 남기고 종료.")
        return

    # 4. Append to entity page under ## Query 축적
    page_text = page_path.read_text(encoding='utf-8')
    today_str = datetime.now().strftime('%Y-%m-%d')
    query_entry = (
        f"\n### {today_str} — {args.query.strip()}\n\n"
        f"{answer_block}\n"
        f"\n_(delta: `{delta_path.relative_to(vault)}`)_\n"
    )
    marker = "<!-- 사용자 query 히스토리가 여기에 축적됩니다 -->"
    if marker in page_text:
        page_text = page_text.replace(marker, marker + query_entry, 1)
    elif "## Query 축적" in page_text:
        # Append entry at the very end of the file
        page_text = page_text.rstrip() + "\n" + query_entry
    else:
        # No section yet — append both header and entry
        page_text = page_text.rstrip() + "\n\n## Query 축적\n" + query_entry
    page_path.write_text(page_text, encoding='utf-8')
    print(f"[absorb-query] entity page 갱신: {page_path.relative_to(vault)}")

    # 5. Log
    log_path = entities_dir / 'log.md'
    log_line = (
        f"{datetime.now().strftime('%Y-%m-%d %H:%M')} | absorb-query | "
        f"{slug} | query=\"{args.query[:60]}\" | delta={delta_path.name}\n"
    )
    if log_path.exists():
        with log_path.open('a', encoding='utf-8') as fp:
            fp.write(log_line)
    else:
        log_path.write_text(
            "---\ntitle: Entities Synthesis Log\ntype: entity-log\n"
            "status: active\ngenerated_by: ai-kg\nkg_exclude: true\n---\n\n"
            "# Entities Synthesis Log\n\n" + log_line,
            encoding='utf-8',
        )


# ---------------------------------------------------------------------------
# Harness mode: lint (Phase 3 — pre-emptive quality check)
# ---------------------------------------------------------------------------

def run_lint(args, config):
    """Pre-emptive quality checks before SYNTHESIZE.

    Checks (warnings/errors):
    1. Entities currently failing passes_synthesize_filter (noise warning).
    2. Resources/Knowledge/entities/*.md files lacking `generated_by: ai-kg` (external insertion).
    3. EXCLUDE_DIRS coverage — must cover EVERY prefix in entity_filter.EXCLUDE_DIR_PREFIXES,
       including the privacy dirs Hiring/Performance/1on1 (ERROR on drift).
    4. canonical_id collisions across entity pages.
    5. user_edited:true count (info).
    6. Privacy leak gate (ERROR): scans .chunks.json source_files AND .all_triplets.json
       _source_file for any excluded-prefix / kg_exclude source. This is the regression
       gate for the privacy bug — a hit makes lint exit 1.

    Exit code: 1 if any ERROR, 0 otherwise (warnings only).
    """
    import re as _re
    from pathlib import Path
    from collections import defaultdict, Counter

    vault = Path(args.input)
    output_dir = Path(args.output_dir)
    entities_dir = vault / 'Resources' / 'Knowledge' / 'entities'

    warnings = 0
    errors = 0

    # Check 3 (always available): EXCLUDE_DIRS coverage.
    # Must cover EVERY privacy/structural prefix from the single source of truth
    # (entity_filter.EXCLUDE_DIR_PREFIXES) — not just entities/synthesis. The
    # privacy dirs (Hiring, Performance, 1on1) are the load-bearing ones: their
    # notes lack kg_exclude, so this prefix gate is the ONLY thing keeping them
    # out of the graph. A drift between EXCLUDE_DIRS and the source of truth here
    # is a privacy regression.
    required_excludes = set(EXCLUDE_DIR_PREFIXES)
    missing = required_excludes - set(EXCLUDE_DIRS)
    if missing:
        print(f"[ERROR] EXCLUDE_DIRS 누락 (privacy/structural prefix): {sorted(missing)}")
        errors += 1
    else:
        print(f"[OK] EXCLUDE_DIRS coverage ({len(required_excludes)} prefixes incl. Hiring/Performance/1on1)")

    # Check 6 (privacy leak gate): the regression gate for the privacy bug.
    # Scan BOTH the chunk source_files (the VERIFIED leak surface — what prep
    # actually fed into extraction) AND the assembled triplet _source_file
    # values. ANY excluded-prefix or kg_exclude source here means a sensitive
    # note slipped into the pipeline → ERROR (lint exits 1).
    chunks_path = output_dir / '.chunks.json'
    leaked_chunk_srcs: set[str] = set()
    leaked_triplet_srcs: set[str] = set()
    if chunks_path.exists():
        try:
            cdata = json.loads(chunks_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            cdata = {}
        for c in cdata.get('chunks', []):
            if not isinstance(c, dict):
                continue
            src = (c.get('source_file') or '').strip()
            if not src:
                continue
            if is_excluded_source(src) or note_has_kg_exclude(vault / src):
                leaked_chunk_srcs.add(src)
    triplets_path6 = output_dir / '.all_triplets.json'
    if triplets_path6.exists():
        try:
            tdata = json.loads(triplets_path6.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            tdata = []
        for t in tdata:
            if not isinstance(t, dict):
                continue
            src = (t.get('_source_file') or '').strip()
            if not src or src == 'inferred':
                continue
            if is_excluded_source(src) or note_has_kg_exclude(vault / src):
                leaked_triplet_srcs.add(src)
    if leaked_chunk_srcs or leaked_triplet_srcs:
        if leaked_chunk_srcs:
            print(f"[ERROR] privacy leak in .chunks.json: {len(leaked_chunk_srcs)} excluded source(s) "
                  f"(예: {sorted(leaked_chunk_srcs)[:5]})")
        if leaked_triplet_srcs:
            print(f"[ERROR] privacy leak in .all_triplets.json: {len(leaked_triplet_srcs)} excluded source(s) "
                  f"(예: {sorted(leaked_triplet_srcs)[:5]})")
        errors += 1
    elif chunks_path.exists() or triplets_path6.exists():
        print("[OK] privacy leak gate (no excluded sources in chunks/triplets)")
    else:
        print("[INFO] privacy leak gate 건너뜀 (.chunks.json/.all_triplets.json 없음)")

    # Check 1: noise entities from current triplets (only if triplets exist)
    triplets_path = output_dir / '.all_triplets.json'
    if triplets_path.exists():
        try:
            all_triplets = json.loads(triplets_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            all_triplets = []
        entity_sources: dict[str, set] = defaultdict(set)
        entity_count: dict[str, int] = defaultdict(int)
        for t in all_triplets:
            if not isinstance(t, dict):
                continue
            src = t.get('_source_file', '')
            for fld in ('subject', 'object'):
                e = (t.get(fld) or '').strip()
                if not e:
                    continue
                if src and src != 'inferred':
                    entity_sources[e].add(src)
                entity_count[e] += 1
        noise = [
            e for e in entity_count
            if not passes_synthesize_filter(e, entity_sources[e], entity_count[e])
        ]
        if noise:
            print(f"[WARNING] passes_synthesize_filter 미통과 entity: {len(noise)}개 "
                  f"(예: {noise[:5]})")
            warnings += 1
        else:
            print("[OK] 노이즈 entity 없음")
    else:
        print(f"[INFO] {triplets_path} 없음 — Check1 (noise) 건너뜀")

    # Checks 2/4/5: only if entities_dir exists
    if not entities_dir.exists():
        print(f"[INFO] {entities_dir} 없음 — entity 파일 기반 체크 건너뜀")
        print(f"\n[lint] warnings={warnings} errors={errors}")
        sys.exit(1 if errors else 0)

    canonical_to_files: dict[str, list] = defaultdict(list)
    external_files: list = []
    user_edited_count = 0
    canon_re = _re.compile(r"^\s*canonical_id\s*:\s*(\S+)\s*$", _re.MULTILINE)
    gen_re = _re.compile(r"^\s*generated_by\s*:\s*ai-kg\s*$", _re.MULTILINE)

    for ent_file in sorted(entities_dir.glob('*.md')):
        if ent_file.name in ('index.md', 'log.md'):
            continue
        try:
            text = ent_file.read_text(encoding='utf-8', errors='ignore')
        except OSError:
            continue
        # Frontmatter only for the checks
        m_fm = _re.match(r"\A---\s*\n(.*?)\n---\s*\n", text, _re.DOTALL)
        fm = m_fm.group(1) if m_fm else ''
        if fm:
            if not gen_re.search(fm):
                external_files.append(ent_file.relative_to(vault).as_posix())
            cm = canon_re.search(fm)
            if cm:
                canonical_to_files[cm.group(1).strip()].append(
                    ent_file.relative_to(vault).as_posix()
                )
            if _re.search(r"^\s*user_edited\s*:\s*(true|True|TRUE)\s*$", fm, _re.MULTILINE):
                user_edited_count += 1
        else:
            external_files.append(ent_file.relative_to(vault).as_posix())

    if external_files:
        print(f"[WARNING] generated_by:ai-kg 누락 entity 파일: {len(external_files)}개 "
              f"(예: {external_files[:3]})")
        warnings += 1
    else:
        print("[OK] 모든 entity 파일이 ai-kg 생성")

    dup_canonicals = {k: v for k, v in canonical_to_files.items() if len(v) > 1}
    if dup_canonicals:
        print(f"[ERROR] canonical_id 중복: {len(dup_canonicals)}건")
        for k, v in list(dup_canonicals.items())[:5]:
            print(f"  - {k}: {v}")
        errors += 1
    else:
        print("[OK] canonical_id 중복 없음")

    # Alias index secondary view
    alias_index_path = output_dir / '.alias_index.json'
    if alias_index_path.exists():
        try:
            ai_data = json.loads(alias_index_path.read_text(encoding='utf-8'))
            canon_counts = Counter()
            if isinstance(ai_data, dict):
                for v in ai_data.values():
                    if isinstance(v, str):
                        canon_counts[v] += 1
            dups = [c for c, n in canon_counts.items() if n > 1]
            if dups:
                print(f"[WARNING] AliasIndex에 다중 alias canonical_id: {len(dups)}개 "
                      f"(예: {dups[:3]})")
                warnings += 1
        except (OSError, json.JSONDecodeError):
            pass

    print(f"[INFO] user_edited:true 파일 수: {user_edited_count}")

    print(f"\n[lint] warnings={warnings} errors={errors}")
    sys.exit(1 if errors else 0)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    """Main entry point for the knowledge graph generator."""
    parser = argparse.ArgumentParser(description='Knowledge Graph Generator and Visualizer')
    parser.add_argument('--test', action='store_true', help='Generate a test visualization with sample data')
    parser.add_argument('--config', type=str, default='config.toml', help='Path to configuration file')
    parser.add_argument('--output', type=str, default='knowledge_graph.html', help='Output HTML file path')
    parser.add_argument('--input', type=str, required=False, help='Path to input text file or vault directory')
    parser.add_argument('--debug', action='store_true', help='Enable debug output')
    parser.add_argument('--no-standardize', action='store_true', help='Disable entity standardization')
    parser.add_argument('--no-inference', action='store_true', help='Disable relationship inference')
    parser.add_argument('--mode', choices=['prep', 'post-extract', 'finalize', 'inject-links', 'expand-nodes', 'enrich-stubs-prep', 'suggest-links', 'synthesize', 'absorb-query', 'lint'],
                        help='Harness integration mode: prep/post-extract/finalize/inject-links/expand-nodes/suggest-links/synthesize/absorb-query/lint')
    parser.add_argument('--output-dir', default=None,
                        help='Output directory for .kg/ harness files')
    parser.add_argument('--update', action='store_true',
                        help='Incremental update: only process changed files')
    parser.add_argument('--target', type=str, default=None,
                        help='Target Idea file or directory for suggest-links mode')
    parser.add_argument('--apply', action='store_true',
                        help='Update frontmatter linked_to after suggesting links')
    parser.add_argument('--merge', action='store_true',
                        help='Preserve existing linked_to values and append new suggestions')
    parser.add_argument('--yes', action='store_true',
                        help='Apply all suggestions without user confirmation (use with --apply)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Synthesize mode: print candidate entities without writing files')
    parser.add_argument('--canary', type=int, default=0,
                        help='Synthesize mode: process only top-N entities by triplet count (0 = all)')
    parser.add_argument('--query', type=str, default=None,
                        help='absorb-query mode: user question to absorb into the entity page')
    parser.add_argument('--entity', type=str, default=None,
                        help='absorb-query mode: target entity name (slugified into Resources/Knowledge/entities/<slug>.md)')
    parser.add_argument('--auto-approve', action='store_true',
                        help='absorb-query mode: skip human approval gate (CI/testing only)')

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)
    if not config:
        print(f"Failed to load configuration from {args.config}. Exiting.")
        return

    # Harness modes — dispatch and return early
    if args.mode == 'prep':
        if not args.input:
            print("Error: --input is required for --mode prep")
            return
        run_prep(args, config)
        return
    elif args.mode == 'post-extract':
        if not args.output_dir:
            print("Error: --output-dir is required for --mode post-extract")
            return
        run_post_extract(args, config)
        return
    elif args.mode == 'finalize':
        if not args.output_dir:
            print("Error: --output-dir is required for --mode finalize")
            return
        run_finalize(args, config)
        return
    elif args.mode == 'inject-links':
        if not args.input or not args.output_dir:
            print("Error: --input and --output-dir are required for --mode inject-links")
            return
        run_inject_links(args, config)
        return
    elif args.mode == 'expand-nodes':
        if not args.input or not args.output_dir:
            print("Error: --input and --output-dir are required for --mode expand-nodes")
            return
        run_expand_nodes(args, config)
        return
    elif args.mode == 'enrich-stubs-prep':
        if not args.input or not args.output_dir:
            print("Error: --input and --output-dir are required for --mode enrich-stubs-prep")
            return
        run_enrich_stubs_prep(args, config)
        return
    elif args.mode == 'suggest-links':
        if not args.input or not args.output_dir:
            print("Error: --input and --output-dir are required for --mode suggest-links")
            return
        if not args.target:
            print("Error: --target is required for --mode suggest-links")
            print("Usage: --mode suggest-links --target <idea-file-or-directory>")
            sys.exit(1)
        run_suggest_links(args, config)
        return
    elif args.mode == 'synthesize':
        if not args.input or not args.output_dir:
            print("Error: --input and --output-dir are required for --mode synthesize")
            return
        run_synthesize(args, config)
        return
    elif args.mode == 'absorb-query':
        if not args.input or not args.output_dir:
            print("Error: --input and --output-dir are required for --mode absorb-query")
            return
        run_absorb_query(args, config)
        return
    elif args.mode == 'lint':
        if not args.input:
            print("Error: --input is required for --mode lint")
            return
        # output_dir 기본값 보강: --output-dir 없으면 <input>/.kg
        if not args.output_dir:
            from pathlib import Path as _P
            args.output_dir = str(_P(args.input) / '.kg')
        run_lint(args, config)
        return

    # --- Legacy / non-harness path below (args.mode is None) ---

    if args.test:
        print("Generating sample data visualization...")
        sample_data_visualization(args.output, config=config)
        print(f"\nSample visualization saved to {args.output}")
        print(f"To view the visualization, open the following file in your browser:")
        print(f"file://{os.path.abspath(args.output)}")
        return

    if not args.input:
        print("Error: --input is required unless --test or --mode is used")
        parser.print_help()
        return

    if args.no_standardize:
        config.setdefault("standardization", {})["enabled"] = False
    if args.no_inference:
        config.setdefault("inference", {})["enabled"] = False

    try:
        with open(args.input, 'r', encoding='utf-8') as f:
            input_text = f.read()
        print(f"Using input text from file: {args.input}")
    except Exception as e:
        print(f"Error reading input file {args.input}: {e}")
        return

    # Legacy chunked processing (will raise RuntimeError — LLM disabled)
    from src.knowledge_graph.main import process_text_in_chunks
    result = process_text_in_chunks(config, input_text, args.debug)

    if result:
        json_output = args.output.replace('.html', '.json')
        try:
            with open(json_output, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2)
            print(f"Saved raw knowledge graph data to {json_output}")
        except Exception as e:
            print(f"Warning: Could not save raw data to {json_output}: {e}")

        stats = visualize_knowledge_graph(result, args.output, config=config)
        print("\nKnowledge Graph Statistics:")
        print(f"Nodes: {stats['nodes']}")
        print(f"Edges: {stats['edges']}")
        print(f"Communities: {stats['communities']}")
        print(f"\nTo view the visualization, open the following file in your browser:")
        print(f"file://{os.path.abspath(args.output)}")
    else:
        print("Knowledge graph generation failed due to errors in LLM processing.")


if __name__ == "__main__":
    main()
