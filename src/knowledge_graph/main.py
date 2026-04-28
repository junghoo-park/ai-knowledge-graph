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
from src.knowledge_graph.entity_standardization import standardize_entities, infer_relationships, limit_predicate_length
from src.knowledge_graph.prompts import prompt_factory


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

    input_path = Path(args.input)
    output_dir = Path(args.output_dir or (str(input_path) + '/.kg'))
    output_dir.mkdir(parents=True, exist_ok=True)
    spo_dir = output_dir / '.spo'
    spo_dir.mkdir(exist_ok=True)

    manifest_path = output_dir / '.source_manifest.json'
    old_manifest = {}
    if args.update and manifest_path.exists():
        old_manifest = json.loads(manifest_path.read_text())

    # vault prose 전용: Wiki/, Team Management/, Ideas/ 하위 .md만
    WATCH_DIRS = ['Wiki', 'Team Management', 'Ideas']
    EXCLUDE_DIRS = {'Team Management/1on1'}

    md_files = []
    for d in WATCH_DIRS:
        p = input_path / d
        if not p.exists():
            continue
        for f in p.rglob('*.md'):
            rel = f.relative_to(input_path).as_posix()
            if any(rel.startswith(ex) for ex in EXCLUDE_DIRS):
                continue
            md_files.append(f)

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

    if args.update:
        to_process = added + modified
        print(f"[prep] added={len(added)} modified={len(modified)} deleted={len(deleted)}")
    else:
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
    chunk_idx = 0
    for rel in to_process:
        f = input_path / rel
        text = f.read_text(encoding='utf-8', errors='ignore')
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for i, chunk in enumerate(chunks):
            chunk_id = f'chunk_{chunk_idx:04d}'
            all_chunks.append({
                'chunk_id': chunk_id,
                'source_file': rel,
                'chunk_index': i,
                'text': chunk
            })
            chunk_idx += 1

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

    # rapidfuzz standardization
    try:
        from rapidfuzz import fuzz
        STRONG = config.get('standardization', {}).get('strong_threshold', 92)
        REVIEW = config.get('standardization', {}).get('review_threshold', 80)

        entities = list(set(
            [t['subject'] for t in all_triplets] + [t['object'] for t in all_triplets]
        ))

        strong_pairs = []
        review_pairs = []
        seen = set()
        for i, a in enumerate(entities):
            for j, b in enumerate(entities):
                if i >= j:
                    continue
                key = tuple(sorted([a, b]))
                if key in seen:
                    continue
                seen.add(key)
                score = fuzz.partial_ratio(a.lower(), b.lower())
                if score >= STRONG:
                    strong_pairs.append({'a': a, 'b': b, 'score': score})
                elif score >= REVIEW:
                    review_pairs.append({'a': a, 'b': b, 'score': score})

        candidates = {'strong': strong_pairs, 'review': review_pairs, 'hidden': []}
        (output_dir / '.standardize_candidates.json').write_text(
            json.dumps(candidates, ensure_ascii=False, indent=2)
        )
        print(f"[post-extract] standardize: strong={len(strong_pairs)} review={len(review_pairs)}")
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

    # triplets 임시 저장
    (output_dir / '.all_triplets.json').write_text(
        json.dumps(all_triplets, ensure_ascii=False, indent=2)
    )
    (output_dir / '.failed_chunks.json').write_text(json.dumps(failed))


# ---------------------------------------------------------------------------
# Harness mode: finalize
# ---------------------------------------------------------------------------

def run_finalize(args, config):
    """inferred_edges 머지 + deleted 노드 제거 + 시각화."""
    from pathlib import Path
    output_dir = Path(args.output_dir)

    all_triplets = json.loads((output_dir / '.all_triplets.json').read_text())

    # approved standardization 적용
    approved_path = output_dir / '.standardize_approved.json'
    if approved_path.exists():
        approved = json.loads(approved_path.read_text())
        rename_map = {}
        for pair in approved.get('merged', []):
            rename_map[pair['b'].lower()] = pair['a']
        for t in all_triplets:
            t['subject'] = rename_map.get(t['subject'].lower(), t['subject'])
            t['object'] = rename_map.get(t['object'].lower(), t['object'])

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
    parser.add_argument('--mode', choices=['prep', 'post-extract', 'finalize'],
                        help='Harness integration mode: prep/post-extract/finalize')
    parser.add_argument('--output-dir', default=None,
                        help='Output directory for .kg/ harness files')
    parser.add_argument('--update', action='store_true',
                        help='Incremental update: only process changed files')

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
