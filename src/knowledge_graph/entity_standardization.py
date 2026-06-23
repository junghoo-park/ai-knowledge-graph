"""Entity standardization and relationship inference for knowledge graphs."""
import re
import unicodedata
from collections import defaultdict
# call_llm removed in harness-integration
from src.knowledge_graph.prompts import prompt_factory
from src.knowledge_graph import entity_filter

def limit_predicate_length(predicate, max_words=3):
    """
    Enforce a maximum word limit on predicates.
    
    Args:
        predicate: The original predicate string
        max_words: Maximum number of words allowed (default: 3)
        
    Returns:
        Shortened predicate with no more than max_words
    """
    words = predicate.split()
    if len(words) <= max_words:
        return predicate
    
    # If too long, use only the first max_words words
    shortened = ' '.join(words[:max_words])
    
    # Remove trailing prepositions or articles if they're the last word
    stop_words = {'a', 'an', 'the', 'of', 'with', 'by', 'to', 'from', 'in', 'on', 'for'}
    last_word = shortened.split()[-1].lower()
    if last_word in stop_words and len(words) > 1:
        shortened = ' '.join(shortened.split()[:-1])
    
    return shortened

def standardize_entities(triples, config):
    """
    Standardize entity names across all triples.
    
    Args:
        triples: List of dictionaries with 'subject', 'predicate', and 'object' keys
        config: Configuration dictionary
        
    Returns:
        List of triples with standardized entity names
    """
    if not triples:
        return triples
    
    print("Standardizing entity names across all triples...")
    
    # Validate input triples to ensure they have the required fields
    valid_triples = []
    invalid_count = 0
    
    for triple in triples:
        if isinstance(triple, dict) and "subject" in triple and "predicate" in triple and "object" in triple:
            valid_triples.append(triple)
        else:
            invalid_count += 1
    
    if invalid_count > 0:
        print(f"Warning: Filtered out {invalid_count} invalid triples missing required fields")
    
    if not valid_triples:
        print("Error: No valid triples found for entity standardization")
        return []
    
    # 1. Extract all unique entities
    all_entities = set()
    for triple in valid_triples:
        all_entities.add(triple["subject"].lower())
        all_entities.add(triple["object"].lower())
    
    # 2. Group similar entities - first by exact match after lowercasing and removing stopwords
    standardized_entities = {}
    entity_groups = defaultdict(list)
    
    # Helper function to normalize text for comparison
    def normalize_text(text):
        # Convert to lowercase
        text = text.lower()
        # Remove common stopwords that might appear in entity names
        stopwords = {"the", "a", "an", "of", "and", "or", "in", "on", "at", "to", "for", "with", "by", "as"}
        words = [word for word in re.findall(r'\b\w+\b', text) if word not in stopwords]
        return " ".join(words)
    
    # Process entities in order of complexity (longer entities first)
    sorted_entities = sorted(all_entities, key=lambda x: (-len(x), x))
    
    # First pass: Standard normalization
    for entity in sorted_entities:
        normalized = normalize_text(entity)
        if normalized:  # Skip empty strings
            entity_groups[normalized].append(entity)
    
    # 3. For each group, choose the most representative name
    for group_key, variants in entity_groups.items():
        if len(variants) == 1:
            # Only one variant, use it directly
            standardized_entities[variants[0]] = variants[0]
        else:
            # Multiple variants, choose the most common or the shortest one as standard
            # Sort by frequency in triples, then by length (shorter is better)
            variant_counts = defaultdict(int)
            for triple in valid_triples:
                for variant in variants:
                    if triple["subject"].lower() == variant:
                        variant_counts[variant] += 1
                    if triple["object"].lower() == variant:
                        variant_counts[variant] += 1
            
            # Choose the most common variant as the standard form
            standard_form = sorted(variants, key=lambda x: (-variant_counts[x], len(x)))[0]
            for variant in variants:
                standardized_entities[variant] = standard_form
    
    # 4. Second pass: check for root word relationships
    # This handles cases like "capitalism" and "capitalist decay"
    additional_standardizations = {}
    
    # Get all standardized entity names (after first pass)
    standard_forms = set(standardized_entities.values())
    sorted_standards = sorted(standard_forms, key=len)
    
    for i, entity1 in enumerate(sorted_standards):
        e1_words = set(entity1.split())
        
        for entity2 in sorted_standards[i+1:]:
            if entity1 == entity2:
                continue
                
            # Check if one entity is a subset of the other
            e2_words = set(entity2.split())
            
            # If one entity contains all words from the other
            if e1_words.issubset(e2_words) and len(e1_words) > 0:
                # The shorter one is likely the more general concept
                additional_standardizations[entity2] = entity1
            elif e2_words.issubset(e1_words) and len(e2_words) > 0:
                additional_standardizations[entity1] = entity2
            else:
                # Check for stemming/root similarities
                stems1 = {word[:4] for word in e1_words if len(word) > 4}
                stems2 = {word[:4] for word in e2_words if len(word) > 4}
                
                shared_stems = stems1.intersection(stems2)
                
                if shared_stems and (len(shared_stems) / max(len(stems1), len(stems2))) > 0.5:
                    # Use the shorter entity as the standard
                    if len(entity1) <= len(entity2):
                        additional_standardizations[entity2] = entity1
                    else:
                        additional_standardizations[entity1] = entity2
    
    # Apply additional standardizations
    for entity, standard in additional_standardizations.items():
        standardized_entities[entity] = standard
    
    # 5. Apply standardization to all triples
    standardized_triples = []
    for triple in valid_triples:
        subj_lower = triple["subject"].lower()
        obj_lower = triple["object"].lower()
        
        standardized_triple = {
            "subject": standardized_entities.get(subj_lower, triple["subject"]),
            "predicate": limit_predicate_length(triple["predicate"]),
            "object": standardized_entities.get(obj_lower, triple["object"]),
            "chunk": triple.get("chunk", 0)
        }
        standardized_triples.append(standardized_triple)
    
    # 6. Optional: Use LLM to help with entity resolution for ambiguous cases
    if config.get("standardization", {}).get("use_llm_for_entities", False):
        standardized_triples = _resolve_entities_with_llm(standardized_triples, config)
    
    # 7. Filter out self-referencing triples
    filtered_triples = [triple for triple in standardized_triples if triple["subject"] != triple["object"]]
    if len(filtered_triples) < len(standardized_triples):
        print(f"Removed {len(standardized_triples) - len(filtered_triples)} self-referencing triples")
    
    print(f"Standardized {len(all_entities)} entities into {len(set(standardized_entities.values()))} standard forms")
    return filtered_triples

def infer_relationships(triples, config):
    """
    Infer additional relationships between entities to reduce isolated communities.
    
    Args:
        triples: List of dictionaries with standardized entity names
        config: Configuration dictionary
        
    Returns:
        List of triples with additional inferred relationships
    """
    if not triples or len(triples) < 2:
        return triples
    
    print("Inferring additional relationships between entities...")
    
    # Validate input triples to ensure they have the required fields
    valid_triples = []
    invalid_count = 0
    
    for triple in triples:
        if isinstance(triple, dict) and "subject" in triple and "predicate" in triple and "object" in triple:
            valid_triples.append(triple)
        else:
            invalid_count += 1
    
    if invalid_count > 0:
        print(f"Warning: Filtered out {invalid_count} invalid triples missing required fields")
    
    if not valid_triples:
        print("Error: No valid triples found for relationship inference")
        return []
    
    # Create a graph representation for easier traversal
    graph = defaultdict(set)
    all_entities = set()
    for triple in valid_triples:
        subj = triple["subject"]
        obj = triple["object"]
        graph[subj].add(obj)
        all_entities.add(subj)
        all_entities.add(obj)
    
    # Find disconnected communities
    communities = _identify_communities(graph)
    print(f"Identified {len(communities)} disconnected communities in the graph")
    
    new_triples = []
    
    # harness-integration: LLM inference disabled.
    # Load pre-computed inferred edges from disk if available.
    _inferred_edges_path = config.get("inference", {}).get("inferred_edges_path", None)
    if _inferred_edges_path:
        import os, json as _json
        if os.path.exists(_inferred_edges_path):
            try:
                _data = _json.loads(open(_inferred_edges_path).read())
                for e in _data.get("inferred_edges", []):
                    if "source" in e and "target" in e and "predicate" in e:
                        new_triples.append({
                            "subject": e["source"],
                            "predicate": e["predicate"],
                            "object": e["target"],
                            "inferred": True,
                            "confidence": "INFERRED",
                        })
                print(f"[infer_relationships] loaded {len(new_triples)} inferred edges from disk")
            except Exception as _e:
                print(f"[infer_relationships] could not load inferred_edges_path: {_e}")
        else:
            print(f"[infer_relationships] inferred_edges_path not found: {_inferred_edges_path}")
    
    # Apply transitive inference rules
    transitive_triples = _apply_transitive_inference(valid_triples, graph)
    if transitive_triples:
        new_triples.extend(transitive_triples)
    
    # Infer relationships based on lexical similarity
    lexical_triples = _infer_relationships_by_lexical_similarity(all_entities, valid_triples)
    if lexical_triples:
        new_triples.extend(lexical_triples)
    
    # Add new triples to the original set
    if new_triples:
        valid_triples.extend(new_triples)
    
    # De-duplicate triples
    unique_triples = _deduplicate_triples(valid_triples)
    
    # Final pass: ensure all predicates follow the 3-word limit
    for triple in unique_triples:
        triple["predicate"] = limit_predicate_length(triple["predicate"])
    
    # Filter out self-referencing triples
    filtered_triples = [triple for triple in unique_triples if triple["subject"] != triple["object"]]
    if len(filtered_triples) < len(unique_triples):
        print(f"Removed {len(unique_triples) - len(filtered_triples)} self-referencing triples")
    
    print(f"Added {len(filtered_triples) - len(triples)} inferred relationships")
    return filtered_triples

def _identify_communities(graph):
    """
    Identify disconnected communities in the graph.
    
    Args:
        graph: Dictionary representing the graph structure
        
    Returns:
        List of sets, where each set contains nodes in a community
    """
    # Get all nodes
    all_nodes = set(graph.keys()).union(*[graph[node] for node in graph])
    
    # Track visited nodes
    visited = set()
    communities = []
    
    # Depth-first search to find connected components
    def dfs(node, community):
        visited.add(node)
        community.add(node)
        
        # Visit outgoing edges
        for neighbor in graph.get(node, []):
            if neighbor not in visited:
                dfs(neighbor, community)
        
        # Visit incoming edges (we need to check all nodes)
        for source, targets in graph.items():
            if node in targets and source not in visited:
                dfs(source, community)
    
    # Find all communities
    for node in all_nodes:
        if node not in visited:
            community = set()
            dfs(node, community)
            communities.append(community)
    
    return communities

def _apply_transitive_inference(triples, graph):
    """
    Apply transitive inference to find new relationships.
    
    Args:
        triples: List of triple dictionaries
        graph: Dictionary representing the graph structure
        
    Returns:
        List of new inferred triples
    """
    new_triples = []
    
    # Predicates by subject-object pairs
    predicates = {}
    for triple in triples:
        key = (triple["subject"], triple["object"])
        predicates[key] = triple["predicate"]
    
    # Find transitive relationships: A -> B -> C implies A -> C
    for subj in graph:
        for mid in graph[subj]:
            for obj in graph.get(mid, []):
                # Only consider paths where A->B->C and A!=C
                if subj != obj and (subj, obj) not in predicates:
                    # Create a new predicate combining the two relationships
                    pred1 = predicates.get((subj, mid), "relates to")
                    pred2 = predicates.get((mid, obj), "relates to")
                    
                    # Generate a new predicate based on the transitive relationship
                    new_pred = f"indirectly {pred1}" if pred1 == pred2 else f"{pred1} via {mid}"
                    
                    # Add the new transitive relationship
                    new_triples.append({
                        "subject": subj,
                        "predicate": limit_predicate_length(new_pred),
                        "object": obj,
                        "inferred": True  # Mark as inferred
                    })
    
    return new_triples

def _deduplicate_triples(triples):
    """
    Remove duplicate triples, keeping the original (non-inferred) ones.
    
    Args:
        triples: List of triple dictionaries
        
    Returns:
        List of unique triples
    """
    # Use tuple of (subject, predicate, object) as key
    unique_triples = {}
    
    for triple in triples:
        key = (triple["subject"], triple["predicate"], triple["object"])
        # Keep original triples (not inferred) when duplicates exist
        if key not in unique_triples or not triple.get("inferred", False):
            unique_triples[key] = triple
    
    return list(unique_triples.values())

def _resolve_entities_with_llm(triples, config):
    """
    Use LLM to help resolve entity references and standardize entity names.
    
    Args:
        triples: List of triples with potentially non-standardized entities
        config: Configuration dictionary
        
    Returns:
        List of triples with LLM-assisted entity standardization
    """
    # Extract all unique entities
    all_entities = set()
    for triple in triples:
        all_entities.add(triple["subject"])
        all_entities.add(triple["object"])
    
    # If there are too many entities, limit to the most frequent ones
    if len(all_entities) > 100:
        # Count entity occurrences
        entity_counts = defaultdict(int)
        for triple in triples:
            entity_counts[triple["subject"]] += 1
            entity_counts[triple["object"]] += 1
        
        # Keep only the top 100 most frequent entities
        all_entities = {entity for entity, count in 
                       sorted(entity_counts.items(), key=lambda x: -x[1])[:100]}
    
    # Prepare prompt for LLM
    entity_list = "\n".join(sorted(all_entities))
    system_prompt = prompt_factory.get_prompt("entity_resolution_system")
    user_prompt = prompt_factory.get_prompt("entity_resolution_user", entity_list)
    
    # LLM-based standardization disabled in harness-integration.
    # rapidfuzz standardization is handled in post-extract mode.
    print("[standardize] LLM call skipped (harness-integration). Use --mode post-extract for rapidfuzz standardization.")
    return triples

def _infer_relationships_with_llm(triples, communities, config):
    """
    Use LLM to infer relationships between disconnected communities.
    
    Args:
        triples: List of existing triples
        communities: List of community sets
        config: Configuration dictionary
        
    Returns:
        List of new inferred triples
    """
    # Skip if there's only one community
    if len(communities) <= 1:
        print("Only one community found, skipping LLM-based relationship inference")
        return []
    
    # Focus on the largest communities
    large_communities = sorted(communities, key=len, reverse=True)[:5]
    
    # For each pair of large communities, try to infer relationships
    new_triples = []
    
    for i, comm1 in enumerate(large_communities):
        for j, comm2 in enumerate(large_communities):
            if i >= j:
                continue  # Skip self-comparisons and duplicates
            
            # Select representative entities from each community
            rep1 = list(comm1)[:min(5, len(comm1))]
            rep2 = list(comm2)[:min(5, len(comm2))]
            
            # Prepare relevant existing triples for context
            context_triples = []
            for triple in triples:
                if triple["subject"] in rep1 or triple["subject"] in rep2 or \
                   triple["object"] in rep1 or triple["object"] in rep2:
                    context_triples.append(triple)
            
            # Limit context size
            if len(context_triples) > 20:
                context_triples = context_triples[:20]
            
            # Convert triples to text for prompt
            triples_text = "\n".join([
                f"{t['subject']} {t['predicate']} {t['object']}"
                for t in context_triples
            ])
            
            # Prepare entity lists
            entities1 = ", ".join(rep1)
            entities2 = ", ".join(rep2)
            
            # Create prompt for LLM
            system_prompt = prompt_factory.get_prompt("relationship_inference_system")
            user_prompt = prompt_factory.get_prompt(
                "relationship_inference_user", entities1, entities2, triples_text
            )
            
            # LLM call disabled in harness-integration.
            pass
    
    return new_triples 

def _infer_within_community_relationships(triples, communities, config):
    """
    Use LLM to infer relationships between entities within the same community.
    Focus on entities that might be semantically related but not directly connected.
    
    Args:
        triples: List of existing triples
        communities: List of community sets
        config: Configuration dictionary
        
    Returns:
        List of new inferred triples
    """
    new_triples = []
    
    # Process larger communities
    for community in sorted(communities, key=len, reverse=True)[:3]:
        # Skip small communities
        if len(community) < 5:
            continue
            
        # Get all entities in this community
        community_entities = list(community)
        
        # Create an adjacency matrix to identify disconnected entity pairs
        connections = {(a, b): False for a in community_entities for b in community_entities if a != b}
        
        # Mark existing connections
        for triple in triples:
            if triple["subject"] in community_entities and triple["object"] in community_entities:
                connections[(triple["subject"], triple["object"])] = True
        
        # Find disconnected pairs that might be semantically related
        disconnected_pairs = []
        for (a, b), connected in connections.items():
            if not connected and a != b:  # Ensure a and b are different entities
                # Check for potential semantic relationship (e.g., shared words)
                a_words = set(a.lower().split())
                b_words = set(b.lower().split())
                shared_words = a_words.intersection(b_words)
                
                # If they share words or one is contained in the other, they might be related
                if shared_words or a.lower() in b.lower() or b.lower() in a.lower():
                    disconnected_pairs.append((a, b))
        
        # Limit to the most promising pairs
        disconnected_pairs = disconnected_pairs[:10]
        
        if not disconnected_pairs:
            continue
            
        # Get relevant context
        context_triples = []
        entities_of_interest = set()
        for a, b in disconnected_pairs:
            entities_of_interest.add(a)
            entities_of_interest.add(b)
            
        for triple in triples:
            if triple["subject"] in entities_of_interest or triple["object"] in entities_of_interest:
                context_triples.append(triple)
        
        # Limit context size
        if len(context_triples) > 20:
            context_triples = context_triples[:20]
            
        # Convert triples to text for prompt
        triples_text = "\n".join([
            f"{t['subject']} {t['predicate']} {t['object']}"
            for t in context_triples
        ])
        
        # Create pairs text
        pairs_text = "\n".join([f"{a} and {b}" for a, b in disconnected_pairs])
        
        # Create prompt for LLM
        system_prompt = prompt_factory.get_prompt("within_community_system")
        user_prompt = prompt_factory.get_prompt(
            "within_community_user", pairs_text, triples_text
        )
        
        # LLM call disabled in harness-integration.
        pass
    
    return new_triples

def _infer_relationships_by_lexical_similarity(entities, triples):
    """
    Infer relationships between entities based on lexical similarity.
    This can help connect entities like "capitalism" and "capitalist decay".
    
    Args:
        entities: Set of all entities
        triples: List of existing triples
        
    Returns:
        List of new inferred triples
    """
    new_triples = []
    processed_pairs = set()
    
    # Create a dictionary to track existing relationships
    existing_relationships = set()
    for triple in triples:
        existing_relationships.add((triple["subject"], triple["object"]))
    
    # Check for lexical similarity between entities
    entities_list = list(entities)
    for i, entity1 in enumerate(entities_list):
        for entity2 in entities_list[i+1:]:
            # Skip if already connected
            if (entity1, entity2) in existing_relationships or (entity2, entity1) in existing_relationships:
                continue
                
            # Skip if already processed this pair
            if (entity1, entity2) in processed_pairs or (entity2, entity1) in processed_pairs:
                continue
                
            # Skip if the entities are the same (prevent self-reference)
            if entity1 == entity2:
                continue
                
            processed_pairs.add((entity1, entity2))
            
            # Check for containment or shared roots
            e1_lower = entity1.lower()
            e2_lower = entity2.lower()
            
            # Simple word overlap check
            e1_words = set(e1_lower.split())
            e2_words = set(e2_lower.split())
            shared_words = e1_words.intersection(e2_words)
            
            if shared_words:
                # Create relationships based on shared words
                main_shared = max(shared_words, key=len)
                
                if len(main_shared) >= 4:  # Only consider significant shared words
                    if e1_lower.startswith(main_shared) and not e2_lower.startswith(main_shared):
                        new_triples.append({
                            "subject": entity2,
                            "predicate": "relates to",
                            "object": entity1,
                            "inferred": True
                        })
                    elif e2_lower.startswith(main_shared) and not e1_lower.startswith(main_shared):
                        new_triples.append({
                            "subject": entity1,
                            "predicate": "relates to",
                            "object": entity2,
                            "inferred": True
                        })
                    else:
                        new_triples.append({
                            "subject": entity1,
                            "predicate": "related to",
                            "object": entity2,
                            "inferred": True
                        })
            
            # Check if one entity contains the other
            elif e1_lower in e2_lower:
                new_triples.append({
                    "subject": entity2,
                    "predicate": "is type of",
                    "object": entity1,
                    "inferred": True
                })
            elif e2_lower in e1_lower:
                new_triples.append({
                    "subject": entity1,
                    "predicate": "is type of",
                    "object": entity2,
                    "inferred": True
                })
    
    print(f"Inferred {len(new_triples)} relationships based on lexical similarity")
    return new_triples


# ---------------------------------------------------------------------------
# Phase 3 — coverage lever: member->canonical PROJECTION (config-driven).
#
# Rationale (validated by measurement on the real graph): hubs FRAGMENT across
# surface forms (dp-dev-composer, 운영계 dpe-prd-composer-etl, ...) so each form
# alone misses the synthesize gate (min_sources>=2, min_freq>=3). Collapsing the
# *non-version* surface forms onto a single canonical flips the hub to eligible.
#
# This is a PROJECTION (many members -> one canonical), NOT a pairwise fuzzy
# merge. The old fuzz.partial_ratio O(n^2) approach was both garbage-producing
# and self-contradictory: any discriminator guard strong enough to protect
# 1.12.8 vs 1.12.9 also blocks OpenMetadata <-> OpenMetadata-1.12.8 base
# consolidation. Projection sidesteps that: the family regex pulls every member
# in, and the discriminator guard only holds back the *versioned* members.
# ---------------------------------------------------------------------------

# Generic Korean/English structural stopwords that survive is_meaningful (len>=4
# or not in its blocklist) but carry no entity identity. Standalone, these must
# never seed a normalized-equality group nor a review pair.
_STANDARDIZE_STOPWORDS = frozenset({
    # Korean generic structural words
    '전체', '원인', '결정', '단계', '목적', '방법', '대상', '기준', '내용',
    '결과', '문제', '상태', '구조', '설정', '확인', '적용', '변경', '관련',
    '사용', '필요', '경우', '추가', '제거', '수정', '생성', '삭제',
    # English generic words
    'me', 'it', 'the', 'this', 'that', 'these', 'those', 'thing', 'things',
    'item', 'items', 'value', 'values', 'note', 'notes', 'data', 'info',
})


def _std_norm(s: str) -> str:
    """NFKC + lowercase + whitespace-collapse for comparison/grouping."""
    if not s:
        return ''
    s = unicodedata.normalize('NFKC', s).lower()
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def _std_norm_stripped(s: str) -> str:
    """`_std_norm` with generic stopword tokens stripped, used for the REVIEW
    band's fuzzy comparison and token bucketing. Keeps single-space separation
    between content tokens (token_sort_ratio is order-insensitive anyway)."""
    norm = _std_norm(s)
    if not norm:
        return ''
    toks = [t for t in norm.split(' ') if t and t not in _STANDARDIZE_STOPWORDS]
    return ' '.join(toks)


def _std_equality_key(s: str) -> str:
    """Grouping key for the AUTO exact-normalized-equality band.

    NFKC + lowercase + stopword-strip + remove ALL inter-token whitespace, so
    'BigQuery' / 'big query' / 'BIGQUERY' (and 'open metadata' / 'openmetadata')
    collapse to one canonical. Whitespace removal here is bounded to the
    high-precision equality grouping; the fuzzy REVIEW band still uses the
    single-space `_std_norm_stripped` form."""
    norm = _std_norm(s)
    if not norm:
        return ''
    toks = [t for t in norm.split(' ') if t and t not in _STANDARDIZE_STOPWORDS]
    return ''.join(toks)


def _discriminators(s: str) -> frozenset:
    """Extract version/ticket/step/trailing-int discriminators from a surface
    form. Used by (a) the family version_split guard — an entity carrying any
    discriminator is NOT projected onto a bare canonical — and (b) the REVIEW
    guard — a fuzzy pair is never surfaced across differing discriminators.
    """
    if not s:
        return frozenset()
    out = set()
    out |= set(re.findall(r'DPD-\d+', s))                 # Jira tickets
    out |= {m.group(0) for m in re.finditer(r'\d+\.\d+\.\d+', s)}  # semver
    out |= {m.lower().replace(' ', '') for m in re.findall(r'step\s*\d+', s, re.IGNORECASE)}
    m = re.search(r'(?<!\d)(\d+)\s*$', s)                 # standalone trailing int
    if m:
        out.add(m.group(1))
    return frozenset(out)


def _std_prefilter(entities, triplets):
    """Keep only entities that clear is_meaningful, are not generic stopwords,
    and are length>=4. Returns (kept_list, freq_dict) where freq_dict maps the
    entity surface form -> triplet occurrence count (used to pick canonicals)."""
    freq = defaultdict(int)
    for t in triplets:
        subj = t.get('subject')
        obj = t.get('object')
        if subj:
            freq[subj] += 1
        if obj:
            freq[obj] += 1

    kept = []
    for e in entities:
        if not e:
            continue
        es = e.strip()
        if len(es) < 4:
            continue
        if _std_norm(es) in _STANDARDIZE_STOPWORDS:
            continue
        if not entity_filter.is_meaningful(es):
            continue
        kept.append(es)
    return kept, freq


def _compile_families(config):
    """Read [standardization].families from config into a list of
    {canonical, regex, version_split} dicts. Invalid regexes are skipped."""
    out = []
    fams = (config or {}).get('standardization', {}).get('families', []) or []
    for fam in fams:
        canonical = (fam or {}).get('canonical')
        pattern = (fam or {}).get('match')
        if not canonical or not pattern:
            continue
        try:
            rx = re.compile(pattern)
        except re.error:
            continue
        out.append({
            'canonical': canonical,
            'regex': rx,
            'version_split': bool(fam.get('version_split', False)),
        })
    return out


def build_standardization_candidates(entities, triplets, config):
    """Build member->canonical standardization candidates (coverage lever).

    Args:
        entities: iterable of entity surface forms (subjects/objects).
        triplets: list of SPO dicts (for frequency-based canonical selection).
        config:   loaded config dict; reads [standardization].families and
                  [standardization].review_threshold.

    Returns:
        {"auto": [...], "review": [...], "hidden": [...]} where each pair is
        {"a": canonical, "b": variant, "reason": "..."}.

        - auto:   safe to apply (exact-normalized equality + family projection).
        - review: human-gated fuzzy near-matches (NEVER auto-applied).
        - hidden: reserved (always []).

    Does NOT call the dead `standardize_entities`. Projection only; pairwise
    fuzzy matches are confined to the REVIEW band and never auto-applied.
    """
    review_threshold = (config or {}).get('standardization', {}).get('review_threshold', 88)

    kept, freq = _std_prefilter(set(entities), triplets)
    families = _compile_families(config)

    auto = []
    auto_pairs_seen = set()   # (canonical, variant) dedup
    projected = set()         # entities already claimed by AUTO (skip in REVIEW)

    def _emit_auto(canonical, variant, reason):
        if canonical == variant:
            return
        key = (canonical, variant)
        if key in auto_pairs_seen:
            return
        auto_pairs_seen.add(key)
        auto.append({'a': canonical, 'b': variant, 'reason': reason})
        projected.add(variant)

    # --- AUTO band (a): exact-normalized equality -----------------------------
    norm_groups = defaultdict(list)
    for e in kept:
        nk = _std_equality_key(e)
        if not nk:
            continue
        norm_groups[nk].append(e)
    for nk, variants in norm_groups.items():
        uniq = list(dict.fromkeys(variants))
        if len(uniq) < 2:
            continue
        # canonical = most frequent surface form (tie-break: shorter, then sorted)
        canonical = sorted(uniq, key=lambda x: (-freq.get(x, 0), len(x), x))[0]
        for v in uniq:
            _emit_auto(canonical, v, 'exact-normalized-equality')

    # --- AUTO band (b): family projection ------------------------------------
    multi_family_skips = 0
    for e in kept:
        hits = [fam for fam in families if fam['regex'].search(e)]
        if len(hits) > 1:
            multi_family_skips += 1
            continue
        if len(hits) != 1:
            continue
        fam = hits[0]
        canonical = fam['canonical']
        # version_split: an entity carrying a discriminator (version/ticket/step/
        # trailing int) must NOT be projected onto the bare canonical.
        if fam['version_split'] and _discriminators(e):
            continue
        if _std_norm(e) == _std_norm(canonical):
            continue
        _emit_auto(canonical, e, f'family:{canonical}')

    if multi_family_skips:
        print(f"[standardize] {multi_family_skips} entities skipped (matched >1 family, ambiguous)")

    # --- REVIEW band: human-gated fuzzy near-matches --------------------------
    # Confined to entities NOT already claimed by AUTO. Bucketed by shared token
    # to avoid the full O(n^2) scan; guarded by discriminator equality so a merge
    # is NEVER surfaced across differing version/ticket/step.
    from rapidfuzz import fuzz

    review = []
    review_pairs_seen = set()

    review_pool = [e for e in kept if e not in projected]
    # token bucket: entity -> normalized tokens; index token -> entities
    norm_cache = {e: _std_norm_stripped(e) for e in review_pool}
    discr_cache = {e: _discriminators(e) for e in review_pool}
    token_index = defaultdict(set)
    for e in review_pool:
        toks = [t for t in norm_cache[e].split(' ') if len(t) >= 3]
        first = norm_cache[e].split(' ')[0] if norm_cache[e] else ''
        if first:
            token_index[first].add(e)
        for t in toks:
            token_index[t].add(e)

    candidate_pairs = set()
    for _tok, members in token_index.items():
        members = list(members)
        if len(members) < 2 or len(members) > 200:  # cap pathological buckets
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                candidate_pairs.add(tuple(sorted((a, b))))

    for a, b in candidate_pairs:
        na, nb = norm_cache[a], norm_cache[b]
        if not na or not nb:
            continue
        # discriminator guard: never surface a cross-version/ticket/step merge.
        if discr_cache[a] != discr_cache[b]:
            continue
        la, lb = len(na), len(nb)
        if la == 0 or lb == 0:
            continue
        if min(la, lb) / max(la, lb) < 0.5:
            continue
        score = fuzz.token_sort_ratio(na, nb)
        if score < review_threshold:
            continue
        # orient: longer/more-frequent surface form as `a` (canonical-ish)
        if (freq.get(a, 0), len(a)) >= (freq.get(b, 0), len(b)):
            canonical, variant = a, b
        else:
            canonical, variant = b, a
        key = (canonical, variant)
        if key in review_pairs_seen:
            continue
        review_pairs_seen.add(key)
        review.append({
            'a': canonical,
            'b': variant,
            'reason': f'fuzzy:token_sort_ratio={int(score)}',
        })

    return {'auto': auto, 'review': review, 'hidden': []}
    return new_triples 