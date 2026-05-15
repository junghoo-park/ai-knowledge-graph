"""Entity filtering for knowledge graph SYNTHESIZE pipeline.

Centralizes noise-entity rejection so the same rules apply across
prep / post-extract / expand-nodes / synthesize phases.
"""
import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Hard blocklist — frontmatter values, structural markers, generic words
# ---------------------------------------------------------------------------
ENTITY_BLOCKLIST = frozenset({
    # Wiki pipeline frontmatter status values
    "draft", "active", "vault", "personal", "team", "archived", "inbox",
    # Wiki category values
    "architecture", "pattern", "debugging", "research", "decision",
    "team-management", "code",
    # Korean section headers used by ai-kg generated notes
    "출처 노트", "관련 관계", "관련 관계 (ai-kg 추출)", "원문 발췌",
    "관계", "출처", "요약", "맥락", "결정", "근거",
    # Decision-record / generic structural headers
    "rationale", "context", "summary", "consequences",
    # Tool / source markers
    "graphify", "graphify expand-nodes", "ai-kg expand-nodes",
    "ai-kg-generated", "ai-kg",
    # Boolean / null literals
    "true", "false", "none", "null", "yes", "no",
    # Generic metadata words
    "document", "documents", "type", "status", "tags",
    # Single-digit numeric strings that slip past len check
    "0", "1", "2", "3",
})


# ---------------------------------------------------------------------------
# Regex-based rejections
# IMPORTANT: dot-leading pattern requires the trailing `\(` so that
# real paths like `.omc`, `.kg`, `.claude` are NOT filtered out — only
# leading-dot method invocations such as `.run(` are rejected.
# ---------------------------------------------------------------------------
BLOCK_PATTERNS = (
    re.compile(r"^-?\d+(\.\d+)?$"),          # pure number (int / float / neg)
    re.compile(r"^\d+(\.\d+)?\s*[%％]$"),    # percentage
    re.compile(r"^\d+\.\d+\s*[-–]"),         # cohesion score: "0.50 - moderately ..."
    re.compile(r"^\d+\s*\("),                # number + paren: "30 (5에서 ..."
    re.compile(r"^\d{4}-\d{2}-\d{2}"),       # ISO date prefix
    re.compile(r"/"),                         # any slash → path-like
    # File extension suffix — but NOT when the whole entity is just a leading-dot
    # identifier like `.omc`, `.kg`, `.claude` (those are real paths, must survive).
    re.compile(r"(?<!^)\.\w{2,5}$"),
    re.compile(r"^\[.*\]$"),                 # wrapped in brackets
    re.compile(r"^[\-•·▶▪◆]\s"),            # bullet-leader noise
    re.compile(r"^[^\w가-힣]+$"),            # pure punctuation
    re.compile(r"^\.\w+\("),                 # leading-dot method call only — protects .omc/.kg/.claude
)


def is_meaningful(entity: str) -> bool:
    """Return True iff `entity` survives the noise filter.

    Combines the 8 original checks from main.run_expand_nodes plus
    blocklist + bullet/punctuation/dot-method rejection.
    """
    if not entity:
        return False
    e = entity.strip()
    if not e:
        return False
    # Whitelist leading-dot path identifiers (e.g. .omc, .kg, .claude, .harness).
    # They look like extensions to the generic filter, but represent real paths
    # and must survive. Allow letters/digits/underscore/hyphen after the dot.
    if re.fullmatch(r"\.[\w-]{2,}", e):
        return True
    if len(e) < 4:
        return False
    if e.lower() in ENTITY_BLOCKLIST:
        return False
    for pat in BLOCK_PATTERNS:
        if pat.search(e):
            return False
    return True


# ---------------------------------------------------------------------------
# SYNTHESIZE overwrite guard
# ---------------------------------------------------------------------------
# Match `user_edited: true` only inside the YAML frontmatter block that
# starts at the very first line of the file (`---\n`) and ends at the next
# `---` line. This avoids body false positives such as code blocks or
# inline mentions of `user_edited: true`.
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)
_USER_EDITED_RE = re.compile(
    r"^\s*user_edited\s*:\s*(true|True|TRUE)\s*$",
    re.MULTILINE,
)


def _is_user_edited(page_path: Path) -> bool:
    """Return True iff ``page_path`` has ``user_edited: true`` in its YAML
    frontmatter.

    Used by SYNTHESIZE to skip overwriting human-modified entity pages.
    Returns False on:

    - non-existent files,
    - read errors,
    - files without leading YAML frontmatter,
    - frontmatter where ``user_edited`` is missing or set to anything
      other than a truthy literal (``true`` / ``True`` / ``TRUE``).
    """
    if not page_path or not page_path.is_file():
        return False
    try:
        text = page_path.read_text(encoding="utf-8")
    except OSError:
        return False
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return False
    fm_body = match.group(1)
    return _USER_EDITED_RE.search(fm_body) is not None


def passes_synthesize_filter(
    entity: str,
    source_files,
    triplet_count: int,
    min_sources: int = 2,
    min_freq: int = 3,
) -> bool:
    """Stricter SYNTHESIZE gate.

    Requires the entity to clear `is_meaningful` AND appear in at least
    `min_sources` distinct source files AND have at least `min_freq` triplets.
    """
    if not is_meaningful(entity):
        return False
    try:
        n_sources = len(source_files)
    except TypeError:
        n_sources = 0
    if n_sources < min_sources:
        return False
    if triplet_count < min_freq:
        return False
    return True
