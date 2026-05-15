"""Canonical ID utilities for knowledge graph entities.

Provides:
- `slugify`: deterministic, NFKC-normalized, Hangul-preserving slug.
- `AliasIndex`: persistent display-name ↔ canonical-id mapping with alias resolution.
"""
import json
import re
import unicodedata
from pathlib import Path
from typing import Optional


# Characters allowed inside the slug body (after NFKC normalize + lowercase).
# Keeps ASCII alphanumerics, Hangul syllables, and Hangul Jamo.
_SLUG_KEEP = re.compile(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ]+")
_MULTI_HYPHEN = re.compile(r"-{2,}")


def slugify(name: str, max_len: int = 80) -> str:
    """Return a canonical slug for `name`.

    Examples:
        slugify("NGINX Ingress Changelogs")     -> "nginx-ingress-changelogs"
        slugify("관련 관계 (ai-kg 추출)")        -> "관련-관계-ai-kg-추출"
        slugify("")                              -> ""

    Rules:
    - NFKC normalize, lowercase ASCII.
    - Preserve Hangul, drop all other punctuation / symbols.
    - Collapse whitespace + punctuation runs into a single hyphen.
    - Strip leading/trailing hyphens.
    - Truncate to `max_len` characters.
    """
    if not name:
        return ""
    s = unicodedata.normalize("NFKC", name)
    s = s.lower()
    s = _SLUG_KEEP.sub("-", s)
    s = _MULTI_HYPHEN.sub("-", s)
    s = s.strip("-")
    if max_len and len(s) > max_len:
        s = s[:max_len].rstrip("-")
    return s


class AliasIndex:
    """Persistent display-name -> canonical slug + alias resolution.

    Index file layout (JSON):
        {
          "canonical": {
              "nginx-ingress-changelogs": {
                  "display": "NGINX Ingress Changelogs",
                  "aliases": ["nginx ingress changelog", "ingress changelog"]
              }
          },
          "alias_to_canonical": {
              "nginx ingress changelog": "nginx-ingress-changelogs",
              "ingress changelog": "nginx-ingress-changelogs"
          }
        }
    """

    def __init__(self, index_path: Path):
        self.index_path = Path(index_path)
        self._data = self._load()

    # -- public API ---------------------------------------------------------

    def register(self, display_name: str, aliases: Optional[list] = None) -> str:
        """Register a display name (and optional aliases). Returns canonical slug."""
        canonical = slugify(display_name)
        if not canonical:
            return ""
        entry = self._data["canonical"].setdefault(
            canonical, {"display": display_name, "aliases": []}
        )
        # Always keep the first non-empty display we saw — stable identity.
        if not entry.get("display"):
            entry["display"] = display_name

        all_aliases = set(entry.get("aliases", []))
        if aliases:
            for a in aliases:
                if not a:
                    continue
                key = a.strip().lower()
                if not key:
                    continue
                all_aliases.add(key)
                self._data["alias_to_canonical"][key] = canonical
        # Also map the lowercased display itself as an alias for resolve().
        disp_key = display_name.strip().lower()
        if disp_key:
            self._data["alias_to_canonical"].setdefault(disp_key, canonical)
        entry["aliases"] = sorted(all_aliases)
        self._save()
        return canonical

    def resolve(self, name: str) -> Optional[str]:
        """Return canonical slug for `name`, or None if unknown."""
        if not name:
            return None
        # 1. exact slug match
        slug = slugify(name)
        if slug and slug in self._data["canonical"]:
            return slug
        # 2. alias map (lower-case raw match)
        key = name.strip().lower()
        if key in self._data["alias_to_canonical"]:
            return self._data["alias_to_canonical"][key]
        return None

    # -- internals ----------------------------------------------------------

    def _load(self) -> dict:
        if self.index_path.exists():
            try:
                obj = json.loads(self.index_path.read_text(encoding="utf-8"))
                obj.setdefault("canonical", {})
                obj.setdefault("alias_to_canonical", {})
                return obj
            except json.JSONDecodeError:
                pass
        return {"canonical": {}, "alias_to_canonical": {}}

    def _save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
