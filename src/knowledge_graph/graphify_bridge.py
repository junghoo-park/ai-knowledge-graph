"""Read-only bridge from graphify outputs to ai-kg entity pages.

Phase 1 design (spec: docs/superpowers/specs/2026-05-15-ai-kg-synthesize-design.md):

- SYNTHESIZE writes per-entity pages in ``Resources/Knowledge/entities/``.
- Each entity page renders a ``## Code Repos`` section linking to graphify
  graphs in registered repos.
- This module is the policy boundary: read-only (``trust: recall_only``),
  no entity-page mutations, no graph-file mutations.
- Matching is intentionally simple: case-insensitive substring of the
  entity name against graph node labels / ids. Fuzzy matching is out of
  scope for Phase 1.

The bridge degrades gracefully when:

- ``repo-registry.json`` does not exist.
- A repo lacks a ``graphify.vault_graph`` field.
- The referenced ``graph.json`` file is missing or malformed.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional


_NON_WORD = re.compile(r"[^\w가-힣]+")


class GraphifyBridge:
    """Read-only accessor for graphify graphs declared in repo-registry.json.

    The bridge is a thin policy wrapper: it never writes, never resolves
    paths outside the vault, and never raises on missing inputs.
    """

    def __init__(self, repo_registry_path: Path) -> None:
        self.registry_path = Path(repo_registry_path)
        self._registry: Optional[dict] = None
        self._vault_root: Optional[Path] = None
        self._load_registry()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _load_registry(self) -> None:
        if not self.registry_path.is_file():
            return
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        self._registry = data
        vault_path = data.get("vault_path")
        if isinstance(vault_path, str) and vault_path:
            self._vault_root = Path(vault_path)
        else:
            # Fallback: assume registry sits at <vault>/.harness/repo-registry.json
            self._vault_root = self.registry_path.resolve().parent.parent

    def _iter_repos(self):
        if not self._registry:
            return
        repos = self._registry.get("repositories")
        if not isinstance(repos, list):
            return
        for repo in repos:
            if isinstance(repo, dict):
                yield repo

    def _resolve_graph_path(self, vault_graph: str) -> Optional[Path]:
        """Resolve a ``graphify.vault_graph`` field to an absolute Path.

        Returns ``None`` if the file does not exist.
        """
        if not vault_graph or not self._vault_root:
            return None
        candidate = (self._vault_root / vault_graph).resolve()
        if not candidate.is_file():
            return None
        return candidate

    @staticmethod
    def _load_graph(path: Path) -> Optional[dict]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        return data

    @staticmethod
    def _node_labels(graph: dict):
        """Yield candidate label strings for each node in the graph."""
        nodes = graph.get("nodes")
        if not isinstance(nodes, list):
            return
        for node in nodes:
            if not isinstance(node, dict):
                continue
            for key in ("label", "name", "id"):
                value = node.get(key)
                if isinstance(value, str) and value.strip():
                    yield value

    @staticmethod
    def _matches(entity_name: str, label: str) -> Optional[str]:
        """Return match type ('exact' | 'fuzzy') or None.

        - exact: case-insensitive full string equality after stripping
          non-word characters.
        - fuzzy: case-insensitive substring inclusion either direction.
        """
        if not entity_name or not label:
            return None
        e_norm = _NON_WORD.sub("", entity_name).lower()
        l_norm = _NON_WORD.sub("", label).lower()
        if not e_norm or not l_norm:
            return None
        if e_norm == l_norm:
            return "exact"
        if e_norm in l_norm or l_norm in e_norm:
            return "fuzzy"
        return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get_entity_links(self, entity_name: str) -> list[dict]:
        """Return graphify links matching ``entity_name``.

        Each item is ``{"repo": str, "graph_path": str, "match_type": str}``
        where ``graph_path`` is the registry-declared relative path
        (vault-relative, for use inside vault markdown).
        """
        if not entity_name or not self._registry:
            return []

        results: list[dict] = []
        for repo in self._iter_repos():
            graphify = repo.get("graphify")
            if not isinstance(graphify, dict):
                continue
            vault_graph = graphify.get("vault_graph")
            if not isinstance(vault_graph, str) or not vault_graph:
                continue

            graph_file = self._resolve_graph_path(vault_graph)
            if graph_file is None:
                continue
            graph = self._load_graph(graph_file)
            if graph is None:
                continue

            best: Optional[str] = None
            for label in self._node_labels(graph):
                match = self._matches(entity_name, label)
                if match == "exact":
                    best = "exact"
                    break
                if match == "fuzzy" and best is None:
                    best = "fuzzy"
            if best is None:
                continue

            repo_name = repo.get("name") or repo.get("repo_id") or "repo"
            results.append({
                "repo": str(repo_name),
                "graph_path": vault_graph,
                "match_type": best,
            })
        return results

    def format_code_repos_section(self, entity_name: str) -> str:
        """Render the ``## Code Repos`` section for an entity page.

        Returns an empty string when no matches are found, so callers can
        unconditionally append the result.
        """
        links = self.get_entity_links(entity_name)
        if not links:
            return ""
        lines = ["## Code Repos", ""]
        for link in links:
            lines.append(
                f"- [{link['repo']}]({link['graph_path']}) — graphify 결과"
                f" ({link['match_type']})"
            )
        lines.append("")
        return "\n".join(lines)
