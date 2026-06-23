"""Pytest bootstrap: make `from src.knowledge_graph... import ...` work.

Mirrors generate-graph.py's sys.path setup — inserts the repo root (the
directory that contains the `src/` package) onto sys.path so the package
imports resolve identically under pytest and under the CLI entry point.
"""
import os
import sys

# tests/ -> repo root
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
