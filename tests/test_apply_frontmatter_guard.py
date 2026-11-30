"""suggest-links --apply 가 파싱 불가 frontmatter 를 `{}` 로 덮어쓰지 않는지 (하네스 감사 #32).

`title: Airflow: RBAC` 처럼 따옴표 없는 콜론은 yaml.safe_load 예외 → 예전엔 fm={} 로 바뀌어
linked_to 만 남기고 title·tags 가 지워졌다.
"""
import argparse
import json

import yaml

from src.knowledge_graph.main import run_suggest_links

BROKEN = "---\ntitle: Airflow: RBAC\ntags: [airflow]\n---\n\nAirflow RBAC body\n"
OK = "---\ntitle: Airflow RBAC ok\ntags: [airflow]\n---\n\nAirflow RBAC body\n"


def _setup(tmp_path):
    vault = tmp_path / "vault"
    out = tmp_path / "out"
    (vault / "Resources/Ideas").mkdir(parents=True)
    (vault / "Resources/Knowledge").mkdir(parents=True)
    out.mkdir()
    (vault / "Resources/Ideas/broken.md").write_text(BROKEN, encoding="utf-8")
    (vault / "Resources/Ideas/ok.md").write_text(OK, encoding="utf-8")
    (vault / "Resources/Knowledge/cand.md").write_text("---\ntitle: cand\n---\nbody\n", encoding="utf-8")
    triplets = [
        {"subject": "Airflow", "predicate": "uses", "object": "RBAC", "_source_file": src}
        for src in ("Resources/Ideas/broken.md", "Resources/Ideas/ok.md", "Resources/Knowledge/cand.md")
    ]
    (out / ".all_triplets.json").write_text(json.dumps(triplets), encoding="utf-8")
    args = argparse.Namespace(
        input=str(vault), output_dir=str(out), target="Resources/Ideas",
        apply=True, merge=False, yes=True,
    )
    return vault, args


def test_broken_frontmatter_left_byte_identical(tmp_path):
    vault, args = _setup(tmp_path)
    run_suggest_links(args, {})
    assert (vault / "Resources/Ideas/broken.md").read_bytes() == BROKEN.encode("utf-8")


def test_valid_frontmatter_still_gets_linked_to(tmp_path):
    vault, args = _setup(tmp_path)
    run_suggest_links(args, {})
    text = (vault / "Resources/Ideas/ok.md").read_text(encoding="utf-8")
    fm = yaml.safe_load(text.split("---")[1])
    assert fm["linked_to"] == ["[[cand]]"]
    assert fm["title"] == "Airflow RBAC ok"
    assert fm["tags"] == ["airflow"]
