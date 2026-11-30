"""suggest-links --apply 가 frontmatter 를 잃지 않는지 (하네스 감사 #32).

`title: Airflow: RBAC` 처럼 따옴표 없는 콜론은 yaml.safe_load 예외 → 예전엔 fm={} 로 바뀌어
linked_to 만 남기고 title·tags 가 지워졌다. 닫힘 누락·주석만·falsy 스칼라도 같은 손실 경로다.
"""
import argparse
import json

import pytest
import yaml

from src.knowledge_graph.main import run_suggest_links

BODY = "\nAirflow RBAC body\n"
OK = "---\ntitle: Airflow RBAC ok\ntags: [airflow]\n---\n" + BODY
UNTOUCHED = {
    "broken.md": "---\ntitle: Airflow: RBAC\ntags: [airflow]\n---\n" + BODY,
    "unclosed.md": "---\ntitle: Airflow RBAC\ntags: [airflow]\n" + BODY,
    "comment_only.md": "---\n# keep me\n---\n" + BODY,
    "falsy_list.md": "---\n[]\n---\n" + BODY,
    "falsy_zero.md": "---\n0\n---\n" + BODY,
    "falsy_false.md": "---\nfalse\n---\n" + BODY,
}
NO_FM = "Airflow RBAC body\n"


def _setup(tmp_path):
    vault = tmp_path / "vault"
    out = tmp_path / "out"
    ideas = vault / "Resources/Ideas"
    ideas.mkdir(parents=True)
    (vault / "Resources/Knowledge").mkdir(parents=True)
    out.mkdir()
    files = {"ok.md": OK, "no_fm.md": NO_FM, **UNTOUCHED}
    for name, text in files.items():
        (ideas / name).write_text(text, encoding="utf-8")
    (vault / "Resources/Knowledge/cand.md").write_text("---\ntitle: cand\n---\nbody\n", encoding="utf-8")
    sources = [f"Resources/Ideas/{n}" for n in files] + ["Resources/Knowledge/cand.md"]
    triplets = [
        {"subject": "Airflow", "predicate": "uses", "object": "RBAC", "_source_file": src}
        for src in sources
    ]
    (out / ".all_triplets.json").write_text(json.dumps(triplets), encoding="utf-8")
    args = argparse.Namespace(
        input=str(vault), output_dir=str(out), target="Resources/Ideas",
        apply=True, merge=False, yes=True,
    )
    run_suggest_links(args, {})
    return ideas


@pytest.mark.parametrize("name", sorted(UNTOUCHED))
def test_unsafe_frontmatter_left_byte_identical(tmp_path, name):
    ideas = _setup(tmp_path)
    assert (ideas / name).read_bytes() == UNTOUCHED[name].encode("utf-8")


def test_valid_frontmatter_still_gets_linked_to(tmp_path):
    ideas = _setup(tmp_path)
    text = (ideas / "ok.md").read_text(encoding="utf-8")
    assert text.endswith("\n---\n" + BODY)  # 기존 파일 출력 바이트 불변
    fm = yaml.safe_load(text.split("---")[1])
    assert fm["linked_to"] == ["[[cand]]"]
    assert fm["title"] == "Airflow RBAC ok"
    assert fm["tags"] == ["airflow"]


def test_no_frontmatter_gets_new_block_with_newline_before_body(tmp_path):
    ideas = _setup(tmp_path)
    text = (ideas / "no_fm.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    assert text.endswith("\n---\n" + NO_FM)
    assert yaml.safe_load(text.split("---")[1]) == {"linked_to": ["[[cand]]"]}
