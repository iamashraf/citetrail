import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from citetrail.bundle import Bundle, build, is_stale, split_front_matter

SOURCE = Path(__file__).parents[1] / "corpus/synapse-docs"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("b") / "bundle"
    return out, build(SOURCE, out), Bundle(out)


def numbers(text):
    return Counter(re.findall(r"[£$€]?\d(?:[\d,.]*\d)?%?", text))


def test_every_document_body_and_figure_is_preserved_exactly(built):
    _, count, bundle = built
    sources = [p for p in SOURCE.glob("*.md") if p.name != "README.md"]
    assert count == len(sources) == len(bundle.concepts) == 33
    by_name = {Path(p).name: c for p, c in bundle.concepts.items()}
    for src in sources:
        original = split_front_matter(src.read_bytes().decode())[1]
        concept = by_name[src.name]
        assert concept.body == original
        assert numbers(concept.body) == numbers(original)


def test_frontmatter_follows_okf(built):
    out, _, bundle = built
    root = split_front_matter((out / "index.md").read_text())[0]
    assert root["okf_version"] == "0.3"
    old = bundle.concepts["fees/fees-cards-2025.md"].meta
    assert old["status"] == "deprecated" and old["superseded_by"] == "/fees/fees-cards.md"
    for path, concept in bundle.concepts.items():
        assert concept.meta["type"] and isinstance(concept.meta["tags"], list), path
        assert "verified" not in concept.meta and "stale_after" not in concept.meta
    for file in out.rglob("index.md"):
        if file != out / "index.md":
            assert not file.read_text().startswith("---")
    for file in out.rglob("*.md"):
        text = file.read_text()
        if text.startswith("---"):
            assert isinstance(yaml.safe_load(text.split("---\n")[1]), dict)


def test_all_links_resolve_and_index_lists_every_concept(built):
    out, _, bundle = built
    linked = set()
    for file in out.rglob("*.md"):
        path = file.relative_to(out).as_posix()
        for target in re.findall(r"\]\(([^)]+)\)", file.read_text()):
            resolved = bundle.resolve(target, path)
            assert resolved, (path, target)
            if file.name == "index.md":
                linked.add(resolved)
    assert set(bundle.concepts) <= linked


def test_resolve_stays_inside_the_bundle(built):
    bundle = built[2]
    assert bundle.resolve("fees-cards.md", "fees/index.md") == "fees/fees-cards.md"
    assert bundle.resolve("../fees/", "guides/index.md") == "fees/index.md"
    for bad in ("../../config.yaml", "/etc/passwd", "file:///etc/passwd", "fees/../../x.md"):
        assert bundle.resolve(bad) is None


def test_build_refuses_to_replace_a_foreign_directory(tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(ValueError):
        build(SOURCE, tmp_path)
    assert (tmp_path / "keep.txt").exists()


def test_stale_after():
    now = datetime(2026, 6, 1, tzinfo=UTC)
    assert not is_stale(None, now)
    assert not is_stale("2027-01-01", now)
    assert is_stale("2026-01-01T00:00:00Z", now)
    assert is_stale("soon", now)


def test_index_lines_list_each_documents_section_headings(built):
    out = built[0]
    lines = (out / "products/index.md").read_text().splitlines()
    line = next(x for x in lines if "credit-card-rewards" in x)
    assert "Sections: Cashback; " in line and "Switching from a Standard card" in line
