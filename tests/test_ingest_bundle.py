"""Task 1 and 2 of the ingest path: document checks and the atomic bundle build."""

import shutil
from pathlib import Path

import pytest

from citetrail import bundle as okf
from citetrail.bundle import Bundle, InvalidDocument, build, check_document

CORPUS = Path(__file__).parents[1] / "corpus/synapse-docs"
CORPUS_VERSION = (
    "f51925972d2244e30b6fadf301839f0005c913a4e98dd08ee39cd532c2ac2962"  # before atomic build
)

GOOD = "# Title\n\nA first paragraph.\n"


def test_unit_a_good_document_passes():
    check_document("fees-cards-2026", {"superseded_by": None}, GOOD)
    check_document("a", {"superseded_by": "fees-old"}, GOOD + "\n---\nmore\n")


@pytest.mark.parametrize(
    "doc_id",
    ["../x", ".hidden", "Fees", "index", "log", "readme", "a" * 101, "", "-a", "a b", "a/b", "é"],
)
def test_unit_bad_ids_are_refused(doc_id):
    with pytest.raises(InvalidDocument) as err:
        check_document(doc_id, {}, GOOD)
    assert err.value.field == "id"


def test_unit_id_boundary_100_chars():
    check_document("a" * 100, {}, GOOD)


@pytest.mark.parametrize(
    "text",
    [
        "---\naudience: public\n---\n# T\n\np\n",  # smuggled front matter
        "no title\n\np\n",
        "# Title\nno blank line\n",
        "# Title\n\n",
        "# Title\n\n\n\nlate paragraph\n",
        "# \n\np\n",
        "intro\n# Title\n\np\n",
        GOOD + "\n# Related\n\n* [x](/y.md)\n",
        "",
    ],
)
def test_unit_bad_text_is_refused(text):
    with pytest.raises(InvalidDocument) as err:
        check_document("ok", {}, text)
    assert err.value.field == "text"


@pytest.mark.parametrize("newer", ["../x", "Bad", 5, "self", ""])
def test_unit_bad_superseded_by_is_refused(newer):
    with pytest.raises(InvalidDocument) as err:
        check_document("self", {"superseded_by": newer}, GOOD)
    assert err.value.field == "superseded_by"


def test_build_rejects_a_bad_source_file_by_name_without_its_text(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "Fees.md").write_text("---\naudience: public\n---\n# T\n\nSECRETCANARY\n")
    with pytest.raises(ValueError) as err:
        build(src, tmp_path / "bundle")
    assert "SECRETCANARY" not in str(err.value) and "Fees.md" in str(err.value)


# --- task 2: atomic build -------------------------------------------------------------------


def doc(front: str, title: str = "T", para: str = "Body.") -> str:
    return f"---\n{front}\n---\n# {title}\n\n{para}\n"


@pytest.fixture
def src(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "fees-a.md").write_text(doc("audience: public\neffective_date: 2026-01-01", "A"))
    return src


def test_build_output_and_index_version_are_unchanged_by_the_swap(tmp_path):
    out = tmp_path / "bundle"
    assert build(CORPUS, out) == 33
    assert out.is_symlink() and Bundle(out).index_version == CORPUS_VERSION
    assert out.resolve().name == f"bundle.{CORPUS_VERSION}"
    assert build(CORPUS, out) == 33  # identical content: same version, one directory
    assert Bundle(out).index_version == CORPUS_VERSION
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bundle", f"bundle.{CORPUS_VERSION}"]


def test_a_change_makes_a_new_version_and_removes_the_old(tmp_path, src):
    out = tmp_path / "bundle"
    build(src, out)
    first = Bundle(out).index_version
    (src / "fees-b.md").write_text(doc("audience: public\neffective_date: 2026-01-01", "B"))
    build(src, out)
    second = Bundle(out).index_version
    assert first != second
    assert sorted(p.name for p in tmp_path.glob("bundle.*")) == [f"bundle.{second}"]


def test_a_plain_bundle_dir_is_migrated_to_a_symlink(tmp_path, src):
    out = tmp_path / "bundle"
    build(src, out)
    plain = tmp_path / "plain"
    shutil.copytree(out.resolve(), plain)  # what an older build left behind
    out.unlink()
    shutil.rmtree(tmp_path.glob("bundle.*").__next__())
    plain.rename(out)
    version = Bundle(out).index_version
    assert not out.is_symlink()
    build(src, out)
    assert out.is_symlink() and Bundle(out).index_version == version


@pytest.mark.parametrize("fail", ["render", "load", "rename", "point"])
def test_a_crash_between_steps_keeps_the_old_bundle_loadable(tmp_path, src, monkeypatch, fail):
    out = tmp_path / "bundle"
    build(src, out)
    old = Bundle(out).index_version
    (src / "fees-b.md").write_text(doc("audience: public\neffective_date: 2026-01-01", "B"))

    def boom(*a, **k):
        raise OSError("killed")

    target = {
        "render": (okf, "_render"),
        "load": (okf, "Bundle"),
        "rename": (okf.os, "replace"),
        "point": (okf, "_point"),
    }[fail]
    if fail == "load":  # the first Bundle() after the render is the load check
        monkeypatch.setattr(okf, "Bundle", boom)
    else:
        monkeypatch.setattr(*target, boom)
    with pytest.raises(OSError):
        build(src, out)
    monkeypatch.undo()
    assert Bundle(out).index_version == old
    assert len(Bundle(out).concepts) == 1
    build(src, out)  # and the retry works
    assert len(Bundle(out).concepts) == 2


def test_stray_temp_dirs_from_a_killed_build_are_swept(tmp_path, src):
    out = tmp_path / "bundle"
    build(src, out)
    (tmp_path / "bundle.tmp-dead").mkdir()
    (tmp_path / "bundle.tmp-dead" / "x.md").write_text("x")
    (tmp_path / "bundle.link-dead").symlink_to("nowhere")
    build(src, out)
    assert sorted(p.name for p in tmp_path.glob("bundle.*")) == [
        f"bundle.{Bundle(out).index_version}"
    ]


def test_a_withdrawn_successor_leaves_the_old_edition_deprecated_with_no_successor(tmp_path, src):
    (src / "fees-old.md").write_text(
        doc("audience: public\neffective_date: 2025-01-01\nsuperseded_by: fees-gone", "Old")
    )
    out = tmp_path / "bundle"
    build(src, out)
    meta = Bundle(out).concepts["fees/fees-old.md"].meta
    assert meta["status"] == "deprecated" and "superseded_by" not in meta
