"""Task 1 and 2 of the ingest path: document checks and the atomic bundle build."""

import pytest

from citetrail.bundle import InvalidDocument, build, check_document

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
