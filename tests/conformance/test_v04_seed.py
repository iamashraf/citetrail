"""A seed document (in the source dir, no manifest entry) that front matter supersedes is as
immutable as a retained edition (rev 7, E-38 note, S-7): a PUT is 409 superseded unless it repeats
the seed exactly. Seeds are built by hand, as citetrail build reads them."""

import pytest

from citetrail import bundle as okf
from citetrail.ingest import Store
from citetrail.reader import Reader
from retain_support import doc, failure

SA, SB, SC = "fees-sa", "fees-sb", "fees-sc"
SEEDS = ((SA, "2025-01-01", {"superseded_by": SB}), (SB, "2026-01-01", {}), (SC, "2026-06-01", {}))
SUPERSEDED = (409, "superseded", None)


def seeded(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name, eff, extra in SEEDS:
        front = {"labels": ["public"], "effective_date": eff} | extra
        (source / f"{name}.md").write_text(
            okf._front(front) + f"# Fees {name}\n\nCANARY-{name} fee is {len(name)}.\n"
        )
    s = Store(source, tmp_path / "bundle")
    s.start()
    return s


def current(s):
    reader = Reader(s.bundle)
    return {
        c.path for c in s.bundle.concepts.values()
        if reader.servable(c, frozenset({"public"}), False, None)
    }  # fmt: skip


def same(name="fees-sa", **kw):
    return doc(name, eff=dict((n, e) for n, e, _ in SEEDS)[name], **kw)


@pytest.fixture
def s(tmp_path):
    return seeded(tmp_path)


def untouched(s, before):
    assert (s.bundle.index_version, (s.source / f"{SA}.md").read_bytes()) == before
    assert current(s) == {"fees/fees-sb.md", "fees/fees-sc.md"} and s.get(SA) is None


def snapshot(s):
    return s.bundle.index_version, (s.source / f"{SA}.md").read_bytes()


def test_s7_a_put_of_a_superseded_seed_with_new_text_is_409_and_changes_nothing(s):
    before = snapshot(s)
    assert failure(s, SA, same(text="# Fees fees-sa\n\nA new fee.\n")) == SUPERSEDED
    assert failure(s, SA, same(revision=2)) == SUPERSEDED
    untouched(s, before)


def test_s7_a_put_of_a_superseded_seed_with_different_labels_is_409(s):
    before = snapshot(s)
    assert failure(s, SA, same(labels=("public", "verified"))) == SUPERSEDED
    untouched(s, before)


def test_s7_an_exact_repeat_of_a_superseded_seed_is_a_noop(s):
    before = snapshot(s)
    got, result = s.put(SA, same())
    assert result == "noop" and got["superseded_by"] == SB and got["index_version"] == before[0]
    untouched(s, before)


def test_s7_a_dry_run_gives_the_same_answers_and_stores_nothing(s):
    before = snapshot(s)
    assert failure(s, SA, same(text="# Fees fees-sa\n\nA new fee.\n")) == SUPERSEDED
    with pytest.raises(Exception) as err:
        s.put(SA, same(text="# Fees fees-sa\n\nA new fee.\n"), dry_run=True)
    assert err.value.status == 409 and err.value.error == "superseded"
    assert s.put(SA, same(), dry_run=True)[1] == "noop"
    untouched(s, before)


def test_s7_a_withdrawn_seed_is_a_final_tombstone_and_a_withdrawn_successor_changes_nothing(s):
    s.withdraw(SB)  # the successor goes: the old seed is still superseded, never current
    assert failure(s, SA, same(text="# Fees fees-sa\n\nA new fee.\n")) == SUPERSEDED
    assert SA not in {p.split("/")[-1][:-3] for p in current(s)}
    s.withdraw(SA)
    assert failure(s, SA, same()) == (409, "withdrawn", None)


def test_s7_the_refusal_survives_a_restart(s):
    assert failure(s, SA, same(text="# Fees fees-sa\n\nA new fee.\n")) == SUPERSEDED
    again = Store(s.source, s.out)
    again.start()
    assert failure(again, SA, same(text="# Fees fees-sa\n\nA new fee.\n")) == SUPERSEDED
    assert again.put(SA, same())[1] == "noop"
    assert current(again) == {"fees/fees-sb.md", "fees/fees-sc.md"}


def test_s7_a_put_of_a_seed_that_nothing_supersedes_still_works(s):
    got, result = s.put(SC, doc(SC, eff="2026-06-01", text="# Fees fees-sc\n\nA new fee.\n"))
    assert result == "applied" and got["state"] == "indexed" and "superseded_by" not in got
    assert s.put(SC, doc(SC, eff="2026-06-01", text="# Fees fees-sc\n\nA new fee.\n"))[1] == "noop"
    assert s.put(SB, same(SB))[1] == "applied"
