"""Second opinion on a drafted answer: does a quoted passage answer exactly this question?

Replay over a saved eval report: python -m citetrail.checker reports/eval.json reports/checker.json
"""

import json
import re
import sys
import unicodedata
from datetime import date
from pathlib import Path
from string import Template

from citetrail.backend import load_config
from citetrail.bundle import Bundle, Concept, edition_year
from citetrail.figures import figures
from citetrail.llm import LLMClient, OllamaClient

PROMPTS = Path(__file__).parents[2] / "prompts"


def _tool(**params: str) -> list[dict]:
    schema = {
        "type": "object",
        "properties": {name: {"type": kind} for name, kind in params.items()},
        "required": list(params),
    }
    return [{"type": "function", "function": {"name": "verdict", "parameters": schema}}]


QUOTE_TOOLS = _tool(reason="string", accept="boolean", quote="string")
MATCH_TOOLS = _tool(
    asked="string",
    stated="string",
    own_account="boolean",
    other_organisation="boolean",
    accept="boolean",
)
# models retype hyphens and apostrophes with look-alike characters
_LOOKALIKES = str.maketrans("\u2010\u2011\u2012\u2013\u2014\u2018\u2019\u201c\u201d", "-----''\"\"")


def _norm(text: str) -> str:
    """Ignore Markdown marks, table pipes and look-alikes; words and figures must match."""
    text = unicodedata.normalize("NFKC", text).translate(_LOOKALIKES)
    return " ".join(re.sub(r"[*_`|]", " ", text).split()).lower()


def quoted_from(quote: str, cited: list[Concept]) -> bool:
    """Every line of the quote is word for word in a cited file; table rules are skipped."""
    lines = [n for line in quote.splitlines() if (n := _norm(line)).strip("-: ")]
    bodies = [_norm(c.body) for c in cited]
    return bool(lines) and all(len(n) >= 3 and any(n in b for b in bodies) for n in lines)


def _ask(llm: LLMClient, name: str, tools: list[dict], **values: object) -> dict:
    """The verdict arguments, or {} when the reply is unusable."""
    prompt = Template((PROMPTS / name).read_text()).substitute(values)
    try:
        reply = json.loads(
            llm.chat([{"role": "user", "content": prompt}], tools=tools, temperature=0)
        )
        return reply if isinstance(reply, dict) else {}
    except ValueError:
        return {}


def match(question: str, quote: str, cited: list[Concept], llm: LLMClient) -> str | None:
    """Blind check: sees the question and the quote, never the draft answer."""
    title = "; ".join(str(c.meta.get("title", c.path)) for c in cited)
    reply = _ask(llm, "match.txt", MATCH_TOOLS, question=question, title=title, quote=quote)
    if reply.get("own_account") is not False or reply.get("other_organisation") is not False:
        return "scope"
    return None if reply.get("accept") is True else "mismatch"


def check(
    question: str, answer: str, cited: list[Concept], llm: LLMClient, today: date
) -> tuple[str | None, str]:
    """(why it is rejected, or None; the supporting quote). Anything unclear is a rejection."""
    files = "\n\n".join(
        f"File {c.path} (effective {c.meta.get('x-synapse-effective_date')}):\n{c.body}"
        for c in cited
    )
    reply = _ask(
        llm, "checker.txt", QUOTE_TOOLS, today=today, question=question, answer=answer, files=files
    )
    quote = str(reply.get("quote") or "")
    if "accept" not in reply:
        return "unusable", quote
    if reply["accept"] is not True:
        return "rejected", quote
    return code_check(answer, quote, cited) or match(question, quote, cited, llm), quote


def code_check(answer: str, quote: str, cited: list[Concept]) -> str | None:
    if not quoted_from(quote, cited):
        return "quote"
    # an answer may name the year of the edition it cites
    years = {("", str(y)) for c in cited if (y := edition_year(c))}
    return None if figures(answer) <= figures(quote) | years else "figures"


def replay(report: Path, out: Path, config: Path = Path("config.yaml")) -> None:
    cfg = load_config(config)
    bundle = Bundle(config.parent / cfg["bundle"])
    by_stem = {Path(p).stem: c for p, c in bundle.concepts.items()}
    llm = OllamaClient(cfg["model"], cfg["base_url"], cfg["num_ctx"])
    today = cfg.get("today") or date.today()
    rows = [r for r in json.loads(report.read_text()) if r["outcome"] not in ("declined", "error")]
    done = []
    for i, r in enumerate(rows, 1):
        cited = [by_stem[s] for s in r["cited"]]
        reason, quote = check(r["question"], r["answer"], cited, llm, today)
        done.append({"id": r["id"], "outcome": r["outcome"], "rejected": reason, "quote": quote})
        out.write_text(json.dumps(done, indent=1))  # kept if the run is interrupted
        verdict = reason or "accepted"
        print(f"{i}/{len(rows)} {r['id']} {r['outcome']} -> {verdict}", file=sys.stderr)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]))
