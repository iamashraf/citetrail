"""Load the demo corpus: python load.py BASE_URL WRITE_TOKEN. Stdlib only."""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path


def parse(path: Path) -> tuple[str, dict]:
    """(document id, PUT body) from one markdown file with `key: value` front matter."""
    _, head, text = path.read_text().split("---\n", 2)
    meta = dict(line.split(": ", 1) for line in head.splitlines())
    text = text.lstrip("\n")
    body = {
        "revision": 1, "text": text, "labels": meta["labels"].split(","),
        "effective_date": meta["effective_date"],
        "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }  # fmt: skip
    if "supersedes" in meta:
        body |= {"supersedes": meta["supersedes"].split(","), "keep_superseded": True}
    return meta["id"], body


def files() -> list[Path]:
    """Oldest edition first, so each supersedes an id already stored."""
    return sorted(Path(__file__).parent.glob("demo-*.md"))


if __name__ == "__main__":
    base, token = sys.argv[1:3]
    for path in files():
        doc_id, body = parse(path)
        req = urllib.request.Request(
            f"{base}/v1/documents/{doc_id}", json.dumps(body).encode(), method="PUT",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )  # fmt: skip
        with urllib.request.urlopen(req) as res:
            print(doc_id, res.status)
