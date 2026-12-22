"""A one-page local UI. Bound to 127.0.0.1 only."""

from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

from citetrail.contract import KnowledgeBackend, KnowledgeUnavailable, Tier

HOST = "127.0.0.1"
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>citetrail</title>
<style>body{{font:16px system-ui;max-width:44rem;margin:2rem auto;padding:0 1rem}}
input{{width:75%;font:inherit}}button{{font:inherit}}pre{{white-space:pre-wrap}}</style>
<h1>Ask the bank's documents</h1>
<form><label for="q">Question</label><br>
<input id="q" name="q" maxlength="500" value="{q}" required> <button>Ask</button></form>
{result}</html>"""


def render(backend: KnowledgeBackend, question: str, tier: Tier) -> str:
    result = ""
    if question:
        try:
            a = backend.answer(question, tier=tier)
        except KnowledgeUnavailable as err:
            result = f"<h2>Unavailable</h2><p>{escape(str(err))}</p>"
        else:
            files = "".join(
                f"<li><details><summary>{escape(c.heading_path)} ({escape(c.document)}, "
                f"effective {escape(c.effective_date)})</summary><pre>{escape(c.text)}</pre>"
                "</details></li>"
                for c in a.citations
            )
            steps = "".join(f"<li>{escape(s)}</li>" for s in a.trace)
            result = (
                f"<h2>{'Declined' if a.declined else 'Answer'}</h2><p>{escape(a.answer)}</p>"
                f"<h2>Sources</h2><ul>{files or '<li>none</li>'}</ul>"
                f"<h2>Files read and path taken</h2><ol>{steps}</ol>"
            )
    return PAGE.format(q=escape(question), result=result)


def make_server(backend: KnowledgeBackend, port: int, tier: Tier) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            port = self.server.server_address[1]
            # A foreign Host header means DNS rebinding.
            if self.headers.get("Host") not in (f"{HOST}:{port}", f"localhost:{port}"):
                return self.send_error(403)
            if url.path != "/":
                return self.send_error(404)
            question = parse_qs(url.query).get("q", [""])[0].strip()[:500]
            body = render(backend, question, tier).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'",
            )
            self.end_headers()
            self.wfile.write(body)

    return HTTPServer((HOST, port), Handler)
