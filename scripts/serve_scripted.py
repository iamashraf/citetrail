"""Serve the real citetrail server over a bundle of corpus/synapse-docs with a SCRIPTED model.

Answers are canned (tests/synapse_ground/scripted.py), so no GPU or Ollama is needed.
Token: --token-file, else CITETRAIL_TOKEN. No token only with --insecure-localhost on loopback.
"""

import argparse
import contextlib
import os
import ssl
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests/synapse_ground")]

from scripted import SCRIPT, Model  # noqa: E402

from citetrail.backend import OKFBackend  # noqa: E402
from citetrail.bundle import Bundle, build  # noqa: E402
from citetrail.server import LOOPBACK, make_server, tls_context  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token-file", type=Path)
    ap.add_argument("--max-concurrency", type=int, default=2)
    ap.add_argument("--bundle", type=Path, help="build the bundle here (default: a tmp dir)")
    ap.add_argument(
        "--insecure-localhost", action="store_true", help="no token or TLS; loopback only"
    )
    ap.add_argument("--tls-cert", type=Path)
    ap.add_argument("--tls-key", type=Path)
    ap.add_argument("--tls-client-ca", type=Path)
    ap.add_argument(
        "--tls-client-san", action="append", default=[], help="allowed client URI SAN, repeatable"
    )
    return ap


def _refusal(args: argparse.Namespace, tls_files: list[Path | None]) -> str | None:
    """Why the flags cannot start a server, or None."""
    if any(tls_files) and not all(tls_files):
        return "--tls-cert, --tls-key, --tls-client-ca go together"
    if (all(tls_files) or args.tls_client_san) and args.insecure_localhost:
        return "--insecure-localhost cannot be combined with --tls-*"
    if not all(tls_files) and not args.insecure_localhost:
        return "mTLS is required (--tls-cert, --tls-key, --tls-client-ca)"
    return None


def _token(args: argparse.Namespace) -> str | None:
    return (
        args.token_file.read_text().strip()
        if args.token_file
        else os.environ.get("CITETRAIL_TOKEN", "")
    ) or None


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    tls_files = [args.tls_cert, args.tls_key, args.tls_client_ca]
    if reason := _refusal(args, tls_files):
        print(f"refusing to start: {reason}", file=sys.stderr)
        return 2
    try:
        context = tls_context(*map(str, tls_files)) if all(tls_files) else None
    except OSError, ssl.SSLError:
        print("refusing to start: cannot load the TLS files, check them", file=sys.stderr)
        return 2

    if context and not args.tls_client_san:
        print(
            "WARNING: no --tls-client-san: any client identity from the client CA is accepted.",
            file=sys.stderr,
        )
    token = _token(args)
    if token is None and not (args.insecure_localhost and args.host in LOOPBACK):
        print(
            "refusing to start: set --token-file or CITETRAIL_TOKEN, "
            "or pass --insecure-localhost with a loopback --host",
            file=sys.stderr,
        )
        return 2

    out = args.bundle or Path(tempfile.mkdtemp(prefix="citetrail-scripted-")) / "bundle"
    build(ROOT / "corpus/synapse-docs", out)
    backend = OKFBackend(Bundle(out), Model(SCRIPT))
    server = make_server(
        backend,
        token,
        args.host,
        args.port,
        args.max_concurrency,
        tls=context,
        client_sans=tuple(args.tls_client_san),
    )
    print(f"{'https' if context else 'http'}://{args.host}:{server.server_address[1]}", flush=True)
    print("SCRIPTED MODEL: answers are canned, not real", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
