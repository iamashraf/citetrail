"""citetrail build | ask | serve | eval"""

import json
import os
import ssl
import threading
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from citetrail import bundle as okf
from citetrail import eval as evaluation
from citetrail import ingest
from citetrail import server as webserver
from citetrail.backend import load_backend, load_config
from citetrail.contract import KnowledgeUnavailable
from citetrail.generations import bundle_lock
from citetrail.llm import OllamaClient

app = typer.Typer(no_args_is_help=True)
Config = Annotated[Path, typer.Option(help="config file")]
CONFIG = Path("config.yaml")
Verified = Annotated[bool, typer.Option(help="include existing-customer documents")]


@app.command()
def build(source: Path = Path("corpus/synapse-docs"), config: Config = CONFIG):
    """Turn the documents into an OKF bundle."""
    out = config.parent / load_config(config)["bundle"]
    with bundle_lock(out):  # a serving process that ingests holds the same lock
        typer.echo(f"{okf.build(source, out)} concepts written to {out}")


@app.command()
def ask(question: str, config: Config = CONFIG, verified: Verified = False):
    """Ask one question."""
    try:
        a = load_backend(config).answer(question, tier="verified" if verified else "unverified")
    except KnowledgeUnavailable as err:
        typer.echo(str(err), err=True)
        raise typer.Exit(1) from err
    typer.echo(a.answer)
    typer.echo("sources: " + (", ".join(c.document for c in a.citations) or "none"))
    typer.echo("path:\n  " + "\n  ".join(a.trace))


def serve_limits(cfg: dict, slots: int | None) -> tuple[int, dict]:
    """The model slots, and the queue and cache settings for make_server, from the config file.
    --max-concurrency wins over model_slots. A wrong value is a ValueError, never a guess."""
    slots = slots if slots is not None else cfg.get("model_slots", 1)
    limits = {
        "queue_max": cfg.get("queue_max", 0),
        "min_service_s": cfg.get("min_service_s", 1.0),
        "cache_ttl_s": cfg.get("answer_ttl_s", 300.0),
        "service_s": cfg.get("service_s"),
    }
    whole = lambda v, low: type(v) is int and v >= low  # noqa: E731
    number = lambda v, low: type(v) in (int, float) and v >= low  # noqa: E731
    if not whole(slots, 1):
        raise ValueError("model_slots (or --max-concurrency) must be a whole number, at least 1")
    if not whole(limits["queue_max"], 0):
        raise ValueError("queue_max must be a whole number, 0 or more")
    if not number(limits["min_service_s"], 0.001):
        raise ValueError("min_service_s must be a number of seconds above 0")
    if limits["service_s"] is not None and not number(limits["service_s"], 0.001):
        raise ValueError("service_s must be a number of seconds above 0")
    if not number(limits["cache_ttl_s"], 0):
        raise ValueError("answer_ttl_s must be a number of seconds, 0 or more (0 turns it off)")
    return slots, limits


@app.command()
def serve(
    config: Config = CONFIG,
    host: str = webserver.HOST,
    port: int = 8765,
    max_concurrency: Annotated[
        int | None, typer.Option(help="model slots; default model_slots in the config, else 1")
    ] = None,
    tls_cert: Annotated[Path | None, typer.Option(help="server certificate (PEM)")] = None,
    tls_key: Annotated[Path | None, typer.Option(help="server private key (PEM)")] = None,
    tls_client_ca: Annotated[Path | None, typer.Option(help="CA that signs client certs")] = None,
    tls_client_san: Annotated[
        list[str] | None,
        typer.Option(help="allowed client URI SAN, exact match, repeatable"),
    ] = None,
    insecure_localhost: Annotated[bool, typer.Option(help="dev only: plain HTTP")] = False,
    source: Annotated[Path, typer.Option(help="ingested documents (with a write token)")] = Path(
        "data/source"
    ),
    tls_ingest_san: Annotated[
        list[str] | None,
        typer.Option(help="allowed client URI SAN for the write routes, exact, repeatable"),
    ] = None,
    ingest_label: Annotated[
        list[str] | None,
        typer.Option(help="a label a document may carry; repeatable; none listed means any"),
    ] = None,
):
    """Serve the provider API over mutual TLS. The bearer token comes from CITETRAIL_TOKEN.

    CITETRAIL_WRITE_TOKEN turns on document ingest (/v1/documents). It must differ from the read
    token. The documents live in --source and the bundle is rebuilt from them at start.
    CITETRAIL_PURGE_TOKEN (a third secret, with a write token) turns on purge.
    """

    def refuse(message: str) -> NoReturn:
        typer.echo(message, err=True)
        raise typer.Exit(2)

    token = os.environ.get("CITETRAIL_TOKEN") or None
    write_token = os.environ.get("CITETRAIL_WRITE_TOKEN") or None
    purge_token = os.environ.get("CITETRAIL_PURGE_TOKEN") or None
    if write_token and write_token == token:
        refuse("CITETRAIL_WRITE_TOKEN must differ from CITETRAIL_TOKEN")
    if not write_token and (tls_ingest_san or ingest_label):
        refuse("--tls-ingest-san and --ingest-label need CITETRAIL_WRITE_TOKEN")
    files = {"--tls-cert": tls_cert, "--tls-key": tls_key, "--tls-client-ca": tls_client_ca}
    context = None
    if insecure_localhost:
        if any(files.values()) or tls_client_san or tls_ingest_san:
            refuse("--insecure-localhost cannot be combined with --tls-* flags")
        if host not in webserver.LOOPBACK:
            refuse("--insecure-localhost may only listen on a loopback address")
        typer.echo(
            "WARNING: --insecure-localhost serves plain HTTP with no client certificate. "
            "Development only.",
            err=True,
        )
    else:
        if tls_cert is None or tls_key is None or tls_client_ca is None:
            missing = [flag for flag, path in files.items() if path is None]
            refuse(f"mutual TLS is required; missing {', '.join(missing)}")
        if token is None:
            refuse("set CITETRAIL_TOKEN: the bearer token is the second factor beside mutual TLS")
        try:
            context = webserver.tls_context(tls_cert, tls_key, tls_client_ca)
        except OSError, ssl.SSLError:
            refuse("cannot load --tls-cert, --tls-key and --tls-client-ca: check the files")
        if not tls_client_san:
            typer.echo(
                "WARNING: no --tls-client-san: any client identity from the client CA is accepted.",
                err=True,
            )
        if write_token and not tls_ingest_san:
            refuse("ingest over mutual TLS needs --tls-ingest-san: say who may write")
        if set(tls_client_san or ()) & set(tls_ingest_san or ()):
            refuse("an identity may not be in both --tls-client-san and --tls-ingest-san")
    store = None
    try:
        if write_token:
            bundle_path = config.parent / load_config(config)["bundle"]
            labels = frozenset(ingest_label) if ingest_label else None
            days = load_config(config).get("backup_retention_days", 0)
            if type(days) is not int or days < 0:
                raise ValueError("backup_retention_days must be a whole number, 0 or more")
            store = ingest.Store(source, bundle_path, labels, backup_days=days)
            store.start()  # rebuild from source before the first request
        backend = load_backend(config)
        slots, limits = serve_limits(load_config(config), max_concurrency)
        server = webserver.make_server(
            backend, token, host, port, slots, context, tuple(tls_client_san or ()),
            write_token, tuple(tls_ingest_san or ()), store, purge_token, **limits,
        )  # fmt: skip
    except ValueError as err:
        refuse(str(err))
    scheme = "https" if context else "http"
    typer.echo(f"{scheme}://{host}:{server.server_address[1]}")
    threading.Thread(target=backend.warm, daemon=True).start()  # the port is already open
    server.serve_forever()


@app.command(name="eval")
def eval_cmd(
    config: Config = CONFIG,
    questions: Path = Path("data/eval/answers_tune.jsonl"),
    out: Path = Path("reports/eval.json"),
    judge: bool = True,
    judge_model: str = "",
    limit: int = 0,
):
    """Run the tune questions (all documents visible)."""
    backend, cfg = load_backend(config), load_config(config)
    judge_llm = None
    if judge:
        judge_llm = OllamaClient(
            judge_model or cfg["model"],
            cfg["base_url"],
            cfg["num_ctx"],
            keep_alive=cfg["keep_alive"],
        )
    rows = []
    todo = evaluation.load_questions(questions)[: limit or None]
    out.parent.mkdir(parents=True, exist_ok=True)
    for i, q in enumerate(todo, 1):
        rows.append(evaluation.grade(q, backend, judge_llm))
        out.write_text(json.dumps(rows, indent=1))  # kept if the run is interrupted
        typer.echo(f"{i}/{len(todo)} {q['id']} {rows[-1]['outcome']}", err=True)
    typer.echo(evaluation.report(rows))
