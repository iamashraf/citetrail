"""citetrail build | ask | web | eval"""

import json
from pathlib import Path
from typing import Annotated

import typer

from citetrail import bundle as okf
from citetrail import eval as evaluation
from citetrail import web as webui
from citetrail.backend import load_backend, load_config
from citetrail.contract import KnowledgeUnavailable
from citetrail.llm import OllamaClient

app = typer.Typer(no_args_is_help=True)
Config = Annotated[Path, typer.Option(help="config file")]
CONFIG = Path("config.yaml")
Verified = Annotated[bool, typer.Option(help="include existing-customer documents")]


@app.command()
def build(source: Path = Path("corpus/synapse-docs"), config: Config = CONFIG):
    """Turn the documents into an OKF bundle."""
    out = config.parent / load_config(config)["bundle"]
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


@app.command()
def web(config: Config = CONFIG, port: int = 8765, verified: Verified = False):
    """Serve the local web page on 127.0.0.1."""
    server = webui.make_server(load_backend(config), port, "verified" if verified else "unverified")
    typer.echo(f"http://{webui.HOST}:{port}")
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
        judge_llm = OllamaClient(judge_model or cfg["model"], cfg["base_url"], cfg["num_ctx"])
    rows = []
    todo = evaluation.load_questions(questions)[: limit or None]
    out.parent.mkdir(parents=True, exist_ok=True)
    for i, q in enumerate(todo, 1):
        rows.append(evaluation.grade(q, backend, judge_llm))
        out.write_text(json.dumps(rows, indent=1))  # kept if the run is interrupted
        typer.echo(f"{i}/{len(todo)} {q['id']} {rows[-1]['outcome']}", err=True)
    typer.echo(evaluation.report(rows))
