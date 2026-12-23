"""Load test for a citetrail provider: N callers at once, then p50/p95/p99, sheds and fast answers.

  uv run python scripts/loadtest.py --url https://host:port --token-file T --ca CA --cert C --key K

The token and certificate come from file PATHS in the arguments. Neither the paths nor the values
are printed. A fast answer (a 200 under FAST_MS) is the nearest a client can see to a cache hit:
the server does not say which answers it kept. Slot utilisation is an estimate from the server's
own p50 service time (capabilities.load); the pytest run in tests/test_loadtest.py measures it.
"""

import argparse
import json
import math
import ssl
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

FAST_MS = 50.0


@dataclass
class Result:
    status: int  # 0: the call failed before any answer
    ms: float
    error: str = ""  # the body's error, or the reason of a 200 none


def percentile(values: list[float], p: float) -> float | None:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p * len(ordered)) - 1)] if ordered else None


def run_wave(send, callers: int, query) -> list[Result]:
    """callers threads start together. send(query_text) -> Result; query(i) is caller i's text."""
    out: list[Result | None] = [None] * callers
    go = threading.Barrier(callers)

    def one(i: int) -> None:
        go.wait()
        out[i] = send(query(i))

    threads = [threading.Thread(target=one, args=(i,)) for i in range(callers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return [r for r in out if r]


def summarise(results: list[Result], wall_s: float, load_before=None, load_after=None, slots=1):
    ok = [r for r in results if r.status == 200]
    deadline = [r for r in ok if r.error == "deadline"]
    shed = [r for r in results if r.status == 503 and r.error == "overloaded"]
    report = {
        "callers": len(results),
        "answered": len(ok) - len(deadline),
        "none_deadline": len(deadline),  # 200 none/deadline: must stay 0 for load
        "shed_503": len(shed),
        "busy_429": sum(r.status == 429 for r in results),
        "failed": sum(r.status not in (200, 429) and r not in shed for r in results),
        "wall_s": round(wall_s, 2),
    }
    for name, group in (("all", results), ("answered", ok), ("shed", shed)):
        for p in (0.5, 0.95, 0.99):
            v = percentile([r.ms for r in group], p)
            report[f"{name}_p{round(p * 100)}_ms"] = None if v is None else round(v)
    report["fast_rate"] = round(sum(r.ms < FAST_MS for r in ok) / len(ok), 2) if ok else None
    if load_before and load_after:
        report["server_shed_total"] = load_after["shed_total"] - load_before["shed_total"]
        p50 = load_after.get("p50_ms")
        slow = sum(r.ms >= FAST_MS for r in ok)  # the answers that probably ran the model
        if p50 and wall_s > 0:
            report["slot_utilisation_est"] = round(
                min(1.0, slow * p50 / 1000 / (slots * wall_s)), 2
            )
    return report


def client_for(args) -> httpx.Client:
    token = None
    if args.token_file:
        try:
            token = Path(args.token_file).read_text().strip()
        except OSError:
            sys.exit("cannot read the token file")
    verify: ssl.SSLContext | bool = True
    if args.ca:
        try:
            verify = ssl.create_default_context(cafile=args.ca)
            if args.cert:
                verify.load_cert_chain(args.cert, args.key)
        except OSError, ssl.SSLError:
            sys.exit("cannot load the TLS files")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return httpx.Client(
        base_url=args.url, headers=headers, verify=verify, trust_env=False,
        timeout=args.deadline_ms / 1000 + 5,
    )  # fmt: skip


def sender(http: httpx.Client, labels: list[str], deadline_ms: int):
    def send(text: str) -> Result:
        start = time.perf_counter()
        try:
            r = http.post(
                "/v1/ground", json={"query": text, "labels": labels, "deadline_ms": deadline_ms}
            )
            body = (
                r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            )
            error = body.get("error") or body.get("reason") or ""
            return Result(r.status_code, (time.perf_counter() - start) * 1000, str(error))
        except (httpx.HTTPError, ValueError) as err:
            return Result(0, (time.perf_counter() - start) * 1000, type(err).__name__)

    return send


def load_of(http: httpx.Client) -> dict | None:
    try:
        return http.get("/v1/capabilities").json().get("load")
    except httpx.HTTPError, ValueError:
        return None


def texts(pool: list[str], size: int):
    """Caller i's question: from the file, or made up. Callers share size distinct ones."""
    if pool:
        return lambda i: pool[i % size % len(pool)]
    return lambda i: f"What is the late payment fee for plan {i % size}?"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--url", required=True)
    p.add_argument("--token-file")
    p.add_argument("--ca")
    p.add_argument("--cert")
    p.add_argument("--key")
    p.add_argument("--callers", default="10,20,50", help="comma list of simultaneous callers")
    p.add_argument("--distinct", type=int, default=0, help="distinct questions (0: all differ)")
    p.add_argument("--queries-file", help="one question per line (default: made-up ones)")
    p.add_argument("--labels", default="public")
    p.add_argument("--deadline-ms", type=int, default=5000)
    p.add_argument("--slots", type=int, default=1, help="the provider's model slots")
    args = p.parse_args(argv)
    if bool(args.cert) != bool(args.key):
        sys.exit("--cert and --key go together")
    pool = Path(args.queries_file).read_text().splitlines() if args.queries_file else []
    http = client_for(args)
    send = sender(http, args.labels.split(","), args.deadline_ms)
    for n in (int(x) for x in args.callers.split(",")):
        size = args.distinct or n
        before = load_of(http)
        start = time.perf_counter()
        results = run_wave(send, n, texts(pool, size))
        wall = time.perf_counter() - start
        print(json.dumps(summarise(results, wall, before, load_of(http), args.slots)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
