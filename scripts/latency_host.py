"""What the experiment reads off the Mac: swap, free RAM, the models Ollama holds."""

import re
import subprocess
from collections.abc import Callable
from typing import Any

import httpx

MAX_SWAP_MB = 17 * 1024  # compute.md: no heavy job above 17 GB of swap
HEAVY_BYTES = 8 * 10**9  # compute.md: heavy is any model above 8 GB


def sh(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def snapshot(when: str, run: Callable[[list[str]], str] = sh) -> dict[str, Any]:
    swap = re.search(r"used = ([\d.]+)M", run(["sysctl", "-n", "vm.swapusage"]))
    vm = run(["vm_stat"])
    page = re.search(r"page size of (\d+) bytes", vm)
    pages = sum(int(m) for m in re.findall(r"Pages (?:free|speculative):\s+(\d+)", vm))
    if not (swap and page):
        raise RuntimeError("cannot read swap or free RAM from sysctl and vm_stat")
    return {
        "when": when,
        "swap_used_mb": round(float(swap.group(1))),
        "free_ram_mb": round(pages * int(page.group(1)) / 1e6),
    }


def loaded(http: httpx.Client) -> dict[str, int]:
    """Model name to bytes, from Ollama's own /api/ps."""
    resp = http.get("/api/ps", timeout=5)
    resp.raise_for_status()
    return {m["name"]: m.get("size", 0) for m in resp.json().get("models", [])}


def refusals(
    http: httpx.Client, models: set[str], run: Callable[[list[str]], str] = sh
) -> list[str]:
    """Why the run must not start (or go on): swap too full, or someone else's heavy model."""
    out = []
    try:
        used = snapshot("check", run)["swap_used_mb"]
        if used > MAX_SWAP_MB:
            out.append(f"swap used {used} MB is above {MAX_SWAP_MB} MB")
    except (RuntimeError, subprocess.SubprocessError, OSError) as err:
        out.append(f"cannot read swap: {err}")
    try:
        for name, size in loaded(http).items():
            if size > HEAVY_BYTES and name not in models:
                out.append(f"another heavy model is loaded: {name} ({size / 1e9:.1f} GB)")
    except (httpx.HTTPError, ValueError) as err:
        out.append(f"cannot read ollama ps: {type(err).__name__}")
    return out
