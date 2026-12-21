"""Resumable batches of cached Claude calls. A job is (key, system, user, schema, tag).

The tag is part of the cache key only and is never sent to the model, so two jobs that differ
in the tag alone are independent repetitions of an identical request.
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .data import ROOT
from .estimators import llm as L

LIMIT_MARKERS = ("hit your", "usage limit", "out of usage credits", "api_error=429", "rate limit")


def client() -> L._ClaudeJSON:
    return L._ClaudeJSON(backend="claude-code", workers=1)


def path(c, job):
    _, system, user, schema, tag = job
    h = hashlib.sha256(json.dumps([c.backend, c.model, c.effort, L.PROMPT_VERSION, tag, system, user, schema],
                                  sort_keys=True).encode()).hexdigest()
    return c.cache_dir / f"{h}.json"


def cached(c, job):
    p = path(c, job)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def run(c, jobs, name: str, cap_usd: float, workers: int = 3) -> int:
    """Make the missing calls in the given order. Returns the number still missing.
    Stops at the spending cap or at the first usage-limit error; rerun to resume."""
    todo = [j for j in jobs if not path(c, j).exists()]
    log = ROOT / "runs" / f"{name}_calls_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    print(f"{len(todo)} of {len(jobs)} calls missing; cap ${cap_usd:.2f}", flush=True)
    spent, done, failed, stop, it = 0.0, 0, 0, False, iter(todo)
    if not todo:
        return 0
    with ThreadPoolExecutor(workers) as ex, log.open("w", encoding="utf-8") as fh:
        pending = {}

        def submit():
            j = next(it, None)
            if j is not None:
                pending[ex.submit(c.call, *j[1:])] = j

        for _ in range(workers):
            submit()
        while pending:
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in ready:
                j = pending.pop(fut)
                try:
                    u = fut.result()["_usage"]
                    spent, done = spent + u.get("notional_usd", 0.0), done + 1
                    rec = {"key": j[0], "usd": u.get("notional_usd"), "secs": u.get("secs")}
                except Exception as err:  # noqa: BLE001 - logged and left missing, never cached
                    failed += 1
                    rec = {"key": j[0], "error": str(err)[:300]}
                    print(f"  failed {j[0]}: {str(err)[:160]}", flush=True)
                    stop = stop or any(k in str(err).lower() for k in LIMIT_MARKERS)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                stop = stop or spent >= cap_usd
                if not stop:
                    submit()
    left = sum(not path(c, j).exists() for j in jobs)
    print(f"{done} done, {failed} failed, {left} missing, notional ${spent:.2f}", flush=True)
    return left
