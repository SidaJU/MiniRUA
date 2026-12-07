"""Client wall-clock timings, including failed calls, and offline episode reports.

Spans can nest or run concurrently. Their sums are NOT an episode-time partition.
No remote GPU inference or controller IK time is inferred from network latency.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import csv
from functools import wraps
import json
import math
from pathlib import Path
import time


@contextmanager
def timed(log, component, operation, **metadata):
    start = time.perf_counter()
    error = None
    try:
        yield
    except BaseException as exc:
        error = type(exc).__name__
        raise
    finally:
        log({"kind": "timing", "component": component, "operation": operation,
             "duration_s": round(time.perf_counter() - start, 6),
             "ok": error is None, "error_type": error,
             "measurement": "client_wall_inclusive", **metadata})


def timed_method(component, *, argument_operation=False):
    """Time a method without changing its return value, exceptions or call count."""
    def decorate(method):
        @wraps(method)
        def wrapped(self, *args, **kwargs):
            operation = args[0] if argument_operation and args else method.__name__
            metadata = {"cam": args[0].cam} if component == "sam3" and args else {}
            with timed(self.log, component, operation, **metadata):
                return method(self, *args, **kwargs)
        return wrapped
    return decorate


def _read_lines(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def extract_calls(events, cells):
    """Normalize both new spans and old logs; unavailable timings stay absent."""
    calls = []
    timed_sam = any(e.get("kind") == "timing" and e.get("component") == "sam3" for e in events)
    model = "unknown"
    for e in events:
        kind = e.get("kind")
        if kind == "start":
            model = e.get("settings", {}).get("model", model)
        row = None
        if kind == "timing":
            row = dict(e)
        elif kind == "request":
            row = dict(e, component="model_request", operation=e.get("model", model),
                       duration_s=e["seconds"], ok=e.get("status") == 200 and not e.get("error"),
                       measurement="client_http_wall")
        elif kind == "reply":
            row = dict(e, component="model_turn", operation=model, duration_s=e["seconds"],
                       ok=True, measurement="client_wall_including_retries_and_backoff")
        elif kind == "sam3" and not timed_sam:
            row = dict(e, component="sam3", operation="segment", duration_s=e["s"],
                       ok=True, measurement="legacy_success_only_client_wall")
        elif kind == "franka_execution":
            job = e.get("report", {}).get("job", {})
            if isinstance(job.get("elapsed_seconds"), (int, float)):
                row = dict(e, component="controller_motion_report", operation="trajectory",
                           duration_s=job["elapsed_seconds"], ok=job.get("status") == "completed",
                           measurement="controller_reported_job_elapsed_not_solver_time")
        if row is not None:
            calls.append({k: row.get(k) for k in (
                "t", "turn", "cell", "component", "operation", "duration_s", "ok",
                "error_type", "measurement", "cam", "attempt", "status")})
    for cell in cells:
        calls.append(dict(t=cell.get("t"), turn=cell.get("turn"), cell=cell["cell"],
                          component="python_cell", operation="run", duration_s=cell["seconds"],
                          ok=not cell.get("error"), measurement="kernel_wall_inclusive"))
        for c in cell.get("calls", []):
            calls.append(dict(t=None, turn=cell.get("turn"), cell=cell["cell"],
                              component="robot_api", operation=c["name"], duration_s=c["s"],
                              ok=not (c.get("error") or c.get("stop")),
                              measurement="host_dispatch_and_result_transfer_wall"))
    return calls


def summarize(calls, episode_seconds=None):
    buckets = defaultdict(list)
    for call in calls:
        seconds = call.get("duration_s")
        if isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds >= 0:
            buckets[(call["component"], call["operation"])].append(call)
    groups = []
    for (component, operation), rows in sorted(buckets.items()):
        values = sorted(r["duration_s"] for r in rows)
        total = sum(values)
        groups.append(dict(component=component, operation=operation, count=len(rows),
                           failures=sum(r.get("ok") is False for r in rows),
                           unknown_outcomes=sum(r.get("ok") is None for r in rows),
                           total_s=round(total, 6), mean_s=round(total/len(rows), 6),
                           p50_s=values[math.ceil(.5*len(rows))-1],
                           p95_s=values[math.ceil(.95*len(rows))-1], max_s=values[-1]))
    return dict(schema_version=1, episode_wall_s=episode_seconds, groups=groups,
                additive=False, notes=[
                    "Nested spans and concurrent calls overlap: do not sum rows as episode wall time.",
                    "model_turn contains model_request time plus retries/backoff; robot_api and python_cell contain lower-level calls.",
                    "Camera capture includes SDK/IPC wait and data transfer; control preview includes local checks and RPC latency.",
                    "Pure model/SAM GPU time and controller IK/servo computation time are not exposed by these client interfaces.",
                    "No row means no recorded measurement, not zero time. Older logs lack the newly instrumented spans.",
                    "p50/p95 use nearest-rank percentiles. Failed timed calls are included.",
                ], unavailable_server_compute_s={"model": None, "sam3": None, "controller_ik": None})


def write_report(directory):
    """Rebuild derived timing files without changing the source episode records."""
    directory = Path(directory)
    events = _read_lines(directory/"events.jsonl")
    cells = _read_lines(directory/"cells.jsonl")
    result = json.loads((directory/"result.json").read_text()) if (directory/"result.json").exists() else {}
    calls = extract_calls(events, cells)
    report = summarize(calls, result.get("seconds"))
    payloads = {
        "timing_calls.jsonl": "".join(json.dumps(c, ensure_ascii=False)+"\n" for c in calls),
        "timing_summary.json": json.dumps(report, ensure_ascii=False, indent=2)+"\n",
    }
    for name, text in payloads.items():
        tmp = directory/(name+".tmp")
        tmp.write_text(text)
        tmp.replace(directory/name)
    path = directory/"timing_summary.csv"
    fields = ["component", "operation", "count", "failures", "unknown_outcomes",
              "total_s", "mean_s", "p50_s", "p95_s", "max_s"]
    with path.with_suffix(".csv.tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report["groups"])
    path.with_suffix(".csv.tmp").replace(path)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build timing reports from existing episode logs; no robot access.")
    parser.add_argument("episode", type=Path)
    args = parser.parse_args()
    print(json.dumps(write_report(args.episode), ensure_ascii=False, indent=2))
