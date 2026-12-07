"""Read settled sampler metrics; never reconstruct skips from trajectory progress."""

import json
from pathlib import Path


PREFIX = "training/initial_state_sampling/"
FIELDS = (
    "counting_version", "skipped_groups", "skipped_total", "skipped_trajectories",
    "judged_groups", "judged_trajectories", "observed_successes",
    "success_rate_observed", "success_rate_skip_imputed", "legacy_skipped_total",
)


def read_sampling_summary(run_dir: str) -> dict | None:
    """Latest completed step of the newest launch, including when its last line is still being written.

    An empty new launch must not display an older launch's counters. Version 1 skips are invalid for imputation.
    Metrics filenames carry the launch timestamp; their modification times need not preserve that ordering.
    """
    paths = sorted(Path(run_dir).glob("metrics_*.jsonl"))
    if not paths:
        return None
    path = paths[-1]
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            start = max(0, stream.tell() - 131072)
            stream.seek(start)
            if start:
                stream.readline()  # discard the possibly partial first record
            lines = stream.read().splitlines(keepends=True)
    except FileNotFoundError:
        return None
    for line in reversed(lines):
        if not line.endswith(b"\n"):
            continue
        try:
            record = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        metrics = record.get("data", {})
        if metrics.get(PREFIX + "counting_version") != 2:
            return None
        required = ("skipped_groups", "skipped_total", "judged_trajectories", "observed_successes")
        if "step" not in record or any(PREFIX + name not in metrics for name in required):
            return None
        return {"step": record["step"], "source": path.name,
                **{name: metrics[PREFIX + name] for name in FIELDS if PREFIX + name in metrics}}
    return None


def sampling_summary_text(summary: dict) -> str:
    fields = [f"sampling_summary_step={summary['step']}", "counting_version=2"]
    for name in ("skipped_groups", "skipped_total", "success_rate_observed", "success_rate_skip_imputed"):
        if name in summary:
            value = summary[name]
            fields.append(f"{name}={value:.6f}" if "rate" in name else f"{name}={value:g}")
    return " ".join(fields)
