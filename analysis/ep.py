"""Combine the per-worker files of the embarrassingly parallel suite.

  python -m analysis.ep [results/<platform>/<run_id> ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd


def summarise(d: Path) -> Optional[dict]:
    """One <model>/ep_n<K> directory → makespan throughput, spread and energy."""
    rs = [json.loads(f.read_text()) for f in sorted(d.glob("r*.json"))]
    if not rs:
        return None
    n = rs[0]["n_shards"]
    ok = [r for r in rs if r["status"] == "ok"]
    row = {"platform": rs[0]["platform"], "run_id": rs[0]["run_id"], "model": rs[0]["model"],
           "n_gpus": n, "nodes": len({r["host"] for r in rs}), "batch_size": rs[0]["batch_size"],
           "items": rs[0]["n_items_total"], "workers_ok": len(ok)}
    if len(ok) < n:        # a missing shard means the dataset was not processed: no throughput
        return {**row, "status": "incomplete"}
    dur = pd.Series([r["t_end"] - r["t_start"] for r in ok])
    span = max(r["t_end"] for r in ok) - min(r["t_start"] for r in ok)
    e = [r.get("energy_j") for r in ok]
    return {**row, "status": "ok", "makespan_s": span, "throughput": row["items"] / span,
            "start_skew_s": max(r["t_start"] for r in ok) - min(r["t_start"] for r in ok),
            "worker_p50_s": dur.median(), "worker_max_s": dur.max(),
            "setup_max_s": max(r["setup_s"] for r in ok),
            "energy_j_per_item": sum(e) / row["items"] if all(x is not None for x in e) else float("nan")}


def table(run_dirs: List[Path]) -> pd.DataFrame:
    rows = [r for d in run_dirs for e in sorted(d.glob("*/ep_n*")) if (r := summarise(e))]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["platform", "run_id", "model", "n_gpus"]).reset_index(drop=True)
    if "throughput" in df:      # against the same run's smallest GPU count
        base = df[df.status == "ok"].groupby(["platform", "run_id", "model"]).first()
        per_gpu = (base.throughput / base.n_gpus).rename("base")
        df = df.join(per_gpu, on=["platform", "run_id", "model"])
        df["efficiency"] = df.throughput / (df.n_gpus * df.pop("base"))
    return df


def main(argv=None) -> int:
    a = argv if argv is not None else sys.argv[1:]
    dirs = [Path(x) for x in a] or sorted(Path("results").glob("*/*"))
    df = table(dirs)
    if df.empty:
        print("no ep results")
        return 1
    print(df.drop(columns=["run_id"]).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
