"""Combine one run over several platforms:  python -m analysis.combined <run_id>"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from analysis.ep import summarise


def table(run_id: str, results: Path = Path("results")) -> pd.DataFrame:
    pl = json.loads((results / "combined" / f"{run_id}.json").read_text())
    rows = []
    for split, by_model in pl["items"].items():
        for model, by_platform in by_model.items():
            sites, ends, energy = [], [], 0.0
            for name, items in by_platform.items():
                if not items:
                    continue
                d = results / name / run_id / model / f"combined_{split}"
                s = summarise(d) if d.is_dir() else None
                ok = bool(s) and s["status"] == "ok"
                sites.append({"split": split, "model": model, "platform": name, "gpus": pl["gpus"][name],
                              "items": items, "status": "ok" if ok else "missing",
                              "compute_s": s["makespan_s"] if ok else float("nan")})
                if ok:
                    ends.append(max(json.loads(f.read_text())["t_end"] for f in d.glob("r*.json")))
                    energy += s["energy_j_per_item"] * items
            total = sum(by_platform.values())
            done = all(r["status"] == "ok" for r in sites)
            slowest = max(r["compute_s"] for r in sites) if done else float("nan")
            rows += sites + [{
                "split": split, "model": model, "platform": "ALL", "gpus": sum(pl["gpus"].values()),
                "items": total, "status": "ok" if done else "incomplete",
                "compute_s": slowest,             # as if every platform had started together
                "throughput": total / slowest,
                "since_submit_s": max(ends) - pl["submitted"] if done else float("nan"),  # queue + warmup + earlier steps
                "energy_j_per_item": energy / total if done else float("nan")}]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(table(sys.argv[1]).round(2).to_string(index=False))
