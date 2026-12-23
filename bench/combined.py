"""One dataset split over several platforms at the same time (HPC and own PCs).

Every platform runs its share as an ordinary ep job (independent workers, no traffic between
platforms). `proportional` gives each GPU work by its measured speed, `equal` the same count.
Both splits run in the same job, so they use the same GPUs. `python -m analysis.combined` reads
the shared run id back."""

from __future__ import annotations

import datetime as _dt
import json
import shlex
import subprocess
import threading
from typing import Dict

from bench import jobs as J
from bench import transport as T
from bench.platforms import ROOT, get_platform, load_workload


def shares(total: int, weight: Dict[str, float]) -> Dict[str, int]:
    """Whole items per platform in proportion to `weight`; largest remainders get the rest."""
    w = sum(weight.values())
    exact = {k: total * v / w for k, v in weight.items()}
    out = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - out[k], reverse=True)[:total - sum(out.values())]:
        out[k] += 1
    return out


def plan(use: Dict[str, int], splits, cfg: dict) -> dict:
    ps = {n: get_platform(n) for n in use}
    items = {}
    for s in splits:
        for m, total in cfg["ep"]["n_items"].items():
            w = {n: g * (ps[n].ep["rate"][m] if s == "proportional" else 1.0) for n, g in use.items()}
            items.setdefault(s, {})[m] = shares(total, w)
    return {"gpus": use, "items": items}


def build(p, n: int, pl: dict, cfg: dict, run_id: str) -> J.Job:
    steps, models = [], []
    for s, by_model in pl["items"].items():
        for m, by_platform in by_model.items():
            if by_platform[p.name]:
                steps.append(J.ep_step(p, cfg, m, by_platform[p.name], n, f"{m}_{s}",
                                       f"results/{p.name}/{run_id}/{m}/combined_{s}"))
                models.append(m)
    return J.Job(f"combined_n{n}", n, steps, models=list(dict.fromkeys(models)), workers=True,
                 preflight_s=p.preflight_budget_s)


def cmd(a) -> None:
    from bench.__main__ import _check_ready, _roots

    cfg = load_workload()
    use = {k: int(v) for k, v in (x.split(":") for x in a.use.split(","))}
    run_id = J.new_run_id("combined")
    pl = plan(use, a.splits.split(","), cfg)
    jobs = {n: build(get_platform(n), g, pl, cfg, run_id) for n, g in use.items()}
    for s, by_model in pl["items"].items():
        for m, by_platform in by_model.items():
            sec = {n: i / (use[n] * get_platform(n).ep["rate"][m]) for n, i in by_platform.items()}
            print(f"{s:<13}{m:<10}" + "  ".join(f"{n} {i} ({sec[n]:.0f} s)" for n, i in by_platform.items())
                  + f"  → {max(sec.values()):.0f} s")
    for n, j in jobs.items():
        kind = "" if get_platform(n).transport == "slurm" else "  (own PC, not billed)"
        print(f"[cost] {n}: {j.n_gpus} GPU, upper bound {J.gpu_hours_upper_bound([j]):.1f} GPU-h{kind}")
    if not a.yes:
        print("plan only; add --yes to submit")
        return

    # log in, push and write every script first, so all platforms start as close together as possible
    ready = []
    for n, j in jobs.items():
        p = get_platform(n)
        _check_ready(p, for_submit=True)
        remote_root, cache_root = _roots(p)
        rel = f"runs/{n}/{run_id}/{j.tag}.sh"
        (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / rel).write_text(J.render(p, j, run_id, remote_root, cache_root, slurm=p.transport == "slurm"))
        T.push_code(p, remote_root)
        T.push_file(p, ROOT / rel, f"{remote_root}/{rel}")
        ready.append((p, remote_root, rel))
    pl.update(run_id=run_id, submitted=_dt.datetime.now(_dt.timezone.utc).timestamp())
    f = ROOT / "results" / "combined" / f"{run_id}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(pl, indent=1))

    def start(p, root, rel):
        if p.transport == "local":
            subprocess.run(["bash", str(ROOT / rel)], cwd=ROOT, check=False)
        elif p.transport == "slurm":
            r = T.run(p, f"cd {shlex.quote(root)} && sbatch --parsable {shlex.quote(rel)}", capture=True, retry=False)
            print(f"[submit] {p.name}: job {r.stdout.strip().splitlines()[-1]}", flush=True)
        else:
            T.run(p, f"cd {shlex.quote(root)} && bash {shlex.quote(rel)}", check=False, retry=False)

    # clusters first: they may queue; the PCs start at the same moment
    ts = [threading.Thread(target=start, args=r) for r in sorted(ready, key=lambda r: r[0].transport != "slurm")]
    [t.start() for t in ts]
    print(f"[run] run_id={run_id}", flush=True)
    [t.join() for t in ts]
