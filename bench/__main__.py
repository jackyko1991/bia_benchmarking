"""bench — run the BIA benchmark on any platform in config/platforms/.

  bench list                                   platforms, tiers, transports, readiness
  bench probe   <platform>                     arch, GPUs, paths on the target (read-only)
  bench setup   <platform>                     push code, install env, prefetch weights
  bench render  <platform> --suite S           write job scripts to runs/ and print them
  bench cost    <platform> --suite S           upper-bound GPU-hours
  bench run     <platform> --suite S [--yes]   push + run/submit (slurm needs --yes)
  bench status  <platform>                     squeue for this platform's jobs
  bench fetch   <platform>                     rsync results/<platform>/ back

Suites: preflight | smoke | single | scale.  --models a,b limits models.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from bench import jobs as J
from bench import transport as T
from bench.platforms import ROOT, Platform, get_platform, load_platforms, load_workload


def _roots(p: Platform):
    return T.resolve(p.name, p.remote_root), T.resolve(p.name, p.cache_root)


def _models(cfg, arg):
    ms = arg.split(",") if arg else cfg["models"]
    bad = [m for m in ms if m not in cfg["models"]]
    if bad:
        raise SystemExit(f"unknown models {bad}; choose from {cfg['models']}")
    return ms


def _check_ready(p: Platform, for_submit: bool):
    errs = p.validate()
    if errs:
        msg = "\n  ".join(errs)
        if for_submit:
            raise SystemExit(f"platform not ready:\n  {msg}")
        print(f"warning:\n  {msg}", file=sys.stderr)


def _render_all(p: Platform, suite: str, models, run_id: str, per_model: bool):
    cfg = load_workload()
    remote_root, cache_root = _roots(p)
    js = J.build_jobs(p, cfg, suite, models, run_id, per_model_jobs=per_model)
    run_dir = ROOT / "runs" / p.name / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    scripts = []
    for j in js:
        text = J.render(p, j, run_id, remote_root, cache_root, slurm=p.transport == "slurm")
        path = run_dir / f"{j.tag}.sh"
        path.write_text(text)
        scripts.append((j, path))
    return remote_root, cache_root, js, scripts


# ─────────────────────────────────────────────────────────────────────────────


def cmd_list(a):
    plats = load_platforms()
    print(f"{'platform':<20} {'on':<3} {'tier':<16} {'arch':<8} {'backend':<6} {'memory':<9} "
          f"{'transport':<9} {'gpus':>4}  ready")
    for p in plats.values():
        errs = p.validate()
        print(f"{p.name:<20} {'y' if p.enabled else '-':<3} {p.tier:<16} {p.arch:<8} {p.backend:<6} "
              f"{p.memory_model:<9} {p.transport:<9} {p.gpus_per_node:>4}  "
              f"{'ok' if not errs else '; '.join(e.split(': ', 1)[1] for e in errs)}")


def cmd_probe(a):
    p = get_platform(a.platform)
    script = (
        "echo arch=$(uname -m) host=$(hostname) user=$USER home=$HOME; "
        f"echo remote_root={p.remote_root}; echo cache_root={p.cache_root}; "
        "(nvidia-smi -L 2>/dev/null || true); (amd-smi list 2>/dev/null | grep -E 'GPU|MARKET' || true); "
        "(command -v sbatch >/dev/null && echo slurm=yes || echo slurm=no); "
        "(command -v mybalance >/dev/null && mybalance 2>/dev/null | head -20 || true); "
        "(quota -s 2>/dev/null | head -8 || true); (ls -d $HOME/rds/* 2>/dev/null || true); "
        "(df -h $HOME 2>/dev/null | tail -1 || true); echo PROJECTDIR=${PROJECTDIR:-} SCRATCHDIR=${SCRATCHDIR:-}"
    )
    print(T.run(p, script, capture=True, check=False).stdout)


def cmd_setup(a):
    p = get_platform(a.platform)
    _check_ready(p, for_submit=True)
    remote_root, cache_root = _roots(p)
    print(f"[setup] {p.name}: code → {remote_root}")
    T.push_code(p, remote_root)
    env = p.pixi_env
    cd = f"cd {shlex.quote(remote_root)} && export BENCH_CACHE_ROOT={shlex.quote(cache_root)}"
    if p.install == "pixi":
        print(f"[setup] pixi install -e {env} (on the login node / local)")
        T.run(p, f"{cd} && envs/pixi.sh install --frozen -e {env}")
        py = f"envs/pixi.sh run --frozen -e {env} python"
    else:
        # Target arch differs from the login node and compute nodes are offline: pack on the
        # login node for the target arch; the job unpacks it into $BENCH_CACHE_ROOT/envs.
        plat = {"aarch64": "linux-aarch64", "x86_64": "linux-64"}[p.arch]
        pack = f"$BENCH_CACHE_ROOT/packs/{env}-{p.arch}.sh"
        print(f"[setup] pixi-pack {env} for {plat} → {pack}")
        T.run(p, f"{cd} && mkdir -p $BENCH_CACHE_ROOT/packs && rm -rf $BENCH_CACHE_ROOT/envs/{env}-{p.arch} && "
                 f"envs/pixi.sh exec pixi-pack -e {env} -p {plat} --create-executable "
                 f"--use-cache $BENCH_CACHE_ROOT/pixi/pack -o {pack} .")
        # weights are fetched with the login node's own env (same arch-independent files)
        T.run(p, f"{cd} && envs/pixi.sh install --frozen -e {env}")
        py = f"envs/pixi.sh run --frozen -e {env} python"
    print("[setup] prefetching Cellpose cpsam weights into the cache")
    T.run(p, f"{cd} && export CELLPOSE_LOCAL_MODELS_PATH=$BENCH_CACHE_ROOT/cellpose && "
             f"{py} -c 'from cellpose import models; models.CellposeModel(gpu=False); print(\"weights ok\")'")
    print("[setup] done")


def cmd_render(a):
    p = get_platform(a.platform)
    _check_ready(p, for_submit=False)
    run_id = J.new_run_id(a.suite)
    _, _, js, scripts = _render_all(p, a.suite, _models(load_workload(), a.models), run_id, not a.one_job)
    for j, path in scripts:
        print(f"# ── {path.relative_to(ROOT)}  ({j.n_gpus} GPU, budget {j.budget_s / 60:.0f} min)")
        if a.verbose:
            print(path.read_text())
    _print_cost(p, js)


def _print_cost(p, js):
    gh = J.gpu_hours_upper_bound(js)
    print(f"[cost] {p.name}: {len(js)} job(s), upper bound {gh:.2f} GPU-h "
          f"(sum of n_gpus × time limit; real use stops when the work ends)")


def cmd_cost(a):
    p = get_platform(a.platform)
    run_id = J.new_run_id(a.suite)
    cfg = load_workload()
    js = J.build_jobs(p, cfg, a.suite, _models(cfg, a.models), run_id, per_model_jobs=not a.one_job)
    for j in js:
        print(f"  {j.tag:<20} {j.n_gpus} GPU  ≤ {j.budget_s / 60:5.0f} min  ({len(j.steps)} steps)")
    _print_cost(p, js)


def cmd_run(a):
    p = get_platform(a.platform)
    _check_ready(p, for_submit=True)
    run_id = J.new_run_id(a.suite)
    remote_root, _, js, scripts = _render_all(p, a.suite, _models(load_workload(), a.models), run_id,
                                              not a.one_job)
    _print_cost(p, js)
    if a.dry_run:
        for _, path in scripts:
            print(f"(dry run) {path.relative_to(ROOT)}")
        return
    if p.transport == "slurm" and not a.yes:
        raise SystemExit("refusing to submit without --yes (GPU time is billed). Check `bench cost` first.")

    T.push_code(p, remote_root)
    rel = lambda path: str(path.relative_to(ROOT))  # noqa: E731
    for _, path in scripts:
        T.push_file(p, path, f"{remote_root}/{rel(path)}")

    if p.transport == "local":
        for j, path in scripts:
            print(f"[run] {p.name} {j.tag} (local)")
            subprocess.run(["bash", str(path)], cwd=ROOT, check=False)
    elif p.transport == "ssh":
        for j, path in scripts:
            print(f"[run] {p.name} {j.tag} via {p.hpcx_profile} (foreground)")
            T.run(p, f"cd {shlex.quote(remote_root)} && bash {shlex.quote(rel(path))}", check=False)
        T.fetch_results(p, remote_root)
    else:
        for j, path in scripts:
            r = T.run(p, f"cd {shlex.quote(remote_root)} && sbatch --parsable {shlex.quote(rel(path))}",
                      capture=True)
            print(f"[submit] {p.name} {j.tag}: job {r.stdout.strip().splitlines()[-1]}")
    print(f"[run] run_id={run_id}  results → results/{p.name}/{run_id}/")


def cmd_status(a):
    p = get_platform(a.platform)
    if p.transport != "slurm":
        raise SystemExit(f"{p.name} is {p.transport}; status applies to slurm platforms")
    print(T.run(p, f"squeue --me --name=$(squeue --me -h -o %j | grep '^bia_{p.name}_' | sort -u | paste -sd,) "
                   "-o '%.12i %.30j %.8T %.10M %.10l %R' 2>/dev/null || squeue --me", capture=True,
                check=False).stdout)


def cmd_fetch(a):
    p = get_platform(a.platform)
    remote_root, _ = _roots(p)
    dest = T.fetch_results(p, remote_root)
    # results are committed to a public repo: strip device serials/UUIDs from provenance files
    import json

    from benchmarks.common.sysinfo import redact
    for f in list(dest.glob("*/sysinfo.json")) + list(dest.glob("*/env.json")):
        f.write_text(json.dumps(redact(json.loads(f.read_text())), indent=1, default=str))
    for d in sorted(dest.iterdir()):
        if d.is_dir():
            done = sorted(x.name.removeprefix(".done_") for x in d.glob(".done_*"))
            steps = (d / "steps.tsv").read_text().count("\n") if (d / "steps.tsv").exists() else 0
            print(f"  {d.name:<32} done={done} steps={steps}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    for name, fn in (("probe", cmd_probe), ("setup", cmd_setup), ("status", cmd_status),
                     ("fetch", cmd_fetch)):
        s = sub.add_parser(name)
        s.add_argument("platform")
        s.set_defaults(fn=fn)
    for name, fn in (("render", cmd_render), ("cost", cmd_cost), ("run", cmd_run)):
        s = sub.add_parser(name)
        s.add_argument("platform")
        s.add_argument("--suite", required=True, choices=["preflight", "smoke", "single", "scale"])
        s.add_argument("--models", default="")
        s.add_argument("--one-job", action="store_true", help="single suite: one job for all models")
        s.add_argument("-v", "--verbose", action="store_true")
        if name == "run":
            s.add_argument("--yes", action="store_true", help="confirm SLURM submission")
            s.add_argument("--dry-run", action="store_true")
        s.set_defaults(fn=fn)
    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except T.TransportError as e:
        raise SystemExit(f"bench: {e}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
