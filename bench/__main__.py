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
import re
import shlex
import subprocess
import sys
from pathlib import Path

from bench import jobs as J
from bench import transport as T
from bench.platforms import ROOT, Platform, get_platform, load_platforms, load_workload


def _roots(p: Platform):
    if p.transport == "colab":          # the VM does not exist yet: paths are literal
        return p.remote_root, p.cache_root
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
    if p.transport == "colab":
        raise SystemExit("colab: no persistent machine to probe; `bench run` records sysinfo.json per run")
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


def _build_pack(env: str, plat: str, arch: str) -> Path:
    """Build (or reuse) ~/.cache/bia_benchmark/packs/<env>-<arch>.sh and verify its metadata."""
    out_dir = Path.home() / ".cache" / "bia_benchmark" / "packs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{env}-{arch}.sh"
    lock = ROOT / "pixi.lock"
    stamp = out.with_suffix(".lock-sha")
    import hashlib

    sha = hashlib.sha256(lock.read_bytes()).hexdigest()
    if not (out.exists() and stamp.exists() and stamp.read_text() == sha):
        print(f"[setup] building pixi-pack {env} for {plat} locally → {out}")
        subprocess.run(["pixi", "exec", "pixi-pack", "-e", env, "-p", plat, "--create-executable",
                        "--use-cache", str(out_dir.parent / "pixi-pack-cache"), "-o", str(out), str(ROOT)],
                       check=True)
        stamp.write_text(sha)
    _verify_pack(out)
    return out


def _verify_pack(path: Path) -> None:
    """The bundle's channel metadata must be real JSON, not NUL bytes."""
    script = (f"f={shlex.quote(str(path))}; b=$(grep -anm1 '^@@END_HEADER@@' $f | cut -d: -f1); "
              f"e=$(grep -anm1 '^@@END_ARCHIVE@@' $f | cut -d: -f1); "
              f"sed -n \"$((b+1)),$((e-1))p\" $f | base64 -d | tar -xOf - pixi-pack.json")
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    txt = r.stdout.strip()
    if not txt.startswith("{"):
        raise SystemExit(f"pack {path} failed verification (pixi-pack.json = {txt[:40]!r}); delete it and rerun")
    print(f"[setup] pack verified: {txt}")


def cmd_setup(a):
    p = get_platform(a.platform)
    _check_ready(p, for_submit=True)
    if p.transport == "colab":
        from bench import colab as C

        print("[setup] Colab VMs are created per run; `bench run` installs the env there each time.")
        print("[setup] Colab sign-in (open the URL, paste back the code) and balance:")
        if C.signin() != 0:
            raise SystemExit("[setup] Colab sign-in failed")
        print("[setup] signed in; the token stays stored for later runs (`colab logout` removes it).")
        return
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
        # Target arch differs from the login node and compute nodes are offline: build a
        # self-extracting pixi-pack bundle HERE (local disk), verify it, then upload it.
        # Building it on the cluster's GPFS produced zero-filled metadata files (BMRC job
        # 38351498: repodata.json all NUL bytes), so the cluster only receives a checked file.
        plat = {"aarch64": "linux-aarch64", "x86_64": "linux-64"}[p.arch]
        local = _build_pack(env, plat, p.arch)
        remote_pack = f"{cache_root}/packs/{env}-{p.arch}.sh"
        print(f"[setup] uploading {local.name} ({local.stat().st_size / 1e9:.1f} GB) → {remote_pack}")
        T.run(p, f"mkdir -p {shlex.quote(cache_root)}/packs && rm -rf {shlex.quote(cache_root)}/envs/{env}-{p.arch}")
        T.push_file(p, local, remote_pack)
        # weights are fetched with the login node's own env (same arch-independent files)
        T.run(p, f"{cd} && envs/pixi.sh install --frozen -e {env}")
        py = f"envs/pixi.sh run --frozen -e {env} python"
    # Compute nodes may be offline (BMRC): build each pretrained workload once on the CPU of
    # the login node, which downloads its weights into the shared cache.
    print("[setup] prefetching model weights (Cellpose, μSAM2, InstanSeg) into the cache")
    caches = ("export CELLPOSE_LOCAL_MODELS_PATH=$BENCH_CACHE_ROOT/cellpose "
              "MICROSAM_CACHEDIR=$BENCH_CACHE_ROOT/microsam INSTANSEG_BIOIMAGEIO_PATH=$BENCH_CACHE_ROOT/instanseg")
    T.run(p, f"{cd} && {caches} && {py} -m benchmarks.prefetch")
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
    if p.transport in ("slurm", "colab") and not a.yes:
        raise SystemExit("refusing to submit without --yes (GPU time is billed). Check `bench cost` first.")
    if p.transport == "colab":
        from bench import colab as C

        print("[colab] account usage before the run:\n" + C.usage())
        budget = sum(j.budget_s for j in js) + C.INSTALL_MARGIN_S
        dest = C.run(p, run_id, scripts, remote_root, _roots(p)[1], budget_s=budget, keep=a.keep)
        _redact_dir(dest.parent)
        print(f"[run] run_id={run_id}  results → results/{p.name}/{run_id}/")
        return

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
                      capture=True, retry=False)  # never resubmit
            print(f"[submit] {p.name} {j.tag}: job {r.stdout.strip().splitlines()[-1]}")
    print(f"[run] run_id={run_id}  results → results/{p.name}/{run_id}/")


def cmd_status(a):
    p = get_platform(a.platform)
    if p.transport != "slurm":
        raise SystemExit(f"{p.name} is {p.transport}; status applies to slurm platforms")
    print(T.run(p, f"squeue --me --name=$(squeue --me -h -o %j | grep '^bia_{p.name}_' | sort -u | paste -sd,) "
                   "-o '%.12i %.30j %.8T %.10M %.10l %R' 2>/dev/null || squeue --me", capture=True,
                check=False).stdout)


def _account_names(p) -> dict[str, str]:
    """Login name and project/group path segment on the platform → placeholders.

    Results go to a public repo; cluster account names show up in paths and env vars
    (e.g. /home/<project>/<user>.<project>, SLURM_JOB_USER)."""
    out = T.run(p, 'id -un; echo "$HOME"', capture=True).stdout.split()
    user, home = out[-2], out[-1]
    names = {user: "<user>"}
    parts = [x for x in home.split("/") if x and x not in ("home", "users", "gpfs", user)]
    for seg in parts:                      # e.g. a project id in /home/<project>/<user>.<project>
        if seg in user and len(seg) >= 4:
            names[seg] = "<project>"
    return names


def _scrub_account_names(p, dest: Path) -> None:
    names = _account_names(p)
    order = sorted(names, key=len, reverse=True)   # the full user name before its project part
    pat = re.compile("|".join(re.escape(n) for n in order))
    n = 0
    for f in dest.rglob("*"):
        if f.is_file() and f.suffix in (".json", ".log", ".tsv", ".csv", ".txt", ".out", ".err"):
            txt = f.read_text(errors="replace")
            new = pat.sub(lambda m: names[m.group(0)], txt)
            if new != txt:
                f.write_text(new); n += 1
    print(f"[fetch] replaced account names with placeholders in {n} file(s)")


def _redact_dir(dest: Path) -> None:
    """Results are committed to a public repo: strip device serials/UUIDs from provenance files."""
    import json

    from benchmarks.common.sysinfo import redact
    for f in list(dest.glob("*/sysinfo.json")) + list(dest.glob("*/env.json")):
        try:
            doc, end = json.JSONDecoder().raw_decode(f.read_text())
            if f.read_text()[end:].strip():
                print(f"warning: {f} has leftover text after the JSON (two writers); dropped", file=sys.stderr)
        except ValueError as e:      # never leave an uncleaned file behind, nor stop cleaning the rest
            print(f"warning: {f} is damaged ({e}); replaced by a note", file=sys.stderr)
            doc = {"error": "damaged file, removed on fetch"}
        f.write_text(json.dumps(redact(doc), indent=1, default=str))


def cmd_fetch(a):
    p = get_platform(a.platform)
    if p.transport == "colab":
        raise SystemExit("colab: `bench run` downloads the results before the session is stopped")
    remote_root, _ = _roots(p)
    dest = T.fetch_results(p, remote_root)
    _redact_dir(dest)
    _scrub_account_names(p, dest)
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
        s.add_argument("--suite", required=True, choices=["preflight", "smoke", "single", "scale", "ep_smoke", "ep"])
        s.add_argument("--models", default="")
        s.add_argument("--one-job", action="store_true", help="single suite: one job for all models")
        s.add_argument("-v", "--verbose", action="store_true")
        if name == "run":
            s.add_argument("--yes", action="store_true", help="confirm a billed submission (SLURM, Colab)")
            s.add_argument("--keep", action="store_true", help="colab: leave the session running afterwards")
            s.add_argument("--dry-run", action="store_true")
        s.set_defaults(fn=fn)
    s = sub.add_parser("combined", help="one dataset split over several platforms at once")
    s.add_argument("--use", required=True, help="platform:gpus,... e.g. zenith_mi355x:8,kirpc602:2")
    s.add_argument("--splits", default="proportional,equal")
    s.add_argument("--yes", action="store_true", help="submit/run; without it only the plan and cost are shown")
    s.set_defaults(fn=lambda a: __import__("bench.combined", fromlist=["cmd"]).cmd(a))
    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except T.TransportError as e:
        raise SystemExit(f"bench: {e}")
    except Exception as e:
        if type(e).__name__ == "ColabError":
            raise SystemExit(f"bench: {e}")
        raise


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
