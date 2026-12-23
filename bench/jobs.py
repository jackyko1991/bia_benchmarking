"""Render job scripts. The same bash body runs locally, over ssh, or under sbatch; SLURM jobs
only add #SBATCH headers.

Safety (GPU time is billed even when idle):
  * set -euo pipefail + ERR trap; preflight runs first and a failure ends the job at once
  * every model/mode step is wrapped in `timeout`, and a failing step is recorded in
    steps.tsv while the job moves on to the next model (never waits)
  * --time is the sum of step budgets + a fixed margin, never more
  * the last line writes a .done marker that `bench fetch` looks for
"""

from __future__ import annotations

import datetime as _dt
import re
import shlex
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from bench.platforms import Platform

PREFLIGHT_BUDGET_S = 600
SETUP_MARGIN_S = 300


@dataclass
class Step:
    name: str
    cmd: str
    budget_s: int


@dataclass
class Job:
    tag: str                      # e.g. smoke, single_cellpose, scale_n4
    n_gpus: int
    steps: List[Step] = field(default_factory=list)
    preflight_dist: bool = False
    models: List[str] = field(default_factory=list)   # preflight checks only these ([] = all)
    preflight_s: int = PREFLIGHT_BUDGET_S
    workers: bool = False         # ep: one process per GPU, on as many nodes as needed

    @property
    def budget_s(self) -> int:
        return self.preflight_s + SETUP_MARGIN_S + sum(s.budget_s for s in self.steps)


def new_run_id(suite: str) -> str:
    return f"{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}_{suite}"


def _local_scratch(p: Platform) -> List[str]:
    """MIOpen's SQLite kernel DB and compiler temp files hang on Lustre (no POSIX locks):
    with env.local_scratch set, keep TMPDIR + MIOpen DB on node-local disk for the job,
    seeded from and copied back to the shared cache."""
    d = (p.env or {}).get("local_scratch")
    if not d:
        return []
    return [
        f'if [[ -d {shlex.quote(d)} && -w {shlex.quote(d)} ]]; then',
        f'  BENCH_LOCAL={shlex.quote(d)}/bia_"${{SLURM_JOB_ID:-$$}}_${{EP_RANK:-0}}"',
        '  mkdir -p "$BENCH_LOCAL"/{tmp,miopen}',
        '  cp -a "$BENCH_CACHE_ROOT/miopen/." "$BENCH_LOCAL/miopen/" 2>/dev/null || true',
        '  export TMPDIR="$BENCH_LOCAL/tmp" MIOPEN_USER_DB_PATH="$BENCH_LOCAL/miopen" MIOPEN_CUSTOM_CACHE_DIR="$BENCH_LOCAL/miopen"',
        # jobs of one sweep end concurrently: rename each file into place (never a half-written DB)
        '  _miopen_back() {',
        '    local f b',
        '    for f in "$BENCH_LOCAL"/miopen/*; do',
        '      [[ -f "$f" ]] || continue; b="$BENCH_CACHE_ROOT/miopen/$(basename "$f")"',
        '      cp "$f" "$b.tmp.$$.$(hostname)" 2>/dev/null && mv -f "$b.tmp.$$.$(hostname)" "$b" || true',
        '    done',
        '    rm -rf "$BENCH_LOCAL"',
        '  }',
        '  trap _miopen_back EXIT',
        'fi',
    ]


def _rocm_python_shim(p: Platform) -> List[str]:
    """torch's bundled libdrm_amdgpu looks for amdgpu.ids in /opt/amdgpu and, if that is missing,
    walks the whole prefix of the running python binary at every start: minutes on Lustre.
    Run python from a node-local prefix holding only the binary, the file and a link to lib/."""
    if p.backend != "rocm" or not (p.env or {}).get("local_scratch"):
        return []
    return [
        'if [[ -n "${BENCH_LOCAL:-}" && ! -e /opt/amdgpu/share/libdrm/amdgpu.ids ]]; then',
        '  _ids=$(ls "$CONDA_PREFIX"/lib/python3*/site-packages/torch/share/libdrm/amdgpu.ids 2>/dev/null | head -1 || true)',
        '  if [[ -n "$_ids" ]]; then',
        '    mkdir -p "$BENCH_LOCAL/py/bin"; cp "$_ids" "$BENCH_LOCAL/py/"',
        '    cp "$(readlink -f "$CONDA_PREFIX/bin/python")" "$BENCH_LOCAL/py/bin/python"',
        '    ln -s "$CONDA_PREFIX/lib" "$BENCH_LOCAL/py/lib"; export PATH="$BENCH_LOCAL/py/bin:$PATH"',
        '  fi',
        'fi',
    ]


def _ep_launcher(job: Job, script: str, done: str, slurm: bool) -> List[str]:
    """First pass of an ep script: start itself once per GPU. Every worker then runs the whole
    script (environment, node-local scratch, model) on its own; nothing is shared but $OUT."""
    if slurm:
        # --kill-on-bad-exit=0: a failed worker must not take the others down
        start = f"  srun --ntasks={job.n_gpus} --cpus-per-task=$SLURM_CPUS_PER_TASK --kill-on-bad-exit=0 bash {shlex.quote(script)} || rc=$?"
    else:
        start = (f"  pids=(); for r in $(seq 0 {job.n_gpus - 1}); do EP_LOCAL=$r EP_RANK=$r bash {shlex.quote(script)} & pids+=($!); done"
                 "\n  for q in \"${pids[@]}\"; do wait \"$q\" || rc=$?; done")
    return [
        'if [[ -z "${EP_WORKER:-}" ]]; then',
        "  export EP_WORKER=1; rc=0",
        start,
        f"  touch {shlex.quote(done)}",
        "  exit $rc",
        "fi",
        'export EP_RANK="${EP_RANK:-$SLURM_PROCID}" EP_LOCAL="${EP_LOCAL:-$SLURM_LOCALID}"',
    ]


def _fmt_time(seconds: int) -> str:
    m = -(-seconds // 60)
    return f"{m // 60:02d}:{m % 60:02d}:00"


def _parse_mem(s: str) -> Optional[int]:
    m = re.fullmatch(r"(\d+)([KMGT]?)B?", str(s).strip(), re.I)
    if not m:
        return None
    mult = {"": 1, "K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 * 1024}[m.group(2).upper()]
    return int(int(m.group(1)) * mult)


def _activation(p: Platform) -> str:
    env = p.pixi_env
    if p.install == "pack":
        d = f'"$BENCH_CACHE_ROOT/envs/{env}-$(uname -m)"'
        pack = f'"$BENCH_CACHE_ROOT/packs/{env}-$(uname -m).sh"'
        return "\n".join([
            # flock: jobs submitted together must not unpack into the same dir at once
            f'mkdir -p "$BENCH_CACHE_ROOT/envs"',
            f'exec 9>"$BENCH_CACHE_ROOT/envs/.{env}-$(uname -m).lock"',
            "flock -w 1800 9",
            f"if [[ ! -f {d}/activate.sh ]]; then",
            f"  [[ -f {pack} ]] || {{ echo '[bench] missing env pack (run: bench setup {p.name})' >&2; exit 1; }}",
            f"  rm -rf {d} && bash {pack} -o {d} -e {env} -q   # prefix paths are absolute: unpack in place",
            "fi",
            "flock -u 9",
            f"source {d}/activate.sh",
            # pixi-pack's activate.sh does not put the env's lib/ on the search path, so the pip
            # torch wheel pulls in the OS libstdc++ first (BMRC: no GLIBCXX_3.4.32) and scipy
            # then fails to import. The env ships a newer libstdc++; make it win.
            'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"',
        ])
    return f'eval "$(envs/pixi.sh shell-hook --frozen -e {env})"'


def render(p: Platform, job: Job, run_id: str, remote_root: str, cache_root: str,
           slurm: bool) -> str:
    out_dir = f"results/{p.name}/{run_id}"
    lines = ["#!/bin/bash"]
    if slurm:
        s = p.slurm
        n = job.n_gpus
        nodes = -(-n // p.gpus_per_node) if job.workers else 1
        per_node = -(-n // nodes)
        # --gres counts GPUs per node, --gpus per job; CPUs and memory are per node / per task
        gpu_n = per_node if "gres" in s["gpu_flag"] else n
        tasks = [f"--ntasks={n}", f"--ntasks-per-node={per_node}"] if job.workers else ["--ntasks=1"]
        hdr = [f"--job-name=bia_{p.name}_{job.tag}", f"--nodes={nodes}", *tasks,
               s["gpu_flag"].format(n=gpu_n), f"--time={_fmt_time(job.budget_s)}",
               f"--output={remote_root}/slurm_logs/%j_{p.name}_{job.tag}.out",
               f"--error={remote_root}/slurm_logs/%j_{p.name}_{job.tag}.err"]
        if s.get("partition"):
            hdr.append(f"--partition={s['partition']}")
        if s.get("account"):
            hdr.append(f"--account={s['account']}")
        if s.get("cpus_per_gpu"):
            hdr.append(f"--cpus-per-task={int(s['cpus_per_gpu']) * (1 if job.workers else n)}")
        mem = _parse_mem(s.get("mem_per_gpu", "")) if s.get("mem_per_gpu") else None
        if mem:
            hdr.append(f"--mem={mem * per_node}M")
        lines += [f"#SBATCH {h}" for h in hdr]

    vars_ = {
        "BENCH_PLATFORM": p.name, "BENCH_TIER": p.tier, "BENCH_VENDOR": p.vendor,
        "BENCH_MEMORY_MODEL": p.memory_model, "BENCH_RUN_ID": run_id,
        "BENCH_CACHE_ROOT": cache_root,
        **{k: str(v) for k, v in (p.env.get("vars") or {}).items()},
    }
    if job.workers:
        lines += _ep_launcher(job, f"{remote_root}/runs/{p.name}/{run_id}/{job.tag}.sh",
                              f"{remote_root}/{out_dir}/.done_{job.tag}", slurm)
    lines += [
        "set -euo pipefail",
        "trap 'echo \"[bench] FAILED at line $LINENO: $BASH_COMMAND\" >&2' ERR",
        f"cd {shlex.quote(remote_root)}",
        *[f"export {k}={shlex.quote(v)}" for k, v in vars_.items()],
        *(p.env.get("modules") or []),
        # caches/TMPDIR under cache_root (same variables as envs/pixi.sh)
        'mkdir -p "$BENCH_CACHE_ROOT"/{tmp,xdg,hf,torch,cellpose,microsam,instanseg,miopen}',
        'export TMPDIR="$BENCH_CACHE_ROOT/tmp" XDG_CACHE_HOME="$BENCH_CACHE_ROOT/xdg"',
        'export HF_HOME="$BENCH_CACHE_ROOT/hf" TORCH_HOME="$BENCH_CACHE_ROOT/torch"',
        'export CELLPOSE_LOCAL_MODELS_PATH="$BENCH_CACHE_ROOT/cellpose"',
        'export MICROSAM_CACHEDIR="$BENCH_CACHE_ROOT/microsam" INSTANSEG_BIOIMAGEIO_PATH="$BENCH_CACHE_ROOT/instanseg"',
        'export MIOPEN_USER_DB_PATH="$BENCH_CACHE_ROOT/miopen" MIOPEN_CUSTOM_CACHE_DIR="$BENCH_CACHE_ROOT/miopen"',
        'export PYTHONUNBUFFERED=1',
        # some site modules (Zenith) export OMP_NUM_THREADS=1: give torch the CPUs SLURM granted
        'if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"; fi',
        *_local_scratch(p),
        # activation scripts (pixi shell-hook, pixi-pack activate.sh) are not nounset-safe:
        # e.g. LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" when it is unset on compute nodes
        'export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"',
        "set +u",
        _activation(p),
        "set -u",
        *_rocm_python_shim(p),
        f"OUT={out_dir}",
        'mkdir -p "$OUT" slurm_logs',
        'echo "[bench] $(date -Is) host=$(hostname) job=${SLURM_JOB_ID:-local} tag=' + job.tag + '"',
        "# queue wait (time-to-solution on shared platforms): submit/start times from SLURM",
        'if [[ -n "${SLURM_JOB_ID:-}" && "${EP_RANK:-0}" == 0 ]]; then',
        '  [[ -f "$OUT/queue.tsv" ]] || printf "tag\tjob_id\tn_gpus\tsubmit\tstart\tpartition\tnode\n" > "$OUT/queue.tsv"',
        '  printf "%s\t%s\t%s\t%s\n" "' + job.tag + '" "$SLURM_JOB_ID" "' + str(job.n_gpus) + '"'
        ' "$(squeue -j "$SLURM_JOB_ID" -h -o "%V\t%S\t%P\t%N" 2>/dev/null || echo "\t\t\t")" >> "$OUT/queue.tsv" || true',
        "fi",
        "",
        "# ── preflight (fail fast: nothing else runs if this fails) ──",
        *(['if [[ "${EP_RANK:-0}" == 0 ]]; then   # one worker checks the platform; peers wait at the barrier'] if job.workers else []),
        f"timeout {job.preflight_s} python -m benchmarks.preflight --expect-backend {p.backend}"
        + (f" --models {','.join(job.models)}" if job.models else "")
        + f" 2>&1 | tee \"$OUT/preflight_{job.tag}.log\""
        # release the workers waiting at the barrier: they hold GPUs
        + (f" || {{ for m in {' '.join(job.models)}; do mkdir -p \"$OUT/$m/ep_n{job.n_gpus}\";"
           f" touch \"$OUT/$m/ep_n{job.n_gpus}/failed_0\"; done; exit 1; }}" if job.workers else ""),
    ]
    if job.preflight_dist and job.n_gpus > 1:
        lines.append(f"timeout 300 python -m torch.distributed.run --standalone --nproc_per_node={job.n_gpus}"
                     f" -m benchmarks.preflight --expect-backend {p.backend} --dist")
    lines += [
        'python -m benchmarks.common.sysinfo --out "$OUT" >/dev/null',
        *(["fi"] if job.workers else []),
        "",
        "# ── steps: each bounded by timeout; a failure is recorded and the job moves on ──",
        "step() {",
        '  local name=$1 budget=$2; shift 2',
        '  local t0=$SECONDS rc=0',
        '  echo "[bench] step $name (budget ${budget}s)"',
        '  timeout --kill-after=30 "$budget" "$@" || rc=$?',
        '  printf "%s\\t%s\\t%s\\t%s\\n" "' + job.tag + ('_r$EP_RANK' if job.workers else '') + '" "$name" "$rc" "$((SECONDS - t0))" >> "$OUT/steps.tsv"',
        '  if [[ $rc -ne 0 ]]; then echo "[bench] step $name exited $rc (124 = timeout)" >&2; fi',
        "}",
    ]
    for s in job.steps:
        lines.append(f"step {s.name} {s.budget_s} {s.cmd}")
    lines += ["", *([] if job.workers else [f'touch "$OUT/.done_{job.tag}"']), 'echo "[bench] done $(date -Is)"', ""]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Suites → jobs
# ─────────────────────────────────────────────────────────────────────────────


def build_jobs(p: Platform, cfg: Dict, suite: str, models: List[str], run_id: str,
               per_model_jobs: bool) -> List[Job]:
    return _with_preflight(_build_jobs(p, cfg, suite, models, run_id, per_model_jobs), p)


def _build_jobs(p: Platform, cfg: Dict, suite: str, models: List[str], run_id: str,
                per_model_jobs: bool) -> List[Job]:
    out = f"results/{p.name}/{run_id}"
    warm = {**cfg["warmup"], **(p.warmup or {})}
    energy = " --energy" if p.energy else ""

    def batch_steps(model, smoke: bool) -> List[Step]:
        steps = []
        for mode in cfg["modes"][model]:
            if smoke:
                bs = cfg["smoke"]["batch_sizes"]
                n_it = cfg["smoke"]["n_iters"]
                wmin, wmax = cfg["smoke"]["warmup"]["min"], cfg["smoke"]["warmup"]["max"]
                budget = 240
            else:
                bs = cfg["batch_sizes"].get(model, cfg["batch_sizes"]["default"])
                n_it = cfg["n_iters"].get(model, cfg["n_iters"]["default"])
                wmin, wmax = warm["min"], warm["max"]
                budget = cfg["model_budget_s"]
            extend = ""
            if not smoke and cfg.get("extend_until_oom"):
                mb = cfg.get("max_batch", {})
                extend = f" --extend-until-oom --max-batch {mb.get(model, mb.get('default', 65536))}"
            cmd = (f"python -m benchmarks.sweep --suite batch --model {model} --mode {mode}"
                   f" --batch-sizes {','.join(map(str, bs))} --n-iters {n_it}"
                   f" --warmup-min {wmin} --warmup-max {wmax}"
                   f" --point-timeout {cfg['point_timeout_s'] + p.point_timeout_extra_s}{energy}{extend}"
                   f" --output-csv {out}/{model}/batch_scale_{mode}.csv")
            steps.append(Step(f"{model}_{mode}", cmd, budget + p.step_budget_extra_s))
        return steps

    if suite == "preflight":
        return [Job("preflight", 1)]

    if suite == "smoke":
        return [Job("smoke", 1, [s for m in models for s in batch_steps(m, smoke=True)], models=list(models))]

    if suite == "single":
        if per_model_jobs:
            return [Job(f"single_{m}", 1, batch_steps(m, smoke=False), models=[m]) for m in models]
        return [Job("single", 1, [s for m in models for s in batch_steps(m, smoke=False)], models=list(models))]

    if suite == "scale":
        sc = cfg["scale"]
        counts = [n for n in sc["gpu_counts"] if n <= p.gpus_per_node]
        jobs = []
        for n in counts:
            steps = []
            for m in models:
                for mode in cfg["modes"][m]:
                    n_it = sc["n_iters"].get(m, sc["n_iters"]["default"])
                    launcher = (f"python -m torch.distributed.run --standalone --nproc_per_node={n}"
                                if n > 1 else "python")
                    cmd = (f"{launcher} -m benchmarks.sweep --suite scale --model {m} --mode {mode}"
                           f" --batch-size {sc['batch_size'][m]} --n-iters {n_it}"
                           f" --warmup-min {sc['warmup_iters']}"
                           f" --output-csv {out}/{m}/gpu_scale_{mode}.csv")
                    steps.append(Step(f"{m}_{mode}_n{n}", cmd, 900 + p.step_budget_extra_s))
            jobs.append(Job(f"scale_n{n}", n, steps, preflight_dist=True, models=list(models)))
        return jobs

    if suite in ("ep", "ep_smoke"):
        if not p.ep:
            raise SystemExit(f"{p.name}: no `ep:` section (gpu_counts, batch_size, rate)")
        ep, smoke = cfg["ep"], suite == "ep_smoke"
        counts = p.ep["gpu_counts"][:2] if smoke else p.ep["gpu_counts"]
        jobs = []
        for n in counts:
            steps, wanted = [], [m for m in ep["n_items"] if m in models]
            for m in wanted:
                bs = p.ep["batch_size"][m]
                items = ep["n_items"][m]
                if smoke:
                    items = max(2 * bs * n, int(items * ep["smoke_fraction"]))
                steps.append(ep_step(p, cfg, m, items, n, f"{m}_ep_n{n}", f"{out}/{m}/ep_n{n}"))
            jobs.append(Job(f"{suite}_n{n}", n, steps, models=wanted, workers=True))
        return jobs

    raise SystemExit(f"unknown suite {suite}")


def ep_step(p: Platform, cfg: dict, model: str, items: int, n: int, name: str, out_dir: str) -> Step:
    """`items` of one model over `n` independent workers of one platform."""
    warm = {**cfg.get("warmup", {"min": 3, "max": 20}), **(p.warmup or {})}
    # twice the expected time, plus loading, warmup and the wait for worker 0's preflight
    budget = int(2 * items / (p.ep["rate"][model] * n)) + 900 + p.preflight_budget_s + p.step_budget_extra_s
    return Step(name, f"python -m benchmarks.sweep --suite ep --model {model} --mode infer"
                      f" --batch-size {p.ep['batch_size'][model]} --n-items {items} --shard $EP_RANK --n-shards {n}"
                      f" --warmup-min {warm['min']} --warmup-max {warm['max']}{' --energy' if p.energy else ''}"
                      f" --out-dir {out_dir}", budget)


def _with_preflight(jobs, p):
    for j in jobs:
        j.preflight_s = p.preflight_budget_s
    return jobs


def gpu_hours_upper_bound(jobs: List[Job]) -> float:
    return sum(j.n_gpus * j.budget_s for j in jobs) / 3600
