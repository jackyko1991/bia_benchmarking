# Platform files

One YAML per machine. `bench` reads every `*.yaml` here; `enabled: false` marks a platform
as inactive/reserved (`-` in `bench list`) while keeping its slot.

| key | meaning |
|-----|---------|
| `name` | id used in results/ and the `hardware`/`platform` CSV columns |
| `label` | human label for plots |
| `tier` | `workstation` \| `desktop_unified` \| `datacenter` |
| `arch` | `x86_64` \| `aarch64` \| `arm64` |
| `vendor` | `nvidia` \| `amd` \| `apple` |
| `backend` | `cuda` \| `rocm` \| `mps` \| `cpu` (checked by preflight) |
| `memory_model` | `discrete` \| `coherent` (GH200 NVLink-C2C) \| `unified` (Mac, DGX Spark, Strix Halo) |
| `transport` | `local` (this machine) \| `ssh` (run via hpcx, foreground) \| `slurm` (sbatch via hpcx) |
| `hpcx_profile` | hpcx command for ssh/slurm transports (`bmrc`, `isambard-ai`, `zenith`, `kirpc602`) |
| `gpus_per_node` | max GPUs for the scaling suite |
| `remote_root` | repo location on the target (may use remote shell vars; resolved on the target) |
| `cache_root` | all caches + TMPDIR (pixi, HF, cellpose weights, MIOpen db) — project/scratch space |
| `env.pixi_env` | `cuda` \| `cuda13` \| `rocm` \| `mps` (see pixi.toml) |
| `env.install` | `pixi` (pixi install on the login node) \| `pack` (pixi-pack built on login node, unpacked in-job, for offline nodes of another arch) |
| `env.modules` | `module load` lines run before anything else |
| `env.vars` | extra env vars for the job |
| `slurm.*` | partition, account, `gpu_flag` (e.g. `--gres=gpu:{n}`), cpus/mem per GPU, time limits |
| `warmup` | optional override of benchmark_config warmup |
| `energy` | measure GPU energy (NVML / amdsmi) |
| `hardware_notes` | free text: what to confirm in sysinfo.json |
