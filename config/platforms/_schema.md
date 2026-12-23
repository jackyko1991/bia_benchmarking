# Platform files

One YAML per machine. `bench` reads every `*.yaml` here; `enabled: false` marks a platform
as inactive/reserved (`-` in `bench list`) while keeping its slot.

| key | meaning |
|-----|---------|
| `name` | id used in results/ and the `hardware`/`platform` CSV columns |
| `label` | human label for plots |
| `tier` | `workstation` \| `desktop_unified` \| `datacenter` \| `cloud` (rented by the hour, e.g. Colab) |
| `arch` | `x86_64` \| `aarch64` \| `arm64` |
| `vendor` | `nvidia` \| `amd` \| `apple` |
| `backend` | `cuda` \| `rocm` \| `mps` \| `cpu` (checked by preflight) |
| `memory_model` | `discrete` \| `coherent` (GH200 NVLink-C2C) \| `unified` (Mac, DGX Spark, Strix Halo) |
| `transport` | `local` (this machine) \| `ssh` (run via hpcx, foreground) \| `slurm` (sbatch via hpcx) \| `colab` (one throwaway Colab VM per run, via the Colab CLI) |
| `hpcx_profile` | hpcx command for ssh/slurm transports (`bmrc`, `isambard-ai`, `zenith`, `kirpc602`) |
| `gpus_per_node` | max GPUs for the scaling suite |
| `remote_root` | repo location on the target (may use remote shell vars; resolved on the target) |
| `cache_root` | all caches + TMPDIR (pixi, HF, cellpose weights, MIOpen db) — project/scratch space |
| `env.pixi_env` | `cuda` \| `cuda13` \| `rocm` \| `mps` (see pixi.toml) |
| `env.install` | `pixi` (pixi install on the login node) \| `pack` (pixi-pack built on login node, unpacked in-job, for offline nodes of another arch) |
| `env.modules` | `module load` lines run before anything else |
| `env.vars` | extra env vars for the job |
| `preflight_budget_s` / `step_budget_extra_s` / `point_timeout_extra_s` | optional: preflight time limit (default 600 s) and seconds added to every sweep step budget / batch-size point, for JIT-compiling backends (ROCm/MIOpen) |
| `env.local_scratch` | optional node-local dir (e.g. `/local`): TMPDIR and the MIOpen kernel DB live there during a job, seeded from and copied back to `cache_root/miopen` (SQLite locks hang on Lustre) |
| `colab.gpu` | colab only: `T4` \| `L4` \| `G4` \| `A100` \| `H100`; `colab.high_mem` needs Colab Pro/Pro+ |
| `slurm.*` | partition, account, `gpu_flag` (e.g. `--gres=gpu:{n}`), cpus/mem per GPU, time limits |
| `warmup` | optional override of benchmark_config warmup |
| `energy` | measure GPU energy (NVML / amdsmi) |
| `hardware_notes` | free text: what to confirm in sysinfo.json |

## Colab (`transport: colab`)

Needs the official Colab CLI on this machine (`uv tool install --with keyrings.alt
google-colab-cli`, command `colab`) and one interactive sign-in (`bench setup colab_t4` prints a
URL; paste back the code). bench points the CLI's token store at a user-only file
(`keyrings.alt` PlaintextKeyring) because a locked OS keyring breaks unattended runs; set
`PYTHON_KEYRING_BACKEND` yourself to override. `bench run colab_<gpu> --suite S --yes` then:

1. starts a session on that GPU (`colab new`), billed in compute units while it is up;
2. uploads the code and this run's job scripts as one tarball;
3. installs the pixi env and downloads the model weights on the fresh VM (part of every run);
4. runs the job scripts in the background and polls every minute, up to the sum of the job
   budgets plus an install margin;
5. downloads `results/<platform>/<run_id>/`, redacts serials/UUIDs, and stops the session.

The session is stopped in a `finally` on success, failure, timeout or Ctrl-C; `--keep` leaves it
running. `bench setup` only checks the CLI and sign-in; `bench probe`/`fetch`/`status` do not apply.
