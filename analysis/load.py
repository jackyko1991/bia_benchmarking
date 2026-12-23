"""Load and normalise benchmark CSVs and per-run sysinfo.json into one tidy DataFrame.

Supported layouts under results/:
  legacy : results/<hardware>/<model>/{batch_scale,gpu_scale}_{infer,train}.csv
           (14-column schema, hardware in {gh200, a100_80gb, a100_40gb})
  current: results/<platform>/<run_id>/<model>/{batch_scale,gpu_scale}_{infer,train}[.v2].csv
           results/<platform>/<run_id>/{sysinfo,env}.json
"""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.platforms import Platform, load_platforms  # noqa: E402

try:
    from benchmarks.common.gpu_utils import RECORD_FIELDS  # stdlib-only module
except Exception:  # noqa: BLE001 — keep the report usable even if the runner moves
    RECORD_FIELDS = [
        "model", "hardware", "mode", "batch_size", "n_gpus", "throughput_img_per_sec",
        "wall_time_s", "peak_gpu_mem_gb", "img_shape", "status", "gpu_name", "cuda_version",
        "arch", "note", "platform", "tier", "vendor", "backend", "memory_model",
        "runtime_version", "torch_version", "gpu_mem_total_gb", "mem_metric",
        "iter_time_mean_s", "iter_time_std_s", "warmup_iters_used", "energy_j",
        "energy_method", "error_msg", "run_id"]

log = logging.getLogger(__name__)

LEGACY_RUN_ID = "legacy"
LEGACY_PLATFORM_MAP = {
    "gh200": "bmrc_gh200",
    "a100_80gb": "bmrc_a100_80gb",
    "a100_40gb": "bmrc_a100_40gb",
}
STATUSES = ("ok", "oom", "unsupported_op", "timeout", "error")
SOURCES = ("batch_scale", "gpu_scale")
NUMERIC = ["batch_size", "n_gpus", "throughput_img_per_sec", "wall_time_s", "peak_gpu_mem_gb",
           "gpu_mem_total_gb", "iter_time_mean_s", "iter_time_std_s", "warmup_iters_used",
           "energy_j"]
META_FROM_PLATFORM = ("tier", "vendor", "backend", "memory_model")
# Extra columns added by normalisation
DERIVED = ["source", "label", "platform_arch", "arch_class", "is_legacy", "csv_path"]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def source_from_name(name: str) -> str:
    for s in SOURCES:
        if name.startswith(s):
            return s
    return "unknown"


def arch_class(arch: str, memory_model: str) -> str:
    """x86 + discrete | aarch64 + coherent | unified SoC | other."""
    arch = (arch or "").lower()
    mm = (memory_model or "").lower()
    if mm == "unified":
        return "unified SoC"
    if mm == "coherent" and arch in ("aarch64", "arm64"):
        return "aarch64 + coherent"
    if mm == "discrete" and arch in ("x86_64", "amd64", "x86"):
        return "x86 + discrete"
    return "other"


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == ""


def discover_csvs(results_dir: Path) -> List[Tuple[Path, str, str]]:
    """Return (csv_path, platform_dir_name, run_id) for every result CSV."""
    out = []
    for p in sorted(Path(results_dir).rglob("*.csv")):
        rel = p.relative_to(results_dir).parts
        if len(rel) == 3:            # <hw>/<model>/<file>
            out.append((p, rel[0], LEGACY_RUN_ID))
        elif len(rel) == 4:          # <platform>/<run_id>/<model>/<file>
            out.append((p, rel[0], rel[1]))
        else:
            log.warning(f"Skipping CSV with unexpected location: {p}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Loading + normalisation
# ─────────────────────────────────────────────────────────────────────────────

def read_raw(results_dir: Path) -> pd.DataFrame:
    frames = []
    for path, dir_name, run_id in discover_csvs(results_dir):
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
        except Exception as e:  # noqa: BLE001
            log.warning(f"Could not read {path}: {e}")
            continue
        if df.empty:
            log.info(f"Empty CSV skipped: {path}")
            continue
        if "model" not in df.columns or "status" not in df.columns:
            log.warning(f"Not a benchmark CSV (no model/status column): {path}")
            continue
        df["source"] = source_from_name(path.name)
        df["_dir_platform"] = dir_name
        df["_dir_run_id"] = run_id
        df["csv_path"] = str(path)
        frames.append(df)
    if not frames:
        log.warning(f"No benchmark CSVs found under {results_dir}")
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def normalise(raw: pd.DataFrame, platforms: Optional[Dict[str, Platform]] = None) -> pd.DataFrame:
    """Bring legacy and current rows onto the full RECORD_FIELDS schema + derived columns."""
    cols = RECORD_FIELDS + DERIVED
    if raw.empty:
        return pd.DataFrame(columns=cols)
    platforms = load_platforms() if platforms is None else platforms
    df = raw.copy()
    for c in RECORD_FIELDS:
        if c not in df.columns:
            df[c] = ""
    df = df.fillna("")

    is_legacy = df["_dir_run_id"] == LEGACY_RUN_ID
    df["is_legacy"] = is_legacy

    # platform: explicit column → legacy map of hardware → directory name
    def _platform(row) -> str:
        if not _blank(row["platform"]):
            return str(row["platform"]).strip()
        hw = str(row["hardware"]).strip() or row["_dir_platform"]
        return LEGACY_PLATFORM_MAP.get(hw, hw)

    df["platform"] = df.apply(_platform, axis=1)
    df["run_id"] = [r if not _blank(r) else d for r, d in zip(df["run_id"], df["_dir_run_id"])]
    df.loc[is_legacy, "run_id"] = LEGACY_RUN_ID
    df.loc[is_legacy & (df["mem_metric"] == ""), "mem_metric"] = "allocator_peak"

    unknown = sorted(set(df["platform"]) - set(platforms))
    for u in unknown:
        log.warning(f"Platform {u!r} has no config/platforms/{u}.yaml — metadata left blank")

    labels, parch = [], []
    for i, row in df.iterrows():
        pl = platforms.get(row["platform"])
        for k in META_FROM_PLATFORM:
            if _blank(row[k]) and pl is not None:
                df.at[i, k] = getattr(pl, k)
        labels.append(pl.label if pl is not None else row["platform"])
        parch.append(pl.arch if pl is not None else str(row["arch"]))
    df["label"] = labels
    df["platform_arch"] = parch
    df.loc[df["tier"] == "", "tier"] = "unknown"
    df.loc[df["vendor"] == "", "vendor"] = "unknown"
    df["arch_class"] = [arch_class(a, m) for a, m in zip(df["platform_arch"], df["memory_model"])]

    df["status"] = df["status"].astype(str).str.strip().str.lower()
    bad = ~df["status"].isin(STATUSES)
    if bad.any():
        log.warning(f"{bad.sum()} rows with unknown status {sorted(set(df.loc[bad, 'status']))} "
                    "→ treated as 'error'")
        df.loc[bad, "status"] = "error"
    # rows recorded before device.classify_exc knew this message (CUDA kernel launch limit)
    launch = df["error_msg"].astype(str).str.contains("invalid configuration argument", regex=False)
    df.loc[launch & (df["status"] == "error"), "status"] = "unsupported_op"
    df["energy_method"] = df["energy_method"].replace("", "none")
    df["mode"] = df["mode"].astype(str).str.strip()
    df["model"] = df["model"].astype(str).str.strip()

    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # legacy failure rows carry 0.0 placeholders — they are not measurements
    failed = df["status"] != "ok"
    df.loc[failed, ["throughput_img_per_sec", "wall_time_s", "peak_gpu_mem_gb"]] = float("nan")
    df["batch_size"] = df["batch_size"].astype("Int64")
    df["n_gpus"] = df["n_gpus"].fillna(1).astype("Int64")

    return df[cols + [c for c in df.columns if c not in cols and not c.startswith("_")]]


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Re-runs append to the same CSV: keep the last row per measurement point."""
    if df.empty:
        return df
    key = ["platform", "run_id", "model", "mode", "source", "batch_size", "n_gpus"]
    n0 = len(df)
    out = df.drop_duplicates(subset=key, keep="last").reset_index(drop=True)
    if len(out) != n0:
        log.info(f"Dropped {n0 - len(out)} duplicate rows (kept last per point)")
    return out


def select_runs(df: pd.DataFrame, all_runs: bool = False,
                include_legacy: bool = False) -> pd.DataFrame:
    """Pick which run_ids to report.

    - default: per (platform, model, mode, source) keep the lexicographically latest
      non-legacy run_id; legacy rows only for platforms with no non-legacy run at all.
    - all_runs: keep every non-legacy run_id.
    - include_legacy: keep legacy rows even when newer runs exist.
    """
    if df.empty:
        return df
    legacy = df[df["is_legacy"]]
    new = df[~df["is_legacy"]]
    if not all_runs and not new.empty:
        latest = (new.groupby(["platform", "model", "mode", "source"])["run_id"]
                  .transform("max"))
        new = new[new["run_id"] == latest]
    if not include_legacy:
        legacy = legacy[~legacy["platform"].isin(set(new["platform"]))]
    return pd.concat([new, legacy], ignore_index=True)


def load_results(results_dir: Path, platforms: Optional[Dict[str, Platform]] = None,
                 all_runs: bool = False, include_legacy: bool = False) -> pd.DataFrame:
    df = normalise(read_raw(Path(results_dir)), platforms)
    df = dedupe(df)
    df = select_runs(df, all_runs=all_runs, include_legacy=include_legacy)
    log.info(f"Loaded {len(df)} rows: " + ", ".join(
        f"{p}={n}" for p, n in df.groupby("platform").size().items()) if not df.empty
        else "Loaded 0 rows")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# sysinfo.json
# ─────────────────────────────────────────────────────────────────────────────

def load_sysinfo(results_dir: Path) -> Dict[str, Tuple[str, dict]]:
    """platform → (run_id, sysinfo dict) for the latest run that has a readable sysinfo.json."""
    out: Dict[str, Tuple[str, dict]] = {}
    for p in sorted(Path(results_dir).glob("*/*/sysinfo.json")):
        platform, run_id = p.parent.parent.name, p.parent.name
        try:
            info = json.loads(p.read_text())
        except (OSError, ValueError) as e:
            log.warning(f"Unreadable {p}: {e}")
            continue
        if platform not in out or run_id > out[platform][0]:
            out[platform] = (run_id, info)
    return out
