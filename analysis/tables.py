"""Summary tables (CSV + Markdown): peak throughput and GPU-variant fingerprint."""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

from analysis.style import TIER_ORDER, model_sort_key

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Peak throughput
# ─────────────────────────────────────────────────────────────────────────────

def single_gpu_ok(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df[(df["status"] == "ok") & (df["n_gpus"] == 1)
              & df["throughput_img_per_sec"].notna()]


def peak_rows(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (platform, run_id, model, mode): the single-GPU point with max throughput."""
    ok = single_gpu_ok(df)
    if ok.empty:
        return ok
    idx = ok.groupby(["platform", "run_id", "model", "mode"])["throughput_img_per_sec"].idxmax()
    return ok.loc[idx].reset_index(drop=True)


def _fmt_ms(mean_s, std_s) -> str:
    if mean_s is None or pd.isna(mean_s):
        return ""
    s = f"{mean_s * 1e3:.2f}"
    if std_s is not None and not pd.isna(std_s):
        s += f" ± {std_s * 1e3:.2f}"
    return s + " ms"


def peak_throughput_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["platform", "label", "tier", "arch_class", "vendor", "model", "mode", "run_id",
            "peak_throughput_img_per_sec", "at_batch_size", "iter_time", "iter_time_cv",
            "peak_mem_gb", "mem_metric"]
    pk = peak_rows(df)
    if pk.empty:
        return pd.DataFrame(columns=cols)
    cv = pk["iter_time_std_s"] / pk["iter_time_mean_s"]
    out = pd.DataFrame({
        "platform": pk["platform"], "label": pk["label"], "tier": pk["tier"],
        "arch_class": pk["arch_class"], "vendor": pk["vendor"], "model": pk["model"],
        "mode": pk["mode"], "run_id": pk["run_id"],
        "peak_throughput_img_per_sec": pk["throughput_img_per_sec"].round(3),
        "at_batch_size": pk["batch_size"],
        "iter_time": [_fmt_ms(m, s) for m, s in zip(pk["iter_time_mean_s"], pk["iter_time_std_s"])],
        "iter_time_cv": cv.round(4),
        "peak_mem_gb": pk["peak_gpu_mem_gb"].round(3), "mem_metric": pk["mem_metric"],
    })
    tier_rank = {t: i for i, t in enumerate(TIER_ORDER)}
    out = out.assign(_m=out["model"].map(model_sort_key),
                     _t=out["tier"].map(lambda t: tier_rank.get(t, 99)))
    return (out.sort_values(["_m", "mode", "_t", "label", "run_id"])
            .drop(columns=["_m", "_t"]).reset_index(drop=True))


# ─────────────────────────────────────────────────────────────────────────────
# GPU variant table (sysinfo.json)
# ─────────────────────────────────────────────────────────────────────────────

def lscpu_model_name(lscpu: str) -> str:
    for line in (lscpu or "").splitlines():
        m = re.match(r"\s*Model name\s*:\s*(.+)", line)
        if m:
            return m.group(1).strip()
    return ""


def _uniq(values) -> str:
    vals = [str(v).strip() for v in values if v not in (None, "") and str(v).strip()]
    seen = list(dict.fromkeys(vals))
    return " / ".join(seen)


def gpu_variant_row(platform: str, run_id: str, info: dict) -> dict:
    nv = info.get("nvidia") or {}
    gpus = nv.get("gpus") if isinstance(nv, dict) else None
    gpus = gpus if isinstance(gpus, list) else []
    tdevs = info.get("torch_devices") if isinstance(info.get("torch_devices"), list) else []
    tdev = info.get("torch_device") if isinstance(info.get("torch_device"), dict) else {}

    if gpus:
        name = _uniq(g.get("name") for g in gpus)
        mem = _uniq(g.get("memory.total") for g in gpus)
        power = _uniq(g.get("power.limit") for g in gpus)
        sm = _uniq(g.get("clocks.max.sm") for g in gpus)
        memclk = _uniq(g.get("clocks.max.memory") for g in gpus)
        driver = _uniq(g.get("driver_version") for g in gpus)
        count = len(gpus)
    else:  # AMD / Apple / no nvidia-smi: fall back to what torch saw
        name = _uniq(d.get("name") for d in tdevs) or str(tdev.get("gpu_name", ""))
        mem = _uniq(f"{d.get('total_memory_gb')} GB" for d in tdevs if d.get("total_memory_gb"))
        power = sm = memclk = driver = ""
        count = len(tdevs) or (1 if name else 0)
    meminfo = info.get("meminfo") if isinstance(info.get("meminfo"), dict) else {}
    return {
        "platform": platform, "sysinfo_run_id": run_id,
        "hostname": info.get("hostname", ""),
        "gpu_name": name, "gpu_count": count, "gpu_memory_total": mem,
        "power_limit": power, "max_sm_clock": sm, "max_mem_clock": memclk,
        "driver": driver,
        "runtime": str(tdev.get("runtime_version", "")) if tdev else "",
        "host_mem_total": meminfo.get("MemTotal", ""),
        "cpu_model": lscpu_model_name(info.get("lscpu", "")),
        "cpu_count": info.get("cpu_count", ""),
        "machine": info.get("machine", ""),
    }


def gpu_variant_table(sysinfo: Dict[str, Tuple[str, dict]],
                      results: Optional[pd.DataFrame] = None,
                      platforms: Optional[dict] = None) -> pd.DataFrame:
    """One row per platform from its latest sysinfo.json.

    Platforms that only have CSV data (e.g. legacy runs) get a row with the CSV gpu_name and
    sysinfo_run_id='(none)', so the table still shows every reported platform.
    """
    rows = []
    for plat, (run_id, info) in sorted(sysinfo.items()):
        try:
            rows.append(gpu_variant_row(plat, run_id, info))
        except Exception as e:  # noqa: BLE001
            log.warning(f"Could not parse sysinfo for {plat}/{run_id}: {e}")
    if results is not None and not results.empty:
        for plat, g in results.groupby("platform"):
            if plat in sysinfo:
                continue
            rows.append({"platform": plat, "sysinfo_run_id": "(none)",
                         "gpu_name": _uniq(g["gpu_name"]),
                         "gpu_memory_total": _uniq(
                             f"{v:g} GB" for v in g["gpu_mem_total_gb"].dropna() if v > 0)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    if platforms:
        out.insert(1, "label", [getattr(platforms.get(p), "label", p) for p in out["platform"]])
    if "gpu_count" in out:
        out["gpu_count"] = pd.to_numeric(out["gpu_count"], errors="coerce").astype("Int64")
    return out.astype(object).where(out.notna(), "")


# ─────────────────────────────────────────────────────────────────────────────
# Output
# ─────────────────────────────────────────────────────────────────────────────

def to_markdown(df: pd.DataFrame) -> str:
    """Pipe table without the optional `tabulate` dependency."""
    if df.empty:
        return "_(no data)_\n"

    def cell(v) -> str:
        if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
            return ""
        if isinstance(v, float):
            return f"{v:g}"
        return str(v).replace("|", "\\|").replace("\n", " ")

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body]) + "\n"


def write_table(df: pd.DataFrame, out_dir: Path, name: str, title: str = "") -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    md = (f"# {title}\n\n" if title else "") + to_markdown(df)
    (out_dir / f"{name}.md").write_text(md)
    log.info(f"Table → {out_dir / name}.{{csv,md}} ({len(df)} rows)")
