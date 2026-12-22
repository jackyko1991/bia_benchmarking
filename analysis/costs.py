"""Capacity-planning metrics: cost per image, energy per image, time to solution, memory
frontier and platform placement.

Inputs
  config/costs.yaml                    owned (amortised TCO) / allocated (£ per GPU-hour) cost model
  results/<platform>/<run>/queue.tsv   measured SLURM queue waits (tag job_id n_gpus submit start ...)
  normalised results DataFrame          (analysis.load.load_results)

Placeholder policy: an owned platform with capex 0, an allocated platform with
gbp_per_gpu_hour 0, or a platform missing from costs.yaml has "cost input missing" — never £0.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yaml

from analysis.style import TIER_ORDER, model_sort_key
from analysis.tables import peak_rows

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
COSTS_YAML = ROOT / "config" / "costs.yaml"
HOURS_PER_YEAR = 8760.0
DEFAULT_REFERENCE = {"images_2d": 10000, "volumes_3d": 1000}
COST_MISSING = "cost input missing"


# ─────────────────────────────────────────────────────────────────────────────
# Cost model
# ─────────────────────────────────────────────────────────────────────────────

def load_costs(path: Optional[Path] = None) -> dict:
    path = Path(path) if path else COSTS_YAML
    if not path.exists():
        log.warning(f"{path} not found — all costs reported as '{COST_MISSING}'")
        return {"platforms": {}, "reference_workload": dict(DEFAULT_REFERENCE)}
    d = yaml.safe_load(path.read_text()) or {}
    d.setdefault("platforms", {})
    ref = dict(DEFAULT_REFERENCE)
    ref.update(d.get("reference_workload") or {})
    d["reference_workload"] = ref
    return d


def gpu_hour_rate(entry: Optional[dict]) -> Tuple[Optional[float], str]:
    """(£ per GPU-hour excluding electricity, note). None → cost input missing."""
    if not entry:
        return None, "platform not in costs.yaml"
    kind = entry.get("model")
    if kind == "owned":
        capex = float(entry.get("capex_gbp") or 0)
        if capex <= 0:
            return None, "capex_gbp is 0/placeholder"
        life = float(entry.get("lifetime_years") or 0)
        util = float(entry.get("utilisation") or 0)
        gpus = float(entry.get("gpus") or 1)
        if life <= 0 or util <= 0:
            return None, "lifetime_years/utilisation missing"
        opex = float(entry.get("annual_opex_gbp") or 0)
        hours = HOURS_PER_YEAR * util
        return (capex / (life * hours) + opex / hours) / gpus, "owned: amortised TCO"
    if kind == "allocated":
        rate = float(entry.get("gbp_per_gpu_hour") or 0)
        if rate <= 0:
            return None, "gbp_per_gpu_hour is 0/placeholder"
        return rate, "allocated: £/GPU-h (electricity included)"
    return None, f"unknown cost model {kind!r}"


def placeholder_platforms(costs: dict, platforms: List[str]) -> Dict[str, str]:
    """platform → reason, for every platform whose cost inputs are placeholders."""
    out = {}
    for p in platforms:
        rate, note = gpu_hour_rate(costs.get("platforms", {}).get(p))
        if rate is None:
            out[p] = note
    return out


def cost_per_image(entry: Optional[dict], img_per_s: float, j_per_img: float,
                   elec_gbp_per_kwh: float) -> Tuple[float, str]:
    """(£ per image or NaN, note). Owned adds electricity for the measured energy."""
    rate, note = gpu_hour_rate(entry)
    if rate is None or not img_per_s or img_per_s <= 0 or math.isnan(img_per_s):
        return math.nan, f"{COST_MISSING}: {note}" if rate is None else "no throughput"
    gbp = rate / (img_per_s * 3600.0)
    if entry.get("model") == "owned":
        if j_per_img is not None and not math.isnan(j_per_img):
            gbp += j_per_img / 3.6e6 * float(elec_gbp_per_kwh or 0)
            note += " + measured electricity"
        else:
            note += " (electricity not included: no energy measured)"
    return gbp, note


# ─────────────────────────────────────────────────────────────────────────────
# Queue waits
# ─────────────────────────────────────────────────────────────────────────────

def read_queue_tsv(path: Path) -> pd.DataFrame:
    try:
        q = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        if "submit" not in q.columns:  # whitespace-separated fallback
            q = pd.read_csv(path, sep=r"\s+", dtype=str, keep_default_na=False)
    except Exception as e:  # noqa: BLE001
        log.warning(f"Unreadable {path}: {e}")
        return pd.DataFrame()
    if not {"submit", "start"} <= set(q.columns):
        log.warning(f"{path}: no submit/start columns")
        return pd.DataFrame()
    sub = pd.to_datetime(q["submit"], errors="coerce", format="%Y-%m-%dT%H:%M:%S")
    st = pd.to_datetime(q["start"], errors="coerce", format="%Y-%m-%dT%H:%M:%S")
    q["wait_s"] = (st - sub).dt.total_seconds()
    return q[q["wait_s"].notna() & (q["wait_s"] >= 0)]


def measured_queue_waits(results_dir: Path) -> Dict[str, Tuple[float, int]]:
    """platform → (median wait s, n jobs) over every queue.tsv of that platform."""
    waits: Dict[str, List[float]] = {}
    for p in sorted(Path(results_dir).glob("*/*/queue.tsv")):
        q = read_queue_tsv(p)
        if not q.empty:
            waits.setdefault(p.parent.parent.name, []).extend(q["wait_s"].tolist())
    return {k: (float(pd.Series(v).median()), len(v)) for k, v in waits.items()}


def queue_wait(platform: str, costs: dict,
               measured: Dict[str, Tuple[float, int]]) -> Tuple[float, str]:
    if platform in measured:
        s, n = measured[platform]
        return s, f"measured median (n={n})"
    entry = costs.get("platforms", {}).get(platform) or {}
    if "queue_wait_s" in entry:
        return float(entry["queue_wait_s"]), "costs.yaml default"
    return math.nan, "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# Planning metrics
# ─────────────────────────────────────────────────────────────────────────────

def is_3d(img_shape: str, model: str = "") -> bool:
    dims = [d for d in str(img_shape).lower().split("x") if d.strip()]
    return len(dims) >= 3 or (not dims and model == "plantseg")


def j_per_image(row) -> float:
    """energy_j covers n_iters iterations of batch_size images; images = throughput × wall_time."""
    e = row.get("energy_j")
    if e is None or pd.isna(e) or e <= 0 or row.get("energy_method") in ("none", "", None):
        return math.nan
    bs = row.get("batch_size")
    thr, wall = row.get("throughput_img_per_sec"), row.get("wall_time_s")
    if pd.isna(thr) or pd.isna(wall) or not bs or pd.isna(bs):
        return math.nan
    n_iters = max(1, round(thr * wall / bs))
    return float(e) / (bs * n_iters)


def planning_table(df: pd.DataFrame, costs: dict,
                   measured: Dict[str, Tuple[float, int]]) -> pd.DataFrame:
    """Per (platform, model, mode) at the peak-throughput single-GPU point."""
    cols = ["model", "mode", "platform", "label", "tier", "vendor", "run_id", "batch_size",
            "throughput_img_per_sec", "j_per_img", "energy_method", "gbp_per_img", "cost_note",
            "reference_n", "queue_wait_s", "queue_source", "compute_s", "time_to_solution_s"]
    pk = peak_rows(df)
    if pk.empty:
        return pd.DataFrame(columns=cols)
    elec = float(costs.get("electricity_gbp_per_kwh") or 0)
    ref = costs["reference_workload"]
    rows = []
    for _, r in pk.iterrows():
        entry = costs.get("platforms", {}).get(r["platform"])
        jpi = j_per_image(r)
        gbp, note = cost_per_image(entry, r["throughput_img_per_sec"], jpi, elec)
        n = int(ref["volumes_3d"] if is_3d(r["img_shape"], r["model"]) else ref["images_2d"])
        wait, src = queue_wait(r["platform"], costs, measured)
        compute = n / r["throughput_img_per_sec"]
        rows.append({
            "model": r["model"], "mode": r["mode"], "platform": r["platform"],
            "label": r["label"], "tier": r["tier"], "vendor": r["vendor"],
            "run_id": r["run_id"], "batch_size": r["batch_size"],
            "throughput_img_per_sec": r["throughput_img_per_sec"], "j_per_img": jpi,
            "energy_method": r["energy_method"] if not math.isnan(jpi) else "none",
            "gbp_per_img": gbp, "cost_note": note, "reference_n": n,
            "queue_wait_s": wait, "queue_source": src, "compute_s": compute,
            "time_to_solution_s": compute + (0 if math.isnan(wait) else wait),
        })
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["model", "mode", "time_to_solution_s"],
                           key=lambda s: s.map(model_sort_key) if s.name == "model" else s
                           ).reset_index(drop=True)


def memory_frontier(df: pd.DataFrame) -> pd.DataFrame:
    """Per platform × model × mode from single-GPU batch_scale rows."""
    cols = ["model", "mode", "tier", "platform", "label", "run_id", "max_ok_batch",
            "first_fail_batch", "first_fail_status", "peak_mem_gb_at_max_ok", "mem_metric",
            "runnable", "summary"]
    bs = df[(df["source"] == "batch_scale") & (df["n_gpus"] == 1)] if not df.empty else df
    if bs.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for (plat, run_id, model, mode), g in bs.groupby(["platform", "run_id", "model", "mode"]):
        g = g.sort_values("batch_size")
        ok, bad = g[g["status"] == "ok"], g[g["status"] != "ok"]
        max_ok = int(ok["batch_size"].max()) if not ok.empty else None
        later = bad[bad["batch_size"] > (max_ok or 0)]
        ff = (later if not later.empty else bad).head(1)
        ff_bs = int(ff["batch_size"].iloc[0]) if not ff.empty else None
        ff_st = ff["status"].iloc[0] if not ff.empty else ""
        mem = metric = None
        if max_ok is not None:
            at = ok[ok["batch_size"] == max_ok].iloc[-1]
            mem, metric = at["peak_gpu_mem_gb"], at["mem_metric"]
        if max_ok is None:
            summary = f"cannot run ({ff_st} at bs={ff_bs})" if ff_bs is not None else "no data"
        elif ff_bs is not None:
            summary = f"ok ≤ bs {max_ok}; {ff_st} at bs={ff_bs}"
        else:
            summary = f"ok ≤ bs {max_ok} (no failure seen)"
        rows.append({"model": model, "mode": mode, "tier": g["tier"].iloc[0], "platform": plat,
                     "label": g["label"].iloc[0], "run_id": run_id, "max_ok_batch": max_ok,
                     "first_fail_batch": ff_bs, "first_fail_status": ff_st,
                     "peak_mem_gb_at_max_ok": mem, "mem_metric": metric or "",
                     "runnable": max_ok is not None, "summary": summary})
    out = pd.DataFrame(rows, columns=cols)
    rank = {t: i for i, t in enumerate(TIER_ORDER)}
    out = out.assign(_m=out["model"].map(model_sort_key), _t=out["tier"].map(lambda t: rank.get(t, 99)))
    out = out.sort_values(["_m", "mode", "_t", "label"]).drop(columns=["_m", "_t"])
    for c in ("max_ok_batch", "first_fail_batch"):
        out[c] = out[c].astype("Int64")
    return out.reset_index(drop=True)


def frontier_matrix(frontier: pd.DataFrame) -> pd.DataFrame:
    """Wide view: rows (model, mode), columns platforms ordered by tier (header 'tier: label')."""
    if frontier.empty:
        return pd.DataFrame()
    f = frontier.copy()
    rank = {t: i for i, t in enumerate(TIER_ORDER)}
    f["col"] = f["tier"] + ": " + f["label"]
    order = (f.drop_duplicates("col")
             .assign(_t=lambda x: x["tier"].map(lambda t: rank.get(t, 99)))
             .sort_values(["_t", "label"])["col"].tolist())

    def cell(r):
        if not r["runnable"]:
            return r["summary"]
        mem = (f" ({r['peak_mem_gb_at_max_ok']:.1f} GB)"
               if pd.notna(r["peak_mem_gb_at_max_ok"]) else "")
        fail = (f"; {r['first_fail_status']}@{int(r['first_fail_batch'])}"
                if pd.notna(r["first_fail_batch"]) else "")
        return f"≤{int(r['max_ok_batch'])}{mem}{fail}"

    f["cell"] = f.apply(cell, axis=1)
    f["model_mode"] = f["model"] + "/" + f["mode"]
    m = f.pivot_table(index="model_mode", columns="col", values="cell", aggfunc="last")
    m = m.reindex(columns=order)
    keys = sorted(m.index, key=lambda k: (model_sort_key(k.split("/")[0]), k))
    return m.reindex(keys).fillna("not run").reset_index()


# ─────────────────────────────────────────────────────────────────────────────
# Placement
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_time(s: float) -> str:
    if s is None or pd.isna(s):
        return "n/a"
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s / 60:.1f} min"
    return f"{s / 3600:.1f} h"


def _fmt_gbp(v: float) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    return f"£{v:.2e}" if v < 0.01 else f"£{v:.3f}"


def placement(plan: pd.DataFrame, frontier: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Rank platforms per (model, mode); returns (ranked table, {model/mode: sentence})."""
    if plan.empty and frontier.empty:
        return pd.DataFrame(), {}
    p = plan.copy()
    for col, rk in (("time_to_solution_s", "rank_time"), ("gbp_per_img", "rank_cost"),
                    ("j_per_img", "rank_energy")):
        p[rk] = p.groupby(["model", "mode"])[col].rank(method="min").astype("Int64")
    sentences = {}
    keys = set(zip(p["model"], p["mode"])) | set(zip(frontier["model"], frontier["mode"]))
    for model, mode in sorted(keys, key=lambda k: (model_sort_key(k[0]), k[1])):
        g = p[(p["model"] == model) & (p["mode"] == mode)]
        parts = []

        def best(col, fmt, what):
            v = g.dropna(subset=[col])
            if v.empty:
                return f"{what} n/a"
            r = v.loc[v[col].idxmin()]
            only = " — only platform with data" if len(v) == 1 and len(g) > 1 else ""
            return f"{what} {r['platform']} ({fmt(r[col])}{only})"

        if not g.empty:
            parts.append(best("time_to_solution_s", _fmt_time, "fastest"))
            parts.append(best("gbp_per_img", lambda x: _fmt_gbp(x) + "/img", "cheapest"))
            parts.append(best("j_per_img", lambda x: f"{x:.3g} J/img", "most energy-efficient"))
        else:
            parts.append("no successful runs")
        fr = frontier[(frontier["model"] == model) & (frontier["mode"] == mode)
                      & ~frontier["runnable"].astype(bool)]
        if not fr.empty:
            parts.append("not runnable on " + ", ".join(
                f"{r['platform']} ({r['first_fail_status']} at bs={r['first_fail_batch']})"
                for _, r in fr.iterrows()))
        sentences[f"{model}/{mode}"] = f"{model}/{mode}: " + "; ".join(parts) + "."
    return p.sort_values(["model", "mode", "rank_time"],
                         key=lambda s: s.map(model_sort_key) if s.name == "model" else s
                         ).reset_index(drop=True), sentences


def placement_markdown(ranked: pd.DataFrame, sentences: Dict[str, str], frontier: pd.DataFrame,
                       costs: dict, placeholders: Dict[str, str],
                       queue_sources: Dict[str, str]) -> str:
    from analysis.tables import to_markdown

    ref = costs["reference_workload"]
    lines = [
        "# Placement summary — where should each workload run?",
        "",
        f"Reference workload per job: {ref['images_2d']} 2D images (cellpose, stardist, "
        f"noise2void) or {ref['volumes_3d']} 3D volumes (plantseg), on 1 GPU at the "
        "peak-throughput batch size. Time to solution = queue wait + N / throughput.",
        "",
        "## Input caveats",
        "",
    ]
    if placeholders:
        lines.append("**Cost inputs are placeholders for:** " + ", ".join(
            f"`{p}` ({why})" for p, why in sorted(placeholders.items()))
            + f" — their £/img is reported as *{COST_MISSING}* and they are not ranked on cost.")
    else:
        lines.append("All platforms in the report have non-zero cost inputs.")
    lines.append("Values marked TODO in `config/costs.yaml` should be checked before quoting costs.")
    if queue_sources:
        lines.append("")
        lines.append("Queue wait source: " + ", ".join(
            f"`{p}`: {s}" for p, s in sorted(queue_sources.items())) + ".")
    lines.append("Energy is GPU-only; J/img from `avg_power_smoothed` is less accurate than "
                 "`energy_counter`.")
    lines += ["", "## Recommendations", ""]
    lines += [f"- {s}" for s in sentences.values()] or ["- (no data)"]
    lines += ["", "## Ranked platforms", ""]
    if not ranked.empty:
        show = ranked.assign(
            time_to_solution=ranked["time_to_solution_s"].map(_fmt_time),
            queue=[f"{_fmt_time(w)} ({s})" for w, s in zip(ranked["queue_wait_s"],
                                                          ranked["queue_source"])],
            gbp_img=[_fmt_gbp(v) if pd.notna(v) else COST_MISSING for v in ranked["gbp_per_img"]],
            j_img=[f"{v:.3g} ({m})" if pd.notna(v) else "n/a"
                   for v, m in zip(ranked["j_per_img"], ranked["energy_method"])],
            img_s=ranked["throughput_img_per_sec"].map(lambda v: f"{v:.4g}"),
        )[["model", "mode", "platform", "tier", "batch_size", "img_s", "time_to_solution",
           "queue", "gbp_img", "j_img", "rank_time", "rank_cost", "rank_energy"]]
        lines.append(to_markdown(show))
    else:
        lines.append("_(no successful runs)_")
    lines += ["## Memory frontier (max batch that ran on 1 GPU)", ""]
    fm = frontier_matrix(frontier)
    lines.append(to_markdown(fm) if not fm.empty else "_(no data)_\n")
    return "\n".join(lines)
