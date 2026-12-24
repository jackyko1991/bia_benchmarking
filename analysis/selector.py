"""Device selector:  python -m analysis.selector

Writes the measured speeds into docs/index.html (interactive page) and the short tables in the README, which GitHub
shows without scripts. Both rank devices from the same single-device results."""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import re
from pathlib import Path
from statistics import median

from analysis import tables
from analysis.readme_figures import DEVICES, RESULTS, data, num, pairs, reasons, unit
from analysis.style import model_label

PAGE, README = Path("docs/index.html"), Path("README.md")
PLACE = {"kirpc602": "workstation", "kirpc541_rtx4000": "workstation", "colab_t4": "cloud", "colab_tpu_v5e": "cloud"}
# Networks with a transformer encoder; the others are convolutional U-Nets. μSAM2 also has a 3D-convolution decoder.
TRANSFORMERS = ("cellpose", "microsam2", "microsam2_3d")
VOLUMES = ("plantseg", "microsam2_3d")


def waits():
    """Median queue wait in seconds of the one-GPU jobs of each platform, with the number of jobs."""
    out = {}
    for f in RESULTS.glob("*/*/queue.tsv"):
        for r in csv.DictReader(f.open(), delimiter="\t"):
            try:
                s = (dt.datetime.fromisoformat(r["start"]) - dt.datetime.fromisoformat(r["submit"])).total_seconds()
            except (TypeError, ValueError):     # not started yet
                continue
            if r["n_gpus"] == "1":
                out.setdefault(f.parts[-3], []).append(max(s, 0))
    return {p: (median(v), len(v)) for p, v in out.items()}


def build():
    d = data()
    pk = tables.peak_rows(d)
    ok = tables.single_gpu_ok(d)
    ok = ok[(ok.energy_j > 0) & (ok.energy_method == "energy_counter")].copy()
    ok["j"] = ok.energy_j / (ok.throughput_img_per_sec * ok.wall_time_s)
    joules = ok.groupby(["platform", "model", "mode"]).j.min().to_dict()
    wait, here = waits(), [p for p in DEVICES if p in set(d.platform)]
    tests = []
    for m, md in pairs(d):
        g = pk[(pk.model == m) & (pk["mode"] == md)].sort_values("throughput_img_per_sec").groupby("platform").last()
        shape = [int(x) for x in str(g.img_shape.iloc[0]).split("x")]
        why = reasons(d, m, md, set(here) - set(g.index))
        tests.append({"model": m, "label": model_label(m), "mode": md, "dim": "3d" if m in VOLUMES else "2d",
                      "arch": "transformer" if m in TRANSFORMERS else "conv",
                      "shape": shape, "unit": unit(m), "why": why,
                      "dev": {p: {"speed": float(f"{r.throughput_img_per_sec:.4g}"), "batch": int(r.batch_size),
                                  "j": float(f"{joules[p, m, md]:.3g}") if (p, m, md) in joules else None}
                              for p, r in g.iterrows()}})
    mem = d.groupby("platform").gpu_mem_total_gb.max()
    devices = {p: {"name": DEVICES[p], "place": PLACE.get(p, "cluster"),
                   "vendor": d[d.platform == p].vendor.iloc[0],
                   "mem": round(float(mem[p])) if mem[p] > 0 else None,
                   "wait": round(wait[p][0]) if p in wait else 0, "jobs": wait[p][1] if p in wait else 0}
               for p in here}
    return {"devices": devices, "tests": tests}


def rank(b, dim, mode, arch=None):
    """[(device, share of the best speed (geometric mean over the tests), tests it ran)], best first."""
    ts = [t for t in b["tests"] if t["dim"] == dim and t["mode"] == mode and arch in (None, t["arch"])]
    out = []
    for p in b["devices"]:
        s = [t["dev"][p]["speed"] / max(x["speed"] for x in t["dev"].values()) for t in ts if p in t["dev"]]
        if s:
            out.append((p, math.exp(sum(map(math.log, s)) / len(s)), len(s)))
    return ts, sorted(out, key=lambda r: (-r[2], -r[1]))


def readme_block(b):
    parts = []
    for dim, mode, arch, text in (("2d", "infer", "transformer", "2D images, inference, transformer models"),
                                  ("2d", "infer", "conv", "2D images, inference, convolutional models"),
                                  ("3d", "infer", None, "3D volumes, inference"),
                                  ("2d", "train", None, "2D images, training"),
                                  ("3d", "train", None, "3D volumes, training")):
        ts, r = rank(b, dim, mode, arch)
        head = ["Device", *(f"{t['label']} ({t['unit']})" for t in ts), "Typical queue"]
        rows = []
        for p, _, _ in r[:5]:
            w = b["devices"][p]
            q = "none" if w["place"] == "workstation" else "not measured" if not w["jobs"] else \
                "under 1 min" if w["wait"] < 60 else f"{w['wait'] / 60:.0f} min"
            rows.append([w["name"], *(num(t["dev"][p]["speed"]) if p in t["dev"] else t["why"].get(p, "not measured")
                                      for t in ts), q])
        lines = ["| " + " | ".join(x) + " |" for x in [head, ["---"] * len(head), *rows]]
        parts.append(f"<details>\n<summary><b>{text}</b>: start with {b['devices'][r[0][0]]['name']}</summary>\n\n"
                     + "\n".join(lines) + "\n\n</details>")
    return "\n\n".join(parts)


def replace(path, start, end, body):
    s = path.read_text()
    new, n = re.subn(re.escape(start) + ".*?" + re.escape(end), lambda _: start + body + end, s, flags=re.S)
    if n != 1:
        raise SystemExit(f"{path}: expected one {start} … {end}, found {n}")
    path.write_text(new)


def main():
    b = build()
    replace(PAGE, '<script id="data" type="application/json">', "</script>", json.dumps(b, separators=(",", ":")))
    replace(README, "<!-- selector -->", "<!-- /selector -->", "\n" + readme_block(b) + "\n")
    print(f"{PAGE} and {README}: {len(b['devices'])} devices, {len(b['tests'])} tests")


if __name__ == "__main__":
    main()
