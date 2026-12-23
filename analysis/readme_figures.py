"""Figures of the README:  python -m analysis.readme_figures   → docs/img/{single_device,parallel_devices}/*.png and *.svg

Single-device sweeps only (a platform appears once its full `single` run is in results/)."""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from analysis import ep, tables
from analysis.load import load_results
from analysis.style import MODEL_ORDER, PANEL_IN, model_label

RESULTS, OUT = Path("results"), Path("docs/img")
UP, DOWN = "(↑ higher is better)", "(↓ lower is better)"
INK, MUTED, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#c4c4c4"
# vendor brand colours; every bar and line is also named or has its own marker, as red/green alone is not enough
VENDOR = {"nvidia": ("NVIDIA", "#76b900"), "amd": ("AMD", "#ed1c24"), "google": ("Google TPU", "#4285f4")}
DEVICES = {     # top to bottom: newest datacentre hardware first
    "zenith_mi355x": "MI355X 288 GB", "bmrc_gh200": "GH200 144 GB", "isambard_gh200": "GH200 96 GB",
    "bmrc_a100_80gb": "A100 80 GB", "bmrc_a100_40gb": "A100 40 GB", "kirpc602": "RTX A4500 20 GB",
    "kirpc541_rtx4000": "Quadro RTX 4000 8 GB", "colab_t4": "T4 16 GB (Colab)", "colab_tpu_v5e": "TPU v5e (Colab)"}
HIGHLIGHT = {"zenith_mi355x": ("#ed1c24", "s", "-"), "bmrc_gh200": ("#76b900", "o", "-"), "bmrc_a100_80gb": ("#2f5d00", "^", "--")}
# (model, mode) → mark after the title, explained once in the footnote of the figure
MARKS = {("microsam2_3d", "infer"): "*", ("plantseg", "train"): "*", ("instanseg", "infer"): "#",
         ("noise2void", "train"): "†"}
FOOTNOTES = {"*": "MI355X: AMD's library falls back to slow routines for some operations of this model.",
             "#": "Limited by per-image post-processing, not by the GPU.",
             "†": "MI355X hit the time limit, so its best speed could be higher."}

plt.rcParams.update({"svg.hashsalt": "bia", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10, "axes.titlelocation": "center"})


def unit(model):
    return "volumes/s" if model in ("plantseg", "microsam2_3d") else "images/s"


def panels(n, ncols=3, **kw):
    nrows = -(-n // ncols)
    fig, ax = plt.subplots(nrows, ncols, figsize=(ncols * PANEL_IN, nrows * PANEL_IN), squeeze=False,
                           layout="constrained", **kw)
    flat = ax.ravel()
    for a in flat[n:]:
        a.set_visible(False)
    return fig, flat[:n]


def title(ax, model, mode):
    ax.set_title(f"{model_label(model)}, {'training' if mode == 'train' else 'inference'}"
                 f"{' ' + MARKS[model, mode] if (model, mode) in MARKS else ''}", color=INK)


def frame(fig, heading, handles, pairs=(), notes=()):
    """Heading at the top centre, legend at the bottom centre, footnotes under it at the left."""
    used = {MARKS.get(x) for x in pairs}
    notes = [f"{k} {t}" for k, t in FOOTNOTES.items() if k in used] + list(notes)
    # extra strips above and below the panels, so they keep their size
    w, h = fig.get_size_inches()
    strip = 0.4 + 0.17 * len(notes)
    full = h + strip + 0.5
    fig.set_size_inches(w, full)
    fig.get_layout_engine().set(rect=(0, strip / full, 1, h / full))
    y = lambda inch: inch / full  # noqa: E731
    fig.text(0.5, y(full - 0.12), heading, ha="center", va="top", fontsize=15, fontweight="bold", color=INK)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y(strip)), ncol=len(handles), frameon=False)
    if notes:
        fig.text(0.08 / w, y(strip - 0.36), "\n".join(notes), ha="left", va="top", fontsize=8.5, color=MUTED,
                 linespacing=1.3)


def num(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:.3g}"


def data():
    d = load_results(RESULTS)
    full = {p.parent.name for p in RESULTS.glob("*/*_single")}
    return d[d.platform.isin(full & set(DEVICES)) & (d.n_gpus == 1) & (d.source == "batch_scale")]


def pairs(d):
    return [(m, md) for md in ("infer", "train") for m in MODEL_ORDER
            if ((d.model == m) & (d["mode"] == md)).any()]


def bars(ax, vals, vendor, missing, xlabel):
    """Horizontal bars, one row per device in fixed order; devices without a value say why."""
    devs = [p for p in DEVICES if p in vendor]
    top = max(vals.values())
    for i, p in enumerate(devs):
        if p in vals:
            ax.barh(i, vals[p], height=0.62, color=VENDOR[vendor[p]][1])
            ax.text(vals[p] + top * 0.02, i, num(vals[p]), va="center", fontsize=8, color=INK)
        else:
            ax.text(top * 0.02, i, missing.get(p, "not measured"), va="center", fontsize=8, color=MUTED, style="italic")
    ax.set_yticks(range(len(devs)), [DEVICES[p] for p in devs])
    ax.set_ylim(len(devs) - 0.5, -0.5)
    ax.set_xlim(0, top * 1.24)
    ax.tick_params(length=0)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)


def reasons(d, model, mode, platforms):
    out = {}
    for p in platforms:
        st = set(d[(d.platform == p) & (d.model == model) & (d["mode"] == mode)].status)
        out[p] = "not measured" if "ok" in st else "out of memory" if "oom" in st else "too slow" if "timeout" in st \
            else "unsupported" if "unsupported_op" in st else "failed" if "error" in st else "not measured"
    return out


def vendor_handles(vendor):
    used = [v for v in VENDOR if v in set(vendor.values())]
    return [Patch(color=VENDOR[v][1], label=VENDOR[v][0]) for v in used]


def peak(d):
    pk = tables.peak_rows(d)
    vendor = dict(zip(d.platform, d.vendor))
    ps = pairs(d)
    fig, axes = panels(len(ps), sharey=True)
    for (m, md), ax in zip(ps, axes):
        s = pk[(pk.model == m) & (pk["mode"] == md)].groupby("platform").throughput_img_per_sec.max()
        bars(ax, s.to_dict(), vendor, reasons(d, m, md, set(vendor) - set(s.index)), unit(m))
        title(ax, m, md)
    frame(fig, f"Single device: best speed {UP}", vendor_handles(vendor), ps)
    return fig


def batch(d):
    ps = pairs(d)
    fig, axes = panels(len(ps))
    for (m, md), ax in zip(ps, axes):
        s = d[(d.model == m) & (d["mode"] == md) & (d.status == "ok")]
        order = [p for p in DEVICES if p not in HIGHLIGHT] + list(HIGHLIGHT)
        for p in order:
            g = s[s.platform == p].groupby("batch_size").throughput_img_per_sec.max()
            if g.empty:
                continue
            c, mk, ls = HIGHLIGHT.get(p, (GREY, None, "-"))
            ax.plot(g.index.astype(float), g.values, color=c, marker=mk, ls=ls, ms=6, lw=2 if mk else 1.3,
                    zorder=3 if mk else 2)
        b = sorted(s.batch_size.unique())
        ax.set_xscale("log", base=2)
        ax.set_xticks([x for i, x in enumerate(b) if len(b) < 9 or i % 2 == 0])
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:,g}")
        ax.tick_params(length=0, labelcolor=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_xlabel("batch size")
        ax.set_ylabel(unit(m))
        title(ax, m, md)
    frame(fig, f"Single device: speed at different batch sizes {UP}",
          [Line2D([], [], color=c, marker=mk, ls=ls, lw=2, label=DEVICES[p]) for p, (c, mk, ls) in HIGHLIGHT.items()]
           + [Line2D([], [], color=GREY, lw=1.3, label="other devices")], ps)
    return fig


def energy(d):
    e = tables.single_gpu_ok(d)
    e = e[(e.energy_j > 0) & (e.energy_method == "energy_counter") & (e["mode"] == "infer")].copy()
    e["j"] = e.energy_j / (e.throughput_img_per_sec * e.wall_time_s)
    vendor = {p: v for p, v in zip(d.platform, d.vendor) if p in set(e.platform)}
    ps = [x for x in pairs(e)]
    fig, axes = panels(len(ps), ncols=4, sharey=True)
    for (m, md), ax in zip(ps, axes):
        s = e[e.model == m].groupby("platform").j.min()
        k = 1000 if s.max() < 1 else 1
        bars(ax, (s * k).to_dict(), vendor, reasons(d, m, md, set(vendor) - set(s.index)),
             f"{'mJ' if k > 1 else 'J'} per {'volume' if unit(m)[0] == 'v' else 'image'}")
        title(ax, m, md)
    frame(fig, f"Single device: energy per image or volume {DOWN}", vendor_handles(vendor), ps)
    return fig


def scaling(run: Path):
    t = ep.table([run])
    q = {int(r["n_gpus"]): dt.datetime.fromisoformat(r["submit"]).replace(tzinfo=dt.timezone.utc).timestamp()
         for r in csv.DictReader(open(run / "queue.tsv"), delimiter="\t")}
    fig, axes = panels(3)
    for m, ax in zip(("cellpose", "plantseg"), axes):
        g = t[(t.model == m) & (t.status == "ok")]
        base = g.throughput.iloc[0] / g.n_gpus.iloc[0]
        x = np.array([0, g.n_gpus.max()])
        ax.plot(x, x * base, color=GREY, lw=1.3, ls="--")
        ax.plot(g.n_gpus, g.throughput, color=VENDOR["amd"][1], lw=2, marker="s", ms=7)
        for n, y, eff in zip(g.n_gpus, g.throughput, g.efficiency):
            ax.annotate(f"{num(y)}/s, {eff:.0%}", (n, y), xytext=(-8, 2) if n > 1 else (9, -3),
                        textcoords="offset points", ha="right" if n > 1 else "left", fontsize=8)
        ax.set_xticks(g.n_gpus)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("GPUs")
        ax.set_ylabel(unit(m))
        ax.set_title(f"{model_label(m)}, speed {UP}")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(length=0)
    ax = axes[2]
    counts = sorted(t.n_gpus.unique())
    for i, n in enumerate(counts):
        ends = [json.loads(f.read_text())["t_end"] for f in run.glob(f"*/ep_n{n}/r*.json")]
        total = (max(ends) - q[int(n)]) / 60
        work = t[t.n_gpus == n].makespan_s.sum() / 60
        ax.bar(i, work, width=0.55, color="#ed1c24")
        ax.bar(i, total - work, bottom=work, width=0.55, color="#f9c6c8", edgecolor="white", lw=1.5)
        ax.text(i, total + 0.8, f"{total:.0f} min", ha="center", fontsize=9)
    ax.set_xticks(range(len(counts)), counts)
    ax.set_xlabel("GPUs")
    ax.set_ylabel("minutes")
    ax.set_title(f"Total time {DOWN}")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    frame(fig, "Parallel devices: one dataset split over several MI355X GPUs",
          [Line2D([], [], color=VENDOR["amd"][1], marker="s", ms=7, lw=2, label="measured (MI355X)"),
                 Line2D([], [], color=GREY, lw=1.3, ls="--", label="perfect scaling"),
                 Patch(color="#ed1c24", label="computing"),
                 Patch(color="#f9c6c8", label="queue, loading, warm-up")],
           notes=["Total time: both models, from submitting the job to the last result. Percentages: efficiency against 1 GPU."])
    return fig


def batch_table(d):
    """Markdown: largest batch that ran, per device and model."""
    ps = pairs(d)
    head = [f"{model_label(m)}{' training' if md == 'train' else ''}" for m, md in ps]
    out = ["| Device | " + " | ".join(head) + " |", "|---|" + "---:|" * len(ps)]
    for p in [p for p in DEVICES if p in set(d.platform)]:
        cells = []
        for m, md in ps:
            g = d[(d.platform == p) & (d.model == m) & (d["mode"] == md)]
            ok = g[g.status == "ok"].batch_size
            cells.append(f"{int(ok.max()):,}" if len(ok) else reasons(d, m, md, [p])[p])
        out.append(f"| {DEVICES[p]} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def update_readme(table, path=Path("README.md")):
    a, b = "<!-- batch-table -->", "<!-- /batch-table -->"
    s = path.read_text()
    if a in s and b in s:
        path.write_text(s[:s.index(a) + len(a)] + f"\n{table}\n" + s[s.index(b):])


def main():
    d = data()
    figs = {f"single_device/{n}": f(d) for n, f in (("peak_speed", peak), ("batch_size", batch), ("energy", energy))}
    runs = sorted((RESULTS / "zenith_mi355x").glob("*_ep"))
    if runs:
        figs["parallel_devices/multi_gpu"] = scaling(runs[-1])
    for n, f in figs.items():
        (OUT / n).parent.mkdir(parents=True, exist_ok=True)
        f.savefig(OUT / f"{n}.png", dpi=130)
        # for slides; text as outlines looks the same everywhere, no date or random ids keeps diffs empty
        f.savefig(OUT / f"{n}.svg", metadata={"Date": None})
        print(OUT / f"{n}.png", [round(float(x), 1) for x in f.get_size_inches()])
    update_readme(batch_table(d))


if __name__ == "__main__":
    main()
