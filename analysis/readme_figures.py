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

from analysis import combined, ep, tables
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
HIGHLIGHT = {"zenith_mi355x": ("#ed1c24", "s", "-"), "bmrc_gh200": ("#76b900", "o", "-"), "bmrc_a100_80gb": ("#2f5d00", "^", "--"),
             "colab_tpu_v5e": ("#4285f4", "D", "-")}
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


CLUSTERS = {"zenith_mi355x": ("Zenith, MI355X", "#ed1c24", "s", "#f9c6c8", "#fdeaea"),
            "bmrc_gh200": ("BMRC, GH200", "#76b900", "o", "#cfe6a3", "#eef6dd")}
EP_MODELS = ("cellpose", "plantseg")


def ep_runs():
    """Latest complete `ep` run of each cluster: {platform: (run directory, table)}."""
    out = {}
    for p in CLUSTERS:
        for run in sorted((RESULTS / p).glob("*_ep"), reverse=True):
            t = ep.table([run])
            if not t.empty and (t.status == "ok").all():
                out[p] = (run, t)
                break
    return out


def tidy(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def scaling(runs):
    fig, axes = panels(4, ncols=2)
    ticks = sorted({n for _, t in runs.values() for n in t.n_gpus})
    for k, m in enumerate(EP_MODELS):
        speed, eff = axes[k], axes[2 + k]
        for p, (_, t) in runs.items():
            name, c, mk, *_ = CLUSTERS[p]
            g = t[t.model == m]
            x = np.array([0, g.n_gpus.max()])
            speed.plot(x, x * g.throughput.iloc[0] / g.n_gpus.iloc[0], color=GREY, lw=1.3, ls="--")
            speed.plot(g.n_gpus, g.throughput, color=c, marker=mk, lw=2, ms=7)
            speed.annotate(num(g.throughput.iloc[-1]), (g.n_gpus.iloc[-1], g.throughput.iloc[-1]), xytext=(9, -4) if (p, m) == ("bmrc_gh200", "cellpose") else (-9, 3),
                           textcoords="offset points", ha="left" if (p, m) == ("bmrc_gh200", "cellpose") else "right",
                           fontsize=8.5)
            eff.plot(g.n_gpus, 100 * g.efficiency, color=c, marker=mk, lw=2, ms=7)
            eff.annotate(f"{g.efficiency.iloc[-1]:.0%}", (g.n_gpus.iloc[-1], 100 * g.efficiency.iloc[-1]),
                         xytext=(0, -16), textcoords="offset points", ha="center", fontsize=8.5)
        eff.axhline(100, color=GREY, lw=1.3, ls="--", zorder=1)
        eff.set_ylim(0, 110)
        speed.set_ylim(bottom=0)
        speed.set_title(f"{model_label(m)}, speed {UP}")
        eff.set_title(f"{model_label(m)}, efficiency {UP}")
        speed.set_ylabel(unit(m))
        eff.set_ylabel("% of perfect scaling")
        for ax in (speed, eff):
            ax.set_xticks(ticks)
            ax.set_xlabel("GPUs")
            tidy(ax)
    frame(fig, "Parallel devices: scaling on one cluster",
          [Line2D([], [], color=CLUSTERS[p][1], marker=CLUSTERS[p][2], ms=7, lw=2, label=CLUSTERS[p][0]) for p in runs]
          + [Line2D([], [], color=GREY, lw=1.3, ls="--", label="perfect scaling")],
          notes=["20,000 images or volumes, split evenly over the GPUs. Loading, warm-up and queueing are not included."])
    return fig


def total_time(runs):
    """Submission to last result, split into queue, loading + warm-up, and computing."""
    fig, axes = panels(len(runs), ncols=2)
    utc = lambda v: dt.datetime.fromisoformat(v).replace(tzinfo=dt.timezone.utc).timestamp()  # noqa: E731
    for ax, (p, (run, t)) in zip(axes, runs.items()):
        name, dark, _, mid, light = CLUSTERS[p]
        q = {int(r["n_gpus"]): (utc(r["submit"]), utc(r["start"]))
             for r in csv.DictReader(open(run / "queue.tsv"), delimiter="\t")}
        counts = sorted(int(n) for n in t.n_gpus.unique())
        totals = {}
        for i, n in enumerate(counts):
            end = max(json.loads(f.read_text())["t_end"] for f in run.glob(f"*/ep_n{n}/r*.json"))
            work = t[t.n_gpus == n].makespan_s.sum() / 60
            queue = (q[n][1] - q[n][0]) / 60
            rest = (end - q[n][1]) / 60 - work
            bottom = 0
            for v, c in ((work, dark), (rest, mid), (queue, light)):
                ax.bar(i, v, bottom=bottom, width=0.55, color=c, edgecolor="white", lw=1)
                bottom += v
            totals[i] = bottom
        for i, v in totals.items():
            txt = f"{v:.0f} min" if v < 90 else f"{int(v // 60)} h {v % 60:02.0f} min"
            ax.text(i, v + 0.02 * max(totals.values()), txt, ha="center", fontsize=9)
        ax.set_ylim(0, 1.1 * max(totals.values()))
        ax.set_xticks(range(len(counts)), counts)
        ax.set_xlabel("GPUs")
        ax.set_ylabel("minutes")
        ax.set_title(name)
        tidy(ax)
    grey = ("#666666", "#b5b5b5", "#e8e8e8")
    frame(fig, f"Parallel devices: total time {DOWN}",
          [Patch(color=c, label=x) for c, x in zip(grey, ("computing", "loading and warm-up", "waiting in the queue"))],
          notes=["Both models one after the other, from submitting the job to the last result.",
                 "Dark to light as in the legend. The two clusters have different scales; queue times are from one day."])
    return fig


def combined_fig(run_id, runs):
    """One dataset over all machines: time per machine, and speed against one cluster alone."""
    t = combined.table(run_id, RESULTS)
    if (t.status != "ok").any():
        return None
    short = {"zenith_mi355x": "Zenith", "bmrc_gh200": "BMRC", "kirpc602": "Workstation (A4500)",
             "kirpc541_rtx4000": "Workstation (RTX 4000)"}
    colors = {"proportional": "#191919", "equal": "#b5b5b5"}
    fig, axes = panels(4, ncols=2, sharey="row")
    for k, m in enumerate(EP_MODELS):
        ax, ax2 = axes[k], axes[2 + k]
        g = t[(t.model == m) & (t.platform != "ALL")]
        names = list(dict.fromkeys(g.platform))
        top = g.compute_s.max()
        for i, p in enumerate(names):
            for off, split in ((-0.19, "proportional"), (0.19, "equal")):
                v = g[(g.platform == p) & (g.split == split)].compute_s.iloc[0]
                ax.barh(i + off, v, height=0.34, color=colors[split])
                ax.text(v + top * 0.02, i + off, f"{v:,.0f} s", va="center", fontsize=8)
        gpus = g.drop_duplicates("platform").set_index("platform").gpus
        ax.set_yticks(range(len(names)), [f"{short.get(p, p)}\n{gpus[p]} GPU{'s' if gpus[p] > 1 else ''}" for p in names])
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xlim(0, top * 1.2)
        ax.set_xlabel("seconds until this machine finished its share")
        ax.set_title(f"{model_label(m)}, time {DOWN}")
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        tidy(ax, "x")
        rows = []
        for p in ("bmrc_gh200", "zenith_mi355x"):
            e = runs[p][1] if p in runs else None
            e = e[(e.model == m) & (e.n_gpus == gpus.get(p, -1))] if e is not None else ()
            if len(e):
                rows.append((f"{short[p]} alone\n{gpus[p]} GPUs", e.throughput.iloc[0], CLUSTERS[p][1]))
        total = t[(t.model == m) & (t.platform == "ALL")].set_index("split")
        for split, x in (("equal", "All, equal split"), ("proportional", "All, split by speed")):
            rows.append((f"{x}\n{total.gpus[split]} GPUs", total.throughput[split], colors[split]))
        for i, (_, v, c) in enumerate(rows):
            ax2.barh(i, v, height=0.62, color=c)
            ax2.text(v + max(x[1] for x in rows) * 0.02, i, num(v), va="center", fontsize=8)
        ax2.set_yticks(range(len(rows)), [x[0] for x in rows])
        ax2.set_ylim(len(rows) - 0.5, -0.5)
        ax2.set_xlim(0, max(x[1] for x in rows) * 1.2)
        ax2.set_xlabel(unit(m))
        ax2.set_title(f"{model_label(m)}, speed {UP}")
        ax2.xaxis.set_major_locator(plt.MaxNLocator(4))
        tidy(ax2, "x")
    frame(fig, "Parallel devices: one dataset over four systems",
          [Patch(color=colors["proportional"], label="split by speed"), Patch(color=colors["equal"], label="equal split"),
           *[Patch(color=CLUSTERS[p][1], label=f"{short[p]} alone") for p in runs]],
          notes=["Times as if all machines had started together; queueing, loading and warm-up are not included."])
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
    runs = ep_runs()
    if runs:
        figs["parallel_devices/scaling"] = scaling(runs)
        figs["parallel_devices/total_time"] = total_time(runs)
    for f in sorted((RESULTS / "combined").glob("*.json"), reverse=True)[:1]:
        fig = combined_fig(f.stem, runs)
        if fig is not None:
            figs["parallel_devices/combined"] = fig
    for n, f in figs.items():
        (OUT / n).parent.mkdir(parents=True, exist_ok=True)
        f.savefig(OUT / f"{n}.png", dpi=130)
        # for slides; text as outlines looks the same everywhere, no date or random ids keeps diffs empty
        f.savefig(OUT / f"{n}.svg", metadata={"Date": None})
        print(OUT / f"{n}.png", [round(float(x), 1) for x in f.get_size_inches()])
    update_readme(batch_table(d))


if __name__ == "__main__":
    main()
