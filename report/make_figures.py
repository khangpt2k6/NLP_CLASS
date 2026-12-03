"""Build every figure and table body of the final report from the result files.

    python report/make_figures.py

Reads results/<group>/*.json (our runs) and results/notebook/*.csv (tables of the full A100 pass, see
scripts/notebook_tables.py). Writes report/figures/*.pdf, report/tables/*.tex and report/numbers.json
(the statistics quoted in the text).
"""
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "report" / "figures"
TAB = ROOT / "report" / "tables"

# colours: fixed order, checked for colour-blind separation (blue, orange, aqua, yellow)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
BLUE_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # light to dark = small to large
ORANGE_RAMP = ["#ef9060", "#d24f0e", "#8f2f08"]
COL_W, FULL_W = 3.03, 6.3  # ACL column and text width in inches

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "text.color": INK, "pdf.fonttype": 42,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.labelsize": 7.5,
    "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.size": 0, "ytick.minor.size": 0,
    "lines.linewidth": 1.5, "lines.markersize": 5.5, "lines.markeredgecolor": "white", "lines.markeredgewidth": 0.9,
    "legend.frameon": False, "legend.fontsize": 7, "legend.handlelength": 1.6,
    "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
})

# short name -> (label, family, parameters in billions, blocks)
MODELS = {
    "llama7b": ("LLaMA-7B", "llama1", 6.74, 32), "llama13b": ("LLaMA-13B", "llama1", 13.02, 40),
    "opt6.7b": ("OPT-6.7B", "opt", 6.66, 32),
    "qwen2.5-0.5b": ("Qwen2.5-0.5B", "qwen", 0.49, 24), "qwen2.5-1.5b": ("Qwen2.5-1.5B", "qwen", 1.54, 28),
    "qwen2.5-3b": ("Qwen2.5-3B", "qwen", 3.09, 36), "qwen2.5-7b": ("Qwen2.5-7B", "qwen", 7.62, 28),
    "llama3.2-1b": ("Llama-3.2-1B", "llama3", 1.24, 16), "llama3.2-3b": ("Llama-3.2-3B", "llama3", 3.21, 28),
    "llama3.1-8b": ("Llama-3.1-8B", "llama3", 8.03, 32),
}
NEW = ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b", "llama3.2-1b", "llama3.2-3b", "llama3.1-8b"]
PAPER_MODELS = ["llama7b", "llama13b", "opt6.7b"]
FAM = {"qwen": ("Qwen2.5", BLUE, "o"), "llama3": ("Llama 3.x", ORANGE, "s"),
       "llama1": ("LLaMA-1", AQUA, "^"), "opt": ("OPT-6.7B", INK2, "D")}
# Table 3 of the paper, WikiText perplexity at 70%: (Wanda, OWL + Wanda, SparseGPT, OWL + SparseGPT)
PAPER_LLAMA1 = {6.74: (85.77, 24.55, 26.30, 19.49), 13.02: (55.90, 17.17, 19.24, 14.55),
                32.5: (17.37, 10.75, 12.56, 10.28), 65.2: (15.23, 8.61, 10.45, 8.28)}
NUM = {}  # statistics quoted in the text


def J(rel):
    return json.loads((RES / rel).read_text())


def NB(name):
    rows = []
    for r in csv.DictReader(open(RES / "notebook" / name, encoding="utf-8")):
        out = {}
        for k, v in r.items():
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = None if v == "" else v
        rows.append(out)
    return rows


def fppl(v):
    """Perplexity for a table cell."""
    if v is None:
        return "n/a"
    if v >= 1000:
        return f"{v:,.0f}"
    if v >= 100:
        return f"{v:.1f}"
    return f"{v:.2f}"


def sgn(v, nd=2):
    return f"${v:+.{nd}f}$"


def write_table(name, lines):
    (TAB / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("table", name)


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("figure", name)


# ----------------------------------------------------------------------------- data
GAIN = {(r["model"], r["method"], r["sparsity"]): r for r in NB("e1_gain.csv")}  # full A100 pass


def dl(model, method, s=0.7):
    r = GAIN[(model, method, s)]
    return math.log(r["ppl_uniform"] / r["ppl_owl"])


def dense_ppl(model):
    group = "r1" if model in PAPER_MODELS else "e1"
    if model == "llama13b":
        return next(r["ppl"] for r in NB("r1.csv") if r["model"] == "llama13b" and r["setting"] == "dense")
    return J(f"{group}/{model}_dense.json")["ppl"]["wikitext2"]


def lod_summary(model, M="5.0"):
    if model == "llama13b":
        r = next(r for r in NB("e2_lod.csv") if r["model"] == "llama13b")
        k = M.split(".")[0]
        return {"cv": r[f"cv_M{k}"], "u": r[f"u_M{k}"]}
    return J(f"e2/{model}_dense.json")["lod_dense_summary"][M]


# ----------------------------------------------------------------------------- R1
def table_r1():
    rows = {(r["model"], r["setting"]): r for r in NB("r1.csv")}
    settings = [("Dense", "dense"), ("Magnitude", "magnitude/uniform"), ("Wanda", "wanda/uniform"),
                ("OWL + Wanda", "wanda/owl"), ("SparseGPT", "sparsegpt/uniform"), ("OWL + SparseGPT", "sparsegpt/owl")]
    out = [r"\begin{tabular}{l rrr rrr rrr}", r"\toprule",
           r" & \multicolumn{3}{c}{LLaMA-7B} & \multicolumn{3}{c}{LLaMA-13B} & \multicolumn{3}{c}{OPT-6.7B} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
           r"Method & Paper & Ours & Diff. & Paper & Ours & Diff. & Paper & Ours & Diff. \\", r"\midrule"]
    gaps = []
    for label, key in settings:
        cells = [label]
        for m in PAPER_MODELS:
            r = rows[(m, key)]
            d = 100 * (r["ppl"] / r["paper_ppl"] - 1)
            if key not in ("dense", "magnitude/uniform"):
                gaps.append((abs(d), m, key))
            cells += [fppl(r["paper_ppl"]), fppl(r["ppl"]), "$0.0\\%$" if abs(d) < 0.05 else f"${d:+.1f}\\%$"]
        out.append(" & ".join(cells) + r" \\")
        if key in ("dense", "magnitude/uniform"):
            out.append(r"\addlinespace[2pt]")
    out += [r"\bottomrule", r"\end{tabular}"]
    write_table("r1.tex", out)
    gaps.sort(reverse=True)
    NUM["r1_max_gap"] = gaps[0]
    NUM["r1_second_gap"] = gaps[1]
    NUM["r1_gains"] = {m: {meth: rows[(m, f"{meth}/uniform")]["ppl"] - rows[(m, f"{meth}/owl")]["ppl"]
                           for meth in ("wanda", "sparsegpt")} for m in PAPER_MODELS}
    NUM["r1_dl"] = {m: {meth: math.log(rows[(m, f"{meth}/uniform")]["ppl"] / rows[(m, f"{meth}/owl")]["ppl"])
                        for meth in ("wanda", "sparsegpt")} for m in PAPER_MODELS}


# ----------------------------------------------------------------------------- R2
def figure_r2():
    rows = NB("r2.csv")
    xs = [40, 50, 60, 70, 80]
    series = [("uniform", "Uniform", INK2), ("owl", "OWL", BLUE), ("owl_inv", "OWL-inverse", ORANGE),
              ("er", "ER", AQUA), ("er_plus", "ER-plus", YELLOW)]
    fig, ax = plt.subplots(figsize=(COL_W, 2.05))
    for key, label, c in series:
        ours = [next(r["ppl"] for r in rows if r["alloc"] == key and abs(r["sparsity"] - x / 100) < 1e-9) for x in xs]
        paper = [next(r["paper_ppl"] for r in rows if r["alloc"] == key and abs(r["sparsity"] - x / 100) < 1e-9) for x in xs]
        ax.plot(xs, paper, ls="none", marker="o", ms=8.5, mfc="white", mec=c, mew=1.0, zorder=2)
        ax.plot(xs, ours, color=c, marker="o", label=label, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(4, 30000)
    ax.set_xticks(xs, [f"{x}%" for x in xs])
    ax.set_xlabel("Sparsity")
    ax.set_ylabel("WikiText-2 perplexity (log scale)")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], ls="none", marker="o", ms=7, mfc="white", mec=INK2, mew=1.0))
    labels.append("Paper (Table 8)")
    ax.legend(handles, labels, loc="upper left", borderaxespad=0.2, labelspacing=0.3)
    save(fig, "r2_sweep.pdf")

    # appendix table with every allocation, ours and the paper's
    names = [("global", "Global"), ("er_plus", "ER-plus"), ("er", "ER"), ("uniform", "Uniform"),
             ("owl_inv", "OWL-inverse"), ("owl", "OWL")]
    out = [r"\begin{tabular}{ll rrrrr}", r"\toprule", r"Allocation & Source & 40\% & 50\% & 60\% & 70\% & 80\% \\", r"\midrule"]
    for key, label in names:
        for src, col in (("Paper", "paper_ppl"), ("Ours", "ppl")):
            vals = [next(r[col] for r in rows if r["alloc"] == key and abs(r["sparsity"] - x / 100) < 1e-9) for x in xs]
            out.append(f"{label if src == 'Paper' else ''} & {src} & " + " & ".join(fppl(v) for v in vals) + r" \\")
        out.append(r"\addlinespace[2pt]")
    out[-1] = r"\bottomrule"
    out.append(r"\end{tabular}")
    write_table("r2_full.tex", out)
    g = {(r["alloc"], r["sparsity"]): r for r in rows}
    NUM["r2"] = {f"{a}_{int(s * 100)}": [g[(a, s)]["ppl"], g[(a, s)]["paper_ppl"]] for (a, s) in g}


# ----------------------------------------------------------------------------- R3
def table_r3():
    rows = {(r["setting"], r["source"]): r for r in NB("r3_zeroshot.csv")}
    tasks = ["boolq", "rte", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa"]
    norm_tasks = ["hellaswag", "arc_easy", "arc_challenge", "openbookqa"]  # lm-eval reports acc_norm for these
    settings = [("Dense", "dense"), ("Magnitude", "magnitude/uniform"), ("Wanda", "wanda/uniform"),
                ("OWL + Wanda", "wanda/owl"), ("SparseGPT", "sparsegpt/uniform"), ("OWL + SparseGPT", "sparsegpt/owl")]

    def ours(key):
        """Our accuracies, length-normalised where lm-eval defines acc_norm, and the two means."""
        vals = [rows[(key, "acc_norm" if t in norm_tasks else "acc")][t] for t in tasks]
        plain = [rows[(key, "acc")][t] for t in tasks]
        return vals, float(np.mean(vals)), float(np.mean(plain))

    head = r"Method & Source & BoolQ & RTE & HellaSwag & WinoGrande & ARC-e & ARC-c & OBQA & Mean & Mean (acc) \\"
    out = [r"\begin{tabular}{ll rrrrrrr rr}", r"\toprule", head, r"\midrule"]
    for label, key in settings:
        r = rows[(key, "paper")]
        out.append(f"{label} & Paper & " + " & ".join(f"{r[t]:.2f}" for t in tasks) + f" & {r['mean']:.2f} & " + r" \\")
        vals, m_norm, m_acc = ours(key)
        assert abs(m_acc - rows[(key, "acc")]["mean"]) < 0.02
        out.append(" & Ours & " + " & ".join(f"{v:.2f}" for v in vals) + f" & {m_norm:.2f} & {m_acc:.2f}" + r" \\")
        out.append(r"\addlinespace[2pt]")
    out[-1] = r"\bottomrule"
    out.append(r"\end{tabular}")
    write_table("r3.tex", out)

    # appendix: both metrics on the four tasks that have acc_norm
    out = [r"\begin{tabular}{ll rrrr}", r"\toprule", r"Method & Metric & HellaSwag & ARC-e & ARC-c & OBQA \\", r"\midrule"]
    for label, key in settings:
        for src, name in (("paper", "Paper"), ("acc", "acc"), ("acc_norm", r"acc\_norm")):
            r = rows[(key, src)]
            out.append(f"{label if src == 'paper' else ''} & {name} & " + " & ".join(f"{r[t]:.2f}" for t in norm_tasks) + r" \\")
        out.append(r"\addlinespace[2pt]")
    out[-1] = r"\bottomrule"
    out.append(r"\end{tabular}")
    write_table("r3_norm.tex", out)

    paper = lambda k: rows[(k, "paper")]["mean"]
    NUM["r3"] = {
        "means_norm": {k: ours(k)[1] for _, k in settings}, "means_acc": {k: ours(k)[2] for _, k in settings},
        "means_paper": {k: paper(k) for _, k in settings},
        "gain_wanda": {"paper": paper("wanda/owl") - paper("wanda/uniform"), "norm": ours("wanda/owl")[1] - ours("wanda/uniform")[1],
                       "acc": ours("wanda/owl")[2] - ours("wanda/uniform")[2]},
        "gain_sgpt": {"paper": paper("sparsegpt/owl") - paper("sparsegpt/uniform"), "norm": ours("sparsegpt/owl")[1] - ours("sparsegpt/uniform")[1],
                      "acc": ours("sparsegpt/owl")[2] - ours("sparsegpt/uniform")[2]},
        "gap_norm": {k: ours(k)[1] - paper(k) for _, k in settings}, "gap_acc": {k: ours(k)[2] - paper(k) for _, k in settings},
    }


# ----------------------------------------------------------------------------- R4
def table_r4():
    rows = NB("r4.csv")
    pick = lambda model, M, s, method: next(r for r in rows if r["model"] == model and r["M"] == M
                                             and abs(r["sparsity"] - s) < 1e-9 and r["method"] == method)
    order = [(0.0, "dense", "Dense"), (0.6, "magnitude", "Magnitude"), (0.6, "wanda", "Wanda"), (0.6, "sparsegpt", "SparseGPT"),
             (0.7, "magnitude", "Magnitude"), (0.7, "wanda", "Wanda"), (0.7, "sparsegpt", "SparseGPT")]
    out = [r"\begin{tabular}{ll rr rr}", r"\toprule",
           r" & & \multicolumn{2}{c}{LOD (\%)} & \multicolumn{2}{c}{Perplexity} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
           r"Sparsity & Method & Paper & Ours & Paper & Ours \\", r"\midrule"]
    prev = None
    for s, method, label in order:
        r = pick("llama13b", 7, s, method)
        sp = "" if s == prev else ("0\\%" if s == 0 else f"{int(s * 100)}\\%")
        if prev is not None and s != prev:
            out.append(r"\addlinespace[2pt]")
        prev = s
        out.append(f"{sp} & {label} & {r['paper_lod']:.3f} & {r['lod_sum']:.3f} & {fppl(r['paper_ppl'])} & {fppl(r['ppl'])}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write_table("r4.tex", out)

    # appendix: LLaMA-7B at M = 5 and M = 7 (our runs only, the paper has no numbers for it)
    out = [r"\begin{tabular}{ll rr r}", r"\toprule", r"Sparsity & Method & LOD, $M{=}5$ & LOD, $M{=}7$ & Perplexity \\", r"\midrule"]
    prev = None
    for s, method, label in order:
        a, b = pick("llama7b", 5, s, method), pick("llama7b", 7, s, method)
        sp = "" if s == prev else ("0\\%" if s == 0 else f"{int(s * 100)}\\%")
        if prev is not None and s != prev:
            out.append(r"\addlinespace[2pt]")
        prev = s
        out.append(f"{sp} & {label} & {a['lod_sum']:.2f} & {b['lod_sum']:.2f} & {fppl(a['ppl'])}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write_table("r4_7b.tex", out)


# ----------------------------------------------------------------------------- OWL allocation on LLaMA-7B
def figure_alloc():
    r = J("r1/llama7b_wanda_owl_s70_M5_l0.08.json")
    lod, target = r["prune"]["lod"], r["prune"]["block_target"]
    S, lam = 0.7, 0.08
    x = np.arange(1, len(lod) + 1)
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL_W, 2.35), sharex=True, gridspec_kw={"height_ratios": [1, 1.25]})
    a.bar(x, lod, width=0.62, color=BLUE)
    a.set_ylabel("LOD (%), $M = 5$")
    a.set_ylim(0, 1.45)
    a.grid(axis="x", visible=False)
    for y, text in ((S + lam, "$S + \\lambda$"), (S, "$S$"), (S - lam, "$S - \\lambda$")):
        b.axhline(y, color=INK2 if y == S else AXIS, lw=0.8, zorder=1)
        b.text(len(lod) + 1.3, y, text, va="center", ha="left", fontsize=7, color=INK2)
    b.plot(x, target, color=BLUE, marker="o", ms=4.2, zorder=3)
    k = int(np.argmin(target))
    b.annotate(f"{target[k]:.3f}", (x[k], target[k]), xytext=(x[k] + 2.2, target[k] - 0.012), fontsize=7, color=INK,
               arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.6}, va="center")
    b.set_ylim(0.585, 0.80)
    b.set_yticks([0.60, 0.65, 0.70, 0.75, 0.80])
    b.set_ylabel("OWL block sparsity")
    b.set_xlabel("Transformer block")
    b.set_xlim(0.2, len(lod) + 0.8)
    b.set_xticks([1, 8, 16, 24, 32])
    b.grid(axis="x", visible=False)
    save(fig, "owl_alloc.pdf")
    NUM["alloc_7b"] = {"min": min(target), "max": max(target), "argmin": k + 1, "argmax": int(np.argmax(target)) + 1}
    NUM["alloc_qwen3b"] = [min(J("e1/qwen2.5-3b_wanda_owl_s70_M5_l0.08.json")["prune"]["block_target"]),
                           max(J("e1/qwen2.5-3b_wanda_owl_s70_M5_l0.08.json")["prune"]["block_target"])]


# ----------------------------------------------------------------------------- E1
def seed_gains(model):
    """dL with Wanda at 70% for calibration seeds 0 (A100 pass), 1 and 2."""
    out = [dl(model, "wanda")]
    for s in (1, 2):
        u = J(f"e1/{model}_wanda_uniform_s70_seed{s}.json")["ppl"]["wikitext2"]
        o = J(f"e1/{model}_wanda_owl_s70_M5_l0.08_seed{s}.json")["ppl"]["wikitext2"]
        out.append(math.log(u / o))
    return out


def figure_gain_size():
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.0), sharey=True)
    for ax, (meth, title, cols) in zip(axes, (("wanda", "Wanda", (0, 1)), ("sparsegpt", "SparseGPT", (2, 3)))):
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        # the paper's LLaMA-1 numbers, 7B to 65B
        px = sorted(PAPER_LLAMA1)
        py = [math.log(PAPER_LLAMA1[p][cols[0]] / PAPER_LLAMA1[p][cols[1]]) for p in px]
        ax.plot(px, py, color=AQUA, lw=1.0, marker="^", ms=7.5, mfc="white", mec=AQUA, mew=1.0, zorder=2)
        for fam in ("qwen", "llama3", "llama1"):
            _, c, mk = FAM[fam]
            ms = [m for m in MODELS if MODELS[m][1] == fam]
            ax.plot([MODELS[m][2] for m in ms], [dl(m, meth) for m in ms], color=c, marker=mk, zorder=4)
        ax.plot([MODELS["opt6.7b"][2]], [dl("opt6.7b", meth)], color=INK2, marker="D", ls="none", zorder=4)
        if meth == "wanda":
            for m in ("qwen2.5-0.5b", "llama3.2-1b"):
                extra = seed_gains(m)[1:]
                ax.plot([MODELS[m][2]] * 2, extra, ls="none", marker="o", ms=3.6, mfc="white", mec=FAM[MODELS[m][1]][1], mew=0.9, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32, 64], ["0.5", "1", "2", "4", "8", "16", "32", "64"])
        ax.set_xlim(0.38, 85)
        ax.set_xlabel("Parameters (billions, log scale)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("OWL gain $\\Delta L$ at 70% sparsity")
    axes[0].set_ylim(-0.35, 1.5)
    handles = [Line2D([], [], color=BLUE, marker="o"), Line2D([], [], color=ORANGE, marker="s"),
               Line2D([], [], color=AQUA, marker="^"), Line2D([], [], color=INK2, marker="D", ls="none"),
               Line2D([], [], color=AQUA, lw=1.0, marker="^", ms=7, mfc="white", mec=AQUA, mew=1.0),
               Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec=INK2, mew=0.9)]
    labels = ["Qwen2.5 (ours)", "Llama 3.x (ours)", "LLaMA-1 (ours)", "OPT-6.7B (ours)", "LLaMA-1 (paper, Table 3)", "Other calibration seeds"]
    axes[1].legend(handles, labels, loc="upper right", ncol=2, borderaxespad=0.1, columnspacing=1.2, handletextpad=0.5, labelspacing=0.35)
    save(fig, "gain_vs_size.pdf")
    NUM["paper_dl_llama1"] = {str(p): [math.log(v[0] / v[1]), math.log(v[2] / v[3])] for p, v in PAPER_LLAMA1.items()}


def table_e1():
    out = [r"\begin{tabular}{l r r rrr rrr rr rr}", r"\toprule",
           r" & & & \multicolumn{3}{c}{Wanda, perplexity} & \multicolumn{3}{c}{SparseGPT, perplexity} & "
           r"\multicolumn{2}{c}{Wanda, acc.} & \multicolumn{2}{c}{SparseGPT, acc.} \\",
           r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}",
           r"Model & Params & Dense & Unif. & OWL & $\Delta L$ & Unif. & OWL & $\Delta L$ & Unif. & OWL & Unif. & OWL \\", r"\midrule"]

    def row(m):
        label, _, params, _ = MODELS[m]
        cells = [label, f"{params:.2f}B", f"{dense_ppl(m):.2f}"]
        for meth in ("wanda", "sparsegpt"):
            r = GAIN[(m, meth, 0.7)]
            cells += [fppl(r["ppl_uniform"]), fppl(r["ppl_owl"]), sgn(dl(m, meth))]
        for meth in ("wanda", "sparsegpt"):
            r = GAIN[(m, meth, 0.7)]
            cells += ["n/a" if r["zs_uniform"] is None else f"{100 * r['zs_uniform']:.1f}",
                      "n/a" if r["zs_owl"] is None else f"{100 * r['zs_owl']:.1f}"]
        return " & ".join(cells) + r" \\"

    for m in NEW:
        out.append(row(m))
        if m == "qwen2.5-7b":
            out.append(r"\addlinespace[2pt]")
    out.append(r"\midrule")
    for m in PAPER_MODELS:
        out.append(row(m))
    out += [r"\bottomrule", r"\end{tabular}"]
    write_table("e1.tex", out)

    # appendix: every sparsity level
    out = [r"\begin{tabular}{l rrr rrr rrr}", r"\toprule",
           r" & \multicolumn{3}{c}{50\%} & \multicolumn{3}{c}{60\%} & \multicolumn{3}{c}{70\%} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
           r"Model & Unif. & OWL & $\Delta L$ & Unif. & OWL & $\Delta L$ & Unif. & OWL & $\Delta L$ \\"]
    for meth, name in (("wanda", "Wanda"), ("sparsegpt", "SparseGPT")):
        out += [r"\midrule", rf"\multicolumn{{10}}{{l}}{{\textit{{{name}}}}} \\"]
        for m in NEW:
            cells = [MODELS[m][0]]
            for s in (0.5, 0.6, 0.7):
                r = GAIN[(m, meth, s)]
                cells += [fppl(r["ppl_uniform"]), fppl(r["ppl_owl"]), sgn(dl(m, meth, s))]
            out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write_table("e1_all.tex", out)

    NUM["e1_dl"] = {m: {meth: {str(s): dl(m, meth, s) for s in (0.5, 0.6, 0.7)} for meth in ("wanda", "sparsegpt")} for m in NEW}
    NUM["e1_max_abs_dl_50"] = sorted(((abs(dl(m, meth, 0.5)), m, meth) for m in NEW for meth in ("wanda", "sparsegpt")), reverse=True)[:2]
    zs = [(100 * (GAIN[(m, meth, 0.7)]["zs_owl"] - GAIN[(m, meth, 0.7)]["zs_uniform"]), m, meth) for m in NEW for meth in ("wanda", "sparsegpt")]
    NUM["e1_zs_delta"] = sorted(zs)
    NUM["e1_seeds"] = {m: {"dl": seed_gains(m), "mean": float(np.mean(seed_gains(m))), "std": float(np.std(seed_gains(m), ddof=1))}
                       for m in ("qwen2.5-0.5b", "llama3.2-1b")}


def table_hardware():
    """Same code and seed on two GPUs: the L4 files in results/e1 against the A100 pass."""
    out = [r"\begin{tabular}{l rr rr rr}", r"\toprule",
           r" & \multicolumn{2}{c}{Uniform} & \multicolumn{2}{c}{OWL} & \multicolumn{2}{c}{$\Delta L$} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"Model & L4 & A100 & L4 & A100 & L4 & A100 \\"]
    worst, flips = [], []
    for meth, name in (("wanda", "Wanda"), ("sparsegpt", "SparseGPT")):
        out += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\textit{{{name}}}}} \\"]
        for m in NEW:
            u = J(f"e1/{m}_{meth}_uniform_s70.json")
            o = J(f"e1/{m}_{meth}_owl_s70_M5_l0.08.json")
            assert "L4" in u["env"]["gpu"] and "L4" in o["env"]["gpu"]
            ul, ol = u["ppl"]["wikitext2"], o["ppl"]["wikitext2"]
            a = GAIN[(m, meth, 0.7)]
            d_l4, d_a = math.log(ul / ol), dl(m, meth)
            worst += [(abs(ul / a["ppl_uniform"] - 1), m, meth, "uniform"), (abs(ol / a["ppl_owl"] - 1), m, meth, "owl")]
            if d_l4 * d_a < 0:
                flips.append((m, meth, d_l4, d_a))
            out.append(" & ".join([MODELS[m][0], fppl(ul), fppl(a["ppl_uniform"]), fppl(ol), fppl(a["ppl_owl"]), sgn(d_l4), sgn(d_a)]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write_table("hardware.tex", out)
    NUM["hardware_worst"] = sorted(worst, reverse=True)[:4]
    NUM["hardware_flips"] = flips
    big = [w for w in worst if MODELS[w[1]][2] >= 3]
    NUM["hardware_worst_3b_up"] = max(big)


def figure_shuffle():
    order = sorted(NEW, key=lambda m: MODELS[m][2])
    fig, ax = plt.subplots(figsize=(COL_W, 1.95))
    stats = {}
    for i, m in enumerate(order):
        r = GAIN[(m, "wanda", 0.7)]
        sh = [J(f"e1/{m}_wanda_owl_shuffle_s70_M5_l0.08_perm{p}.json")["ppl"]["wikitext2"] for p in (1, 2, 3)]
        y = len(order) - 1 - i
        allv = [r["ppl_uniform"], r["ppl_owl"]] + sh
        ax.plot([min(allv), max(allv)], [y, y], color=GRID, lw=1.2, zorder=1)
        ax.plot(sh, [y] * 3, ls="none", marker="D", ms=4.6, color=ORANGE, zorder=2)
        ax.plot([r["ppl_uniform"]], [y], ls="none", marker="o", ms=6, color=INK2, zorder=3)
        ax.plot([r["ppl_owl"]], [y], ls="none", marker="o", ms=6, color=BLUE, zorder=4)
        stats[m] = {"uniform": r["ppl_uniform"], "owl": r["ppl_owl"], "shuffle": sh,
                    "owl_beats_all": r["ppl_owl"] < min(sh), "dl_shuffle_mean": float(np.mean([math.log(r["ppl_uniform"] / v) for v in sh])),
                    "shuffle_worse_than_uniform": sum(v > r["ppl_uniform"] for v in sh)}
    ax.set_yticks(range(len(order)), [MODELS[m][0] for m in order][::-1])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xscale("log")
    ax.set_xlim(35, 1900)
    ax.set_xticks([50, 100, 200, 500, 1000], ["50", "100", "200", "500", "1000"])
    ax.set_xlabel("WikiText-2 perplexity at 70% sparsity (log scale)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], ls="none", marker="o", ms=6, color=INK2), Line2D([], [], ls="none", marker="o", ms=6, color=BLUE),
               Line2D([], [], ls="none", marker="D", ms=4.6, color=ORANGE)]
    ax.legend(handles, ["Uniform", "OWL", "OWL, shuffled blocks"], loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3,
              columnspacing=1.0, handletextpad=0.2)
    save(fig, "shuffle.pdf")
    NUM["shuffle"] = stats


# ----------------------------------------------------------------------------- E2
def figure_lod_profiles():
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 1.75), sharey=True)
    panels = [("LLaMA-1 and OPT", [("llama7b", AQUA), ("opt6.7b", INK2)]),
              ("Qwen2.5", list(zip(["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b"], BLUE_RAMP))),
              ("Llama 3.x", list(zip(["llama3.2-1b", "llama3.2-3b", "llama3.1-8b"], ORANGE_RAMP)))]
    for ax, (title, items) in zip(axes, panels):
        for m, c in items:
            lod = J(f"e2/{m}_dense.json")["lod_dense"]["5.0"]
            ax.plot(np.linspace(0, 1, len(lod)), lod, color=c, lw=1.4, label=MODELS[m][0])
        ax.set_title(title, loc="left")
        ax.set_xlabel("Relative depth of the block")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.legend(loc="upper right", borderaxespad=0.1, labelspacing=0.25, handlelength=1.3)
    axes[0].set_ylabel("LOD (%), $M = 5$")
    axes[0].set_ylim(0, None)
    save(fig, "lod_profiles.pdf")


def correlations():
    """Spearman correlation between the unevenness of the dense LOD and the OWL gain at 70%."""
    rng = np.random.default_rng(0)
    models = list(MODELS)
    out = {}
    for meth in ("wanda", "sparsegpt"):
        y = np.array([dl(m, meth) for m in models])
        for stat in ("cv", "u"):
            x = np.array([lod_summary(m)[stat] for m in models])
            rho = spearmanr(x, y)[0]
            boot = []
            while len(boot) < 10000:
                idx = rng.integers(0, len(models), len(models))
                if len(set(x[idx])) > 1 and len(set(y[idx])) > 1:
                    boot.append(spearmanr(x[idx], y[idx])[0])
            lo, hi = np.percentile(boot, [2.5, 97.5])
            lofo = {}
            for fam in ("llama1", "opt", "qwen", "llama3"):
                keep = [i for i, m in enumerate(models) if MODELS[m][1] != fam]
                lofo[fam] = float(spearmanr(x[keep], y[keep])[0])
            out[f"{meth}_{stat}"] = {"rho": float(rho), "ci": [float(lo), float(hi)], "leave_family_out": lofo}
    NUM["spearman"] = out
    return out


def figure_lod_gain():
    rho = NUM["spearman"]["wanda_cv"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.05))
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    short = {"llama7b": "7B", "llama13b": "13B", "opt6.7b": "6.7B", "qwen2.5-0.5b": "0.5B", "qwen2.5-1.5b": "1.5B",
             "qwen2.5-3b": "3B", "qwen2.5-7b": "7B", "llama3.2-1b": "1B", "llama3.2-3b": "3B", "llama3.1-8b": "8B"}
    offset = {"llama7b": (0, -9), "llama13b": (6, 0), "opt6.7b": (-6, 0), "qwen2.5-1.5b": (6, 0), "qwen2.5-0.5b": (6, -1),
              "llama3.2-1b": (6, -2), "llama3.2-3b": (0, 6), "llama3.1-8b": (6, 1), "qwen2.5-3b": (-6, 5), "qwen2.5-7b": (6, -3)}
    for m, (label, fam, _, _) in MODELS.items():
        _, c, mk = FAM[fam]
        x, y = lod_summary(m)["cv"], dl(m, "wanda")
        ax.plot([x], [y], ls="none", marker=mk, ms=6.5, color=c, zorder=3)
        dx, dy = offset[m]
        ax.annotate(short[m], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.8, color=INK,
                    ha="left" if dx > 0 else ("right" if dx < 0 else "center"), va="center")
    ax.set_xlabel("CV of the dense LOD across blocks ($M = 5$)")
    ax.set_ylabel("$\\Delta L$ with Wanda at 70%")
    ax.set_xlim(0.05, 0.75)
    ax.set_ylim(-0.4, 1.65)
    ax.text(0.02, 0.97, f"Spearman $\\rho$ = {rho['rho']:+.2f} ($n$ = 10)", transform=ax.transAxes, va="top", fontsize=7.2)
    handles = [Line2D([], [], ls="none", marker=FAM[f][2], ms=6, color=FAM[f][1]) for f in ("qwen", "llama3", "llama1", "opt")]
    ax.legend(handles, ["Qwen2.5", "Llama 3.x", "LLaMA-1", "OPT"], loc="lower right", borderaxespad=0.2, labelspacing=0.25, handletextpad=0.2)
    save(fig, "lod_vs_gain.pdf")


def table_lod_summary():
    out = [r"\begin{tabular}{l r rrrr rrrr}", r"\toprule",
           r" & & \multicolumn{4}{c}{CV across blocks} & \multicolumn{4}{c}{$U$ (outer minus middle)} \\",
           r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
           r"Model & Blocks & $M{=}3$ & $M{=}5$ & $M{=}7$ & $M{=}10$ & $M{=}3$ & $M{=}5$ & $M{=}7$ & $M{=}10$ \\", r"\midrule"]
    for m in PAPER_MODELS + NEW:
        cv = [lod_summary(m, f"{k}.0")["cv"] for k in (3, 5, 7, 10)]
        u = [lod_summary(m, f"{k}.0")["u"] for k in (3, 5, 7, 10)]
        out.append(" & ".join([MODELS[m][0], str(MODELS[m][3])] + [f"{v:.2f}" for v in cv] + [sgn(v) for v in u]) + r" \\")
        if m in ("opt6.7b", "qwen2.5-7b"):
            out.append(r"\addlinespace[2pt]")
    out += [r"\bottomrule", r"\end{tabular}"]
    write_table("lod_summary.tex", out)
    NUM["lod_m5"] = {m: lod_summary(m) for m in MODELS}
    NUM["lod_mean_m5"] = {m: J(f"e2/{m}_dense.json")["lod_dense_summary"]["5.0"]["mean"] for m in MODELS if m != "llama13b"}


# ----------------------------------------------------------------------------- E3
def figure_e3():
    Ms, lams = [3, 5, 7, 10], [0.02, 0.05, 0.08, 0.1, 0.2]
    cmap = LinearSegmentedColormap.from_list("div", ["#c8302f", "#efefef", "#1b64be"])
    norm = TwoSlopeNorm(vmin=-2.1, vcenter=0, vmax=2.1)
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 2.75))
    stats = {}
    for ax, m in zip(axes, ("qwen2.5-1.5b", "llama3.2-1b")):
        uni = GAIN[(m, "wanda", 0.7)]["ppl_uniform"]
        wt = np.array([[J(f"e3/{m}_wanda_owl_s70_M{M}_l{lam:g}.json")["ppl"]["wikitext2"] for lam in lams] for M in Ms])
        c4 = np.array([[J(f"e3/{m}_wanda_owl_s70_M{M}_l{lam:g}.json")["ppl"]["c4"] for lam in lams] for M in Ms])
        gain = np.log(uni / wt)
        im = ax.pcolormesh(np.arange(6), np.arange(5), gain, cmap=cmap, norm=norm, edgecolors="white", linewidth=1.6)
        bi, bj = np.unravel_index(np.argmin(c4), c4.shape)
        for i in range(4):
            for j in range(5):
                dark = abs(gain[i, j]) > 1.15
                text = f"{wt[i, j]:.0f}" + ("*" if (i, j) == (bi, bj) else "")
                ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=7, color="white" if dark else INK,
                        fontweight="bold" if (i, j) in ((bi, bj), (1, 2)) else "normal")
        ax.add_patch(plt.Rectangle((2.04, 1.04), 0.92, 0.92, fill=False, ec=INK, lw=1.0))  # the paper's default
        ax.set_xticks(np.arange(5) + 0.5, [f"{v:g}" for v in lams] if m == "llama3.2-1b" else [""] * 5)  # shared x labels
        ax.set_yticks(np.arange(4) + 0.5, [str(v) for v in Ms])
        ax.invert_yaxis()
        ax.tick_params(length=0)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_ylabel("$M$")
        ax.set_title(f"{MODELS[m][0]} (uniform: {uni:.0f})", loc="left")
        stats[m] = {"uniform": uni, "best_M": Ms[bi], "best_lam": lams[bj], "best_wt": float(wt[bi, bj]), "best_c4": float(c4[bi, bj]),
                    "default_wt": float(wt[1, 2]), "default_c4": float(c4[1, 2]), "n_better_than_uniform": int((wt < uni).sum()),
                    "min_wt": float(wt.min()), "max_wt": float(wt.max())}
    axes[1].set_xlabel("$\\lambda$")
    cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.03, ticks=[-2, -1, 0, 1, 2])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=6.5)
    cb.set_label("$\\Delta L$ against uniform", fontsize=7)
    save(fig, "e3_grid.pdf")
    NUM["e3"] = stats

    # appendix: the C4 validation perplexities the selection used
    out = [r"\begin{tabular}{ll rrrrr}", r"\toprule", r"Model & $M$ & $\lambda{=}0.02$ & 0.05 & 0.08 & 0.1 & 0.2 \\", r"\midrule"]
    for m in ("qwen2.5-1.5b", "llama3.2-1b"):
        for k, M in enumerate(Ms):
            vals = [J(f"e3/{m}_wanda_owl_s70_M{M}_l{lam:g}.json")["ppl"]["c4"] for lam in lams]
            best = min(J(f"e3/{m}_wanda_owl_s70_M{a}_l{b:g}.json")["ppl"]["c4"] for a in Ms for b in lams)
            cells = [rf"\textbf{{{fppl(v)}}}" if v == best else fppl(v) for v in vals]
            out.append(f"{MODELS[m][0] if k == 0 else ''} & {M} & " + " & ".join(cells) + r" \\")
        out.append(r"\addlinespace[2pt]")
    out[-1] = r"\bottomrule"
    out.append(r"\end{tabular}")
    write_table("e3_grid_c4.tex", out)


def table_transfer():
    rows = {r["model"]: r for r in NB("e3_transfer.csv")}
    out = [r"\begin{tabular}{l r rr rr}", r"\toprule",
           r" & & \multicolumn{2}{c}{Default OWL} & \multicolumn{2}{c}{Tuned OWL} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
           r"Model & Unif. & PPL & $\Delta L$ & PPL & $\Delta L$ \\", r"\midrule"]
    for m in NEW:
        r = rows[m]
        tuned_here = m in ("qwen2.5-1.5b", "llama3.2-1b")
        name = MODELS[m][0] + (r"$^\dagger$" if tuned_here else "")
        d0, d1 = math.log(r["ppl_uniform"] / r["ppl_owl_default"]), math.log(r["ppl_uniform"] / r["ppl_owl_tuned"])
        out.append(" & ".join([name, fppl(r["ppl_uniform"]), fppl(r["ppl_owl_default"]), sgn(d0), fppl(r["ppl_owl_tuned"]), sgn(d1)]) + r" \\")
        if m == "qwen2.5-7b":
            out.append(r"\addlinespace[2pt]")
    out += [r"\bottomrule", r"\end{tabular}"]
    write_table("transfer.tex", out)
    NUM["transfer"] = {m: {"uniform": rows[m]["ppl_uniform"], "default": rows[m]["ppl_owl_default"], "tuned": rows[m]["ppl_owl_tuned"]} for m in NEW}


# ----------------------------------------------------------------------------- run time
def resources():
    import glob
    runs = [json.loads(Path(p).read_text()) for p in glob.glob(str(RES / "*" / "*.json")) if Path(p).parent.name != "smoke"]
    hours = {}
    for r in runs:
        g = "A100" if "A100" in r["env"]["gpu"] else "L4"
        hours[g] = hours.get(g, 0) + r["total_seconds"] / 3600
    NUM["resources"] = {"runs_in_repo": len(runs), "hours": hours, "total_hours": sum(hours.values()),
                        "max_mem_gb": max(r.get("max_gpu_mem_gb", 0) for r in runs)}
    mem = {}
    for r in runs:
        short = next(k for k, v in {"llama7b": "llama-7b", "opt6.7b": "opt-6.7b", "qwen2.5-0.5b": "Qwen2.5-0.5B", "qwen2.5-1.5b": "Qwen2.5-1.5B",
                                    "qwen2.5-3b": "Qwen2.5-3B", "qwen2.5-7b": "Qwen2.5-7B", "llama3.2-1b": "Llama-3.2-1B",
                                    "llama3.2-3b": "Llama-3.2-3B", "llama3.1-8b": "Llama-3.1-8B"}.items() if r["args"]["model"].endswith(v))
        key = (short, r["args"]["method"])
        e = mem.setdefault(key, {"mem": 0, "prune": []})
        e["mem"] = max(e["mem"], r.get("max_gpu_mem_gb", 0))
        if "A100" in r["env"]["gpu"] and "prune" in r and r["args"]["alloc"] == "uniform":
            e["prune"].append(r["prune"]["prune_seconds"])
    NUM["mem_gb"] = {f"{k[0]}/{k[1]}": round(v["mem"], 1) for k, v in sorted(mem.items())}
    NUM["prune_seconds_a100_uniform"] = {f"{k[0]}/{k[1]}": round(float(np.median(v["prune"])), 1) for k, v in sorted(mem.items()) if v["prune"]}
    nb_r1 = NB("r1.csv")
    NUM["a100_pass_r1_minutes"] = sum(r["minutes"] for r in nb_r1)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    table_r1()
    figure_r2()
    table_r3()
    table_r4()
    figure_alloc()
    figure_gain_size()
    table_e1()
    table_hardware()
    figure_shuffle()
    figure_lod_profiles()
    correlations()
    figure_lod_gain()
    table_lod_summary()
    figure_e3()
    table_transfer()
    resources()
    (ROOT / "report" / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float), encoding="utf-8")
    print("wrote report/numbers.json")


if __name__ == "__main__":
    main()
