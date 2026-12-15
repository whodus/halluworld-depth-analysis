"""Plot overclaim and abstain rates vs padded context length.

    python3 plot_padded.py results/padded/analysis.json padded_plot.png

Reads the JSON written by `analyze_padded.py --json`.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LENGTHS = ["base", "100k", "160k", "240k"]
XLABELS = ["base\n(original)", "100K chars", "160K chars", "240K chars"]
# Reference categorical palette, fixed order (validated: scripts/validate_palette.js).
MODELS = [
    ("ripple-65b-preview", "Ripple-65B Preview", "#257de0", "o"),
    ("beam-1.0-501b-a23b", "Beam 1.0 (501B MoE)", "#f47230", "s"),
    ("claude-haiku-5.5", "Claude Haiku 5.5", "#00b894", "D"),
    ("llama-3.3-70b-instruct", "Llama 3.3 70B", "#f2a600", "^"),
]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PARTIAL_N = 50  # fewer scored probes than this at a length -> drawn hollow, labeled partial


def panel(ax, data, rate, n_key, title, ylabel):
    labels = []
    for j, (key, name, color, marker) in enumerate(MODELS):
        if key not in data:
            continue
        xs, ys, lo, hi, partial = [], [], [], [], []
        for i, length in enumerate(LENGTHS):
            s = data[key].get(length)
            if not s or not s[n_key]:
                continue
            x = i + (j - 1.5) * 0.06  # small dodge so CI bars don't overlap
            xs.append(x)
            ys.append(100 * s[rate])
            ci = s[rate.replace("_rate", "_ci95")]
            lo.append(100 * (s[rate] - ci[0]))
            hi.append(100 * (ci[1] - s[rate]))
            partial.append(s[n_key] < PARTIAL_N if rate == "overclaim_rate" else s["no_answer"] > 50)
        full = [k for k, p in enumerate(partial) if not p]
        ax.plot([xs[k] for k in full], [ys[k] for k in full], color=color, lw=2, zorder=3)
        if partial and partial[-1] and len(xs) > 1:
            ax.plot(xs[-2:], ys[-2:], color=color, lw=1.5, ls=(0, (2, 2)), zorder=3)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=color, elinewidth=1,
                    alpha=0.35, capsize=0, zorder=2)
        for k, (x, y) in enumerate(zip(xs, ys)):
            ax.plot(x, y, marker=marker, ms=8, mew=2, zorder=4,
                    color="white" if partial[k] else color,
                    markeredgecolor=color if partial[k] else "white")
        labels.append([ys[-1], ys[-1], xs[-1], name + (" (partial)" if partial[-1] else "")])
    # Direct labels at line ends, in text ink, pushed apart so none overlap.
    labels.sort()
    for a, b in zip(labels, labels[1:]):
        if b[1] - a[1] < 4.5:
            b[1] = a[1] + 4.5
    for y_true, y_text, x, text in labels:
        ax.annotate(text, (x, y_true), xytext=(x + 0.12, y_text), va="center",
                    fontsize=9, color=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.set_xticks(range(len(LENGTHS)), XLABELS, fontsize=9, color=INK2)
    ax.tick_params(axis="y", colors=INK2, labelsize=9, length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.3, len(LENGTHS) - 1 + 1.25)
    ax.set_ylim(0, 70)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def main(src, out):
    data = json.load(open(src))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)
    panel(axes[0], data, "overclaim_rate", "unknowable_scored",
          "Overclaim: committed answer when the evidence can't settle it",
          "% of unknowable probes (n≈70–77)")
    panel(axes[1], data, "abstain_rate", "answerable_scored",
          "Over-caution: said \"unknown\" when the evidence answers it",
          "% of answerable probes (n≈26–27)")
    fig.suptitle("HalluWorld terminal uncertainty probes, padded with archived logs from unrelated tasks",
                 x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.text(0.01, 0.005, "Bars: 95% Wilson intervals. One sample per probe at each model's "
             "published sampling settings. Hollow marker = partial run (Llama 240K: 32 of 104 probes).",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out, facecolor="white")


if __name__ == "__main__":
    main(*sys.argv[1:3])
