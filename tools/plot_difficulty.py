"""Draw the challenge comparison and the complete mixed-precision gate map."""
import argparse
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

from analyze_difficulty import summarize
from visual_theme import AXIS, CYAN, GOLD, GRID, INK, MUTED, NAVY, PANEL, VIOLET


GAIN, LOSS, OTHER = CYAN, GOLD, VIOLET


def signed(n):
    return f"{n:+.2f}".rstrip("0").rstrip(".") if n else "0"


def axis(ax):
    ax.set_facecolor(NAVY)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID)
    ax.axvline(0, color=AXIS, lw=1.2, zorder=0.8)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=9, length=0, colors=MUTED)
    for side in ax.spines.values():
        side.set_visible(False)


def comparison(results, output):
    fig = Figure(facecolor=NAVY, figsize=(12, 5.6), dpi=150)
    fig.text(.045, .90, "Does adding the second gate help?", fontsize=22, color=INK, weight="bold")
    fig.text(.045, .83, "Qwen2.5-1.5B-Instruct   /   120 fresh problems   /   Difference in correct answers",
             fontsize=12, color=MUTED)
    rows = (("gate_0_gain", "Gate 0 vs baseline"), ("gain", "Pair vs baseline"),
            ("vs_gate_0", "Pair vs gate 0"), ("vs_mean_control", "Pair vs control mean"))
    extent = max(abs(n) for name in ("pure", "mixed") for k, _ in rows
                 for n in results[name]["effects"][k]["range_95"])
    limit = max(10, 5 * (1 + int((extent + 1) // 5)))
    for i, (_, title) in enumerate(rows):
        fig.text(.045, .627 - .115*i, title, color=INK, fontsize=12, va="center",
                 weight="bold" if i == 2 else "normal")
    for j, (name, label, color) in enumerate([("pure", "Q4_0", VIOLET), ("mixed", "Q4_K_M", GAIN)]):
        condition = results[name]
        ax = fig.add_axes((.275 + .36*j, .225, .30, .46))
        axis(ax)
        ax.set_ylim(3.5, -.5)
        ax.set_xlim(-limit, limit)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.set_title(f"{label}    ·    {condition['baseline']}/120 baseline", fontsize=12,
                     color=INK, weight="bold", pad=15)
        for i, (metric, _) in enumerate(rows):
            entry = condition["effects"][metric]
            point = entry["answers"]
            ax.plot(entry["range_95"], [i, i], color=color, lw=3, solid_capstyle="round")
            ax.scatter(point, i, color=color, s=55, edgecolors=NAVY, zorder=4)
            ax.annotate(signed(point), (point, i), xytext=(0, 9), textcoords="offset points",
                        ha="center", color=color, fontsize=10, weight="bold",
                        bbox=dict(facecolor=NAVY, edgecolor="none", pad=0.8))
    fig.text(.045, .09, "The pair restores gates 0 and 11. Each control pair adds the same number of bytes.",
             fontsize=10.5, color=INK)
    fig.text(.045, .038, "Dots show observed differences. Lines cover the central 95% of 20,000 paired question resamples.",
             fontsize=10.5, color=MUTED)
    fig.savefig(output, facecolor=NAVY)


def gate_map(results, output):
    fig = Figure(facecolor=NAVY, figsize=(12, 8), dpi=150)
    data = results["mixed"]
    gates = data["gates"]
    fig.text(.04, .925, "Which gates changed the most answers?", fontsize=22, color=INK, weight="bold")
    fig.text(.04, .87, f"Qwen2.5-1.5B-Instruct   /   Q4_K_M   /   One gate restored per run   /   Baseline {data['baseline']}/120",
             fontsize=11.5, color=MUTED)
    for x, color, label in [(.04, LOSS, "Lost a correct answer"), (.335, GAIN, "Recovered an FP16 success"),
                            (.68, OTHER, "Fixed a question FP16 missed")]:
        fig.text(x, .805, "■", color=color, fontsize=15)
        fig.text(x+.022, .807, label, color=INK, fontsize=10.5)
    left = max(2, max(r["lost"] for r in gates.values())) + 1
    right = max(2, max(r["fixed"] for r in gates.values())) + 1
    for j in range(2):
        x0 = .04 + .49*j
        ax = fig.add_axes((x0+.061, .148, .30, .577))
        axis(ax)
        ax.set_xlim(-left, right)
        ax.set_ylim(13.5, -.5)
        step = 1 if left + right < 11 else 2
        ax.xaxis.set_major_locator(MultipleLocator(step))
        for x, label in [(x0+.019, "Block"), (x0+.21, "Correct answers lost or gained"), (x0+.404, "Net")]:
            fig.text(x, .744, label, ha="center", color=INK, fontsize=10, weight="bold")
        for i in range(14):
            block = str(j * 14 + i)
            row = gates[block]
            net = row["gain"]
            weight = "bold" if block in ("0", "11") else "normal"
            if i % 2 == 0:
                ax.axhspan(i-.5, i+.5, color=PANEL, zorder=-1)
            for start, width, color in [(0, -row["lost"], LOSS), (0, row["recovered"], GAIN),
                                        (row["recovered"], row["fixed"]-row["recovered"], OTHER)]:
                if width:
                    ax.barh(i, width, left=start, height=.59, color=color)
                    ax.text(start + width/2, i, str(abs(width)), ha="center", va="center",
                            color=NAVY, size=9, weight="bold")
            for x, label, color in [(-.14, block, INK), (1.145, signed(net),
                                       GAIN if net > 0 else LOSS if net < 0 else MUTED)]:
                ax.text(x, i, label, transform=ax.get_yaxis_transform(), ha="center", va="center",
                        color=color, fontsize=11, weight=weight)
    fig.text(.04, .063, "Each row compares one restored matrix with the unchanged mixed model. Bold block numbers mark the original pair.",
             fontsize=10, color=INK)
    fig.text(.04, .022, "Only changes between correct and incorrect count. This exploratory scan uses the same 120 questions across all 28 blocks.",
             fontsize=10, color=MUTED)
    fig.savefig(output, facecolor=NAVY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="output directory for comparison.png and gates.png")
    args = parser.parse_args()
    results = summarize()
    args.output.mkdir(exist_ok=True, parents=True)
    comparison(results, args.output / "comparison.png")
    gate_map(results, args.output / "gates.png")
