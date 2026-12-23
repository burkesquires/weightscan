"""Draw paired question-resampling ranges from verified transfer results."""
import argparse
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

from analyze_transfer import summarize


def draw(results, output):
    rows = list(results["conditions"].values())
    ink, muted = "#142e42", "#475f72"
    fig = Figure(figsize=(12, 6.2), dpi=150)
    fig.text(.04, .91, "Do the same two gates help across models?", fontsize=22, color=ink, weight="bold")
    fig.text(.04, .848, "Qwen2.5 Instruct  /  Blocks 0 and 11 restored to FP16  /  Same 120 problems in every run",
             fontsize=12, color=muted)
    fig.text(.04, .747, "Model and recipe", color=ink, weight="bold", size=11)
    for i, row in enumerate(rows):
        y = .70 - (i + .5) * .112
        fig.text(.04, y + .009, f"{row['size']}   {row['recipe']}", size=11, color=ink, weight="bold")
        fig.text(.04, y - .028, f"{row['baseline']} to {row['pairs'][0]['correct']} correct", size=10, color=muted)
    columns = (("gain", "Gain over baseline"), ("vs_mean_control", "Lead over control mean"),
               ("interaction", "Interaction"))
    maximum = max(abs(end) for row in rows for key, _ in columns for end in row["target"][key]["range_95"])
    limit = max(10, 5 * (1 + int(maximum // 5)))
    for j, (key, title) in enumerate(columns):
        ax = fig.add_axes((.22 + j * .26, .252, .21, .448))
        ax.set_title(title, color=ink, pad=20, size=11, weight="bold")
        ax.set_ylim(3.5, -.5)
        ax.set_xlim(-limit, limit)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.tick_params(axis="x", labelsize=9, length=0, colors=muted)
        ax.grid(axis="x", color="#e1e9ed", linewidth=.75)
        ax.axvline(0, color="#7f969e", linewidth=1.2)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, row in enumerate(rows):
            effect = row["target"][key]
            point = effect["answers"]
            lo, hi = effect["range_95"]
            color = "#066d64" if i == 0 else "#315678"
            ax.plot([lo, hi], [i, i], lw=3, color=color, solid_capstyle="round")
            ax.scatter(point, i, s=58, color=color, edgecolors="white", zorder=3)
            label = f"{point:+.2f}".rstrip("0").rstrip(".") if point else "0"
            ax.annotate(label, (point, i), xytext=(0, 9), textcoords="offset points",
                        ha="center", color=color, fontsize=10, weight="bold",
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    fig.text(.04, .145, "Dots show differences in correct answers. Lines cover the central 95% of 20,000 paired question resamples.",
             color=ink, size=10)
    fig.text(.04, .095, "We averaged three equally sized control pairs. Interaction subtracts both single-gate gains from the pair’s gain.",
             color=muted, size=10)
    fig.text(.04, .045, "Green marks the original comparison. Blue marks the three transfer tests.", color=muted, size=10)
    fig.savefig(output, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(summarize(), parser.parse_args().output)
