"""Draw the Qwen pilot from a map-sensitivity JSON report. Requires Matplotlib."""
import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch


ROLES = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
INK, MUTED = "#142e42", "#475f72"
COLORS = {-4: "#8b2d19", -3: "#ad4120", -2: "#de7542", -1: "#ffcfab",
          0: "#ecf0f3", 1: "#b5e5dc", 2: "#49b3a3", 3: "#076d64"}


def draw(report, output):
    rows = report["variants"]
    if report["suite"] != "arithmetic-90-v1" or report["analysis_status"] != "complete":
        raise ValueError("Expected a completed 90-question Qwen map")
    base = next(iter(rows.values()))["scores"]["all"]["baseline_correct"]
    fig = Figure(figsize=(12, 8), dpi=150)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1200), ylim=(800, 0))
    ax.set_axis_off()

    def label(x, y, text, size=10, color=INK, bold=False, center=False):
        ax.text(x, y, text, fontsize=size, color=color, weight="bold" if bold else "normal",
                ha="center" if center else "left", va="center", fontfamily="DejaVu Sans")

    def cell(x, y, w, name):
        row = rows.get(name)
        if not row:
            label(x, y, "—", 14, MUTED, center=True)
            return
        scores = row["scores"]["all"]
        n = scores["net_correct"]
        fill = COLORS[min(3, max(-4, n))]
        ax.add_patch(FancyBboxPatch((x-w/2, y-23), w, 46, boxstyle="round,pad=0,rounding_size=5",
                                    facecolor=fill, edgecolor="none"))
        mark = "*" if scores["lost"] and n == 0 else ""
        value = f"{n:+d}" if n else "0"
        label(x, y, value + mark, 13, "white" if n >= 3 or n <= -3 else INK, True, True)

    label(48, 42, "QWEN2.5  0.5B INSTRUCT     /     Q4_0  →  ONE FP16 MATRIX", 10, "#076d64", True)
    label(48, 89, "How much does restoring one matrix change the score?", 21, bold=True)
    label(48, 134, f"Cells show the net change in correct answers from a baseline of {base}/90.  "
          "Each cell is a separate model run.", 12, MUTED)
    label(48, 196, "Seven matrices in three sampled blocks", 14, bold=True)
    label(958, 196, "Global matrices", 14, bold=True)
    for j, role in enumerate(("Query", "Key", "Value", "Attn. out", "FFN gate", "FFN up", "FFN down")):
        label(207+109*j, 242, role, 10, MUTED, True, True)
    for i, block in enumerate((0, 11, 22)):
        y = 286+54*i
        label(48, y, f"Block {block}", 11, bold=True)
        for j, role in enumerate(ROLES):
            cell(207+109*j, y, 101, f"blk.{block}.{role}.weight")
    ax.plot([929, 929], [228, 412], color="#cbd6dd", lw=1)
    for i, (name, title) in enumerate((("token_embd", "Embedding"), ("output", "Output"))):
        label(958, 286+54*i, title, 11)
        cell(1115, 286+54*i, 78, name+".weight")
    label(48, 469, "Feed-forward gate across all 24 blocks", 14, bold=True)
    label(115, 516, "Block", 10, MUTED, True, True)
    for block in range(24):
        x, y = 206+82*(block % 12), 557+94*(block//12)
        label(x, y-41, str(block), 10, MUTED, True, True)
        cell(x, y, 75, f"blk.{block}.ffn_gate.weight")
    label(48, 557, "FFN gate", 11, bold=True)
    label(48, 651, "FFN gate", 11, bold=True)
    ax.plot([48, 1152], [706, 706], color="#cbd6dd", lw=1)
    label(48, 738, "0*  A gain and a loss canceled out.     0  No change in which answers were correct.     "
          "—  Untested.", 10, MUTED)
    label(48, 767, "The lower panel repeats blocks 0, 11 and 22. The other 21 gates were selected after the first sweep.", 10, MUTED)
    fig.savefig(output, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.report.read_text(encoding="utf-8")), args.output)
