"""Draw the Qwen pilot from a map-sensitivity JSON report. Requires Matplotlib."""
import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

from visual_theme import AXIS, CYAN, GOLD, GRID, INK, MUTED, NAVY, PANEL, VIOLET


ROLES = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
COLORS = {-4: GOLD, -3: "#edaa54", -2: "#895926", -1: "#513b2c",
          0: PANEL, 1: "#124851", 2: "#14706f", 3: CYAN}


def draw_replication(folder, output):
    """Compare the target and matched controls on the same questions."""
    from check_sensitivity_pilot import check_replication
    check_replication(folder)
    starts = (0, 2, 7, 12)
    labels = [f"{i} + {i + 11}" for i in starts]
    reports = [json.loads((folder / f"pair-{i}-{i + 11}-report.json").read_text(encoding="utf-8"))
               for i in starts]
    base = reports[0]["pair"]["scores"]["all"]["baseline_correct"]
    gains = [r["pair"]["scores"]["all"]["net_correct"] for r in reports]
    contrasts = [r["pair"]["interactions"]["all"]["interaction_correct"] for r in reports]
    fig = Figure(facecolor=NAVY, figsize=(10.4, 4.8), dpi=150)
    fig.text(.04, .89, "Two restored gates versus matched controls", color=INK, size=19, weight="bold")
    fig.text(.04, .81, f"Qwen2.5-0.5B-Instruct    /    {base} of 120 correct at Q4_0    /    "
             "12.53 MB added per pair", color=MUTED, size=11)
    limit = max(2, max(map(abs, gains + contrasts)) + 2)
    for i, (title, values) in enumerate((("Gain over Q4_0", gains), ("Interaction", contrasts))):
        ax = fig.add_axes((.18 + .425*i, .235, .365, .45), facecolor=NAVY)
        ax.set_title(title, size=12, color=INK, weight="bold", pad=12)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(3.55, -.55)
        ax.axvline(0, color=AXIS, lw=1)
        ax.barh(range(4), values, height=.53, color=[CYAN] + [VIOLET]*3)
        for y, v in enumerate(values):
            ax.text(v + (.35 if v >= 0 else -.35), y, f"{v:+}" if v else "0",
                    ha="left" if v >= 0 else "right", va="center", color=INK, weight="bold")
        ax.set_yticks(range(4))
        ax.set_yticklabels([("Target   " if j == 0 else "Control   ") + s
                            for j, s in enumerate(labels)] if not i else [], color=INK)
        ax.set_xticks([])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.04, .127, "Units are correct answers. Interaction is the pair’s gain minus the sum of the two single gains.",
             size=10, color=INK)
    fig.text(.04, .063, "A pair can have a positive interaction even if its accuracy falls. Read both columns together.",
             size=10, color=MUTED)
    fig.savefig(output, facecolor=NAVY)


def draw_pair(report, output):
    """Display only questions where at least one intervention changed correctness."""
    targets = ["blk.0.ffn_gate.weight", "blk.11.ffn_gate.weight"]
    if report["analysis_status"] != "complete" or report["pair"]["tensors"] != targets:
        raise ValueError("Expected the verified Qwen gate 0 and gate 11 pair")
    cases = report["cases"]
    pair = report["pair"]
    trials = [report["variants"][k] for k in targets] + [pair]
    answers = [[c["baseline"] for c in cases]] + [v["answers"] for v in trials]
    expected = [c["expected"] for c in cases]
    totals = [sum(x == y for x, y in zip(column, expected)) for column in answers]
    changes = [i for i, y in enumerate(expected) if len({v[i] == y for v in answers}) > 1]
    height = 344 + 38 * len(changes)
    fig = Figure(facecolor=NAVY, figsize=(11.2, height / 100), dpi=150)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1120), ylim=(height, 0))
    ax.set_axis_off()

    def text(x, y, label, size=10, color=INK, bold=False, center=False):
        ax.text(x, y, label, fontsize=size, color=color, weight="bold" if bold else "normal",
                ha="center" if center else "left", va="center", fontfamily="DejaVu Sans")

    text(42, 37, "QWEN2.5  0.5B INSTRUCT     /     Q4_0  +  FP16 FEED-FORWARD GATES", 10, CYAN, True)
    text(42, 83, "What changed when both gates were restored?", 21, bold=True)
    text(42, 127, f"Correct answers on {len(cases)} questions.  The table shows the {len(changes)} questions "
         "where correctness changed across the four runs.", 11, MUTED)
    xs = (355, 510, 665, 820)
    text(42, 194, "Question", 11, bold=True)
    text(247, 194, "Answer", 10, MUTED, True, True)
    for x, label, n in zip(xs, ("Baseline", "Gate 0", "Gate 11", "Both gates"), totals):
        text(x, 173, label, 10, MUTED, True, True)
        text(x, 205, f"{n}/{len(cases)}", 14, CYAN if x == xs[-1] else INK, True, True)
    text(919, 194, "Combined result", 10, MUTED, True)
    ax.plot([42, 1078], [231, 231], color=GRID, lw=1)
    effects = pair["interactions"]["all"]
    for j, i in enumerate(changes):
        y = 259 + j * 38
        c, target = cases[i], expected[i]
        text(42, y, c["question"].replace("*", "×"), 11, bold=True)
        text(247, y, f"{target}", 10, MUTED, center=True)
        for x, column in zip(xs, answers):
            correct = column[i] == target
            ax.add_patch(FancyBboxPatch((x-73, y-16), 146, 32, boxstyle="round,pad=0,rounding_size=4",
                                        facecolor=CYAN if correct else PANEL, edgecolor="none"))
            text(x, y, f"{column[i]}", 11, NAVY if correct else MUTED, correct, True)
        if c["id"] in effects["pair_only_gains"]:
            label, color = "Pair only", CYAN
        elif c["id"] in effects["lost_single_gains"]:
            label, color = "Gain lost", GOLD
        elif c["baseline"] == target and pair["answers"][i] != target:
            label, color = "Baseline loss", GOLD
        elif c["baseline"] == target:
            label, color = "Baseline kept", MUTED
        else:
            label, color = "Gain kept", INK
        text(919, y, label, 10, color, True)
    ax.plot([42, 1078], [height-64, height-64], color=GRID, lw=1)
    text(42, height-32, "Bold on cyan means correct.  Dark cells show errors.  "
         "“Pair only” means the baseline and both single-gate runs missed it.", 10, MUTED)
    fig.savefig(output, facecolor=NAVY)


def draw(report, output):
    if report.get("schema_version") == "weightscan-interaction-1":
        return draw_pair(report, output)
    rows = report["variants"]
    if report["suite"] != "arithmetic-90-v1" or report["analysis_status"] != "complete":
        raise ValueError("Expected a completed 90-question Qwen map")
    base = next(iter(rows.values()))["scores"]["all"]["baseline_correct"]
    fig = Figure(facecolor=NAVY, figsize=(12, 8), dpi=150)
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
        label(x, y, value + mark, 13, NAVY if n >= 3 or n <= -3 else INK, True, True)

    label(48, 42, "QWEN2.5  0.5B INSTRUCT     /     Q4_0  →  ONE FP16 MATRIX", 10, CYAN, True)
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
    ax.plot([929, 929], [228, 412], color=GRID, lw=1)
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
    ax.plot([48, 1152], [706, 706], color=GRID, lw=1)
    label(48, 738, "0*  A gain and a loss canceled out.     0  No change in which answers were correct.     "
          "—  Untested.", 10, MUTED)
    label(48, 767, "The lower panel repeats blocks 0, 11 and 22. The other 21 gates were selected after the first sweep.", 10, MUTED)
    fig.savefig(output, facecolor=NAVY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.report.is_dir():
        draw_replication(args.report, args.output)
    else:
        draw(json.loads(args.report.read_text(encoding="utf-8")), args.output)
