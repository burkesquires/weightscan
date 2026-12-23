"""Build the GitHub Pages lesson from the same checked evidence as the README."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

from analyze_difficulty import STUDY, summarize
from analyze_transfer import PILOT, summarize as transfer_summary
from check_sensitivity_pilot import load_report, validated_records
from visual_theme import css_colors
from weightscan import __version__
from weightscan.difficulty import CHALLENGE


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "docs" / "learn"
COVER = TEMPLATE / "weightscan.jpg"


def verified_data():
    results = summarize()
    previous = transfer_summary()
    if (results != load_report(STUDY / "summary.json")
            or previous != load_report(PILOT / "transfer" / "summary.json")):
        raise ValueError("Update the checked study summaries before publishing")
    controls = load_report(PILOT / "interaction" / "controls.json")
    validated_records(controls)
    earlier = controls["pair"]["scores"]
    original = earlier["original"]
    easy = earlier["easy"]
    mixed = results["mixed"]
    pure = results["pure"]
    trial = load_report(STUDY / "mixed" / "pair-0-11-report.json")
    product = next(c for c in pure["target_changes"] if c["question"] == "67 * 75")
    # The examples depend on particular relationships. Changes trigger an editorial
    # review before a new public page can attach an old explanation to new data.
    pair = mixed["pairs"]["0+11"]
    by_gate = mixed["gates"]
    best_control = max(row["correct"] for label, row in mixed["pairs"].items() if label != "0+11")
    old_score = previous["conditions"]["large-mixed"]["baseline"]
    checks = {
        "example": product["baseline"] != product["expected"] == product["gate_0"]
                   and product["pair"] == product["baseline"],
        "recipe": mixed["effects"]["vs_gate_0"]["answers"] > 0 > pure["effects"]["vs_gate_0"]["answers"],
        "difficulty": old_score > mixed["baseline"] and round(100 * original["source_correct"] / original["total"]) == 33,
        "gains": pair["lost"] == 0 and pair["correct"] > best_control,
        "map": len(by_gate) == 28 and by_gate["0"]["lost"] == 0 and by_gate["2"]["lost"] == 1
               and {i for i, g in by_gate.items() if g["gain"] == max(v["gain"] for v in by_gate.values())}
               == {"0", "2", "14"},
        "scores": original["source_correct"] * easy["total"] < easy["source_correct"] * original["total"],
    }
    for label, ok in checks.items():
        if not ok:
            raise ValueError(f"Review the guide's {label} explanation before publishing")
    return dict(version=__version__, count=len(CHALLENGE), mixed=mixed, pure=pure,
                original=[original["source_correct"], original["total"]],
                easy=[easy["source_correct"], easy["total"]], prior=old_score,
                product=product, bestControl=best_control,
                sourceBytes=trial["source"]["size_bytes"], mixedBytes=trial["baseline"]["size_bytes"],
                shape=trial["variants"]["blk.0.ffn_gate.weight"]["source_tensor"]["shape"])


def build(output):
    data = verified_data()
    html = (TEMPLATE / "index.html").read_text(encoding="utf-8")
    for token, value in {
            "@@style@@": (TEMPLATE / "style.css").read_text(encoding="utf-8"),
            "@@colors@@": css_colors(),
            "@@code@@": (TEMPLATE / "guide.js").read_text(encoding="utf-8"),
            "@@evidence@@": json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c"),
    }.items():
        if html.count(token) != 1:
            raise ValueError(f"Missing or repeated template field {token}")
        html = html.replace(token, value)
    # Keep stable download paths while refreshing cached covers and handouts.
    edition = hashlib.sha256(html.encode("utf-8"))
    edition.update(COVER.read_bytes())
    html = html.replace("@@edition@@", edition.hexdigest()[:12])
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(html, encoding="utf-8")
    copyfile(COVER, output / COVER.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "guide")
    build(parser.parse_args().output)
