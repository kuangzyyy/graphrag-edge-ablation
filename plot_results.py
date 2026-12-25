"""Generate the paper's second-hop information-gain chart from summary.json."""

import argparse
import json
import math
from pathlib import Path


def negative_gain_chart(summary):
    """Return a LaTeX picture with bars for the BM25 and IG-del edge rates."""
    groups = (
        ("BM25", 27, "black!44"),
        ("IG-del", 17, "blue!55!black"),
    )
    rates = {
        name: summary["methods"][name]["by_hop"][1]["ig_negative"]
        for name, _, _ in groups
    }
    if any(not 0 <= rate <= 1 for rate in rates.values()):
        raise ValueError("Negative-gain rates must be between 0 and 1")

    axis_left = 47
    axis_width = 80
    axis_max = max(0.5, math.ceil(4 * max(rates.values())) / 4)
    lines = [
        r"\setlength{\unitlength}{0.8mm}",
        r"\begin{picture}(151,38)",
        r"\color{black!55}",
        rf"\put({axis_left},8){{\line(1,0){{{axis_width}}}}}",
        rf"\put({axis_left},8){{\line(0,1){{24}}}}",
    ]
    for fraction in (0, 0.5, 1):
        x = axis_left + fraction * axis_width
        value = 100 * fraction * axis_max
        lines.append(rf"\put({x:g},7){{\line(0,1){{2}}}}")
        lines.append(rf"\put({x:g},3){{\makebox(0,0){{{value:g}\%}}}}")

    lines.append(r"\color{black}")
    for name, y, color in groups:
        width = axis_width * rates[name] / axis_max
        value = 100 * rates[name]
        lines.extend([
            rf"\put({axis_left - 5},{y}){{\makebox(0,0)[r]{{{name}}}}}",
            rf"\put({axis_left},{y - 2}){{\color{{{color}}}\rule{{{width:.4f}\unitlength}}{{4\unitlength}}}}",
            rf"\put({axis_left + width + 2:.4f},{y}){{\makebox(0,0)[l]{{{value:.2f}\%}}}}",
        ])
    lines.append(r"\end{picture}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Path to run.py's summary.json")
    parser.add_argument("--out", type=Path, default=Path("negative_gain.tex"))
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(negative_gain_chart(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
