"""Exercise the four RTL layouts with a reproducible INT8 test matrix."""

import argparse
import json
from pathlib import Path
import random
import shutil

from pruning_fpga.hardware import INPUTS, OUTPUTS
from pruning_fpga.rtl_tools import export_variants, yosys_command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results_rtl_demo"))
    parser.add_argument("--skip-synthesis", action="store_true")
    parser.add_argument("--rtl-check", action="store_true")
    args = parser.parse_args()
    yosys = None if args.skip_synthesis else yosys_command()
    if yosys is None and not args.skip_synthesis:
        parser.error("Install Yosys or pass --skip-synthesis.")
    icarus = (shutil.which("iverilog"), shutil.which("vvp")) if args.rtl_check else None
    if icarus and not all(icarus):
        parser.error("--rtl-check requires iverilog and vvp on PATH.")

    rng = random.Random(42)
    counts = [95, 45, 26, 14, 5, 4, 3, 2, 1, 0]
    weights = []
    for count in counts:
        row = [0] * INPUTS
        for index in rng.sample(range(INPUTS), count):
            row[index] = rng.choice((-127, -43, -5, 7, 60, 127))
        weights.append(row)
    biases = [rng.randint(-1000, 1000) for _ in range(OUTPUTS)]
    vectors = [[rng.randrange(-128, 128) for _ in range(INPUTS)] for _ in range(24)]
    vectors += [[0] * INPUTS, [-128] * INPUTS, [127] * INPUTS, [-128, 127] * (INPUTS // 2)]
    expected = [[bias + sum(x * w for x, w in zip(vector, row, strict=True))
                 for row, bias in zip(weights, biases, strict=True)] for vector in vectors]
    rows = export_variants(args.out, weights, biases, vectors, expected,
                           ("dense", "csr", "csr2_fixed", "csr2_balanced"), yosys, icarus)
    report = {"data": "synthetic INT8 test fixture, not MNIST", "nnz_by_row": counts, "rtl": rows}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
