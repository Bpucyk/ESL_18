"""Export a quantized final layer and collect simulation and synthesis metrics."""

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from pruning_fpga import hardware as hw


def yosys_command():
    native = shutil.which("yosys")
    if native:
        return [native]
    if importlib.util.find_spec("yowasp_yosys") is not None:
        return [sys.executable, "-c", "from yowasp_yosys import _run_yosys_argv; _run_yosys_argv()"]
    return None


def synthesize(yosys, directory, top):
    script = (
        f"read_verilog -noautowire {top}.v; "
        f"synth_xilinx -family xc7 -top {top} -noiopad -noclkbuf; "
        "check -assert; tee -o synthesis.json stat -json -tech xilinx"
    )
    with (directory / "synthesis.log").open("w", encoding="utf-8") as log:
        subprocess.run([*yosys, "-Q", "-T", "-p", script], cwd=directory, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    report = json.loads((directory / "synthesis.json").read_text(encoding="utf-8"))
    cells = report["design"]["num_cells_by_type"]
    return {
        "lut": sum(cells.get(f"LUT{size}", 0) for size in range(1, 7)),
        "ff": sum(count for name, count in cells.items() if name.startswith("FD")),
        "dsp": cells.get("DSP48E1", 0),
        "bram": sum(count for name, count in cells.items() if name.startswith("RAMB")),
        "distributed_ram": sum(
            count for name, count in cells.items() if name.startswith("RAM") and not name.startswith("RAMB")
        ),
        "yosys": report["creator"],
    }


def export_variants(directory, weights, biases, vectors, expected, layouts, yosys=None, icarus=None):
    measured = []
    for layout in layouts:
        if layout.startswith("csr2_"):
            data = hw.parallel_coefficients(weights, biases, balanced=layout == "csr2_balanced")
        else:
            data = hw.coefficients(weights, biases, sparse=layout == "csr")
        top = f"fc_{layout}"
        rtl_dir = Path(directory) / top
        rtl_dir.mkdir(parents=True, exist_ok=True)
        cycles = hw.simulate(data, vectors, expected)
        hw.convert(data, rtl_dir, top)
        hw.write_test_vectors(rtl_dir, vectors, expected)
        if icarus:
            hw.verify_verilog(rtl_dir, top, len(vectors), cycles, *icarus)
        banks = data.banks if isinstance(data, hw.ParallelCoefficients) else (data,)
        row = {
            "layout": layout, "mac_units": len(banks), "cycles": cycles, "macs": data.macs,
            "coefficient_bits": data.bits, "vectors_verified": len(vectors),
            "verilog_verified": bool(icarus),
            "cycles_per_bank": "/".join(str(bank.cycles - hw.INPUTS) for bank in banks),
        }
        if isinstance(data, hw.ParallelCoefficients):
            row["rows_per_bank"] = " | ".join(",".join(map(str, group)) for group in data.classes)
        if yosys:
            row.update(synthesize(yosys, rtl_dir, top))
        print(f"  {layout}: {cycles} cycles, {data.bits} coefficient bits", flush=True)
        measured.append(row)
    return measured
