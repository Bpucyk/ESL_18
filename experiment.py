"""Run the full PyTorch, MyHDL and FPGA synthesis experiment."""

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import sys

import myhdl
import torch
from torch.nn.utils import prune

from pruning_fpga import hardware as hw
from pruning_fpga import model as ml
from pruning_fpga.results_report import write_report
from pruning_fpga.rtl_tools import export_variants, yosys_command


def tool(name):
    found = shutil.which(name)
    if found:
        return str(Path(found).resolve())
    suffix = ".exe" if os.name == "nt" else ""
    sibling = Path(sys.executable).with_name(name + suffix)
    return str(sibling) if sibling.is_file() else None


def export_hardware(quantized, layouts, directory, yosys, icarus):
    weight, bias, qinput, logits, input_scale, weight_scale = quantized
    weights, biases = weight.tolist(), bias.tolist()
    (directory / "quantization.json").write_text(json.dumps({
        "input_scale": input_scale, "weight_scale": weight_scale,
        "bias_scale": input_scale * weight_scale, "weight_int8": weights, "bias_int32": biases,
    }, indent=2) + "\n", encoding="utf-8")

    # Include zero and INT8 boundary vectors.
    edge = torch.tensor([
        [0] * hw.INPUTS, [-128] * hw.INPUTS, [127] * hw.INPUTS,
        [-128, 127] * (hw.INPUTS // 2),
    ], dtype=torch.int32)
    test_inputs = torch.cat((qinput[:24].to(torch.int32), edge))
    expected = torch.cat((logits[:24], edge @ weight.to(torch.int32).T + bias)).tolist()
    vectors = test_inputs.tolist()

    return export_variants(directory, weights, biases, vectors, expected, layouts, yosys, icarus)


@torch.no_grad()
def measure(model, initial_accuracy, level, method, features, labels, directory,
            layouts, yosys, icarus, bench_seconds):
    train_x, test_x = features
    directory.mkdir(parents=True, exist_ok=True)
    accuracy = ml.accuracy(model(test_x), labels)
    payload, tensor_bytes, file_bytes = ml.save_weights(model, directory, sparse=level != 0)
    sparse_predict = ml.sparse_inference(payload) if level else None
    if sparse_predict:
        torch.testing.assert_close(sparse_predict(test_x), model(test_x), rtol=1e-4, atol=5e-5)
    else:
        reloaded = ml.new_model()
        for layer, entry in zip((reloaded[0], reloaded[2]), payload.values(), strict=True):
            layer.weight.copy_(entry["weight"])
            layer.bias.copy_(entry["bias"])
        torch.testing.assert_close(reloaded(test_x), model(test_x))
    timings = ml.benchmark(model, sparse_predict, test_x, bench_seconds)
    quantized = ml.quantize_output(model, train_x, test_x)
    output_weights = model[2].weight
    total_weights = sum(layer.weight.numel() for layer in (model[0], model[2]))
    model_nonzero = sum(torch.count_nonzero(layer.weight).item() for layer in (model[0], model[2]))
    print(f"{directory.name}: accuracy FP32 {accuracy:.2f}%, {model_nonzero}/{total_weights} nonzero", flush=True)
    return {
        "variant": directory.name,
        "prune_pct": level,
        "method": method,
        "accuracy_after_pruning_pct": initial_accuracy,
        "accuracy_fp32_pct": accuracy,
        "accuracy_int8_fc_pct": ml.accuracy(quantized[3], labels),
        "nonzero_model_fp32": model_nonzero,
        "model_weights": total_weights,
        "nonzero_fc_fp32": torch.count_nonzero(output_weights).item(),
        "nonzero_fc_int8": torch.count_nonzero(quantized[0]).item(),
        "fc_weights": output_weights.numel(),
        "zero_model_fp32_pct": 100 * (1 - model_nonzero / total_weights),
        "zero_fc_int8_pct": 100 * (1 - torch.count_nonzero(quantized[0]).item() / output_weights.numel()),
        "active_hidden_units": torch.count_nonzero(torch.any(model[0].weight != 0, dim=1)).item(),
        "model_tensor_bytes": tensor_bytes,
        "model_file_bytes": file_bytes,
        "cpu": timings,
        "rtl": export_hardware(quantized, layouts, directory, yosys, icarus),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, default=Path("data/mnist"),
                        help="Directory containing MNIST IDX files, or the official mnist.npz archive.")
    parser.add_argument("--pruning", nargs="+", type=int, default=[80, 85, 90], metavar="PERCENT")
    parser.add_argument("--skip-structured", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--finetune-epochs", type=int, default=3)
    parser.add_argument("--bench-seconds", type=float, default=0.3)
    parser.add_argument("--skip-synthesis", action="store_true")
    parser.add_argument("--rtl-check", action="store_true", help="Verify generated Verilog using Icarus.")
    args = parser.parse_args()
    if len(set(args.pruning)) != len(args.pruning) or any(not 1 <= level <= 100 for level in args.pruning):
        parser.error("--pruning requires distinct integers between 1 and 100.")
    if args.epochs < 1 or args.finetune_epochs < 0 or not 0 < args.bench_seconds < float("inf"):
        parser.error("Invalid training or benchmark duration.")

    yosys = None if args.skip_synthesis else yosys_command()
    if not args.skip_synthesis and not yosys:
        parser.error("Install Yosys or yowasp-yosys, or use --skip-synthesis.")
    icarus = (tool("iverilog"), tool("vvp")) if args.rtl_check else None
    if icarus and not all(icarus):
        parser.error("--rtl-check requires iverilog and vvp on PATH.")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    train_x, train_y, test_x, test_y = ml.load_mnist(args.data)
    baseline = ml.new_model()
    ml.train(baseline, train_x, train_y, args.epochs, lr=0.004, seed=args.seed)
    measurements = []
    with torch.no_grad():
        baseline_accuracy = ml.accuracy(baseline(test_x), test_y)
    levels = sorted(args.pruning)
    variants = [("base", 0, "baseline"), *((f"p{level}", level, "unstructured") for level in levels)]
    if not args.skip_structured:
        variants.append((f"s{levels[-1]}", levels[-1], "structured"))
    for name, level, method in variants:
        directory = args.out / name
        model, initial_accuracy = baseline, baseline_accuracy
        layouts = ("dense",)
        if level:
            print(f"Pruning {name} ({method}): {level}%", flush=True)
            model, masks = ml.apply_pruning(baseline, level / 100, structured=method == "structured")
            with torch.no_grad():
                initial_accuracy = ml.accuracy(model(test_x), test_y)
            ml.train(model, train_x, train_y, args.finetune_epochs, lr=0.001, seed=args.seed)
            for layer, component in masks:
                mask = getattr(layer, f"{component}_mask")
                prune.remove(layer, component)
                assert torch.count_nonzero(getattr(layer, component)[mask == 0]).item() == 0
            layouts = ("dense", "csr")
            if level == levels[-1]:
                layouts += ("csr2_fixed", "csr2_balanced")
        measurements.append(measure(model, initial_accuracy, level, method, (train_x, test_x), test_y,
                                    directory, layouts, yosys, icarus, args.bench_seconds))

    settings = {
        "dataset": "MNIST", "architecture": [ml.IMAGE_PIXELS, ml.HIDDEN, ml.CLASSES],
        "seed": args.seed, "epochs": args.epochs, "finetune_epochs": args.finetune_epochs,
        "train_samples": len(train_x), "test_samples": len(test_x), "python": platform.python_version(),
        "torch": str(torch.__version__), "myhdl": myhdl.__version__,
        "platform": platform.platform(), "processor": platform.processor(),
        "torch_cpu_threads": torch.get_num_threads(), "benchmark_min_seconds": args.bench_seconds,
    }
    write_report(args.out, settings, measurements)
    print(f"Report: {args.out / 'wyniki.md'}", flush=True)


if __name__ == "__main__":
    main()
