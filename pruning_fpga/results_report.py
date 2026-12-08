"""Render results as a Markdown report, CSV files and a PNG chart."""

import csv
from importlib.util import find_spec
import json


LAYOUTS = {
    "dense": "Gęsta",
    "csr": "CSR, 1 MAC",
    "csr2_fixed": "CSR, 2 MAC, stałe",
    "csr2_balanced": "CSR, 2 MAC, równoważone",
}


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(path, models):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, panels = plt.subplots(2, 2, figsize=(11, 7.3), layout="constrained")
    labels = [model["variant"] for model in models]
    indices = list(range(len(models)))
    blue, green, orange = "#244f82", "#148378", "#b85423"
    ax = panels[0, 0]
    series = [
        ("accuracy_after_pruning_pct", "Po przycięciu", orange, "^", "--"),
        ("accuracy_fp32_pct", "Po dostrojeniu, FP32", blue, "o", "-"),
        ("accuracy_int8_fc_pct", "Końcowa FC w INT8", green, "x", ":"),
    ]
    for key, label, color, marker, style in series:
        ax.plot(indices, [model[key] for model in models], label=label, color=color,
                marker=marker, linestyle=style)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set(title="Trafność klasyfikacji", ylim=(0, 104))
    ax.legend(loc="lower left", frameon=False)

    ax = panels[0, 1]
    size = [model["model_file_bytes"] / 1024 for model in models]
    bars = ax.bar(indices, size, color=[blue] + [green] * (len(models) - 1), width=0.55)
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set(title="Rozmiar model.pt", ylabel="KiB", ylim=(0, max(size) * 1.18))

    for ax, key, title, label in (
        (panels[1, 0], "cycles", "Latencja warstwy końcowej", "Cykle / wektor"),
        (panels[1, 1], "lut", "Logika warstwy końcowej po syntezie", "Komórki LUT1–LUT6"),
    ):
        maximum = 0
        series = zip(LAYOUTS, (-0.30, -0.10, 0.10, 0.30), (blue, green, orange, "#684f97"))
        for layout, offset, color in series:
            values = [(index, rtl[key]) for index, model in enumerate(models)
                      for rtl in model["rtl"] if rtl["layout"] == layout and key in rtl]
            if values:
                bars = ax.bar([i + offset for i, _ in values], [value for _, value in values],
                              width=0.18, label=LAYOUTS[layout], color=color)
                ax.bar_label(bars, padding=2, fontsize=7, rotation=90)
                maximum = max(maximum, max(value for _, value in values))
        ax.set(title=title, ylabel=label)
        if maximum:
            ax.set_ylim(0, maximum * 1.31)
            ax.legend(loc="upper right", frameon=False)
        else:
            ax.text(0.5, 0.5, "Synteza pominięta", ha="center", transform=ax.transAxes)

    for ax in panels.flat:
        ax.set_xticks(indices, labels)
        ax.set_xlabel("Wariant modelu")
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def markdown(settings, models, include_plot):
    lines = [
        "# Wyniki eksperymentu", "",
        f"Ziarno {settings['seed']}, {settings['train_samples']} próbek uczących i "
        f"{settings['test_samples']} testowych. Bazowy trening trwał {settings['epochs']} epok, "
        f"a dostrajanie {settings['finetune_epochs']} epok. PyTorch {settings['torch']}, "
        f"MyHDL {settings['myhdl']}, Python {settings['python']}.", "",
        "## PyTorch i kwantyzacja warstwy końcowej", "",
        "| Wariant | Cel | Zera FP32 w sieci | Zera INT8 w FC | Tuż po cięciu | Dostrojony FP32 | Ostatnia FC INT8 | Plik [B] |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in models:
        lines.append(
            f"| {model['variant']} | {model['prune_pct']}% | {model['zero_model_fp32_pct']:.2f}% | "
            f"{model['zero_fc_int8_pct']:.2f}% | {model['accuracy_after_pruning_pct']:.2f}% | "
            f"{model['accuracy_fp32_pct']:.2f}% | {model['accuracy_int8_fc_pct']:.2f}% | "
            f"{model['model_file_bytes']} |"
        )

    lines.extend([
        "", "## Czas inferencji całej sieci na CPU", "",
        "Mediany w µs dla pojedynczego wywołania. Pomiar FP32 na jednym wątku PyTorch, "
        "z już załadowanymi wagami. Czas dla partii 128 dotyczy 128 przykładów łącznie.", "",
        "| Wariant | Gęsta, 1 | CSR, 1 | Gęsta, 128 | CSR, 128 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for model in models:
        timings = {(row["batch"], row["layout"]): f"{row['median_us']:.2f}" for row in model["cpu"]}
        times = [timings.get((batch, layout), "—") for batch in (1, 128) for layout in ("dense", "csr")]
        lines.append(f"| {model['variant']} | " + " | ".join(times) + " |")

    lines.extend([
        "", "## Symulacja i synteza warstwy 128 → 10", "",
        "Cykle obejmują odbiór 128 aktywacji i emisję dziesiątego wyniku przy ciągłym podawaniu wejścia. "
        "Bity obejmują współczynniki oraz indeksy CSR. LUT liczy komórki LUT1–LUT6. "
        "Rozproszoną pamięć RAM podano jako osobne komórki.", "",
        "| Wariant | Format | MAC / wektor | Cykle / wektor | Cykle obliczeń na tor | Bity | LUT | FF | DSP | BRAM | RAM rozpr. |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for model in models:
        for row in model["rtl"]:
            layout = LAYOUTS[row["layout"]]
            resources = " | ".join(str(row.get(key, "—")) for key in ("lut", "ff", "dsp", "bram", "distributed_ram"))
            lines.append(f"| {model['variant']} | {layout} | {row['macs']} | {row['cycles']} | "
                         f"{row['cycles_per_bank']} | {row['coefficient_bits']} | {resources} |")
    verified = models[0]["rtl"][0]
    verification = "MyHDL oraz Verilogu w Icarus Verilog" if verified["verilog_verified"] else "MyHDL"
    lines.extend(["", f"Każdy wariant przeszedł symulację {verification} z "
                  f"{verified['vectors_verified']} wektorami i porównaniem bitowym do referencji INT32."])
    if "yosys" in verified:
        lines.extend(["", "Mapowanie logiki wykonano dla rodziny Xilinx 7 Series bez buforów I/O i zegara. "
                      "Komórki po syntezie opisują zajętość logiki. Do wyznaczenia częstotliwości "
                      "i czasu w sekundach potrzebna jest implementacja dla konkretnego układu."])
    if include_plot:
        lines.extend(["", "![Porównanie trafności, rozmiaru modelu, cykli i LUT](porownanie.png)"])
    lines.append("")
    return "\n".join(lines)


def write_report(directory, settings, models):
    (directory / "metrics.json").write_text(
        json.dumps({"settings": settings, "models": models}, indent=2) + "\n", encoding="utf-8",
    )
    write_csv(directory / "models.csv", [
        {key: value for key, value in model.items() if key not in {"rtl", "cpu"}} for model in models
    ])
    for group in ("cpu", "rtl"):
        write_csv(directory / f"{group}.csv", [
            {"variant": model["variant"], "prune_pct": model["prune_pct"], **row}
            for model in models for row in model[group]
        ])
    include_plot = find_spec("matplotlib") is not None
    if include_plot:
        plot(directory / "porownanie.png", models)
    (directory / "wyniki.md").write_text(markdown(settings, models, include_plot), encoding="utf-8")
