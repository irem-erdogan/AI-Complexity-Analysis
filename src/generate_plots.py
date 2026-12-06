import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 9.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

MODEL_ORDER = ["MLP", "SmallCNN", "MediumCNN", "DeepCNN"]
COLORS = {
    "MLP": "#4E79A7",
    "SmallCNN": "#59A14F",
    "MediumCNN": "#F28E2B",
    "DeepCNN": "#E15759",
}
MARKERS = {
    "MLP": "o",
    "SmallCNN": "s",
    "MediumCNN": "^",
    "DeepCNN": "D",
}


def format_hw_label(folder_name: str, device: str, custom_map: dict) -> str:
    if folder_name in custom_map:
        return custom_map[folder_name]
    if "285H" in folder_name:
        return f"Intel Core Ultra 9 285H ({device.upper()})"
    clean = folder_name.replace("HW1_", "").replace("HW2_", "").replace("_", " ")
    return f"{clean} ({device.upper()})"


def plot_scaling_curves(df: pd.DataFrame, out_dir: Path, hw_label: str):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    panels = [
        ("acc_mean", "acc_std", "Test Accuracy (%)", 100.0,
         "(a) Test Accuracy vs. Data Scale"),
        ("train_time_mean", "train_time_std", "Training Time (s)", 1.0,
         "(b) Training Time vs. Data Scale"),
        ("train_energy_mean", "train_energy_std", "Training Energy (kJ)", 0.001,
         "(c) Energy Consumption vs. Data Scale"),
        ("train_ram_mean", "train_ram_std", "Peak RAM Usage (MB)", 1.0,
         "(d) Peak Memory Footprint vs. Data Scale"),
    ]

    for ax, (mean_col, std_col, ylabel, scale, title) in zip(axes.flat, panels):
        for model in MODEL_ORDER:
            sub = df[df["model"] == model].sort_values("data_fraction")
            x = sub["data_fraction"] * 100
            y = sub[mean_col] * scale
            err = sub[std_col] * scale
            ax.errorbar(
                x, y, yerr=err, label=model, color=COLORS[model],
                marker=MARKERS[model], linewidth=2, markersize=6, capsize=4
            )
        ax.set_xlabel("Training Dataset Fraction (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks([20, 40, 60, 80, 100])
        ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle(f"Data Scaling Analysis — {hw_label}", fontsize=14,
                 fontweight="bold", y=0.99)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_data_scaling.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_pareto_tradeoff(df: pd.DataFrame, out_dir: Path, hw_label: str):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for model in MODEL_ORDER:
        sub = df[df["model"] == model].sort_values("data_fraction")
        x = sub["train_energy_mean"] / 1000.0
        y = sub["acc_mean"] * 100.0
        lbl = f"{model} ({int(sub['parameters'].iloc[0]):,} params)"
        ax.plot(x, y, label=lbl, color=COLORS[model],
                marker=MARKERS[model], linewidth=2, markersize=7)
        for _, row in sub.iterrows():
            pct = int(row["data_fraction"] * 100)
            ax.annotate(
                f"{pct}%",
                (row["train_energy_mean"] / 1000.0, row["acc_mean"] * 100.0),
                textcoords="offset points", xytext=(5, 4),
                fontsize=8, color=COLORS[model]
            )

    ax.set_xlabel("Total Training Energy (kJ)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title(f"Accuracy–Energy Pareto Trade-off — {hw_label}",
                 fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_accuracy_energy_tradeoff.{ext}",
                    bbox_inches="tight")
    plt.close(fig)


def plot_train_vs_inference(df: pd.DataFrame, out_dir: Path, hw_label: str):
    sub = df[df["data_fraction"] == 1.0].copy()
    sub["model"] = pd.Categorical(sub["model"], categories=MODEL_ORDER, ordered=True)
    sub = sub.sort_values("model")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    x = np.arange(len(MODEL_ORDER))
    bar_colors = [COLORS[m] for m in MODEL_ORDER]

    bars1 = ax1.bar(
        x, sub["train_energy_mean"] / 1000.0,
        yerr=sub["train_energy_std"] / 1000.0,
        color=bar_colors, capsize=5, edgecolor="black", linewidth=0.7
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(MODEL_ORDER)
    ax1.set_ylabel("Training Energy (kJ)")
    ax1.set_title("(a) Training Energy at 100% Data (10 Epochs)", fontweight="bold")
    for bar in bars1:
        h = bar.get_height()
        ax1.annotate(f"{h:.2f} kJ", (bar.get_x() + bar.get_width() / 2, h),
                     ha="center", va="bottom", xytext=(0, 4),
                     textcoords="offset points", fontsize=9)

    bars2 = ax2.bar(
        x, sub["inf_energy_mean"],
        yerr=sub["inf_energy_std"],
        color=bar_colors, capsize=5, edgecolor="black", linewidth=0.7
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(MODEL_ORDER)
    ax2.set_ylabel("Inference Energy (J / 10k Images)")
    ax2.set_title("(b) Test-Set Inference Energy", fontweight="bold")
    for bar in bars2:
        h = bar.get_height()
        ax2.annotate(f"{h:.1f} J", (bar.get_x() + bar.get_width() / 2, h),
                     ha="center", va="bottom", xytext=(0, 4),
                     textcoords="offset points", fontsize=9)

    fig.suptitle(f"Training vs. Inference Energy Cost — {hw_label}",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_train_vs_inference_energy.{ext}",
                    bbox_inches="tight")
    plt.close(fig)


def plot_efficiency_score(df: pd.DataFrame, out_dir: Path, hw_label: str):
    sub = df[df["data_fraction"] == 1.0].copy()
    sub["model"] = pd.Categorical(sub["model"], categories=MODEL_ORDER, ordered=True)
    sub = sub.sort_values("model")
    eff = (sub["acc_mean"] * 100.0) / (sub["train_energy_mean"] / 1000.0)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(MODEL_ORDER, eff, color=[COLORS[m] for m in MODEL_ORDER],
                  edgecolor="black", linewidth=0.7)
    ax.set_ylabel("Energy Efficiency (Accuracy % / kJ)")
    ax.set_title(f"Energy Efficiency Ratio (100% Data) — {hw_label}",
                 fontweight="bold")
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                     ha="center", va="bottom", xytext=(0, 4),
                     textcoords="offset points", fontsize=10, fontweight="bold")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig4_energy_efficiency.{ext}", bbox_inches="tight")
    plt.close(fig)


def generate_latex_table(df: pd.DataFrame, out_file: Path, hw_label: str):
    sub = df[df["data_fraction"] == 1.0].copy()
    sub["model"] = pd.Categorical(sub["model"], categories=MODEL_ORDER, ordered=True)
    sub = sub.sort_values("model")

    lines = [
        "% Auto-generated LaTeX Table",
        "\\begin{table*}[htbp]",
        "\\centering",
        f"\\caption{{Empirical Profile on {hw_label} (100\\% CIFAR-10, Mean $\\pm$ Std)}}",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Params} & \\textbf{Acc (\\%)} & "
        "\\textbf{F1 (\\%)} & \\textbf{Time (s)} & \\textbf{Energy (kJ)} & "
        "\\textbf{RAM (MB)} & \\textbf{Inf (J)} \\\\",
        "\\midrule",
    ]
    for _, r in sub.iterrows():
        lines.append(
            f"{r['model']} & {int(r['parameters']):,} & "
            f"{r['acc_mean']*100:.2f} $\\pm$ {r['acc_std']*100:.2f} & "
            f"{r['f1_mean']*100:.2f} $\\pm$ {r['f1_std']*100:.2f} & "
            f"{r['train_time_mean']:.1f} $\\pm$ {r['train_time_std']:.1f} & "
            f"{r['train_energy_mean']/1000:.2f} $\\pm$ {r['train_energy_std']/1000:.2f} & "
            f"{r['train_ram_mean']:.1f} $\\pm$ {r['train_ram_std']:.1f} & "
            f"{r['inf_energy_mean']:.1f} $\\pm$ {r['inf_energy_std']:.1f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    out_file.write_text("\n".join(lines), encoding="utf-8")


def plot_cross_hardware(hw_datasets: list, out_dir: Path):
    """Generates side-by-side comparison plots across multiple hardware runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hw1_label, df1 = hw_datasets[0]
    hw2_label, df2 = hw_datasets[1]

    # 1. 100% Data Side-by-Side Comparison (Time, Energy, Inf Time, Efficiency)
    s1 = df1[df1["data_fraction"] == 1.0].set_index("model").loc[MODEL_ORDER]
    s2 = df2[df2["data_fraction"] == 1.0].set_index("model").loc[MODEL_ORDER]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    x = np.arange(len(MODEL_ORDER))
    w = 0.36

    specs = [
        (axes[0, 0], s1["train_time_mean"], s2["train_time_mean"],
         "Training Time (s)", "(a) Training Time at 100% Data (s)"),
        (axes[0, 1], s1["train_energy_mean"] / 1000.0, s2["train_energy_mean"] / 1000.0,
         "Training Energy (kJ)", "(b) Training Energy at 100% Data (kJ)"),
        (axes[1, 0], s1["inf_time_mean"], s2["inf_time_mean"],
         "Inference Time (s / 10k)", "(c) Test-Set Inference Latency (s)"),
        (axes[1, 1],
         (s1["acc_mean"] * 100.0) / (s1["train_energy_mean"] / 1000.0),
         (s2["acc_mean"] * 100.0) / (s2["train_energy_mean"] / 1000.0),
         "Efficiency (Acc % / kJ)", "(d) Energy Efficiency Ratio (Acc % / kJ)"),
    ]

    for ax, v1, v2, ylabel, title in specs:
        b1 = ax.bar(x - w / 2, v1, width=w, label=hw1_label, color="#2B5C8F", edgecolor="black")
        b2 = ax.bar(x + w / 2, v2, width=w, label=hw2_label, color="#D95F02", edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels(MODEL_ORDER)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.legend(frameon=True, facecolor="white")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", xytext=(0, 3),
                        textcoords="offset points", fontsize=8)

    fig.suptitle(f"Cross-Hardware Comparison: {hw1_label} vs. {hw2_label}",
                 fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"comp1_cross_hardware_bars.{ext}", bbox_inches="tight")
    plt.close(fig)

    # 2. Scaling Comparison (Train Time & Train Energy vs Data Fraction)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    for model in MODEL_ORDER:
        m1 = df1[df1["model"] == model].sort_values("data_fraction")
        m2 = df2[df2["model"] == model].sort_values("data_fraction")
        ax1.plot(m1["data_fraction"] * 100, m1["train_time_mean"],
                 color=COLORS[model], marker=MARKERS[model], linestyle="-",
                 linewidth=2, label=f"{model} (HW1)")
        ax1.plot(m2["data_fraction"] * 100, m2["train_time_mean"],
                 color=COLORS[model], marker=MARKERS[model], linestyle="--",
                 linewidth=2, alpha=0.8, label=f"{model} (HW2)")

        ax2.plot(m1["data_fraction"] * 100, m1["train_energy_mean"] / 1000.0,
                 color=COLORS[model], marker=MARKERS[model], linestyle="-",
                 linewidth=2, label=f"{model} (HW1)")
        ax2.plot(m2["data_fraction"] * 100, m2["train_energy_mean"] / 1000.0,
                 color=COLORS[model], marker=MARKERS[model], linestyle="--",
                 linewidth=2, alpha=0.8, label=f"{model} (HW2)")

    for ax, yl, ttl in [
        (ax1, "Training Time (s)", "(a) Training Time Scaling (Solid=HW1, Dashed=HW2)"),
        (ax2, "Training Energy (kJ)", "(b) Energy Scaling (Solid=HW1, Dashed=HW2)"),
    ]:
        ax.set_xlabel("Training Dataset Fraction (%)")
        ax.set_ylabel(yl)
        ax.set_title(ttl, fontweight="bold")
        ax.set_xticks([20, 40, 60, 80, 100])
        ax.legend(ncol=2, fontsize=8, frameon=True, facecolor="white")

    fig.suptitle(f"Scaling Trajectory: {hw1_label} vs. {hw2_label}",
                 fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"comp2_scaling_comparison.{ext}", bbox_inches="tight")
    plt.close(fig)

    # 3. Combined LaTeX Table
    lines = [
        "% Auto-generated Cross-Hardware Comparison LaTeX Table",
        "\\begin{table*}[htbp]",
        "\\centering",
        f"\\caption{{Cross-Hardware Comparison at 100\\% CIFAR-10: {hw1_label} vs. {hw2_label}}}",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Hardware} & \\textbf{Acc (\\%)} & "
        "\\textbf{Train Time (s)} & \\textbf{Train Energy (kJ)} & "
        "\\textbf{Inf Time (s)} & \\textbf{Inf Energy (J)} \\\\",
        "\\midrule",
    ]
    for model in MODEL_ORDER:
        for lbl, d in [(hw1_label, s1), (hw2_label, s2)]:
            r = d.loc[model]
            lines.append(
                f"{model} & {lbl} & {r['acc_mean']*100:.2f} & "
                f"{r['train_time_mean']:.1f} & {r['train_energy_mean']/1000:.2f} & "
                f"{r['inf_time_mean']:.2f} & {r['inf_energy_mean']:.1f} \\\\"
            )
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.extend(["\\end{tabular}", "\\end{table*}"])
    (out_dir / "comparison_table.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Generate all single and cross-hardware plots.")
    parser.add_argument("--results_root", type=str, default="results",
                        help="Root directory containing hardware result folders")
    parser.add_argument("--hw1_label", type=str, default="", help="Optional custom label for HW1")
    parser.add_argument("--hw2_label", type=str, default="", help="Optional custom label for HW2")
    args = parser.parse_args()

    root = Path(args.results_root)
    summary_files = sorted(root.glob("*/summary_mean_std.csv"))
    if not summary_files:
        raise FileNotFoundError(f"No summary_mean_std.csv found under '{root}'.")

    custom_map = {}
    hw_datasets = []

    for idx, csv_path in enumerate(summary_files):
        res_dir = csv_path.parent
        df = pd.read_csv(csv_path)
        device = str(df["device"].iloc[0])
        if idx == 0 and args.hw1_label:
            custom_map[res_dir.name] = args.hw1_label
        elif idx == 1 and args.hw2_label:
            custom_map[res_dir.name] = args.hw2_label

        hw_label = format_hw_label(res_dir.name, device, custom_map)
        plots_dir = res_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        plot_scaling_curves(df, plots_dir, hw_label)
        plot_pareto_tradeoff(df, plots_dir, hw_label)
        plot_train_vs_inference(df, plots_dir, hw_label)
        plot_efficiency_score(df, plots_dir, hw_label)
        generate_latex_table(df, res_dir / "tables.tex", hw_label)
        print(f"[OK] Generated 4 plots + tables.tex for {hw_label} -> '{plots_dir}'")
        hw_datasets.append((hw_label, df))

    if len(hw_datasets) >= 2:
        comp_dir = root / "comparison"
        plot_cross_hardware(hw_datasets, comp_dir)
        print(f"[OK] Generated cross-hardware comparison plots + table -> '{comp_dir}'")


if __name__ == "__main__":
    main()