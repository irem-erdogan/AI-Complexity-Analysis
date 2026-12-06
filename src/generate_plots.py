import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Akademik yayın (IEEE / ACM) tarzı grafik ayarları
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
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


def plot_scaling_curves(df: pd.DataFrame, out_dir: Path, hw_label: str):
    """Şekil 1: Veri Ölçeğine Göre Doğruluk, Eğitim Süresi, Enerji ve Peak RAM (2x2 Panel)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    panels = [
        ("acc_mean", "acc_std", "Test Doğruluğu (Accuracy)", 100.0, "(a) Veri Ölçeğine Göre Doğruluk (%)"),
        ("train_time_mean", "train_time_std", "Eğitim Süresi (Saniye)", 1.0, "(b) Veri Ölçeğine Göre Eğitim Süresi (sn)"),
        ("train_energy_mean", "train_energy_std", "Eğitim Enerjisi (kJ)", 0.001, "(c) Veri Ölçeğine Göre Enerji Tüketimi (kJ)"),
        ("train_ram_mean", "train_ram_std", "Maksimum Bellek / Peak RAM (MB)", 1.0, "(d) Veri Ölçeğine Göre Bellek Kullanımı (MB)"),
    ]

    for ax, (mean_col, std_col, ylabel, scale, title) in zip(axes.flat, panels):
        for model in MODEL_ORDER:
            sub = df[df["model"] == model].sort_values("data_fraction")
            x = sub["data_fraction"] * 100
            y = sub[mean_col] * scale
            err = sub[std_col] * scale
            ax.errorbar(
                x, y, yerr=err,
                label=model,
                color=COLORS[model],
                marker=MARKERS[model],
                linewidth=2,
                markersize=6,
                capsize=4,
            )
        ax.set_xlabel("Eğitim Verisi Oranı (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks([20, 40, 60, 80, 100])
        ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle(f"Veri Ölçekleme Analizi — {hw_label}", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_data_scaling.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_pareto_tradeoff(df: pd.DataFrame, out_dir: Path, hw_label: str):
    """Şekil 2: Doğruluk vs. Enerji Tüketimi (Pareto Ödünleşimi - %100 Veri ve Tüm Ölçekler)."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    for model in MODEL_ORDER:
        sub = df[df["model"] == model].sort_values("data_fraction")
        x = sub["train_energy_mean"] / 1000.0  # kJ
        y = sub["acc_mean"] * 100.0
        ax.plot(
            x, y,
            label=f"{model} ({sub['parameters'].iloc[0]:,} param)",
            color=COLORS[model],
            marker=MARKERS[model],
            linewidth=2,
            markersize=7,
        )
        for _, row in sub.iterrows():
            frac_pct = int(row["data_fraction"] * 100)
            ax.annotate(
                f"%{frac_pct}",
                (row["train_energy_mean"] / 1000.0, row["acc_mean"] * 100.0),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
                color=COLORS[model],
            )

    ax.set_xlabel("Toplam Eğitim Enerjisi (kJ)")
    ax.set_ylabel("Test Doğruluğu (%)")
    ax.set_title(f"Doğruluk – Enerji Ödünleşim Eğrisi (Trade-off) — {hw_label}", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_accuracy_energy_tradeoff.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_train_vs_inference(df: pd.DataFrame, out_dir: Path, hw_label: str):
    """Şekil 3: %100 Veride Eğitim vs. Çıkarım (Inference) Enerji ve Süre Karşılaştırması."""
    sub = df[df["data_fraction"] == 1.0].copy()
    sub["model"] = pd.Categorical(sub["model"], categories=MODEL_ORDER, ordered=True)
    sub = sub.sort_values("model")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    x = np.arange(len(MODEL_ORDER))
    bar_colors = [COLORS[m] for m in MODEL_ORDER]

    # Sol: Eğitim Enerjisi (kJ)
    bars1 = ax1.bar(
        x, sub["train_energy_mean"] / 1000.0,
        yerr=sub["train_energy_std"] / 1000.0,
        color=bar_colors, capsize=5, edgecolor="black", linewidth=0.7
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(MODEL_ORDER)
    ax1.set_ylabel("Eğitim Enerjisi (kJ)")
    ax1.set_title("(a) %100 Veride Eğitim Enerjisi (10 Epoch)", fontweight="bold")
    for bar in bars1:
        h = bar.get_height()
        ax1.annotate(f"{h:.2f} kJ", (bar.get_x() + bar.get_width() / 2, h),
                     ha="center", va="bottom", xytext=(0, 4), textcoords="offset points", fontsize=9)

    # Sağ: Çıkarım Enerjisi (Joule - 10.000 test görüntüsü)
    bars2 = ax2.bar(
        x, sub["inf_energy_mean"],
        yerr=sub["inf_energy_std"],
        color=bar_colors, capsize=5, edgecolor="black", linewidth=0.7
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(MODEL_ORDER)
    ax2.set_ylabel("Çıkarım Enerjisi (Joule / 10K Görüntü)")
    ax2.set_title("(b) Test Seti Çıkarım (Inference) Enerjisi", fontweight="bold")
    for bar in bars2:
        h = bar.get_height()
        ax2.annotate(f"{h:.1f} J", (bar.get_x() + bar.get_width() / 2, h),
                     ha="center", va="bottom", xytext=(0, 4), textcoords="offset points", fontsize=9)

    fig.suptitle(f"Eğitim ve Çıkarım Enerji Maliyeti Karşılaştırması — {hw_label}", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_train_vs_inference_energy.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_efficiency_score(df: pd.DataFrame, out_dir: Path, hw_label: str):
    """Şekil 4: Enerji Başına Doğruluk Verimliliği (Accuracy % / kJ) (%100 Veri)."""
    sub = df[df["data_fraction"] == 1.0].copy()
    sub["model"] = pd.Categorical(sub["model"], categories=MODEL_ORDER, ordered=True)
    sub = sub.sort_values("model")
    efficiency = (sub["acc_mean"] * 100.0) / (sub["train_energy_mean"] / 1000.0)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(MODEL_ORDER, efficiency, color=[COLORS[m] for m in MODEL_ORDER], edgecolor="black", linewidth=0.7)
    ax.set_ylabel("Enerji Verimliliği (Doğruluk % / kJ)")
    ax.set_title(f"Model Başına Enerji Verimlilik Oranı (%100 Veri) — {hw_label}", fontweight="bold")
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                     ha="center", va="bottom", xytext=(0, 4), textcoords="offset points", fontsize=10, fontweight="bold")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig4_energy_efficiency.{ext}", bbox_inches="tight")
    plt.close(fig)


def generate_latex_table(df: pd.DataFrame, out_file: Path, hw_label: str):
    """Makale için hazır LaTeX tablosu üretir (%100 Veri Özeti)."""
    sub = df[df["data_fraction"] == 1.0].copy()
    sub["model"] = pd.Categorical(sub["model"], categories=MODEL_ORDER, ordered=True)
    sub = sub.sort_values("model")

    lines = [
        "% Otomatik Üretilen LaTeX Tablosu",
        "\\begin{table*}[htbp]",
        "\\centering",
        f"\\caption{{{hw_label} Donanımı Üzerinde Modellerin Performans, Süre, Bellek ve Enerji Profili (\\%100 CIFAR-10, 5 Tekrar Ort. $\\pm$ Std.)}}",
        "\\label{tab:hw1_results}",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Parametre} & \\textbf{Accuracy (\\%)} & \\textbf{F1-Skoru (\\%)} & \\textbf{Eğitim (sn)} & \\textbf{Enerji (kJ)} & \\textbf{RAM (MB)} & \\textbf{Çıkarım (J)} \\\\",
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
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ])
    out_file.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Makale grafikleri ve LaTeX tabloları üretir.")
    parser.add_argument("--results_dir", type=str, default="results/HW1_Zenbook14_285H", help="Sonuç klasörü")
    parser.add_argument("--hw_label", type=str, default="ASUS Zenbook 14 (Core Ultra 9 285H - CPU)", help="Grafik başlığı")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    summary_path = res_dir / "summary_mean_std.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} bulunamadı!")

    df = pd.read_csv(summary_path)
    plots_dir = res_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_scaling_curves(df, plots_dir, args.hw_label)
    plot_pareto_tradeoff(df, plots_dir, args.hw_label)
    plot_train_vs_inference(df, plots_dir, args.hw_label)
    plot_efficiency_score(df, plots_dir, args.hw_label)
    generate_latex_table(df, res_dir / "tables.tex", args.hw_label)

    print(f"Tüm grafikler (300 DPI PNG + PDF) '{plots_dir}' klasörüne ve LaTeX tablosu '{res_dir / 'tables.tex'}' dosyasına kaydedildi!")


if __name__ == "__main__":
    main()