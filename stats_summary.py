import glob
import os
import pandas as pd
from scipy import stats

HW1_DIR = r"results\HW1_Zenbook14_285H"
HW2_DIR = r"results\HW2_Laptop_RTX3060"

def load_raw_csv(folder):
    # summary / aggregated olmayan ham sonuç CSV'sini bul
    csvs = [f for f in glob.glob(os.path.join(folder, "*.csv"))
            if "summary" not in os.path.basename(f).lower()
            and "agg" not in os.path.basename(f).lower()]
    if not csvs:
        csvs = glob.glob(os.path.join(folder, "*.csv"))
    path = csvs[0]
    print(f"[Yüklendi] {path}")
    return pd.read_csv(path)

def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    # Kısmi eşleşme fallback
    for cand in candidates:
        for col in df.columns:
            if cand.lower() in col.lower():
                return col
    return None

df1 = load_raw_csv(HW1_DIR)
df2 = load_raw_csv(HW2_DIR)
print("Sütunlar:", list(df2.columns), "\n")

col_model = pick_col(df2, ["model", "architecture"])
col_frac  = pick_col(df2, ["data_fraction", "fraction", "subset", "scale"])
col_seed  = pick_col(df2, ["seed"])
col_ttime = pick_col(df2, ["train_time_s", "train_time", "training_time"])
col_teng  = pick_col(df2, ["train_energy_kj", "train_energy_j", "train_energy"])
col_itime = pick_col(df2, ["inf_time_s", "inference_time_s", "inference_time", "test_time"])
col_ieng  = pick_col(df2, ["inf_energy_j", "inference_energy_j", "inference_energy"])
col_vram  = pick_col(df2, ["peak_vram", "vram", "gpu_mem"])
col_f1    = pick_col(df2, ["macro_f1", "f1_score", "f1"])

# %100 veri ölçeğini filtrele (1.0 veya 100 olabilir)
max_frac = df2[col_frac].max()
d1 = df1[df1[col_frac] == max_frac].copy()
d2 = df2[df2[col_frac] == max_frac].copy()

models = ["MLP", "SmallCNN", "MediumCNN", "DeepCNN"]

print("=== 1. HW2 (RTX 3060) EKSİK TABLO DEĞERLERİ (100% Veri, Mean ± Std) ===")
for m in models:
    sub = d2[d2[col_model] == m]
    it_m, it_s = sub[col_itime].mean(), sub[col_itime].std(ddof=1)
    ms_m = (it_m / 10000.0) * 1000.0
    vram_str = ""
    if col_vram:
        v_m, v_s = sub[col_vram].mean(), sub[col_vram].std(ddof=1)
        vram_str = f" | Peak VRAM: {v_m:.1f} ± {v_s:.1f} MB"
    print(f"{m:10s} | Inf Time: {it_m:.2f} ± {it_s:.2f} s ({ms_m:.3f} ms/img){vram_str}")

print("\n=== 2. HW1 (CPU) vs HW2 (GPU) EŞLEŞTİRİLMİŞ t-TESTİ (p-değerleri) ===")
for m in models:
    s1 = d1[d1[col_model] == m].sort_values(col_seed)
    s2 = d2[d2[col_model] == m].sort_values(col_seed)
    _, p_tt = stats.ttest_rel(s1[col_ttime], s2[col_ttime])
    _, p_te = stats.ttest_rel(s1[col_teng],  s2[col_teng])
    _, p_it = stats.ttest_rel(s1[col_itime], s2[col_itime])
    print(f"{m:10s} | Train Time p={p_tt:.4g} | Train Energy p={p_te:.4g} | Inf Time p={p_it:.4g}")

print("\n=== 3. MODELLER ARASI FRIEDMAN TESTİ (100% Veri, 5 Seed) ===")
for name, df_cur in [("HW1 (CPU)", d1), ("HW2 (GPU)", d2)]:
    for metric_name, col in [("Macro F1", col_f1), ("Train Energy", col_teng), ("Inf Time", col_itime)]:
        if col:
            groups = [df_cur[df_cur[col_model] == m].sort_values(col_seed)[col].values for m in models]
            stat, p_val = stats.friedmanchisquare(*groups)
            print(f"{name} - {metric_name:12s} | chi2={stat:.2f}, p={p_val:.4g}")