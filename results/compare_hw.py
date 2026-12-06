import sys, pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams.update({"font.family":"serif","font.size":11,"savefig.dpi":300,"axes.grid":True,"grid.alpha":0.3,"grid.linestyle":"--"})
M=["MLP","SmallCNN","MediumCNN","DeepCNN"]
h1=pd.read_csv(sys.argv[1]); h2=pd.read_csv(sys.argv[2]); out=Path(sys.argv[3]); out.mkdir(parents=True,exist_ok=True)
a=h1[h1.data_fraction==1.0].set_index("model").loc[M]; b=h2[h2.data_fraction==1.0].set_index("model").loc[M]
x=np.arange(4); w=0.38
fig,ax=plt.subplots(1,3,figsize=(15,4.6))
for i,(col,lab,sc) in enumerate([("train_time","Training Time (s)",1),("train_energy","Training Energy (kJ)",1e-3),("inf_energy","Inference Energy (J / 10k img)",1)]):
    ax[i].bar(x-w/2,a[col+"_mean"]*sc,w,yerr=a[col+"_std"]*sc,capsize=4,label="CPU: Core Ultra 9 285H",color="#4E79A7",edgecolor="black",lw=.6)
    ax[i].bar(x+w/2,b[col+"_mean"]*sc,w,yerr=b[col+"_std"]*sc,capsize=4,label="GPU: RTX 3060 Laptop",color="#E15759",edgecolor="black",lw=.6)
    ax[i].set_xticks(x); ax[i].set_xticklabels(M); ax[i].set_ylabel(lab); ax[i].set_title(f"({'abc'[i]}) {lab.split(' (')[0]}",fontweight="bold")
ax[0].legend()
for j in range(4):
    s=a["train_time_mean"].iloc[j]/b["train_time_mean"].iloc[j]
    ax[0].annotate(f"{s:.1f}x",(x[j],max(a['train_time_mean'].iloc[j],b['train_time_mean'].iloc[j])),xytext=(0,8),textcoords="offset points",ha="center",fontweight="bold")
fig.suptitle("Cross-Hardware Comparison at 100% CIFAR-10 (mean ± std, 5 seeds)",fontweight="bold",y=1.02)
plt.tight_layout()
for e in ("png","pdf"): fig.savefig(out/f"fig5_cpu_vs_gpu.{e}",bbox_inches="tight")
