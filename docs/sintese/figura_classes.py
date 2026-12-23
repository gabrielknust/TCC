import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("RESULTS_DIR", str(ROOT / "results_v5"))

from src.per_class import CLASSES  # noqa: E402
from src.plots import CAT, CLOUD_COLOR, INK_2, MUTED, new_fig  # noqa: E402
from src.stats import cascade, load  # noqa: E402

OUT = Path(__file__).with_name("classes.pdf")
P_TAR = 0.90
TEXT = {"fontsize": 8.5, "color": INK_2}


def br(value, decimals):
    return f"{value:.{decimals}f}".replace(".", ",")


for font in Path("/usr/share/fonts/truetype/liberation").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(font)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42})

# Configuração escolhida (b3 linspace, overall, p_tar 0,90) nos 5 treinos: fração de
# cada classe enviada à nuvem e acurácia da cascata na classe.
cloud, acc, overall = [], [], []
for seed in range(1, 6):
    d = load(f"mobilenet_r{seed}-last_b3_linspace_best", "test")
    correct, _, exit_idx = cascade(d, "overall", P_TAR)
    sent = exit_idx == d["logits"].shape[1] - 1
    cloud.append([100 * sent[d["labels"] == c].mean() for c in range(len(CLASSES))])
    acc.append([100 * correct[d["labels"] == c].mean() for c in range(len(CLASSES))])
    overall.append(100 * correct.mean())
cloud, acc, mean_acc = np.mean(cloud, axis=0), np.mean(acc, axis=0), np.mean(overall)
order = np.argsort(cloud)
names = [CLASSES[i] for i in order]
y = np.arange(len(names))

fig, axes = new_fig(1, 2, w=3.3, h=2.45, layout="constrained", sharey=True)
fig.set_facecolor("white")
left, right = axes[0]
for ax in (left, right):
    ax.set_facecolor("white")
    ax.grid(False, axis="y")
    ax.tick_params(labelsize=9, colors=INK_2)
    ax.tick_params(axis="y", length=0)

left.barh(y, cloud[order], height=0.62, color=CLOUD_COLOR, zorder=3)
for i, value in enumerate(cloud[order]):
    left.text(value + 0.4, i, br(value, 1), va="center", ha="left", **TEXT)
left.set_yticks(y, names)
left.set_xlim(0, 26)
left.set_xlabel("imagens da classe enviadas à nuvem (%)", fontsize=9)

right.axvline(mean_acc, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
right.text(mean_acc - 0.3, len(names) - 0.4, f"média, {br(mean_acc, 2)}%", va="center",
           ha="right", **TEXT)
right.scatter(acc[order], y, s=28, color=CAT[2], edgecolor="white", linewidth=1, zorder=3)
for i, value in enumerate(acc[order]):
    right.text(value + 0.5, i, br(value, 1), va="center", ha="left", **TEXT)
right.set_xlim(78, 100)
right.set_xlabel("acurácia da cascata na classe (%)", fontsize=9)
fig.savefig(OUT)
plt.close(fig)
print(OUT)
