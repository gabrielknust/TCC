import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("RESULTS_DIR", str(ROOT / "results_v5"))

from src.plots import CALIB_COLOR, CALIB_STYLE, INK_2, MUTED, new_fig  # noqa: E402
from src.stats import cascade, load  # noqa: E402

OUT = Path(__file__).with_name("calibracao.pdf")
P_TAR = [0.80, 0.85, 0.90, 0.95, 0.96, 0.97, 0.98, 0.99]
MODES = {"none": "sem calibração", "overall": "overall", "branches": "branches"}
TAGS = [f"mobilenet_r{seed}-last_b{n}_{w}_best"
        for n in (2, 3, 4, 5) for w in ("equal", "linspace") for seed in range(1, 6)]
TEXT = {"fontsize": 8.5, "color": INK_2}
COMMA = FuncFormatter(lambda value, _: f"{value:.2f}".replace(".", ","))

for font in Path("/usr/share/fonts/truetype/liberation").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(font)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42})

# Para cada modo e limiar: a folga do acerto na borda sobre o limiar no pior dos 40
# modelos da grade e a fração enviada à nuvem na média dos 40.
models = [load(tag, "test") for tag in TAGS]
margin = {mode: [] for mode in MODES}
cloud = {mode: [] for mode in MODES}
for mode in MODES:
    for p_tar in P_TAR:
        edge_acc, sent = [], []
        for d in models:
            correct, _, exit_idx = cascade(d, mode, p_tar)
            edge = exit_idx < d["logits"].shape[1] - 1
            edge_acc.append(100 * correct[edge].mean())
            sent.append(100 * (~edge).mean())
        margin[mode].append(min(edge_acc) - 100 * p_tar)
        cloud[mode].append(np.mean(sent))

fig, axes = new_fig(1, 2, w=3.3, h=2.3, layout="constrained")
fig.set_facecolor("white")
left, right = axes[0]
for ax, values in ((left, margin), (right, cloud)):
    ax.set_facecolor("white")
    ax.grid(False, axis="x")
    ax.tick_params(labelsize=9, colors=INK_2)
    ax.set_xticks([0.80, 0.85, 0.90, 0.95, 0.99])
    ax.xaxis.set_major_formatter(COMMA)
    ax.set_xlim(0.785, 1.0)
    ax.set_xlabel("p_tar", fontsize=9)
    for mode, label in MODES.items():
        ax.plot(P_TAR, values[mode], color=CALIB_COLOR[mode], ls=CALIB_STYLE[mode], lw=2,
                marker="o", ms=3.5, label=label, zorder=3)

left.axhline(0, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
left.text(0.79, 0.5, "a promessa vale", va="bottom", ha="left", **TEXT)
left.text(0.79, -0.5, "não vale", va="top", ha="left", **TEXT)
left.set_ylabel("acerto na borda − p_tar (pp)", fontsize=9)
right.set_ylabel("imagens enviadas à nuvem (%)", fontsize=9)
right.legend(fontsize=9, frameon=False, labelcolor=INK_2, loc="upper left")
fig.savefig(OUT)
plt.close(fig)
print(OUT)
