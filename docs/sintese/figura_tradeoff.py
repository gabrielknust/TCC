from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

from src.plots import CAT, INK, INK_2, MUTED, curve, new_fig

RESULTS = Path(__file__).resolve().parents[2] / "results_v5"
OUT = Path(__file__).with_name("tradeoff.pdf")
COLOR = {"equal": CAT[2], "linspace": CAT[3]}
TEXT = {"fontsize": 9, "color": INK_2}


def br(value, decimals):
    return f"{value:.{decimals}f}".replace(".", ",")


def at(df, p_tar):
    return df[df["p_tar"].round(2) == p_tar].iloc[0]


for font in Path("/usr/share/fonts/truetype/liberation").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(font)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42})

curves = pd.read_csv(RESULTS / "replicas_curves.csv")
ops = pd.read_csv(RESULTS / "replicas_operating_points.csv")
b0 = ops[ops["config"] == "b0"].iloc[0]
equal = curve(curves, "b3 equal")
linspace = curve(curves, "b3 linspace")
chosen = at(linspace, 0.90)

fig, axes = new_fig(1, 1, w=6.6, h=2.25, layout="constrained")
fig.set_facecolor("white")
ax = axes[0][0]
ax.set_facecolor("white")
ax.grid(False, axis="x")
ax.tick_params(labelsize=9, colors=INK_2)

ax.axhline(b0["acc_mean"], color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1,
           label="b0 (sem saídas antecipadas)")
for name, df in (("equal", equal), ("linspace", linspace)):
    ax.plot(df["macs_mean"], df["acc_mean"], lw=2, color=COLOR[name], zorder=3,
            solid_capstyle="round", label=f"b3 {name}")

ax.scatter([chosen["macs_mean"]], [chosen["acc_mean"]], s=60, color=COLOR["linspace"],
           edgecolor="white", linewidth=1.5, zorder=5)
ax.annotate(f"configuração escolhida, {br(chosen['acc_mean'], 2)}% com "
            f"{br(chosen['macs_mean'], 1)} M MACs",
            (chosen["macs_mean"], chosen["acc_mean"]), textcoords="offset points",
            xytext=(-5, 8), ha="left", va="bottom", **TEXT)
ax.scatter([b0["macs_mean"]], [b0["acc_mean"]], s=60, color=INK, edgecolor="white",
           linewidth=1.5, zorder=5)
ax.annotate(f"b0, {br(b0['acc_mean'], 2)}% com {br(b0['macs_mean'], 1)} M MACs",
            (b0["macs_mean"], b0["acc_mean"]), textcoords="offset points",
            xytext=(6, -6.5), ha="right", va="center", **TEXT)

point = at(equal, 0.60)
ax.annotate("equal", (point["macs_mean"], point["acc_mean"]), textcoords="offset points",
            xytext=(-7, 2), ha="right", va="center", **TEXT)
point = at(linspace, 0.60)
ax.annotate("linspace", (point["macs_mean"], point["acc_mean"]), textcoords="offset points",
            xytext=(7, -4), ha="left", va="center", **TEXT)

ax.set_xlabel("MACs médios por imagem (M)", fontsize=9)
ax.set_ylabel("acurácia no teste (%)", fontsize=9)
ax.set_xticks(range(10, 29, 2))
ax.set_yticks(range(86, 93, 2))
ax.set_xlim(10, 28)
ax.set_ylim(85, 93)
ax.legend(fontsize=9, frameon=False, labelcolor=INK_2, loc="lower right")
fig.savefig(OUT)
plt.close(fig)
print(OUT)
