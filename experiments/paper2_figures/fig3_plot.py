import json, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from common import C, GRAY
HERE = Path(__file__).parent
d = json.load(open(HERE / "data/fig3_coupling.json"))
names = ["CIC, momentum, spectral (paper)", "TSC, momentum, spectral", "CIC, energy-conserving, fd2 (WarpX-like)", "TSC, energy-conserving, fd2"]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True, sharey=True)
def band(ax):
    ax.axhspan(0.95, 1.05, color="#e8f1fc", zorder=0); ax.axhline(1, color=GRAY, lw=0.7)
    ax.set_xlabel("mode m_x  (k_x Δx = 2π m_x/128)"); ax.set_ylim(0, 1.08)
my = 1
for i, n in enumerate(names):
    r = d[f"{n}|my{my}"]; m = sorted(int(x) for x in r)
    axs[0].plot(m, [r[str(x)]["unf"] for x in m], "-o", ms=3.5, color=C[i], label=n, ls="--" if "TSC, energy" in n else "-")
band(axs[0]); axs[0].set_ylabel("γ / γ_Vlasov   (modes (m_x, 1))")
axs[0].set_title("(a) unfiltered: shape and coupling alone"); axs[0].legend(fontsize=7, loc="lower left")
for ax, n, tag in ((axs[1], names[0], "(b) paper coupling"), (axs[2], names[2], "(c) WarpX-like coupling")):
    r = d[f"{n}|my{my}"]; m = sorted(int(x) for x in r)
    for j, (key, lab) in enumerate((("unf", "unfiltered"), ("dens_only", "one 1-2-1 pass, density only"), ("matched", "one 1-2-1 pass, density and field"))):
        ax.plot(m, [max(r[str(x)][key], 0) for x in m], "-o", ms=3.5, color=C[j], label=lab)
    band(ax); ax.set_title(f"{tag}: + one binomial pass"); ax.legend(fontsize=7, loc="lower left")
axs[0].text(12.2, 1.0, "±5%", fontsize=7, color=GRAY, va="center")
fig.suptitle("Linear growth of the oblique two-stream family on the paper mesh (v_b = 0.8, v_th = 0.05, Δx = 0.5): dispersion model, 4 aliases; γ_Vlasov from a 64× finer mesh", fontsize=9, x=0.01, ha="left")
for e in ("png", "pdf"): fig.savefig(HERE / f"fig3_coupling_and_shape.{e}")
