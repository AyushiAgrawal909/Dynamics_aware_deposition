import json, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from common import C, GRAY
HERE = Path(__file__).parent; EPS = 0.05
r = json.load(open(HERE / "data/fig2_sigma_safe.json"))
vbs = sorted({q["vb"] for q in r})
fig, axs = plt.subplots(1, 3, figsize=(11, 3.7), constrained_layout=True)
for i, vb in enumerate(vbs):
    s = [q for q in r if q["vb"] == vb]
    k = np.array([q["k"] for q in s]); g = np.array([q["gamma0"] for q in s]); sg = np.array([q["sigma_safe"] for q in s])
    sl = np.array([q["sigma_lin"] for q in s]); ac = np.array([q["a_marginal"] if q["a_marginal"] is not None else np.nan for q in s])
    kw = dict(s=18, color=C[i], edgecolors="white", lw=0.5, label=f"v_b = {vb}")
    axs[0].scatter(g / k, sg, **kw)
    axs[1].scatter(sl * k, sg * k, **kw)
    axs[2].scatter(np.sqrt(2 * EPS * (1 - ac)), sg * k, **kw)
axs[0].set_xscale("log"); axs[0].set_yscale("log")
import matplotlib.ticker as mt
axs[0].xaxis.set_minor_formatter(mt.NullFormatter()); axs[0].set_xticks([0.05,0.1,0.2,0.5,1.0]); axs[0].xaxis.set_major_formatter(mt.ScalarFormatter())
axs[0].set_xlabel("γ₀ / |k|   (velocity units, ω_p = 1)"); axs[0].set_ylabel("σ_safe  (length, Δx = 0.5)")
axs[0].set_title("(a) proposed σ_safe ∝ γ₀/k: no collapse")
x = np.logspace(-2.2, 0.2, 10)
for ax in axs[1:]:
    ax.plot([0, 0.35], [0, 0.35], color=GRAY, ls="--", lw=0.8)
    ax.set_xlim(0, 0.35); ax.set_ylim(0, 0.35); ax.set_aspect("equal")
    ax.set_ylabel("σ_safe |k|  (exact, from branch continuation)")
axs[1].set_xlabel("√(ε γ₀ / |∂γ/∂a|)   at a = 1")
axs[1].set_title("(b) collapse on the log-sensitivity of the rate")
axs[2].set_xlabel("√(2ε (1 − a_c))   (square-root law near marginality)")
axs[2].set_title("(c) marginal-coupling approximation")
ss = np.array([q["sigma_safe"] for q in r]); sl = np.array([q["sigma_lin"] for q in r])
axs[1].text(0.97, 0.05, f"{len(r)} modes, median |error| {100*np.median(abs(sl/ss-1)):.1f}%\nmax {100*np.max(abs(sl/ss-1)):.0f}% (weakly growing modes)", transform=axs[1].transAxes, ha="right", fontsize=7.5)
k = np.array([q["k"] for q in r]); ac = np.array([q["a_marginal"] if q["a_marginal"] is not None else np.nan for q in r])
e = np.sqrt(2 * EPS * (1 - ac)) / (ss * k) - 1
axs[2].text(0.97, 0.05, f"{np.isfinite(e).sum()} modes with a_c > 10⁻³\nmedian |error| {100*np.nanmedian(abs(e)):.0f}%", transform=axs[2].transAxes, ha="right", fontsize=7.5)
axs[0].legend(fontsize=7, loc="upper left")
fig.suptitle("Safe Gaussian width at 5% rate tolerance — two-stream, v_th = 0.05, paper mesh 128×16, modes (4–24, 0–3); dispersion model (CIC, 4 aliases), no PIC runs", fontsize=9, x=0.01, ha="left")
for ext in ("png", "pdf"): fig.savefig(HERE / f"fig2_sigma_safe_scaling.{ext}")
