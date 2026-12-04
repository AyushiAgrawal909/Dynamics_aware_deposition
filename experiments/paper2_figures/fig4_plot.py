import json, glob, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from common import C, GRAY
HERE = Path(__file__).parent
def load(sh):
    rows = []
    for f in glob.glob(str(HERE / f"data/fig4_debye_window_{sh}_part*.json")): rows += json.load(open(f))
    rows.sort(key=lambda r: r["lambda_D_over_dx"]); return rows
fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.6, 1]))
ax = axs[0]; summ = {}
for i, sh in enumerate(("cic", "tsc")):
    R = load(sh)
    if not R: continue
    r = np.array([q["lambda_D_over_dx"] for q in R]); smin = np.array([q["sigma_min"] for q in R], float)
    ls = "-" if sh == "cic" else "--"
    pos = smin > 0
    ax.plot(r[pos], smin[pos], ls, marker="o", ms=4, color=C[7], label="σ_min: grid heating ≤ 10⁻³ ω_p" if sh == "cic" else None)
    ax.plot(r[~pos], np.full((~pos).sum(), 0.045 if sh == "cic" else 0.054), "v", ms=6, color=C[7], mfc="white" if sh == "tsc" else C[7])
    for j, ks in enumerate((0.3, 0.5)):
        smax = np.array([q.get(f"sigma_max_k{ks}") if q.get(f"sigma_max_k{ks}") is not None else np.nan for q in R], float)
        ax.plot(r, smax, ls, marker="s", ms=4, color=C[j], label=f"σ_max: Landau rate, kλ_D = {ks}, within 5%" if sh == "cic" else None)
        ok = np.isfinite(smax) & (smin <= smax)
        summ[f"{sh}_k{ks}"] = float(r[ok].min()) if ok.any() else None
    axs[1].semilogy(r, [max(q["fgi_gamma_max_unfiltered"], 1e-8) for q in R], ls, marker="o", ms=4, color=C[7], label=sh.upper())
ax.set_xlabel("λ_D / Δx"); ax.set_ylabel("matched Gaussian width σ / Δx"); ax.set_yscale("log")
ax.set_ylim(0.04, 2.5)
ax.plot([], [], "k-", label="CIC (solid)"); ax.plot([], [], "k--", label="TSC (dashed)")
ax.text(0.352, 0.05, "▼ no filter needed (γ_FGI < 10⁻³)\nfilled CIC, open TSC", ha="right", va="bottom", fontsize=7)
ax.set_title("(a) window σ_min < σ < σ_max: empty wherever σ_min > 0"); ax.legend(fontsize=7, loc="upper right")
axs[1].axhline(1e-3, color=GRAY, ls=":", lw=0.8); axs[1].text(0.34, 1.2e-3, "threshold", ha="right", fontsize=7, color=GRAY)
axs[1].set_xlabel("λ_D / Δx"); axs[1].set_ylabel("max grid-instability growth, unfiltered (ω_p)")
axs[1].set_title("(b) finite-grid instability, no filter"); axs[1].legend(fontsize=7)
fig.suptitle("Debye-resolution window, 1D Maxwellian, immobile ions, momentum-conserving spectral solve: dispersion model with 4 aliases, no PIC runs", fontsize=9, x=0.01, ha="left")
for e in ("png", "pdf"): fig.savefig(HERE / f"fig4_debye_window.{e}")
json.dump(summ, open(HERE / "data/fig4_summary.json", "w"), indent=1); print(summ)
