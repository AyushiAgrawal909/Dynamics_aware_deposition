"""Fig 4: Debye-resolution window (dispersion model only).
Lower limit sigma_min: smallest matched Gaussian width that makes every grid mode linearly
stable against the finite-grid (aliasing) instability of a single Maxwellian, immobile ions.
Upper limit sigma_max: largest width keeping the Landau rate of a protected Langmuir wave
(k lambda_D = k*) within 5% of the unfiltered grid value. 1D, momentum-conserving, spectral solve."""
import json, sys, warnings, numpy as np
from pathlib import Path
from dabs import Grid, Plasma, Species, ModeDispersion, ProtectedMode, ModelObjective, Selector
from dabs import roots as rt
warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
SHAPE = sys.argv[1] if len(sys.argv) > 1 else "cic"
RATIOS = [0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.35]
PART = int(sys.argv[2]) if len(sys.argv) > 2 else -1
if PART >= 0: RATIOS = RATIOS[PART::2]
KSTAR = [0.3, 0.5]
NA = 4

GTHR = 1e-3   # tolerated residual grid-instability growth rate (omega_p units)

def max_growth(g, pl, sigma):
    worst, wm = 0.0, None
    for m in range(1, g.N[0] // 2):
        d = ModeDispersion(g, pl, (m,), n_alias=NA); k = abs(d.k[0])
        rts = rt.find_roots(d, float(np.exp(-(k * sigma) ** 2)), grid_density=2)
        if rts and rts[0].imag > worst: worst, wm = rts[0].imag, m
    return worst, wm

def fgi_sigma_min(r):
    """Smallest matched Gaussian sigma (cells) with max_m gamma <= GTHR, by bisection on sigma
    (every root search covers all modes with a dense start grid)."""
    g = Grid([64], [64.0], shape=SHAPE)
    pl = Plasma([Species(-1, 1, 1.0, [0.0], r)]).resolve(1)
    g0, m0 = max_growth(g, pl, 0.0)
    if g0 <= GTHR: return 0.0, g0, m0, []
    lo, hi = 0.0, 0.5
    while max_growth(g, pl, hi)[0] > GTHR:
        lo, hi = hi, hi * 2
        if hi > 16: return np.inf, g0, m0, []
    hist = []
    while hi - lo > 0.01 * hi:
        mid = 0.5 * (lo + hi); gm, mm = max_growth(g, pl, mid); hist.append((mid, gm, mm))
        if gm > GTHR: lo = mid
        else: hi = mid
    return hi, g0, m0, hist

def landau_sigma_max(r, ks):
    k = ks / r                      # dx = 1 nominal
    if k >= 0.95 * np.pi: return None, None, k   # protected mode not resolved at dx = 1
    M = 20                                  # protected mode index; N ~ 2 pi M / k keeps dx ~ 1
    L = 2 * np.pi * M / k; N = max(2 * M + 2, int(round(L)))
    g = Grid([N], [L], shape=SHAPE)
    if abs(k * g.dx[0]) >= np.pi * 0.98: return None, None, k * g.dx[0]
    pl = Plasma([Species(-1, 1, 1.0, [0.0], r)]).resolve(1)
    sel = Selector(g, pl, [ProtectedMode((M,), branch="least_damped", sign=1)], ModelObjective(g, pl, ppc=100),
                   tolerance=0.05, n_alias=NA, verify_roots=False, a_min=1e-4)
    ma = sel.analyse_modes()[0]
    a_lo = ma.lower_threshold(0.05)
    s = np.sqrt(-np.log(a_lo)) / k if a_lo and a_lo < 1 else np.inf
    return s / g.dx[0], ma.omega0, k * g.dx[0]

out = []
for r in RATIOS:
    smin, gmax, mmax, hist = fgi_sigma_min(r)
    row = dict(lambda_D_over_dx=r, sigma_min=smin, gamma_threshold=GTHR, fgi_gamma_max_unfiltered=gmax, fgi_fastest_mode=mmax, bisection=hist)
    for ks in KSTAR:
        try:
            smax, w0, kdx = landau_sigma_max(r, ks)
            row[f"sigma_max_k{ks}"] = smax; row[f"omega0_k{ks}"] = None if w0 is None else [w0.real, w0.imag]; row[f"kdx_k{ks}"] = kdx
        except Exception as e:
            row[f"sigma_max_k{ks}"] = None; row[f"err_k{ks}"] = str(e)
    out.append(row)
    print(SHAPE, r, f"smin={smin:.3f} gmax={gmax:.4f} m={mmax}", {k: row[k] for k in row if k.startswith("sigma_max")}, flush=True)
json.dump(out, open(HERE / f"data/fig4_debye_window_{SHAPE}_part{PART}.json", "w"), indent=1, default=float)
