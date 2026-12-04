"""Fig 2: safe Gaussian width sigma_safe (matched, isotropic) at 5% rate tolerance vs gamma0/|k|,
two-stream scan on the paper mesh (128x16, L=64x16, CIC, 4 aliases). Dispersion-model prediction."""
import json, warnings, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from common import C, GRAY
from dabs import Grid, Plasma, Species, ProtectedMode, ModelObjective, Selector
warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
EPS = 0.05
grid = Grid([128, 16], [64.0, 16.0], shape="cic")
rows = []
for vb in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    plasma = Plasma([Species(-1, 1, 0.5, [vb, 0], 0.05), Species(-1, 1, 0.5, [-vb, 0], 0.05)]).resolve(2)
    obj = ModelObjective(grid, plasma, ppc=32)
    for my in (0, 1, 2, 3):
        for mx in range(4, 26, 2):
            try:
                sel = Selector(grid, plasma, [ProtectedMode((mx, my))], obj, tolerance=EPS, n_alias=4, verify_roots=False, a_min=1e-3)
                ma = sel.analyse_modes()[0]
            except Exception as e:
                continue
            g0 = ma.gamma0
            if g0 <= 1e-3: continue
            a_lo = ma.lower_threshold(EPS)
            if a_lo is None: continue
            k = np.linalg.norm(ma.disp.k)
            sig = np.sqrt(-np.log(a_lo)) / k if a_lo < 1 else 0.0
            # linear-response estimate from the branch slope at a=1
            av, wv = ma.branch.sorted(); i = np.argsort(-av)[:3]
            dg = np.polyfit(av[i], wv[i].imag, 1)[0]
            sig_lin = np.sqrt(EPS * g0 / abs(dg)) / k
            rows.append(dict(vb=vb, mode=[mx, my], k=k, kx=ma.disp.k[0], gamma0=g0, a_lo=a_lo,
                             a_marginal=ma.branch.a_marginal, sigma_safe=sig, sigma_lin=sig_lin,
                             sigma_safe_cells=sig / grid.dx[0], status=ma.branch.status))
            print(vb, mx, my, f"g0={g0:.4f} a_lo={a_lo:.4f} sig={sig:.4f} sig_lin={sig_lin:.4f}", flush=True)
json.dump(rows, open(HERE / "data/fig2_sigma_safe.json", "w"), indent=1, default=float)
