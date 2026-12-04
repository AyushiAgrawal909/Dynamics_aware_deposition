"""Fig 3: how the code's coupling changes linear growth before any 'smoothing' choice is made.
Two-stream, v_b=0.8, v_th=0.05, paper mesh (dx=0.5), modes (m_x,0) and (m_x,1).
gamma / gamma_Vlasov for several deposit/solve/filter couplings (dispersion model, 4 aliases);
gamma_Vlasov from the same model on a 64x finer mesh (shape and aliases negligible)."""
import json, warnings, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from common import C, GRAY
from dabs import Grid, Plasma, Species, ModeDispersion, Binomial
from dabs import roots as rt
warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
plasma = Plasma([Species(-1, 1, 0.5, [0.8, 0], 0.05), Species(-1, 1, 0.5, [-0.8, 0], 0.05)]).resolve(2)
L = [64.0, 16.0]; N = [128, 16]
fine = Grid([N[0] * 64, N[1] * 64], L, shape="cic")
cfgs = {
    "CIC, momentum, spectral (paper)": dict(shape="cic", scheme="momentum", poisson="spectral", gradient="spectral"),
    "TSC, momentum, spectral": dict(shape="tsc", scheme="momentum", poisson="spectral", gradient="spectral"),
    "CIC, energy-conserving, fd2 (WarpX-like)": dict(shape="cic", scheme="energy", poisson="fd2", gradient="centered"),
    "TSC, energy-conserving, fd2": dict(shape="tsc", scheme="energy", poisson="fd2", gradient="centered"),
}
filt = Binomial(0, (1,))   # one plain 1-2-1 pass per axis
def gamma(grid, mode, a=1.0, guess=None):
    d = ModeDispersion(grid, plasma, mode, n_alias=4 if grid.N[0] == N[0] else 1)
    rts = rt.find_roots(d, a, guesses=[guess] if guess else ())
    g = [r for r in rts if abs(r.real) < 1e-6]
    return max([r.imag for r in g], default=max(r.imag for r in rts))
out = {}
modes = {my: list(range(2, 31)) for my in (0, 1)}
for my in (0, 1):
    ref = {}
    for mx in modes[my]:
        try: ref[mx] = gamma(fine, (mx, my))
        except Exception: ref[mx] = np.nan
    out[f"vlasov_my{my}"] = ref
    for name, kw in cfgs.items():
        g = Grid(N, L, **kw); res = {}
        for mx in modes[my]:
            if ref[mx] is None or not np.isfinite(ref[mx]) or ref[mx] < 2e-3: continue
            try:
                res[mx] = dict(unf=gamma(g, (mx, my)) / ref[mx],
                               dens_only=gamma(g, (mx, my), a=filt.at_mode(g, (mx, my))) / ref[mx],
                               matched=gamma(g, (mx, my), a=filt.at_mode(g, (mx, my)) ** 2) / ref[mx])
            except Exception as e:
                pass
        out[f"{name}|my{my}"] = res
        print(name, my, len(res), flush=True)
json.dump(out, open(HERE / "data/fig3_coupling.json", "w"), indent=1, default=float)
