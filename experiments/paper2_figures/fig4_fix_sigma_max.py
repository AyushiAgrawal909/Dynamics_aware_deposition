"""Recompute only the sigma_max side of the fig4 JSONs (protected mode index 20, so dx ~ 1)."""
import sys, json, glob
sys.argv = ["x", sys.argv[1]]
__file__ = "fig4_debye_window.py"
exec(open("fig4_debye_window.py").read().split("out = []")[0])
for f in glob.glob(f"data/fig4_debye_window_{SHAPE}_part*.json"):
    rows = json.load(open(f))
    for row in rows:
        r = row["lambda_D_over_dx"]
        for ks in KSTAR:
            for key in list(row):
                if key.endswith(f"k{ks}"): del row[key]
            try:
                smax, w0, kdx = landau_sigma_max(r, ks)
                row[f"sigma_max_k{ks}"] = smax; row[f"omega0_k{ks}"] = None if w0 is None else [w0.real, w0.imag]; row[f"kdx_k{ks}"] = kdx
            except Exception as e:
                row[f"sigma_max_k{ks}"] = None; row[f"err_k{ks}"] = str(e)
        print(SHAPE, r, {k: row[k] for k in row if k.startswith(("sigma_max", "kdx"))}, flush=True)
    json.dump(rows, open(f, "w"), indent=1, default=float)
