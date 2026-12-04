# Paper 2 exploratory figures (2026-12-04)

Figures for the follow-up to arXiv 2610.03230, made with the `dabs` package on `main`.
Only Fig. 1 uses PIC data: the paper's own ten paired reconstruction seeds,
`dabs/examples/two_stream_paper/paper_spectral_stats.npz`. Figs. 2 to 4 are
**dispersion-model predictions only**. No new PIC runs were made.

| figure | script | data |
|---|---|---|
| `fig1_reference_free_vs_reference.{png,pdf}` | `fig1_reference_free.py` | `data/fig1_candidates.json`, `data/fig1_summary.json` |
| `fig2_sigma_safe_scaling.{png,pdf}` | `fig2_sigma_safe.py` (compute, ~3 min), `fig2_plot.py` | `data/fig2_sigma_safe.json` |
| `fig3_coupling_and_shape.{png,pdf}` | `fig3_coupling.py` (~6 min), `fig3_plot.py` | `data/fig3_coupling.json` |
| `fig4_debye_window.{png,pdf}` | `fig4_debye_window.py <shape> <part>` (~20 min per part), `fig4_plot.py` | `data/fig4_debye_window_*.json` |

Install with `pip install -e dabs`, then run the scripts from this directory.

## Fig. 1: objective without a reference run, on the paper's data
Oblique two-stream, v_b = 0.8, protected mode (12,1), production PPC 32 against reference PPC 1024, 10 seeds.
The candidates are 168 Gaussians on a 0.25-cell lattice up to 3 cells, plus 30 compensated binomials.
- Density: Spearman ρ = 0.977 over all 198 candidates and 1.000 over the 11 admissible ones. Both objectives pick binomial (4,8), with 76.0% measured reduction over all 10 seeds against 73.4% from the model.
- Field: ρ = 0.920 overall and 1.000 among admissible candidates, again picking (4,8). The model reduction is 13.2% against 36.7% measured.
- Panel (d) shows the cause of the field gap. The paper's runs use a quiet-start marker lattice, and the measured baseline error power is only 0.36 of the uncorrelated-marker model overall. It falls to 0.02 to 0.1 of the model at |k|Δx < 0.5. The field metric weights error ∝ 1/k², so the model loads the field error into low-k noise that the filter cannot remove, and that noise is largely absent in the runs. A model that includes quiet-start marker correlations should close the gap; that is still to be done.

## Fig. 2: σ_safe scaling (model)
124 growing two-stream modes: v_b from 0.5 to 1.0, m_x from 4 to 24, m_y from 0 to 3. Paper mesh, CIC, 4 aliases, isotropic matched Gaussian, 5% tolerance.
- σ_safe ∝ γ₀/k does **not** collapse the data (panel a).
- The linear-response width σ_safe·|k| = √(ε γ₀ / |∂γ/∂a|) at a = 1 collapses all 124 modes. The median error is 1.2%, and the worst is 12%, on weakly growing modes (panel b).
- The square-root law near marginality, σ|k| ≈ √(2ε(1−a_c)), works only for small widths (median error 21%, panel c).

## Fig. 3: coupling and shape (model)
Modes (m_x, 1), v_b = 0.8, γ compared with the same model on a 64× finer mesh.
- Unfiltered, the paper's protected mode (12,1) already grows at about 0.60 of the fine-mesh rate (0.1175 against 0.195). TSC gives 0.21 and the WarpX-like coupling (energy-conserving, fd2) gives 0.76. The paper's tolerance is relative to the unfiltered grid rate, so this does not contradict it, but a reviewer may ask about it.
- A single 1-2-1 pass removes the growth of m_x = 12 in both couplings. With the paper's coupling it moves every mode from m_x = 7 up (matched) or m_x = 8 up (density only) outside 5%. Unfiltered, the first mode outside 5% is m_x = 10.
- For k_y = 0 modes, TSC with energy-conserving fd2 agrees with CIC with momentum-conserving spectral to within 5e-5 in γ/γ_V. In 1D, sinc²(qΔ/2) q² = (2 sin(kΔ/2)/Δ)² for every alias, so the principal terms are identical. The equivalence does not survive in 2D: for (12,1) the ratios are 0.50 and 0.60.

## Fig. 4: Debye-resolution window (model)
1D Maxwellian with immobile ions, momentum-conserving spectral solve, matched Gaussian filter, 4 aliases.
- σ_min is the smallest width that brings every grid mode's finite-grid-instability growth to γ ≤ 10⁻³ ω_p. It is found by bisection, with a full root search over all modes at each width.
- σ_max is the largest width that keeps the Landau rate of a Langmuir wave at kλ_D = 0.3 or 0.5 within 5% of the unfiltered grid rate. It is defined only where the wave is resolved (kΔx < 0.95π).
- Unfiltered grid instability drops below 10⁻³ ω_p at λ_D/Δx ≈ 0.20 for CIC and ≈ 0.11 for TSC (panel b).
- Wherever filtering is needed, σ_min exceeds σ_max. For CIC at λ_D/Δx = 0.2, σ_min = 0.15Δx against σ_max = 0.09 to 0.11Δx. At lower resolution σ_min is 0.7 to 1.5Δx. **In this model the window that filtering opens is empty.** A Gaussian cannot suppress grid heating without breaking the protected Landau rate. The usable resolution is set by the shape's own threshold.
- Caveats: Gaussian filters only (compensated binomials not yet tried); one choice of tolerated growth; weakly damped Landau rates are very sensitive to coupling, which makes σ_max small; the tolerance is relative to the grid rate, not the Vlasov rate; no PIC confirmation yet.
