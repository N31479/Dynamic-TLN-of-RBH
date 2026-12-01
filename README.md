# Dynamical tidal response of regular black holes

Numerical code and data accompanying *Dynamical tidal response of regular black holes: Perturbative analysis and shell EFT interpretation* by Arpan Bhattacharyya, Naman Kumar, and Shailesh Kumar. The calculations cover the polar and axial quadrupolar response of Bardeen, Hayward, and Fan–Wang black holes, the scalar shell-EFT matching, and the fixed-background tensor probe.

## Reproduce the results

Use Python 3.12. From the directory containing `reproduce.py`, run

```bash
python -m pip install -r requirements.txt
python reproduce.py --mode data
```

| Command | Output |
| --- | --- |
| `python reproduce.py --mode data` | Regenerates the low-frequency panels, QNM proximity plots, and table exports from the included data. |
| `python reproduce.py --mode tables --workers 4` | Recomputes the canonical and full-metric comparison, matching-radius and frequency-order checks, the axial Schwarzschild (Regge–Wheeler) benchmark, and static and near-extremal convergence checks. |
| `python reproduce.py --mode full --workers 4` | Recomputes the low-frequency scan grids as well as the numerical checks in `tables` mode. This is the default mode. |
| `python reproduce.py --mode qnm` | Regenerates the six QNM proximity plots from the included scattering scans and ringdown fits. |
| `python codes/schwarzschild_polar_benchmark.py` | Reproduces the polar Schwarzschild (Zerilli) benchmark in Appendix A.5. |
| `python codes/axial_scaling_check.py --workers 3` | Recomputes the axial response through $\omega^4$, $\omega^6$, and $\omega^8$ for Table 10. |

The finite-frequency extraction subtracts the static amplitude at each matching radius before extrapolating the difference. The low-frequency plots use the canonical response with the outer series through $\omega^4$. Table 10 gives the higher-order axial checks. The QNM comparison uses the magnitude of the direct master-field scattering response and measures the peak offset in units of the fitted damping width.

## Manuscript figures and tables

| Figures | Files in `figures/` |
| --- | --- |
| 1, 2 | `scalar_shell_eft_all_models.pdf`, `all_models_static_direct.pdf` |
| 3, 5, 7, 9, 12, 13 | `<model>_<parity>_metric_dynamic_tln_vs_ell_ratio.pdf` and `<model>_<parity>_metric_dynamic_tln_vs_frequency.pdf` |
| 4, 6, 8, 10, 11, 14 | `<model>_<parity>_qnm_proximity.pdf` |
| 15 | `tensor_probe_all_models.pdf` |

The CSV and LaTeX files in `tables/` follow the numbering of manuscript Tables 4–13. Compile `all_tables.tex` from that directory to view the tables together. The static-fit data for Tables 2–3 are under `codes/results/`. The recurrence and matching used for the appendix amplitudes are implemented in `codes/numerical_nearzone_asymptotics.py`.

For separate calculations, use `codes/scalar_shell_eft_all_models.py` for the scalar probe, `codes/derive_all_static_tln.py` and `codes/plot_all_models_static_direct.py` for the direct static comparison, and `codes/tensor_probe_response.py` for the tensor probe. The symbolic calculations are in `codes/mathematica/`.

The files in `logs/` record the release verification runs. The JSON files `run_info.json` and `verification_report.json` record the software versions and numerical checks for the saved-data workflow.
