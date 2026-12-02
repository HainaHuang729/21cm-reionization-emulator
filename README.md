> **Repository Merged & Archived (2026-12-02)**  
> This repository has been merged into **[`HainaHuang729/early-galaxies-reionization-bt`](https://github.com/HainaHuang729/early-galaxies-reionization-bt)**:
> - The 10D emulator source code, frozen contracts, configs, and tests (`src/`, `contracts/`, `configs/`, `tests/`, `docs/`) now live under [`emulator/`](https://github.com/HainaHuang729/early-galaxies-reionization-bt/tree/main/emulator).
> - The unified 13-page *Physical Review D* manuscript and audited figures live under [`paper/`](https://github.com/HainaHuang729/early-galaxies-reionization-bt/tree/main/paper).
> - This legacy repository is archived read-only for provenance and historical commit links.

---

> **Track Separation (Updated 2026-11-28)**:
> - **Track B · Standalone Emulator Methods & 21-cm Inference Manuscript (PRD: *Emulating Cosmic Reionization Histories and 21-cm Power Spectra for Nonstandard Small-Scale Matter Power*)** is maintained in [`paper/emulator_methods_prd/`](paper/emulator_methods_prd/emulator_methods.pdf) ([TeX](paper/emulator_methods_prd/emulator_methods.tex) · [QA Report](paper/emulator_methods_prd/qa/QA_REPORT.md), 17-page, 9-figure APS/PRD release covering the 10D history emulator, `PSX-emu v1.0` 300-point zero-overlap audit, Plan A RBF & ARD-GP lightcone patches, strictly converged HERA-272 3-way 8D chains, CMB+Ly$\alpha$ heating ablation Fisher verification, and 10D multi-fidelity joint $(k_p, m_s)$ inference with 16-draw native `21cmFAST` closed-loop auditing).
> - **Track A · Physics Manuscript (PRD)** is maintained separately in [`HainaHuang729/early-galaxies-reionization-bt`](https://github.com/HainaHuang729/early-galaxies-reionization-bt) (Overleaf `65bb0b5b88b6a217ce396530`).

> Historical working notes start from [`paper/MAINLINE.md`](paper/MAINLINE.md); dated materials and site pages are preserved for provenance.

# 21cm Reionization Emulator (`PSX-emu v1.0`)

A ten-dimensional neural and multi-fidelity emulation framework for the broken-power-law (BT) modified `21cmFAST` forward model over $k_{p,h}\in[1,30]\,h\,\mathrm{Mpc}^{-1}$, $m_s\in[0.5,4.0]$, and eight astrophysical parameters: 32-node global neutral-fraction histories `x_HI(z)`, full-box and lightcone 21-cm power spectra `Delta^2_21(k, z)`, localized Matérn-5/2 ARD-GP patches, and fine-tuned 10D HERA-272 inference.

- [Project progress and measured validation](docs/progress.md)
- [Progress dashboard](https://hainahuang729.github.io/21cm-reionization-emulator/)
- [Interactive 3D/2D/1D Atlas Portal](https://hainahuang729.github.io/21cm-reionization-3d/)
- [Scientific contract](contracts/science_contract.json)
- [Development comparison procedure](docs/archive/development_comparison_20261005.md)

## Technical Scope

Eight astrophysical coordinates plus `KP_h_Mpc` $\in [1, 30]$ and `MS` $\in [0.5, 4.0]$ (PL limit `MS = 0.968`, $\sigma_8 = 0.815$, `N_THREADS=16` pinned GSL Fourier-mode initialization). Original $\log_{10}$ parameter coordinates are preserved; Thomson optical depth $\tau$ uses the native `compute_tau` / `tau_from_history` integration over 31 integer redshifts $z\in[5,35]$, and exact/interpolated 10D UV LFs (`FastUVLF10D`) pair with the reionization surrogates without learned $\tau$ heads.

## Repository contents

`paper/emulator_methods_prd/` holds the compiled Track B PRD manuscript (`emulator_methods.{tex,bib,bbl,pdf}`), all nine audited vector PDF figures, `figure_manifest.json`, QA receipts (`9/9 PASS`), and plotting scripts. `src/` contains exact adapters, provenance/QA, transforms, ResMLP decoders, and training modules; `contracts/` and `configs/` record simulation contracts and protocols; `tests/` verifies software behavior; `site/` contains the live project dashboard. Raw simulation arrays and native binaries are stored externally on HPC/GPU storage.
