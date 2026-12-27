# Reduced-site auscultation protocols for pediatric murmur screening

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25681774.svg)](https://doi.org/10.5281/zenodo.25681774)

Code and derived results for the manuscript:

> Samara, M.N.; Samara, W.; Al-Obeidallah, M.; Harry, K. *Threshold Transfer Bias in the Evaluation of Reduced-Site Auscultation Protocols for Pediatric Murmur Screening: A Sensitivity-Matched Analysis of the CirCor DigiScope Dataset.* Submitted to *Diagnostics* (MDPI).

The study compares visit protocols that record fewer auscultation sites, or stop early, on the CirCor DigiScope Phonocardiogram Dataset v1.0.3. It shows that comparisons at thresholds transferred from training data reverse between child-grouped cross-validation and temporal validation, while comparisons at matched held-out sensitivity do not.

## Data

The CirCor DigiScope Phonocardiogram Dataset v1.0.3 is available from PhysioNet (https://doi.org/10.13026/tshs-mw03) under the Open Data Commons Attribution License v1.0. It is **not** included here. Download the archive and save it as `CirCor_1.0.3.zip`. Step 01 checks its SHA-256 hash:

```
8c8126c36f3b566b898a4d16f78e2370790fe2eec85a0ac30f7cb2109b23616d
```

## Repository layout

| Folder | Contents |
|---|---|
| `pipeline/` | The twelve analysis steps, one script each, in the order they were run |
| `results/` | Derived result tables (no audio, no identifiers) used for every number, table and figure in the paper |
| `figures/` | `make_figures.py`, which redraws Figures 1 to 4 from `results/` |

## Pipeline

| Step | Script | Purpose |
|---|---|---|
| 01 | `CirCor_01_feasibility_audit.py` | Archive audit, visit linkage, eligibility |
| 02 | `CirCor_02_annotation_replay.py` | Expert murmur-location coverage of every site subset (no model) |
| 03 | `CirCor_03_primary_cohort.py`, `CirCor_03b_early_stopping_feasibility.py` | Primary cohort and early-stopping feasibility pilot |
| 04 | `CirCor_04_baseline_policies.py` | Grouped folds, temporal split, baseline policies |
| 05 | `CirCor_05_diagnostics.py` | Site classifiers on reference segmentation, calibration, shift |
| 06 | `CirCor_06_adaptive_routing.py` | Fixed-order and adaptive stagewise routing |
| 07 | `CirCor_07_automatic_segmentation.py` | Automatic segmentation (MLP + cyclic Viterbi) and frozen site scores used in the paper |
| 08 | `CirCor_08_training_targets.py` | All protocols at training sensitivity targets 70 to 99% |
| 09 | `CirCor_09_robustness.py` | Holm-adjusted paired tests, calibration, robustness |
| 10 | `CirCor_10_matched_and_decision_map.py` | Sensitivity-matched comparison and cost decision map |
| 11 | `CirCor_11_matched_selector.py` | Matched comparison with adaptive stopping; training-based protocol selection |
| 12 | `CirCor_12_decision_regret.py` | Regret of the frozen training-based selections |

Each step reads earlier outputs, verifies their hashes and writes a time-stamped folder with a `Readme.txt`.

### Running

The scripts were written as single Google Colab cells (CPU only). Each mounts Google Drive and expects this layout:

```
MyDrive/Healthcare_Research_Bank/
    01_Raw/CirCor_1.0.3.zip
    CirCor_Adaptive_Study/          # created by the steps
```

To run elsewhere, replace the `drive.mount(...)` call and the root path in the `main` function at the bottom of each script with a local folder. Steps 07 to 12 reproduce the results in the paper; steps 01 to 06 document how the analysis developed. Random seeds are fixed (711 unless stated in a script).

```bash
pip install -r requirements.txt
python figures/make_figures.py      # redraws Figures 1 to 4 from results/
```

## Status of the analysis

This is an exploratory, retrospective analysis. Both campaigns were inspected before steps 07 to 12 were defined, no threshold or protocol was chosen on held-out data, and no external dataset was available. See Note S1 of the Supplementary Materials.

## Citation

If you use this code, please cite the article and the archived release, https://doi.org/10.5281/zenodo.25681774 (see `CITATION.cff`), and the CirCor dataset:

- Oliveira, J. et al. The CirCor DigiScope dataset: from murmur detection to murmur classification. *IEEE J. Biomed. Health Inform.* 2022, 26, 2524–2535. https://doi.org/10.1109/JBHI.2021.3137048
- Goldberger, A.L. et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 2000, 101, e215–e220. https://doi.org/10.1161/01.CIR.101.23.e215

## License

Code: MIT (see `LICENSE`). Derived tables in `results/` are derived from the CirCor dataset and are shared under its Open Data Commons Attribution License v1.0.
