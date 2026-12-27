Exploratory, after both campaigns had been studied. Frozen step 07 automatic Phase34 margins. No acoustic refit.
Policies: All4, TV_PV, SelectedPair (training-chosen pair), TV, FixedStage (24 orders, stagewise clearance, as step 08).
AdaptiveStage is omitted because steps 06 to 09 found it equal to FixedStage within 1 pp specificity.
Each policy is fitted at training sensitivity targets 70 to 99 percent; held-out operating points come from these rules.
Matched specificity = best held-out specificity among the policy's operating points whose held-out sensitivity is at least 85, 90 or 95 percent.
This envelope uses held-out sensitivity to place points and is descriptive, not a deployable threshold.
pAUC = area under that envelope for sensitivity from 0.80 to the highest held-out sensitivity reached by every policy except TV only (column pAUC_range), scaled to 0 to 1.
Intervals: 2000 person bootstrap draws on frozen decisions, seed 711. No multiplicity adjustment.
Decision map: for each cost and prevalence scenario, every policy's target is chosen on TRAINING rates by expected loss,
then scored on held-out visits with the same loss reweighted to that prevalence. Costs are hypothetical, FP = 1.
Audio excludes handling. No external validation.