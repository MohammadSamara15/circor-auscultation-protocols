CirCor 11 | Exploratory analysis after both campaigns were reviewed.
Frozen automatic scores from 07. Existing 08 rules fitted at integer training sensitivity targets 70-99.
No acoustic refits. The same 08 cost function tunes stage rules. Scenario optimization selects among these fitted rules, not new orders.
PositiveOnly and All4 share all decisions. Their duration differs. SelectedPair may duplicate TV_PV.
OperatingPoints reports achieved sensitivity, specificity and audio. Pareto considers all three objectives at observed prevalence.
Matched reports best observed specificity at or above each minimum held-out sensitivity. Actual sensitivity can exceed it.
Scaled pAUC is the exact mean step-envelope specificity on 80-95 or 85-95 percent sensitivity. It is not conventional ROC partial area.
No extrapolation. Missing values indicate insufficient support. Check boot_defined and defined_fraction before interpreting intervals.
Paired contrasts use common defined draws only, method minus reference. These exploratory intervals are not multiplicity adjusted.
All training choices use outer-training OOF predictions. Each fold chooses a feasible target within each policy.
TrainingSelector evaluates the actual training-chosen policy on held-out data. Exact training ties use first listed policy, tracked in FoldChoices.
DecisionMap compares held-out results for each policy at training-chosen targets. Its winners are descriptive and not a deployment rule.
Loss = prevalence * FN cost * (1-sensitivity) + (1-prevalence) * (1-specificity) + cost per 20s * reweighted audio / 20.
Audio is reweighted from class-specific means. Scenarios assume stable conditional rates and durations. Costs are hypothetical.
2000 paired participant resamples, seed 711, fixed predictions and trained choices. No refitting or uncertainty in prevalence or cost.
boot_best_feasible is frequency of minimum loss among policies meeting the floor in each draw, splitting ties.
boot_none_feasible is mass with no qualifying policy. boot_best_cost_only ignores the test floor for training-constrained candidates.
Bootstrap shares measure empirical stability, not posterior probabilities. Grid counts are not population probabilities.
Grouped04 and Temporal overlap. Time denotes recorded audio. Report violations of the training target on test.