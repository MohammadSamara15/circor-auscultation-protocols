CirCor 12 | Exploratory post hoc decision analysis
Unit: one prevalence, false-negative price, audio price and sensitivity floor in a given evaluation design.
Each floor has 144 equally weighted scenarios. These are not independent samples. No scenario-level inference.
The training selector is frozen. Seven comparator families use their own training-selected operating points.
The benchmark is the least costly of those seven achieving the observed test floor. It is a retrospective reference only.
Signed gap = selector loss minus benchmark loss, conditional on both being feasible.
Regret = positive part of signed gap, equivalent to including the selector itself among the candidates.
Grouped CV can combine different families by fold, so negative signed gaps are preserved and flagged.
Temporal selection is one family per scenario. Ties use a tolerance of 1e-10.
Floor violations have missing regret, never zero. Shortfall is in sensitivity percentage points.
Relative regret (%) uses best feasible comparator loss as denominator. Means average scenario-specific ratios.
Loss is hypothetical in false-positive units per visit, not currency. Per 1000 scales this loss gap by 1000.
The original costs, prevalence weighting and selected policies are unchanged. Both campaigns informed development.
No paired regret confidence intervals can be reconstructed from aggregate step 11 summaries alone.

Source SHA256 f17c57d7361c92395ba47be3e5adfb560c49d0694a0598e08eb85f7def0fbc14