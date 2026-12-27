Exploratory comparison after both campaigns had been studied. No external validation.
The segmenter is trained with phase annotations only on disjoint incomplete 2014 visits.
At inference only current site audio enters automatic Phase34. Target TSVs score segmentation on labeled frames only.
Frame F1 is pooled by recording site and campaign, not an event timing score. Missing predicted phases remain as NaN for HGB.
TSV comparator uses frozen step 05 margins. Raw AUROC and AP use maximum site margin. Policies are fitted separately per source.
As in step 06, fixed order searches 24 permutations, adaptive changes continuation only. First site is shared within source.
Paired intervals compare adaptive minus baseline WITHIN source, conditional on predictions, not Auto versus TSV.
Costs hypothetical FP=1, FN=10 (5,20 scenarios), audio=.02/20s. Savings concern duration, not clinical workflow.
Training target 90 percent sensitivity is not guaranteed at test. No clinical equivalence claim.