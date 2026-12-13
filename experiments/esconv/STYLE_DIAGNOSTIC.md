# Post-test diagnostic of the within-dialogue mixture

Specified **after** reading the v1 primary results. This is exploratory and cannot rehabilitate a negative held-out result. Neither official validation nor test conversations will enter this diagnostic. Preserve all v1 scores unchanged.

The paired H2 result tells us that blending earlier actions lowers loss against one unblended model. It does not show that dialogue-specific information is responsible. Increasing shrinkage alone could repair an overconfident count estimator. Does the content of the actions help after matching the extra probability mass? Do actions older than the three-label context provide any additional information?

Use five whole-conversation folds on the original 910 training dialogues (sklearn KFold, shuffle, random_state 771). Refit every count and prior on the other four folds. Evaluate all 12,271 eligible targets once out-of-fold. Keep depth 3, stage, gap, tilt 0.5 and all three original shrinkage strengths 4, 16, 64. No selection. For an unblended base p and m observed strategy labels set W = sum(0.7^i, i = 0...m−1). Compare p to (12p + Wq)/(12+W) for these fixed q:

- Training-fold global smoothed prior.
- Recent labels with the original decay 0.7, normalized.
- Equal proportions over all m labels.
- Point mass on the last label.
- Normalized recency weights over the labels **before** the last three. For m ≤ 3 use the global prior. The contrast against global on m > 3 isolates what the additional labels tell us beyond the count model's direct context. It cannot identify a person-specific causal effect.

Report NLL in nats per target, macro-F1, accuracy and confidence summaries. For NLL report paired descriptive intervals using 5,000 dialogue bootstraps, seed 711, plus the individual fold contrasts. Keep predictions fixed when resampling. These intervals ignore dependence from overlapping training folds, so no null-hypothesis tests or additional confirmatory claims. Check support of the most specific context (zero, 1–4, 5–19, ≥20 training-fold examples). This is a diagnostic for sparse counts, not an independent replication.
