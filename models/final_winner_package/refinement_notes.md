# Final Hybrid Refinement Notes

## Goal

The last neutral improvement pass builds on the locked hybrid CatBoost winner:

1. threshold optimization on the current baseline
2. a compact CatBoost retune on the 68-feature baseline
3. the best small geo-context extension with threshold and calibration checked jointly
4. SHAP explanations for the final selected variant

## Selection Rules

1. Keep the same chronological train / validation / test protocol.
2. Fit models on train only for validation-based selection, then refit on train+validation for test.
3. Use validation F1 as the main operating-threshold selection metric.
4. Evaluate calibration with time-aware climate-regime isotonic calibration because that was the recommended family in the locked winner analysis.
5. Promote a challenger only if it improves the holdout story without breaking the validation story.

