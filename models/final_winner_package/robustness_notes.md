# Robustness Validation Notes

## Goal

Show that the retained CatBoost winner is credible across time, geography, and seasonal structure rather than only on one favorable split.

## Clean Scientific Blocks

This robustness file answers only the stability question. It does not repeat:

- threshold optimization
- hyperparameter retuning
- feature-extension testing
- probability calibration benchmarking

Those questions belong to their own experiment blocks. Here the model family, feature set, and selection rule stay fixed.

## Stability Checks

1. Rolling time-window validation:
   - train on earlier periods
   - validate on the next block
   - test on the following block
2. Segmented holdout validation for the locked best candidate:
   - by location
   - by season
   - by climate regime

## Interpretation Plan

- If scores remain stable across windows, the model looks temporally credible.
- If scores remain reasonable across seasons and climate regimes, the winner looks geographically defensible.
- If a few locations are weaker, that becomes a limitation to discuss rather than something hidden inside one global score.

