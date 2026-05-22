# Final Model Summary

## Recommendation

Retain **two models** in the final workflow:

- **Logistic Regression** as the interpretable baseline
- **Final hybrid baseline raw** as the stronger final model

- Logistic Regression remains the clearest reproducible benchmark model.
- The final hybrid baseline raw has the best holdout F1 among the final shortlisted views.
- The calibrated hybrid view remains useful when probability reliability matters.
- The geo-context challenger and both CNN variants are credible challengers, but none beat the final hybrid baseline on the main holdout F1 story.

## Retained Baseline

The retained baseline in the active notebook workflow is **Logistic Regression** on the aligned top-25 feature table.

| Model | Role | Threshold | Holdout ROC-AUC | Holdout F1 | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | Interpretable baseline | 0.58 | 0.862041 | 0.630010 | 0.582631 | 0.685777 |

## Ranked Comparison

Ranked by holdout test F1.

| Rank | Model View | Selection Basis | Threshold | Test ROC-AUC | Test F1 | Precision | Recall | Delta vs Final Baseline F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Final hybrid baseline raw | validation-first chronological split | 0.58 | 0.901629 | 0.685286 | 0.630170 | 0.750966 | 0.000000 |
| 2 | Temporal CNN 14-day dilated | validation-first chronological split | 0.60 | 0.897144 | 0.682381 | 0.632020 | 0.741463 | -0.002905 |
| 3 | Geo-context challenger with climate isotonic view | validation-first plus time-aware calibration check | 0.34 | 0.901275 | 0.682286 | 0.627025 | 0.748228 | -0.003000 |
| 4 | Hybrid calibrated climate-regime isotonic | time-series OOF climate-regime isotonic | 0.34 | 0.901149 | 0.680325 | 0.614306 | 0.762242 | -0.004961 |
| 5 | Temporal CNN 14-day light | validation-first chronological split | 0.62 | 0.899158 | 0.674714 | 0.597811 | 0.774323 | -0.010572 |

## Reading Notes

- The calibrated hybrid row is the best **probability-reliability** view from calibration work, not the best raw classification winner.
- The dilated CNN was the strongest CNN side experiment and slightly beat the older uncalibrated winner-calibration raw view, but it still stayed below the stricter final hybrid baseline selected in the refinement pass.
- The geo-context challenger improved the richer calibrated selection-side story, but it still did not surpass the final hybrid baseline on holdout F1.

## Robustness Notes

- The final winner was also checked as a **stability** question rather than another performance-tuning question.
- Across rolling chronological windows, the retained CatBoost winner stayed close to its main holdout result:
  - mean rolling-window test F1: `0.6800`
  - rolling-window F1 standard deviation: `0.0085`
  - mean rolling-window ROC-AUC: `0.9037`
- Season-level performance stayed credible in every season, with the strongest F1 in **Winter** and the weakest in **Summer**, which is meteorologically plausible rather than suspicious.
- Climate-regime performance stayed strongest in **Winter dominant** regions and weakest in **Arid** regions, but the model remained usable across all retained regimes instead of succeeding only in one narrow environmental setting.
- Location-level robustness showed meaningful variation across stations, but not collapse. That matters more for credibility than a tiny extra headline gain.

## Source Files

- Retained baseline summary: `C:\Users\user 1\Desktop\feb26_bds_int_weather\models\final_winner_package\retained_logistic_baseline_summary.json`
- Final winner package: `C:\Users\user 1\Desktop\feb26_bds_int_weather\models\final_winner_package\final_hybrid_refinement_summary.json`
- Calibration package: `C:\Users\user 1\Desktop\feb26_bds_int_weather\models\final_winner_package\winner_calibration_summary.json`
- Robustness validation: `C:\Users\user 1\Desktop\feb26_bds_int_weather\models\final_winner_package\robustness_summary.json`
- Ranked shortlist comparison: `C:\Users\user 1\Desktop\feb26_bds_int_weather\models\final_winner_package\final_model_comparison.csv`
- Deep challenger summaries: `C:\Users\user 1\Desktop\feb26_bds_int_weather\models\final_winner_package\dense_nn_summary.json`, `C:\Users\user 1\Desktop\feb26_bds_int_weather\models\final_winner_package\lstm_summary.json`, `C:\Users\user 1\Desktop\feb26_bds_int_weather\models\final_winner_package\gru_summary.json`, `C:\Users\user 1\Desktop\feb26_bds_int_weather\models\final_winner_package\attention_summary.json`


