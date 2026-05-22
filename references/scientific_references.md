# Scientific References Used In This Project

This file collects the scientific journal references that were actually used to ground the main method families in the `RainTomorrow` project.

These same references are already cited inside [reports/project_docs/final_experiment_stage.md](C:\Users\user 1\Desktop\feb26_bds_int_weather\reports\project_docs\final_experiment_stage.md), but this copy keeps them in the project `references/` section for easier review.

## Missing-Data Modeling And Imputation

- van Buuren, S., & Groothuis-Oudshoorn, K. (2011). *Journal of Statistical Software*, 45(3). https://doi.org/10.18637/jss.v045.i03
- Troyanskaya, O. et al. (2001). *Bioinformatics*, 17(6). https://doi.org/10.1093/bioinformatics/17.6.520
- Teegavarapu, R. S. V., & Chandramouli, V. (2005). *Journal of Hydrology*, 312(1-4). https://doi.org/10.1016/j.jhydrol.2005.02.015

Used here for:
- missingness-aware design choices
- neighbor-style imputation baselines
- spatial same-date donor filling and fallback logic in the hybrid pipeline

## Weather Modeling With Boosted Trees And Deep Learning

- Niu, X. et al. (2021). *Atmosphere*, 12(12), 1618. https://doi.org/10.3390/atmos12121618
- Wani, S. et al. (2024). *Scientific Reports*, 14, 27876. https://doi.org/10.1038/s41598-024-77687-x
- Ni, L. et al. (2020). *Journal of Hydrology*, 583, 124296. https://doi.org/10.1016/j.jhydrol.2019.124296
- Guo, Y. et al. (2025). *Atmosphere*, 16(3), 333. https://doi.org/10.3390/atmos16030333

Used here for:
- CatBoost and XGBoost rainfall-model benchmarking
- the retained hybrid winner comparison
- LSTM and GRU temporal-sequence benchmarks
- the later attention-based rainfall benchmark

## Probability Calibration And Reliability

- Gneiting, T. et al. (2007). *Journal of the Royal Statistical Society: Series B*, 69(2). https://doi.org/10.1111/j.1467-9868.2007.00587.x
- Bröcker, J., & Smith, L. A. (2007). *Weather and Forecasting*, 22(3). https://doi.org/10.1175/WAF993.1
- Silva Filho, T. M. et al. (2023). *Machine Learning*, 112. https://doi.org/10.1007/s10994-023-06336-7

Used here for:
- calibration benchmarking after the winner was fixed
- reliability diagrams
- Brier score and log-loss interpretation
- isotonic probability calibration by season and climate regime

## Notes

- This file is limited to the scientific references that were explicitly used to justify the main method families kept in the project.
- Climate maps, station links, and other external data/context links remain in [links.md](C:\Users\user 1\Desktop\feb26_bds_int_weather\references\links.md).
