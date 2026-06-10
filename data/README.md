# Data Inventory

The project keeps data assets in three groups.

| Folder | Content | Git storage |
| --- | --- | --- |
| `data/raw/` | Original weather dataset | Git LFS |
| `data/processed/` | Modeling tables, feature rankings, selected feature lists, and location metadata | Git LFS for large modeling tables, normal Git for small metadata files |
| `data/external/` | Station and climate reference files | Normal Git |

Large CSV datasets are stored with Git LFS so the repository keeps lightweight pointers in GitHub while the file content is handled by LFS storage.

The current tracked large datasets are:

| File | Size | Role |
| --- | ---: | --- |
| `data/raw/weatherAUS.csv` | 13.44 MB | Original weather data |
| `data/processed/rain_model_dataset.csv` | 90.69 MB | Main processed modeling table |
| `data/processed/rain_model_dataset_aligned.csv` | 99.25 MB | Aligned processed table used by the Phase 1 baseline |
| `data/processed/rain_model_dataset_feature_experiments.csv` | 121.51 MB | Extended processed table used for feature experiments |

Small processed metadata files are tracked directly in Git:

| File | Role |
| --- | --- |
| `data/processed/locations_metadata.csv` | Station metadata used by the Streamlit app |
| `data/processed/ines_feature_ranking.csv` | Feature ranking output |
| `data/processed/ines_feature_ranking_aligned.csv` | Aligned feature ranking output |
| `data/processed/ines_feature_ranking_feature_experiments.csv` | Feature-experiment ranking output |
| `data/processed/ines_selected_top25_features.txt` | Selected top-25 feature list |
| `data/processed/ines_selected_top25_features_aligned.txt` | Aligned top-25 feature list used by Phase 1 |
| `data/processed/ines_selected_top25_features_feature_experiments.txt` | Feature-experiment top-25 feature list |

The Phase 2 data-versioning direction is Git LFS for the current GitHub repository, with DVC as the next option once a shared remote storage location is selected.
