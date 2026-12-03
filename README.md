# Global coral reef thermal bleaching stress prediction (6COSC017C-n CW1)

Student ID: `00013219` | Module: `6COSC017C-n, Machine Learning and Data Analytics` | Marker: Ruslan Isaev

Code licence: MIT. Data licence: CC-BY 4.0 (OpenWaterAtlas v1.0.0, Zenodo DOI [10.5281/zenodo.20668393](https://doi.org/10.5281/zenodo.20668393)).

This project predicts active thermal bleaching stress on coral reefs from six open tables. They link ERA5 weather records with OBIS and GBIF marine sightings, NOAA Coral Reef Watch (CRW) bleaching alerts, OpenFlights air routes, OpenStreetMap site metadata, and ISO-3166 country centroids. Everything runs offline once packages are installed. No paid API keys are needed.

## Main findings

Raw annual mean air temperature fails to separate stressed reefs from unstressed ones. Its Mann-Whitney U test returns $p = 0.0527$ ($|r| = 0.068$, Spearman $\rho = +0.06$). Hot desert-bordered reefs in the Red Sea share the same yearly average as equatorial sites. Once we calculate annual temperature range (`air_temp_range`), the two classes pull cleanly apart ($|r| = 0.850$, $p = 1.82 \times 10^{-128}$). Stressed equatorial reefs sit inside a flat seasonal band under 2 degrees Celsius. Subtropical sites cool down in winter by roughly 10 degrees.

Standard random splits hide spatial overfitting here. On a stratified 20% test hold-out, Random Forest and XGBoost tie at ROC-AUC 0.9996 (F1 0.9892). That number drops once we hold out entire countries using 5-fold `StratifiedGroupKFold`. Across unseen nations, Random Forest leads at 0.8738 (±0.094), with Logistic Regression close behind at 0.8609 (±0.098). Both beat XGBoost (0.8453 ± 0.141), KNN (0.7940 ± 0.101), and RBF-SVC (0.7241 ± 0.094).

Refitting Random Forest on all 1,373 monitored reefs lets us score 529 unmonitored tropical coastal sites within 35 degrees of the equator, flagging 197 sites at probability 0.65 or higher. Most of them (176 sites) sit outside any listed Marine Protected Area. Busy dive hubs such as Hanifaru Bay in the Maldives and Anemone Reef near Phuket fall into that unprotected group.

## Model comparison

Every metric below comes from the untouched held-out test set ($n = 275$) and 5-fold country-blocked cross-validation across all 40 reef-zone countries.

| Algorithm | Family | TPR | TNR | Precision | F1 | ROC-AUC | PR-AUC | Brier | Spatial CV AUC | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest (selected) | Bagging ensemble | 0.9857 | 0.9926 | 0.9928 | 0.9892 | 0.9996 | 0.9996 | 0.0134 | 0.8738 ± 0.094 | 0.8417 |
| XGBoost | Gradient boosting | 0.9857 | 0.9926 | 0.9928 | 0.9892 | 0.9996 | 0.9996 | 0.0101 | 0.8453 ± 0.141 | 0.8292 |
| Logistic Regression | ElasticNet linear | 0.9643 | 0.9259 | 0.9310 | 0.9474 | 0.9840 | 0.9833 | 0.0473 | 0.8609 ± 0.098 | 0.8255 |
| K-Nearest Neighbors | Distance-based | 0.9857 | 0.9037 | 0.9139 | 0.9485 | 0.9829 | 0.9843 | 0.0489 | 0.7940 ± 0.101 | 0.7947 |
| RBF Support Vector Machine | Kernel margin | 0.9071 | 0.9407 | 0.9407 | 0.9236 | 0.9718 | 0.9722 | 0.0612 | 0.7241 ± 0.094 | 0.7570 |

## Repository layout

```text
.
├── app.py                                      # Main Streamlit dashboard and global map
├── pages/
│   ├── 1_Data_Exploration.py                   # Distributions, Mann-Whitney U, correlations, monthly climate
│   ├── 2_Preprocessing_and_Audit.py            # Raw error browser and live preprocessing comparison
│   ├── 3_Model_Training_and_Evaluation.py      # 5-model table, spatial CV, threshold slider, custom trainer
│   └── 4_Reef_Risk_Simulator_and_Screening.py  # 5-model risk simulator and 529-site screening table
├── src/
│   ├── data_pipeline.py                        # 6-table relational and Haversine joins, cleaning, features
│   ├── transformers.py                         # Train-only IQRWinsorizer transformer
│   ├── modeling.py                             # 60/20/20 split, GridSearchCV, spatial CV, ablations
│   ├── visualizations.py                       # 8 matplotlib/seaborn figures saved at 300 DPI
│   └── streamlit_utils.py                      # Cached data/model loaders and shared page layout
├── notebooks/
│   └── 01_coral_bleaching_ml_pipeline.ipynb    # Executed notebook reproducing the full workflow
├── data/
│   ├── raw/                                    # 6 OpenWaterAtlas CSV files, SHA256SUMS.txt, LICENSE.txt
│   └── processed/                              # Joined tables, unmonitored scores, data_audit.json
├── models/                                     # Saved joblib pipelines and experiment_results.json
├── figures/                                    # 8 report and notebook PNG figures
├── report/                                     # Coursework report (MLDA_CW1_00013219_Report.pdf)
├── tests/                                      # 10 pytest checks covering ETL, leakage, and all 5 app pages
├── pyproject.toml, uv.lock, requirements.txt   # Locked Python 3.12 dependencies
├── Dockerfile, docker-compose.yml              # Container setup exposing Streamlit on port 8501
└── LICENSE                                     # MIT code licence plus CC-BY 4.0 data attribution
```

## Setup and installation

Pick whichever environment tool you prefer. Every route installs the same pinned Python 3.12 packages.

### Using uv (recommended)

```bash
uv sync --python 3.12
shasum -a 256 -c data/raw/SHA256SUMS.txt
uv run pytest -v
```

### Using venv and pip

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pytest -v
```

### Using Docker

```bash
docker compose up --build
```

Once the container finishes starting, open `http://localhost:8501` in a browser.

## Running the workflow

Run these three scripts sequentially to rebuild processed tables, trained models, and figures from the raw CSV files:

```bash
uv run python -m src.data_pipeline
uv run python -m src.modeling
uv run python -m src.visualizations
```

Open the notebook interactively, or run every cell from the terminal:

```bash
uv run jupyter notebook notebooks/01_coral_bleaching_ml_pipeline.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_coral_bleaching_ml_pipeline.ipynb
```

Launch the five-page Streamlit app locally:

```bash
uv run streamlit run app.py
```

For cloud deployment, push this repository to GitHub and open [share.streamlit.io](https://share.streamlit.io). Set the entrypoint to `app.py` on Python 3.12. Streamlit reads `requirements.txt` and loads the serialized pipelines in `models/` on startup.

## Data provenance and attribution

The six raw CSV files come from Nitrovic, A. (2026), OpenWaterAtlas Spot-Climate-Species-Routes Dataset (v1.0.0), Zenodo (`https://doi.org/10.5281/zenodo.20668393`, CC-BY 4.0). We located the release under the EarthScience list of `awesome-public-datasets`. It has no Kaggle mirror.

Upstream providers credited under the CC-BY 4.0 chain include NOAA Coral Reef Watch (Public Domain; Liu et al., 2014), Open-Meteo and ECMWF ERA5 (CC-BY 4.0), Ocean Biodiversity Information System v3 (CC-BY 4.0), Global Biodiversity Information Facility (CC0 and CC-BY), OpenFlights Routes Database (CC-BY 3.0), Copernicus Marine Service, and OpenStreetMap Contributors (ODbL 1.0).
