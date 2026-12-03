"""Load, clean, join, and engineer features for the OpenWaterAtlas v1.0.0 dataset."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

EARTH_RADIUS_KM = 6371.0088

# Columns with >75% missingness or direct metadata leakage
SPARSE_DROP_COLS = [
    "visibility_m_avg",
    "min_depth_m",
    "max_depth_m",
    "water_temp_c_min",
    "water_temp_c_max",
    "current_strength",
    "mpa_name",
]

NUMERIC_FEATURES = [
    # Location and seasonal timing (no longitude or country IDs)
    "abs_lat",
    "hemisphere_north",
    "dist_from_country_centroid_km",
    "best_months_count",
    "peak_season_sin",
    "peak_season_cos",
    "in_mpa_flag",
    "n_dive_types",
    # Weather features from ERA5
    "wind_p50_mean",
    "wind_p50_max",
    "wind_p50_std",
    "wind_p90_mean",
    "wind_gust_ratio",
    "wind_seasonality_cv",
    "air_temp_mean",
    "air_temp_min",
    "air_temp_max",
    "air_temp_std",
    "air_temp_range",
    "precip_mean",
    "precip_max",
    "precip_concentration",
    "dry_months_count",
    "thermal_wind_stress_idx",
    # Species counts and diversity from OBIS/GBIF
    "log_species_richness",
    "log_total_obs",
    "shannon_diversity",
    "pielou_evenness",
    "reef_indicator_ratio",
    "megafauna_present",
    "modern_obs_span_yr",
    # Airport proximity and route counts
    "log_nearest_airport_km",
    "log_nearest_hub_km",
    "log_nearest_airport_routes",
    "airports_within_100km",
    "tourism_accessibility_idx",
    # Missingness flags
    "has_climate_data",
    "has_species_data",
    "has_best_months",
]

CATEGORICAL_FEATURES = [
    "activity_clean",
    "difficulty_clean",
]

# Raw subset used for the baseline ablation
BASELINE_NUMERIC_FEATURES = [
    "abs_lat",
    "in_mpa_flag",
    "wind_p50_mean",
    "wind_p90_mean",
    "air_temp_mean",
    "precip_mean",
    "n_species",
    "total_obs",
    "nearest_airport_km",
    "nearest_airport_routes",
]


def haversine_matrix_km(
    lat1_deg: np.ndarray,
    lon1_deg: np.ndarray,
    lat2_deg: np.ndarray,
    lon2_deg: np.ndarray,
) -> np.ndarray:
    """Compute pairwise geodesic distances (km) on WGS-84 sphere between two coordinate arrays."""
    lat1 = np.radians(lat1_deg)[:, None]
    lon1 = np.radians(lon1_deg)[:, None]
    lat2 = np.radians(lat2_deg)[None, :]
    lon2 = np.radians(lon2_deg)[None, :]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return EARTH_RADIUS_KM * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def haversine_pairwise_km(
    lat1_deg: np.ndarray,
    lon1_deg: np.ndarray,
    lat2_deg: np.ndarray,
    lon2_deg: np.ndarray,
) -> np.ndarray:
    """Element-wise Haversine distance (km) between equal-length coordinate vectors."""
    lat1 = np.radians(lat1_deg)
    lon1 = np.radians(lon1_deg)
    lat2 = np.radians(lat2_deg)
    lon2 = np.radians(lon2_deg)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return EARTH_RADIUS_KM * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_raw_tables(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load all 6 raw OpenWaterAtlas CSV tables from disk."""
    table_names = [
        "spots",
        "countries",
        "monthly_climate",
        "species_by_spot",
        "airports",
        "airport_routes",
    ]
    tables: dict[str, pd.DataFrame] = {}
    for name in table_names:
        path = raw_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing raw dataset file: {path}")
        tables[name] = pd.read_csv(path)
    return tables


def _parse_best_months(val: Any) -> tuple[int, float, float]:
    """Parse comma-separated best_months string into count and circular phase (sin, cos)."""
    if pd.isna(val) or str(val).strip() == "":
        return 0, np.nan, np.nan
    tokens = [t.strip() for t in str(val).strip("[]").split(",") if t.strip()]
    months = []
    for t in tokens:
        try:
            m = int(float(t))
            if 1 <= m <= 12:
                months.append(m)
        except ValueError:
            continue
    if not months:
        return 0, np.nan, np.nan
    angles = np.array(months, dtype=float) * (2.0 * math.pi / 12.0)
    mean_sin = float(np.mean(np.sin(angles)))
    mean_cos = float(np.mean(np.cos(angles)))
    return len(set(months)), mean_sin, mean_cos


def _parse_dive_types_count(val: Any) -> int:
    """Count integer tags in PostgreSQL/JSON-like dive_type_ids array string."""
    if pd.isna(val):
        return 0
    s = str(val).strip().strip("[]")
    if not s:
        return 0
    return len([x for x in s.split(",") if x.strip()])


def build_master_dataset(
    raw_dir: Path = RAW_DIR,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Join all six raw CSVs, clean data errors, and build the reef modeling table."""
    tables = load_raw_tables(raw_dir)
    spots = tables["spots"].copy()
    countries = tables["countries"].copy()
    climate = tables["monthly_climate"].copy()
    species = tables["species_by_spot"].copy()
    airports = tables["airports"].copy()
    routes = tables["airport_routes"].copy()

    audit: dict[str, Any] = {
        "raw_shapes": {k: [int(v.shape[0]), int(v.shape[1])] for k, v in tables.items()},
        "errors_detected": {},
        "join_coverage": {},
        "cleaning_actions": [],
    }

    # Check coordinates, duplicate slugs, and co-located spots
    invalid_coords = int(
        ((spots["lat"].abs() > 90) | (spots["lon"].abs() > 180) | ((spots["lat"] == 0) & (spots["lon"] == 0))).sum()
    )
    spots["coord_key"] = spots["lat"].round(4).astype(str) + "_" + spots["lon"].round(4).astype(str)
    colocated_pairs = int((spots.groupby("coord_key").size() > 1).sum())
    colocated_rows = int(spots.duplicated(subset=["coord_key", "activity"], keep=False).sum())
    repeated_slugs = int((spots.groupby("slug").size() > 1).sum())
    country_slug_unique = int(spots.duplicated(subset=["country_slug", "slug"]).sum())

    audit["errors_detected"]["invalid_coordinates"] = invalid_coords
    audit["errors_detected"]["colocated_coordinate_pairs"] = colocated_pairs
    audit["errors_detected"]["colocated_same_activity_rows"] = colocated_rows
    audit["errors_detected"]["repeated_slug_strings_across_countries"] = repeated_slugs
    audit["errors_detected"]["duplicate_country_slug_pairs"] = country_slug_unique

    # Check mismatches between NOAA status and DHW
    has_status = spots["bleaching_status"].notna()
    no_stress_pos_dhw = int(((spots["bleaching_status"] == "no_stress") & (spots["bleaching_dhw"] > 0)).sum())
    watch_high_dhw = int(((spots["bleaching_status"] == "watch") & (spots["bleaching_dhw"] >= 4.0)).sum())
    no_stress_missing_dhw = int(((spots["bleaching_status"] == "no_stress") & spots["bleaching_dhw"].isna()).sum())
    audit["errors_detected"]["noaa_no_stress_with_residual_dhw_gt_0"] = no_stress_pos_dhw
    audit["errors_detected"]["noaa_watch_with_dhw_ge_4"] = watch_high_dhw
    audit["errors_detected"]["noaa_no_stress_missing_dhw"] = no_stress_missing_dhw
    audit["cleaning_actions"].append(
        f"Audited {no_stress_pos_dhw + watch_high_dhw} NOAA CRW status-vs-DHW residual discordances "
        f"and {no_stress_missing_dhw} missing DHW records; excluded bleaching_dhw from model predictors "
        "to eliminate co-measurement target leakage while constructing a reconciled sensitivity target."
    )

    # Check species observation year bounds
    pre_1800_rows = int((species["first_year"] < 1800).sum())
    pre_1950_rows = int((species["first_year"] < 1950).sum())
    future_year_rows = int((species["last_year"] > 2026).sum())
    inverted_year_rows = int((species["first_year"] > species["last_year"]).sum())
    missing_family_rows = int(species["family"].isna().sum())
    missing_year_rows = int(species["first_year"].isna().sum())

    audit["errors_detected"]["species_pre_1800_whaling_logbook_rows"] = pre_1800_rows
    audit["errors_detected"]["species_pre_1950_archival_rows"] = pre_1950_rows
    audit["errors_detected"]["species_future_year_rows"] = future_year_rows
    audit["errors_detected"]["species_inverted_year_rows"] = inverted_year_rows
    audit["errors_detected"]["species_missing_family_rows"] = missing_family_rows
    audit["errors_detected"]["species_missing_year_rows"] = missing_year_rows

    # Keep only modern observation years (1950 to 2026); drops future typos and old archival logs
    species["first_year_modern"] = species["first_year"].where(
        (species["first_year"] >= 1950) & (species["first_year"] <= 2026), np.nan
    )
    species["last_year_modern"] = species["last_year"].where(
        (species["last_year"] >= 1950) & (species["last_year"] <= 2026), np.nan
    )
    species["modern_span"] = (species["last_year_modern"] - species["first_year_modern"]).clip(lower=0)
    audit["cleaning_actions"].append(
        f"Filtered {future_year_rows} impossible future-year observations (years 2107 and 2930) and "
        f"{pre_1950_rows} pre-1950 archival artifacts (including year 1 and {pre_1800_rows} pre-1800 "
        "Linnaean-taxonomy / whaling-logbook records) when computing contemporary marine monitoring spans."
    )

    # Sanity check climate ranges
    clim_bad_wind = int(
        ((climate["wind_kn_p50_mean"] > climate["wind_kn_p90_mean"]) | (climate["wind_kn_p50_mean"] < 0)).sum()
    )
    clim_neg_precip = int((climate["precip_mm_mean"] < 0).sum())
    audit["errors_detected"]["climate_wind_order_or_negative_errors"] = clim_bad_wind
    audit["errors_detected"]["climate_negative_precip_errors"] = clim_neg_precip

    sparse_missing_pct = {c: round(float(spots[c].isna().mean() * 100.0), 2) for c in SPARSE_DROP_COLS}
    audit["errors_detected"]["ultra_sparse_columns_missing_pct"] = sparse_missing_pct
    audit["cleaning_actions"].append(
        "Dropped 7 ultra-sparse / leaky columns (>75% missingness): " + ", ".join(SPARSE_DROP_COLS)
    )

    # Merge rare activity and difficulty labels
    spots["in_mpa_flag"] = (spots["in_mpa"].astype(str).str.lower() == "t").astype(int)
    raw_rare_act = int(spots["activity"].isin(["freedive", "snorkel"]).sum())
    spots["activity_clean"] = spots["activity"].replace({"freedive": "other_subsurface", "snorkel": "other_subsurface"})
    raw_expert_diff = int((spots["difficulty"] == "expert").sum())
    spots["difficulty_clean"] = (
        spots["difficulty"].fillna("unknown").replace({"expert": "advanced_expert", "advanced": "advanced_expert"})
    )
    audit["errors_detected"]["rare_activity_rows_consolidated"] = raw_rare_act
    audit["errors_detected"]["rare_expert_difficulty_rows_consolidated"] = raw_expert_diff
    audit["cleaning_actions"].append(
        f"Consolidated {raw_rare_act} ultra-rare activity labels (freedive/snorkel -> other_subsurface), "
        f"{raw_expert_diff} expert difficulty rows into advanced_expert, and explicitly encoded missing difficulty as 'unknown'."
    )

    # Join countries
    countries_slim = countries[["country_code", "iso3", "name_en", "lat", "lon"]].rename(
        columns={"name_en": "country_name", "lat": "country_lat", "lon": "country_lon"}
    )
    master = spots.merge(countries_slim, on="country_code", how="left", validate="many_to_one")
    audit["join_coverage"]["countries_matched_spots"] = int(master["country_name"].notna().sum())

    # Aggregate monthly climate to one row per spot
    clim = climate.copy()
    clim["is_dry_month"] = (clim["precip_mm_mean"] < 1.0).astype(int)
    clim_agg = (
        clim.groupby("spot_id", as_index=False)
        .agg(
            wind_p50_mean=("wind_kn_p50_mean", "mean"),
            wind_p50_max=("wind_kn_p50_mean", "max"),
            wind_p50_std=("wind_kn_p50_mean", "std"),
            wind_p90_mean=("wind_kn_p90_mean", "mean"),
            air_temp_mean=("air_temp_c_mean", "mean"),
            air_temp_min=("air_temp_c_mean", "min"),
            air_temp_max=("air_temp_c_mean", "max"),
            air_temp_std=("air_temp_c_mean", "std"),
            precip_mean=("precip_mm_mean", "mean"),
            precip_max=("precip_mm_mean", "max"),
            dry_months_count=("is_dry_month", "sum"),
            climate_months_n=("month", "nunique"),
        )
        .rename(columns={"spot_id": "id"})
    )
    master = master.merge(clim_agg, on="id", how="left", validate="one_to_one")
    audit["join_coverage"]["monthly_climate_matched_spots"] = int(master["wind_p50_mean"].notna().sum())

    # Aggregate species sightings and compute Shannon diversity per spot
    sp = species.copy()
    sp["is_elasmobranch"] = (sp["class"] == "Elasmobranchii").astype(int)
    sp["is_anthozoa"] = (sp["class"] == "Anthozoa").astype(int)
    sp["is_mammal"] = (sp["class"] == "Mammalia").astype(int)
    sp["is_cnidaria"] = (sp["phylum"] == "Cnidaria").astype(int)
    sp["is_mollusca"] = (sp["phylum"] == "Mollusca").astype(int)
    sp["is_echinodermata"] = (sp["phylum"] == "Echinodermata").astype(int)
    sp["is_chordata"] = (sp["phylum"] == "Chordata").astype(int)

    spot_totals = sp.groupby("spot_id")["observations"].transform("sum")
    p_i = np.where(spot_totals > 0, sp["observations"] / spot_totals, 0.0)
    sp["neg_p_ln_p"] = np.where(p_i > 0, -p_i * np.log(np.where(p_i > 0, p_i, 1.0)), 0.0)

    spec_agg = (
        sp.groupby("spot_id", as_index=False)
        .agg(
            n_species=("scientific_name", "nunique"),
            total_obs=("observations", "sum"),
            shannon_diversity=("neg_p_ln_p", "sum"),
            n_elasmobranch=("is_elasmobranch", "sum"),
            n_anthozoa=("is_anthozoa", "sum"),
            n_mammal=("is_mammal", "sum"),
            n_cnidaria=("is_cnidaria", "sum"),
            n_mollusca=("is_mollusca", "sum"),
            n_echinodermata=("is_echinodermata", "sum"),
            n_chordata=("is_chordata", "sum"),
            modern_obs_span_yr=("modern_span", "max"),
        )
        .rename(columns={"spot_id": "id"})
    )
    master = master.merge(spec_agg, on="id", how="left", validate="one_to_one")
    audit["join_coverage"]["species_matched_spots"] = int(master["n_species"].notna().sum())

    # Count routes per airport and find nearest airport and major hub (>=20 routes)
    out_deg = routes.groupby("source_iata").size().rename("out_routes")
    in_deg = routes.groupby("dest_iata").size().rename("in_routes")
    air_enriched = airports.merge(out_deg, left_on="iata", right_index=True, how="left")
    air_enriched = air_enriched.merge(in_deg, left_on="iata", right_index=True, how="left")
    air_enriched["out_routes"] = air_enriched["out_routes"].fillna(0).astype(int)
    air_enriched["in_routes"] = air_enriched["in_routes"].fillna(0).astype(int)
    air_enriched["total_routes"] = air_enriched["out_routes"] + air_enriched["in_routes"]
    active_air = air_enriched[air_enriched["total_routes"] > 0].reset_index(drop=True)
    hub_air = air_enriched[air_enriched["out_routes"] >= 20].reset_index(drop=True)
    audit["join_coverage"]["airports_with_active_routes"] = int(len(active_air))
    audit["join_coverage"]["major_aviation_hubs_ge20_out_routes"] = int(len(hub_air))

    dist_active = haversine_matrix_km(
        master["lat"].to_numpy(),
        master["lon"].to_numpy(),
        active_air["lat"].to_numpy(),
        active_air["lon"].to_numpy(),
    )
    nearest_idx = dist_active.argmin(axis=1)
    master["nearest_airport_km"] = dist_active[np.arange(len(master)), nearest_idx]
    master["nearest_airport_routes"] = active_air["out_routes"].to_numpy()[nearest_idx]
    master["nearest_airport_iata"] = active_air["iata"].to_numpy()[nearest_idx]
    master["nearest_airport_name"] = active_air["name"].to_numpy()[nearest_idx]
    master["airports_within_100km"] = (dist_active <= 100.0).sum(axis=1)

    dist_hubs = haversine_matrix_km(
        master["lat"].to_numpy(),
        master["lon"].to_numpy(),
        hub_air["lat"].to_numpy(),
        hub_air["lon"].to_numpy(),
    )
    master["nearest_hub_km"] = dist_hubs.min(axis=1)
    audit["join_coverage"]["aviation_spatial_join_spots"] = int(master["nearest_airport_km"].notna().sum())

    # Derived features
    master["abs_lat"] = master["lat"].abs()
    master["hemisphere_north"] = (master["lat"] >= 0).astype(int)
    master["dist_from_country_centroid_km"] = haversine_pairwise_km(
        master["lat"].to_numpy(),
        master["lon"].to_numpy(),
        master["country_lat"].to_numpy(),
        master["country_lon"].to_numpy(),
    )

    parsed_months = master["best_months"].apply(_parse_best_months)
    master["best_months_count"] = [p[0] for p in parsed_months]
    master["peak_season_sin"] = [p[1] for p in parsed_months]
    master["peak_season_cos"] = [p[2] for p in parsed_months]
    master["has_best_months"] = (master["best_months_count"] > 0).astype(int)
    master["n_dive_types"] = master["dive_type_ids"].apply(_parse_dive_types_count)

    master["has_climate_data"] = master["wind_p50_mean"].notna().astype(int)
    master["has_species_data"] = master["n_species"].notna().astype(int)

    master["air_temp_range"] = master["air_temp_max"] - master["air_temp_min"]
    master["wind_gust_ratio"] = master["wind_p90_mean"] / (master["wind_p50_mean"] + 0.1)
    master["wind_seasonality_cv"] = master["wind_p50_std"] / (master["wind_p50_mean"] + 0.1)
    master["precip_concentration"] = master["precip_max"] / (master["precip_mean"] + 0.05)
    master["thermal_wind_stress_idx"] = master["air_temp_max"] / (master["wind_p50_mean"] + 1.0)

    master["log_species_richness"] = np.log1p(master["n_species"])
    master["log_total_obs"] = np.log1p(master["total_obs"])
    master["pielou_evenness"] = np.where(
        master["n_species"] > 1,
        master["shannon_diversity"] / np.log(master["n_species"].clip(lower=2)),
        np.where(master["n_species"].notna(), 0.0, np.nan),
    )
    reef_taxa = master["n_anthozoa"] + master["n_cnidaria"] + master["n_echinodermata"]
    master["reef_indicator_ratio"] = reef_taxa / (master["n_species"] + 1.0)
    master["megafauna_present"] = np.where(
        master["n_species"].notna(),
        ((master["n_elasmobranch"] + master["n_mammal"]) > 0).astype(float),
        np.nan,
    )

    master["log_nearest_airport_km"] = np.log1p(master["nearest_airport_km"])
    master["log_nearest_hub_km"] = np.log1p(master["nearest_hub_km"])
    master["log_nearest_airport_routes"] = np.log1p(master["nearest_airport_routes"])
    master["tourism_accessibility_idx"] = master["log_nearest_airport_routes"] / (
        np.log1p(master["nearest_airport_km"] + 1.0)
    )

    master_clean = master.drop(columns=SPARSE_DROP_COLS)

    # Filter to NOAA-labeled coral reef sites and drop exact coordinate+activity duplicates
    valid_statuses = ["no_stress", "watch", "warning", "alert_1", "alert_2"]
    reef_df = master_clean[master_clean["bleaching_status"].isin(valid_statuses)].copy()

    before_dedup = len(reef_df)
    reef_df = reef_df.sort_values(["has_climate_data", "has_species_data", "id"], ascending=[False, False, True])
    reef_df = reef_df.drop_duplicates(subset=["coord_key", "activity_clean"], keep="first").reset_index(drop=True)
    dedup_removed = before_dedup - len(reef_df)
    audit["errors_detected"]["reef_cohort_colocated_duplicates_removed"] = int(dedup_removed)
    if dedup_removed > 0:
        audit["cleaning_actions"].append(
            f"Removed {dedup_removed} exact co-located duplicate coordinate+activity records in the reef cohort, "
            "retaining the record with richest climate/species telemetry."
        )

    # Binary target plus a DHW-reconciled version for the A5 sensitivity check
    reef_df["thermal_stress"] = (reef_df["bleaching_status"] != "no_stress").astype(int)
    reef_df["thermal_stress_reconciled"] = (
        (reef_df["bleaching_status"] != "no_stress") | (reef_df["bleaching_dhw"].fillna(0.0) >= 1.0)
    ).astype(int)

    audit["reef_cohort_summary"] = {
        "n_rows": int(len(reef_df)),
        "n_countries": int(reef_df["country_code"].nunique()),
        "positive_count": int(reef_df["thermal_stress"].sum()),
        "negative_count": int((reef_df["thermal_stress"] == 0).sum()),
        "positive_rate": round(float(reef_df["thermal_stress"].mean()), 4),
        "reconciled_positive_rate": round(float(reef_df["thermal_stress_reconciled"].mean()), 4),
        "climate_coverage_pct": round(float(reef_df["has_climate_data"].mean() * 100.0), 2),
        "species_coverage_pct": round(float(reef_df["has_species_data"].mean() * 100.0), 2),
        "unmonitored_tropical_candidates": int(
            ((~master_clean["bleaching_status"].isin(valid_statuses)) & (master_clean["abs_lat"] <= 35.0)).sum()
        ),
    }

    if save_outputs:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        master_clean.to_csv(PROCESSED_DIR / "master_all_spots.csv", index=False)
        reef_df.to_csv(PROCESSED_DIR / "reef_modeling_dataset.csv", index=False)
        with open(PROCESSED_DIR / "data_audit.json", "w", encoding="utf-8") as fh:
            json.dump(audit, fh, indent=2)

    return master_clean, reef_df, audit


if __name__ == "__main__":
    master_df, reef_df, audit = build_master_dataset(save_outputs=True)
    print(json.dumps(audit, indent=2))
    print(f"\nMaster shape: {master_df.shape} | Reef modeling cohort shape: {reef_df.shape}")
