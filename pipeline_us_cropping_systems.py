"""
pipeline_us_cropping_systems.py

Offline pipeline to build `us_cropping_systems_national.csv` for the
US Cropping Systems Explorer dashboard.

Steps:
1. Ingest APSIM/DSSAT trial outputs to a standard schema.
2. Join NASS Quick Stats county yields, compute calibration scaling.
3. Merge SSURGO root-zone metrics (horizon expansion).
4. Train ML models to predict composite scores where trials are missing.
5. Emit final us_cropping_systems_national.csv ready for the dashboard.
"""

from pathlib import Path
from typing import Tuple, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# 1. Ingest APSIM/DSSAT outputs
# ---------------------------------------------------------------------------

TRIAL_COLUMNS = [
    "trial_id", "location_id", "state", "county", "county_fips",
    "lat", "lon", "year", "season",
    "crop", "system_name", "rotation_code", "previous_crop",
    "tillage_type", "cover_crop",
    "planting_date", "harvest_date",
    "irrigation_system", "seasonal_irrigation_mm",
    "n_rate_kg_ha", "p_rate_kg_ha", "k_rate_kg_ha", "manure_applied",
    "gdd_season_degC", "precip_season_mm", "et0_season_mm",
    "heat_days_gt35C", "frost_events_gs",
    "soil_series", "soil_texture_class", "awc_rootzone_mm",
    "depth_rootzone_cm", "drainage_class", "slope_percent",
    "salinity_dS_m", "ph_rootzone",
    "grain_yield_t_ha", "biomass_yield_t_ha", "protein_percent",
    "water_use_mm", "wue_kg_grain_per_m3",
]


def parse_apsim_to_standard(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Map a single APSIM output table to the standard trial schema.

    NOTE: You must customize this mapping to your APSIM output columns.
    This function is provided as a template.
    """
    df = pd.DataFrame(columns=TRIAL_COLUMNS)

    # Example only: update these mappings to match your APSIM output structure.
    df["trial_id"] = df_raw.get("SimulationID", pd.NA)
    df["location_id"] = df_raw.get("Location", pd.NA)
    df["state"] = df_raw.get("State", pd.NA)
    df["county"] = df_raw.get("County", pd.NA)
    df["county_fips"] = df_raw.get("CountyFIPS", pd.NA)
    df["lat"] = df_raw.get("Latitude", pd.NA)
    df["lon"] = df_raw.get("Longitude", pd.NA)
    df["year"] = df_raw.get("Year", pd.NA)
    df["season"] = "Main"

    df["crop"] = df_raw.get("Crop", pd.NA)
    df["system_name"] = df_raw.get("SystemName", pd.NA)
    df["rotation_code"] = df_raw.get("RotationCode", pd.NA)
    df["previous_crop"] = df_raw.get("PreviousCrop", pd.NA)

    df["tillage_type"] = df_raw.get("Tillage", pd.NA)
    df["cover_crop"] = df_raw.get("CoverCrop", 0)
    df["planting_date"] = df_raw.get("PlantingDate", pd.NA)
    df["harvest_date"] = df_raw.get("HarvestDate", pd.NA)

    df["irrigation_system"] = df_raw.get("IrrigationSystem", pd.NA)
    df["seasonal_irrigation_mm"] = df_raw.get("Irrigation_mm", pd.NA)

    df["n_rate_kg_ha"] = df_raw.get("NRate_kg_ha", pd.NA)
    df["p_rate_kg_ha"] = df_raw.get("PRate_kg_ha", pd.NA)
    df["k_rate_kg_ha"] = df_raw.get("KRate_kg_ha", pd.NA)
    df["manure_applied"] = df_raw.get("ManureApplied", 0)

    df["gdd_season_degC"] = df_raw.get("GDD", pd.NA)
    df["precip_season_mm"] = df_raw.get("Rain_mm", pd.NA)
    df["et0_season_mm"] = df_raw.get("ET0_mm", pd.NA)
    df["heat_days_gt35C"] = df_raw.get("HotDays", pd.NA)
    df["frost_events_gs"] = df_raw.get("FrostEvents", pd.NA)

    df["soil_series"] = df_raw.get("SoilSeries", pd.NA)
    df["soil_texture_class"] = df_raw.get("SoilTexture", pd.NA)
    df["awc_rootzone_mm"] = df_raw.get("AWC_mm", pd.NA)
    df["depth_rootzone_cm"] = df_raw.get("RootDepth_cm", pd.NA)
    df["drainage_class"] = df_raw.get("DrainageClass", pd.NA)
    df["slope_percent"] = df_raw.get("Slope_pct", pd.NA)
    df["salinity_dS_m"] = df_raw.get("Salinity_dS_m", pd.NA)
    df["ph_rootzone"] = df_raw.get("pH", pd.NA)

    df["grain_yield_t_ha"] = df_raw.get("GrainYield_t_ha", pd.NA)
    df["biomass_yield_t_ha"] = df_raw.get("Biomass_t_ha", pd.NA)
    df["protein_percent"] = df_raw.get("Protein_pct", pd.NA)
    df["water_use_mm"] = df_raw.get("WaterUse_mm", pd.NA)
    df["wue_kg_grain_per_m3"] = df_raw.get("WUE_kg_per_m3", pd.NA)

    return df


def parse_dssat_to_standard(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Map a single DSSAT output table to the standard trial schema.

    NOTE: You must customize this mapping to your DSSAT output columns.
    """
    df = pd.DataFrame(columns=TRIAL_COLUMNS)

    # Example placeholders; replace with your actual DSSAT column names.
    df["trial_id"] = df_raw.get("TRIAL", pd.NA)
    df["location_id"] = df_raw.get("LID", pd.NA)
    df["state"] = df_raw.get("STATE", pd.NA)
    df["county"] = df_raw.get("COUNTY", pd.NA)
    df["county_fips"] = df_raw.get("FIPS", pd.NA)
    df["lat"] = df_raw.get("LAT", pd.NA)
    df["lon"] = df_raw.get("LON", pd.NA)
    df["year"] = df_raw.get("YEAR", pd.NA)
    df["season"] = "Main"

    df["crop"] = df_raw.get("CROP", pd.NA)
    df["system_name"] = df_raw.get("SYSNAME", pd.NA)
    df["rotation_code"] = df_raw.get("ROTCODE", pd.NA)
    df["previous_crop"] = df_raw.get("PREV_CROP", pd.NA)

    df["tillage_type"] = df_raw.get("TILLAGE", pd.NA)
    df["cover_crop"] = df_raw.get("COVER", 0)
    df["planting_date"] = df_raw.get("PDATE", pd.NA)
    df["harvest_date"] = df_raw.get("HDATE", pd.NA)

    df["irrigation_system"] = df_raw.get("IRR_SYS", pd.NA)
    df["seasonal_irrigation_mm"] = df_raw.get("IRR_SEASON", pd.NA)

    df["n_rate_kg_ha"] = df_raw.get("N_APPL", pd.NA)
    df["p_rate_kg_ha"] = df_raw.get("P_APPL", pd.NA)
    df["k_rate_kg_ha"] = df_raw.get("K_APPL", pd.NA)
    df["manure_applied"] = df_raw.get("MANURE", 0)

    df["gdd_season_degC"] = df_raw.get("GDD", pd.NA)
    df["precip_season_mm"] = df_raw.get("RAIN", pd.NA)
    df["et0_season_mm"] = df_raw.get("ET0", pd.NA)
    df["heat_days_gt35C"] = df_raw.get("HOTDAYS", pd.NA)
    df["frost_events_gs"] = df_raw.get("FROST", pd.NA)

    df["soil_series"] = df_raw.get("SOIL_SER", pd.NA)
    df["soil_texture_class"] = df_raw.get("SOIL_TXT", pd.NA)
    df["awc_rootzone_mm"] = df_raw.get("AWC", pd.NA)
    df["depth_rootzone_cm"] = df_raw.get("ROOTD", pd.NA)
    df["drainage_class"] = df_raw.get("DRAIN", pd.NA)
    df["slope_percent"] = df_raw.get("SLOPE", pd.NA)
    df["salinity_dS_m"] = df_raw.get("EC", pd.NA)
    df["ph_rootzone"] = df_raw.get("PH", pd.NA)

    df["grain_yield_t_ha"] = df_raw.get("YIELD", pd.NA)
    df["biomass_yield_t_ha"] = df_raw.get("BIOMASS", pd.NA)
    df["protein_percent"] = df_raw.get("PROT", pd.NA)
    df["water_use_mm"] = df_raw.get("W_USE", pd.NA)
    df["wue_kg_grain_per_m3"] = df_raw.get("WUE", pd.NA)

    return df


def ingest_apsim_dssat_outputs(model_root: Path) -> pd.DataFrame:
    """
    Walk a folder of APSIM/DSSAT outputs, parse each into the standard trial schema
    and concatenate into a single apsim_dssat_trials DataFrame.
    """
    dfs: List[pd.DataFrame] = []

    for csv_file in model_root.rglob("*.csv"):
        df_raw = pd.read_csv(csv_file)
        name_upper = csv_file.name.upper()
        if "APSIM" in name_upper:
            df_std = parse_apsim_to_standard(df_raw)
        elif "DSSAT" in name_upper:
            df_std = parse_dssat_to_standard(df_raw)
        else:
            continue
        dfs.append(df_std)

    if not dfs:
        raise ValueError("No APSIM/DSSAT CSV files found under " + str(model_root))

    trials = pd.concat(dfs, ignore_index=True)
    return trials


def aggregate_trials_to_county_system(trials: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate APSIM/DSSAT trial outputs to county × system level.
    """
    group_cols = ["state", "county", "county_fips", "system_name", "rotation_code"]

    agg = (
        trials
        .groupby(group_cols)
        .agg(
            n_trials=("trial_id", "nunique"),
            baseline_yield_t_ha=("grain_yield_t_ha", "mean"),
            yield_sd=("grain_yield_t_ha", "std"),
            water_use_mm=("water_use_mm", "mean"),
            seasonal_irrigation_mm=("seasonal_irrigation_mm", "mean"),
            n_rate_kg_ha=("n_rate_kg_ha", "mean"),
        )
        .reset_index()
    )

    agg["yield_cv"] = agg["yield_sd"] / agg["baseline_yield_t_ha"]
    return agg


# ---------------------------------------------------------------------------
# 2. NASS Quick Stats calibration
# ---------------------------------------------------------------------------

def nass_bushel_to_t_ha(value: float, crop: str) -> Optional[float]:
    """
    Convert bushel/acre yields to t/ha for selected crops.
    """
    BUSHEL_KG = {
        "CORN": 25.4,
        "SOYBEANS": 27.2,
        "WHEAT": 27.2,
    }
    if crop.upper() not in BUSHEL_KG:
        return None
    kg_per_bu = BUSHEL_KG[crop.upper()]
    # 1 acre = 0.40468564224 ha
    return value * kg_per_bu / 1000.0 / 0.40468564224


def compute_nass_scaling(trial_agg: pd.DataFrame,
                         nass: pd.DataFrame,
                         crop: str,
                         nass_years: Tuple[int, int] = (2015, 2023)) -> pd.DataFrame:
    """
    Compute scaling factors = NASS_mean / APSIM_mean per county × system.
    """
    nass_crop = nass[
        (nass["commodity_desc"].str.upper() == crop.upper()) &
        (nass["year"].between(nass_years[0], nass_years[1]))
    ].copy()

    nass_crop["Value"] = nass_crop["Value"].astype(str).str.replace(",", "")
    nass_crop["Value"] = pd.to_numeric(nass_crop["Value"], errors="coerce")
    nass_crop["yield_t_ha"] = nass_crop["Value"].apply(lambda v: nass_bushel_to_t_ha(v, crop))

    nass_county = (
        nass_crop
        .groupby(["state_alpha", "county_ansi"])
        .agg(nass_yield_t_ha=("yield_t_ha", "mean"))
        .reset_index()
    )
    nass_county["county_fips"] = (
        nass_county["state_alpha"] +
        nass_county["county_ansi"].astype(str).str.zfill(3)
    )

    df = trial_agg.copy()
    df["county_fips"] = df["county_fips"].astype(str).str.zfill(5)

    merged = df.merge(
        nass_county[["county_fips", "nass_yield_t_ha"]],
        on="county_fips",
        how="left",
    )

    merged["scaling_factor"] = merged["nass_yield_t_ha"] / merged["baseline_yield_t_ha"]
    merged["scaling_factor"] = merged["scaling_factor"].clip(lower=0.5, upper=1.5)

    merged["baseline_yield_t_ha_model"] = merged["baseline_yield_t_ha"]
    merged["baseline_yield_t_ha"] = merged["baseline_yield_t_ha_model"] * merged["scaling_factor"]
    return merged


# ---------------------------------------------------------------------------
# 3. SSURGO root-zone metrics (placeholder)
# ---------------------------------------------------------------------------

def merge_ssurgo_rootzone(county_systems: pd.DataFrame,
                          ssurgo_rootzone: pd.DataFrame) -> pd.DataFrame:
    """
    Merge pre-computed SSURGO root-zone metrics (one row per county_fips)
    into the county_system DataFrame.

    ssurgo_rootzone is expected to have:
    - county_fips
    - awc_rootzone_mm
    - clay_rootzone_pct
    - om_rootzone_pct
    - salinity_dS_m
    - ph_rootzone
    - soil_texture_class
    """
    df = county_systems.copy()
    df["county_fips"] = df["county_fips"].astype(str).str.zfill(5)
    rootz = ssurgo_rootzone.copy()
    rootz["county_fips"] = rootz["county_fips"].astype(str).str.zfill(5)

    merged = df.merge(rootz, on="county_fips", how="left", suffixes=("", "_ssurgo"))
    return merged


# ---------------------------------------------------------------------------
# 4. ML-based composite score for missing systems
# ---------------------------------------------------------------------------

def train_system_score_model(systems: pd.DataFrame,
                             county_feats: pd.DataFrame,
                             system_name: str,
                             target_col: str = "composite_score") -> Tuple[RandomForestRegressor, float]:
    """
    Train a RandomForest model to predict composite_score for a given system_name
    based on county-level features.
    """
    df_sys = systems[systems["system_name"] == system_name].copy()
    df = df_sys.merge(county_feats, on="county_fips", how="inner")

    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col} not in systems DataFrame.")

    feature_candidates = [
        "gdd_season_degC", "precip_season_mm", "et0_season_mm",
        "heat_days_gt35C", "frost_events_gs",
        "awc_rootzone_mm", "clay_rootzone_pct", "om_rootzone_pct",
        "salinity_dS_m", "ph_rootzone",
    ]
    feature_cols = [c for c in feature_candidates if c in df.columns]

    df = df.dropna(subset=[target_col] + feature_cols)
    if len(df) < 50:
        raise ValueError("Not enough records to train a robust model for " + system_name)

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)
    r2 = model.score(X_test, y_test)

    return model, r2


def predict_missing_scores(systems: pd.DataFrame,
                           county_feats: pd.DataFrame,
                           target_col: str = "composite_score") -> pd.DataFrame:
    """
    For systems that are missing composite_score, predict values using ML
    trained on counties where composite_score is available.
    """
    df = systems.copy()
    df["county_fips"] = df["county_fips"].astype(str).str.zfill(5)

    systems_with_score = df[df[target_col].notna()]
    systems_missing = df[df[target_col].isna()]

    if systems_missing.empty:
        return df

    models = {}
    for system_name in systems_with_score["system_name"].unique():
        try:
            model, r2 = train_system_score_model(systems_with_score, county_feats, system_name, target_col=target_col)
            models[system_name] = model
            print(f"Trained model for {system_name} with R^2={r2:.2f}")
        except Exception as exc:
            print(f"Skipping ML model for {system_name}: {exc}")

    # Predict for missing rows where we have a model
    preds = []
    for idx, row in systems_missing.iterrows():
        sys_name = row["system_name"]
        if sys_name not in models:
            continue
        model = models[sys_name]
        feature_candidates = [
            "gdd_season_degC", "precip_season_mm", "et0_season_mm",
            "heat_days_gt35C", "frost_events_gs",
            "awc_rootzone_mm", "clay_rootzone_pct", "om_rootzone_pct",
            "salinity_dS_m", "ph_rootzone",
        ]
        features = {c: row.get(c, np.nan) for c in feature_candidates}
        x = pd.DataFrame([features])
        if x.isna().any(axis=None):
            continue
        yhat = model.predict(x)[0]
        preds.append((idx, yhat))

    for idx, yhat in preds:
        df.at[idx, target_col] = yhat
        df.at[idx, "score_source"] = "ML_predicted"

    return df


# ---------------------------------------------------------------------------
# 5. Dominant system selection and final CSV
# ---------------------------------------------------------------------------

def assign_dominant_systems_by_county(systems: pd.DataFrame,
                                      score_col: str = "composite_score") -> pd.DataFrame:
    """
    For each county_fips, pick the system with the highest composite score.
    """
    df = systems.copy()
    df["county_fips"] = df["county_fips"].astype(str).str.zfill(5)

    if score_col not in df.columns:
        raise ValueError(f"{score_col} must exist in systems DataFrame")

    df = df.sort_values(score_col, ascending=False)
    idx = df.groupby("county_fips")[score_col].head(1).index

    df["dominant_flag"] = 0
    df.loc[idx, "dominant_flag"] = 1
    return df


def build_us_cropping_systems_national(
    model_root: Path,
    nass_path: Path,
    ssurgo_rootzone_path: Path,
    county_feats_path: Path,
    crop: str,
    out_csv: Path,
) -> None:
    """
    High-level orchestration function to produce us_cropping_systems_national.csv.
    """
    # 1. Ingest APSIM/DSSAT trials
    trials = ingest_apsim_dssat_outputs(model_root)

    # 2. Aggregate to county × system
    county_systems = aggregate_trials_to_county_system(trials)

    # 3. Read NASS and compute scaling
    nass = pd.read_csv(nass_path)
    county_systems_scaled = compute_nass_scaling(county_systems, nass, crop=crop)

    # 4. Merge SSURGO root-zone metrics (pre-computed externally)
    ssurgo_rootzone = pd.read_csv(ssurgo_rootzone_path)
    county_systems_soil = merge_ssurgo_rootzone(county_systems_scaled, ssurgo_rootzone)

    # 5. Read county-level climate/feature file for ML
    county_feats = pd.read_csv(county_feats_path)
    # Ensure county_fips is a key
    county_feats["county_fips"] = county_feats["county_fips"].astype(str).str.zfill(5)

    # 6. Optionally compute composite_score offline (example: simple profit-water-soil weighting)
    # Here we just create a placeholder composite score if missing.
    df = county_systems_soil
    if "composite_score" not in df.columns:
        # Simple placeholder: combine yield and water use
        df["composite_score"] = (
            (df["baseline_yield_t_ha"] - df["baseline_yield_t_ha"].min()) /
            (df["baseline_yield_t_ha"].max() - df["baseline_yield_t_ha"].min() + 1e-6)
        ) - (
            (df["water_use_mm"] - df["water_use_mm"].min()) /
            (df["water_use_mm"].max() - df["water_use_mm"].min() + 1e-6)
        )

    # 7. Use ML to fill missing composite scores (if any)
    df_ml = predict_missing_scores(df, county_feats, target_col="composite_score")

    # 8. Assign dominant system per county
    df_dom = assign_dominant_systems_by_county(df_ml, score_col="composite_score")

    # 9. Save final CSV for the dashboard
    out_cols = [
        "system_id" if "system_id" in df_dom.columns else None,
        "state", "county", "county_fips",
        "system_name", "rotation_code",
        "irrigation_system",
        "soil_texture_class" if "soil_texture_class" in df_dom.columns else None,
        "awc_rootzone_mm" if "awc_rootzone_mm" in df_dom.columns else None,
        "baseline_yield_t_ha", "yield_cv",
        "water_use_mm", "n_rate_kg_ha",
        "composite_score", "dominant_flag",
    ]
    out_cols = [c for c in out_cols if c is not None and c in df_dom.columns]

    df_dom[out_cols].to_csv(out_csv, index=False)
    print(f"Saved final national systems file to {out_csv}")


if __name__ == "__main__":
    # Example usage (you must adjust these paths to your environment):
    root = Path("MODEL_OUTPUTS_APSIM_DSSAT")
    nass_csv = Path("nass_county_yields.csv")
    ssurgo_root = Path("ssurgo_rootzone_by_county.csv")
    county_feats = Path("us_county_features.csv")
    out_file = Path("data/us_cropping_systems_national.csv")

    # Ensure output directory exists
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Example for corn; you can loop over crops or systems
    build_us_cropping_systems_national(
        model_root=root,
        nass_path=nass_csv,
        ssurgo_rootzone_path=ssurgo_root,
        county_feats_path=county_feats,
        crop="CORN",
        out_csv=out_file,
    )
