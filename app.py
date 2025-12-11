
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import requests
from pathlib import Path
from datetime import date, timedelta

# Optional libraries
try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import pygridmet as gridmet
    GRIDMET_AVAILABLE = True
except ImportError:
    GRIDMET_AVAILABLE = False

st.set_page_config(
    page_title="US Cropping Systems Explorer (Clean v5)",
    layout="wide",
)

st.title("US Cropping Systems Explorer - Clean v5")

st.markdown("Use the sidebar to set your region and strategy, then explore maps and tabs below.")
DATA_DIR = Path("data")

@st.cache_data
def load_us_data():
    """
    Load full US counties + national cropping systems if CSVs exist.

    Expected CSVs in ./data:
    - us_counties_fips_centroids.csv
    - us_cropping_systems_national.csv

    If not found, falls back to a small embedded example.
    """
    counties_path = DATA_DIR / "us_counties_fips_centroids.csv"
    systems_path = DATA_DIR / "us_cropping_systems_national.csv"

    if counties_path.exists() and systems_path.exists():
        counties = pd.read_csv(counties_path, dtype={"fips": str, "county_fips": str})
        systems = pd.read_csv(systems_path)
    else:
        counties = pd.DataFrame({
            "fips": ["20161", "20055", "31035", "48303"],
            "state": ["Kansas", "Kansas", "Nebraska", "Texas"],
            "state_abbr": ["KS", "KS", "NE", "TX"],
            "county": ["Riley", "Finney", "Clay", "Lubbock"],
            "lat": [39.3, 38.0, 41.6, 33.6],
            "lon": [-96.7, -100.9, -97.1, -101.8],
            "region": ["Central", "Western High Plains", "Northern Plains", "Southern High Plains"],
            "gdd": [2800, 3200, 2600, 3400],
            "frost_free_days": [170, 185, 155, 200],
            "annual_precip_mm": [800, 450, 650, 450],
            "et0_mm": [1100, 1300, 1000, 1400],
        })

        systems = pd.DataFrame({
            "system_id": [1, 2, 3, 4, 5],
            "state": ["Kansas", "Kansas", "Nebraska", "Texas", "Texas"],
            "state_abbr": ["KS", "KS", "NE", "TX", "TX"],
            "county": ["Riley", "Finney", "Clay", "Lubbock", "Lubbock"],
            "county_fips": ["20161", "20055", "31035", "48303", "48303"],
            "region": ["Central", "Western High Plains", "Northern Plains", "Southern High Plains", "Southern High Plains"],
            "system_name": [
                "Corn-Soybean (no-till, rainfed)",
                "Corn-Wheat-Sorghum (strip-till, limited irrigation)",
                "Corn-Soybean (reduced tillage, rainfed)",
                "Cotton-Sorghum (strip-till, pivot)",
                "Alfalfa-Pasture (sprinkler, forage-focused)",
            ],
            "rotation": [
                "Corn -> Soybean",
                "Corn -> Wheat -> Sorghum",
                "Corn -> Soybean",
                "Cotton -> Sorghum",
                "Alfalfa (3-4 yrs) -> Pasture",
            ],
            "irrigation_system": [
                "Rainfed",
                "Pivot (limited)",
                "Rainfed",
                "Pivot",
                "Sprinkler",
            ],
            "soil_texture": ["Silt loam", "Loam", "Silt loam", "Sandy loam", "Loam"],
            "awc_mm": [180, 160, 170, 140, 190],
            "baseline_yield_t_ha": [11.0, 9.0, 10.0, 3.0, 9.0],
            "yield_cv": [0.18, 0.22, 0.20, 0.25, 0.15],
            "net_return_usd_ha": [650, 580, 600, 520, 550],
            "variable_cost_usd_ha": [900, 850, 880, 780, 700],
            "water_use_mm": [550, 620, 500, 700, 650],
            "n_applied_kg_ha": [180, 160, 170, 150, 50],
            "cover_crop_fraction": [0.6, 0.4, 0.4, 0.2, 0.7],
            "erosion_risk_index": [0.3, 0.4, 0.35, 0.5, 0.25],
            "ghg_index": [0.55, 0.6, 0.5, 0.65, 0.45],
            "dominant_flag": [1, 1, 1, 1, 0],
        })

    return counties, systems


@st.cache_data(show_spinner=False)
def fetch_era5land_daily(lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join([
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "et0_fao_evapotranspiration",
        ]),
        "timezone": "auto",
    }
    try:
        r = requests.get(url, params=params, timeout=25)
        r.raise_for_status()
        data = r.json()
    except Exception as exc:
        st.warning(f"ERA5-Land / Open-Meteo request failed: {exc}")
        return pd.DataFrame()

    if "daily" not in data:
        return pd.DataFrame()

    df = pd.DataFrame(data["daily"])
    if "time" in df.columns:
        df["date"] = pd.to_datetime(df["time"])
    return df

@st.cache_data(show_spinner=False)
def fetch_gridmet_daily(lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
    if not GRIDMET_AVAILABLE:
        st.warning("pygridmet is not installed; using ERA5/Open-Meteo instead.")
        return pd.DataFrame()

    try:
        dates = (start_date, end_date)
        df = gridmet.get_bycoords((lon, lat), dates, variables=["pr", "tmmx", "tmmn", "etr"])
    except Exception as exc:
        st.warning(f"GRIDMET / pygridmet request failed: {exc}")
        return pd.DataFrame()

    df = df.reset_index()
    if "time" in df.columns:
        df["date"] = pd.to_datetime(df["time"])

    for col in df.columns:
        if col.startswith("tmmx"):
            df["tmax_C"] = df[col] - 273.15
        if col.startswith("tmmn"):
            df["tmin_C"] = df[col] - 273.15
        if col.startswith("pr"):
            df["precip_mm"] = df[col]
        if col.startswith("etr"):
            df["et_ref_mm"] = df[col]

    keep_cols = [c for c in ["date", "tmax_C", "tmin_C", "precip_mm", "et_ref_mm"] if c in df.columns]
    return df[keep_cols].copy()

SDA_URL = "https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest"

@st.cache_data(show_spinner=False)
def fetch_ssurgo_by_point(lat: float, lon: float) -> pd.DataFrame:
    """Query SSURGO via SDA around a small polygon.
    This version is defensive against different JSON formats.
    """
    d = 0.001
    polygon_wkt = f"polygon(({lon-d} {lat-d},{lon-d} {lat+d},{lon+d} {lat+d},{lon+d} {lat-d},{lon-d} {lat-d}))"

    sql = f"""
    SELECT TOP 10
        mu.mukey,
        mu.musym,
        mu.muname,
        muagg.aws0150wta AS awc_0_150mm,
        muagg.drclassdcd AS drainage_class,
        muagg.hydgrpdcd AS hydrologic_group
    FROM SDA_Get_Mukey_from_intersection_with_WktWgs84('{polygon_wkt}') AS s
    INNER JOIN mapunit AS mu ON mu.mukey = s.mukey
    LEFT JOIN muaggatt AS muagg ON muagg.mukey = mu.mukey;
    """

    payload = {
        "SERVICE": "query",
        "REQUEST": "query",
        "QUERY": sql,
        "FORMAT": "JSON+COLUMNNAME",
    }

    try:
        r = requests.post(SDA_URL, data=payload, timeout=30)
        r.raise_for_status()
        rows = r.json()
    except Exception as exc:
        st.warning(f"SSURGO / SDA query failed: {exc}")
        return pd.DataFrame()

    # SDA sometimes returns a dict wrapper or a simple list-of-lists.
    if isinstance(rows, dict):
        # Common pattern: {"Table": [[cols...],[row1...], ...]}
        if "Table" in rows and isinstance(rows["Table"], list):
            rows = rows["Table"]
        else:
            # Unknown structure – fail gracefully
            return pd.DataFrame()

    if not isinstance(rows, list) or len(rows) < 2:
        # No data or unexpected format
        return pd.DataFrame()

    columns = rows[0]
    data = rows[1:]
    try:
        df = pd.DataFrame(data, columns=columns)
    except Exception:
        # If something still goes wrong, just return empty rather than crashing the app
        return pd.DataFrame()

    return df

NASS_BASE = "https://quickstats.nass.usda.gov/api/api_GET/"

@st.cache_data(show_spinner=False)
def fetch_nass_quickstats(api_key: str,
                          commodity: str,
                          state_alpha: str,
                          year: int,
                          agg_level: str = "COUNTY",
                          statisticcat: str = "YIELD") -> pd.DataFrame:
    params = {
        "key": api_key,
        "commodity_desc": commodity.upper(),
        "year": str(year),
        "agg_level_desc": agg_level.upper(),
        "state_alpha": state_alpha.upper(),
        "statisticcat_desc": statisticcat.upper(),
        "format": "JSON",
    }
    try:
        r = requests.get(NASS_BASE, params=params, timeout=40)
        r.raise_for_status()
        j = r.json()
    except Exception as exc:
        st.warning(f"NASS Quick Stats request failed: {exc}")
        return pd.DataFrame()

    if "data" not in j or not j["data"]:
        return pd.DataFrame()

    df = pd.DataFrame(j["data"])
    keep_cols = [
        "commodity_desc", "class_desc", "util_practice_desc",
        "state_alpha", "state_name",
        "county_ansi", "county_name",
        "year", "short_desc", "Value", "unit_desc",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    return df[keep_cols].copy()

@st.cache_data(show_spinner=False)
def load_us_counties_geojson():
    url = "https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return r.json()

def normalize_series(s: pd.Series, invert: bool = False) -> pd.Series:
    s = s.astype(float)
    if s.max() == s.min():
        return pd.Series(0.5, index=s.index)
    norm = (s - s.min()) / (s.max() - s.min())
    return 1 - norm if invert else norm

def annotate_suitability(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    profit_q = df["net_return_usd_ha"].quantile(0.75)
    water_q = df["water_use_mm"].quantile(0.25)
    risk_q = df["yield_cv"].quantile(0.25)
    erosion_median = df["erosion_risk_index"].median()
    cover_q = df["cover_crop_fraction"].quantile(0.75)

    tags = []
    for _, row in df.iterrows():
        t = []
        if row["net_return_usd_ha"] >= profit_q:
            t.append("Maximum profit")
        if row["water_use_mm"] <= water_q:
            t.append("Water saver")
        if (
            row["yield_cv"] <= risk_q and
            row["cover_crop_fraction"] >= cover_q and
            row["erosion_risk_index"] <= erosion_median
        ):
            t.append("High-resilience rotation")
        if not t:
            t.append("Balanced/general")
        tags.append(", ".join(t))
    df["suitability_tags"] = tags
    return df

def compute_scores(df: pd.DataFrame,
                   w_profit: float,
                   w_water: float,
                   w_soil: float,
                   w_risk: float,
                   w_emissions: float) -> pd.DataFrame:
    df = df.copy()
    df["score_profit"] = normalize_series(df["net_return_usd_ha"], invert=False)
    df["score_water"] = normalize_series(df["water_use_mm"], invert=True)
    df["score_soil"] = (
        normalize_series(df["cover_crop_fraction"], invert=False) +
        normalize_series(df["erosion_risk_index"], invert=True)
    ) / 2.0
    df["score_risk"] = normalize_series(df["yield_cv"], invert=True)
    df["score_emissions"] = normalize_series(df["ghg_index"], invert=True)

    total_w = w_profit + w_water + w_soil + w_risk + w_emissions
    if total_w == 0:
        total_w = 1.0

    df["composite_score"] = (
        w_profit * df["score_profit"] +
        w_water * df["score_water"] +
        w_soil * df["score_soil"] +
        w_risk * df["score_risk"] +
        w_emissions * df["score_emissions"]
    ) / total_w

    df = annotate_suitability(df)
    return df

def apply_strategy_preset(strategy: str):
    if strategy == "Maximum profit":
        return 5.0, 2.0, 2.0, 2.0, 1.0
    elif strategy == "Water saver":
        return 3.0, 5.0, 3.0, 3.0, 2.0
    elif strategy == "High-resilience rotation":
        return 3.0, 3.0, 5.0, 4.0, 3.0
    else:
        return 4.0, 4.0, 3.0, 3.0, 2.0

counties, systems = load_us_data()

st.sidebar.header("1. Region & Farm Context")

state_options = ["All"] + sorted(systems["state"].unique().tolist())
selected_state = st.sidebar.selectbox("State", state_options, index=0)

if selected_state != "All":
    regions_list = sorted(systems.loc[systems["state"] == selected_state, "region"].unique().tolist())
else:
    regions_list = sorted(systems["region"].unique().tolist())

region_options = ["All"] + regions_list
selected_region = st.sidebar.selectbox("Region (within state)", region_options, index=0)

irrigation_options = ["All"] + sorted(systems["irrigation_system"].unique().tolist())
selected_irrigation = st.sidebar.selectbox("Irrigation system", irrigation_options, index=0)

st.sidebar.markdown("---")
st.sidebar.header("2. Strategy & Objectives")

strategy = st.sidebar.radio(
    "Strategy lens",
    options=["Balanced", "Maximum profit", "Water saver", "High-resilience rotation"],
    index=0,
)
preset_profit, preset_water, preset_soil, preset_risk, preset_emissions = apply_strategy_preset(strategy)

st.sidebar.markdown("Objective weights (0-5) - you can tweak presets:")
w_profit = st.sidebar.slider("Profitability", 0.0, 5.0, preset_profit, 0.5)
w_water = st.sidebar.slider("Water savings / productivity", 0.0, 5.0, preset_water, 0.5)
w_soil = st.sidebar.slider("Soil health & erosion", 0.0, 5.0, preset_soil, 0.5)
w_risk = st.sidebar.slider("Yield stability (low risk)", 0.0, 5.0, preset_risk, 0.5)
w_emissions = st.sidebar.slider("Lower GHG footprint", 0.0, 5.0, preset_emissions, 0.5)

st.sidebar.markdown("Constraints")
max_water = st.sidebar.number_input("Max irrigation water (mm)", min_value=0.0, value=800.0, step=50.0)
max_n = st.sidebar.number_input("Max N fertilizer (kg N/ha)", min_value=0.0, value=200.0, step=10.0)
allow_rainfed_only = st.sidebar.checkbox("Rainfed systems only", value=False)
require_cover_crop = st.sidebar.checkbox("Require cover crops", value=False)

st.sidebar.markdown("---")
st.sidebar.header("3. Cropping Systems Data")

uploaded_systems = st.sidebar.file_uploader(
    "Upload cropping systems CSV (optional)",
    type=["csv"],
    help=(
        "Expected columns include: state, region, system_name, rotation, irrigation_system, "
        "soil_texture, awc_mm, net_return_usd_ha, variable_cost_usd_ha, water_use_mm, "
        "n_applied_kg_ha, cover_crop_fraction, yield_cv, erosion_risk_index, ghg_index, "
        "composite_score (optional), suitability_tags (optional)."
    ),
)

if uploaded_systems is not None:
    try:
        systems_use = pd.read_csv(uploaded_systems)
        st.sidebar.success("Using uploaded cropping systems dataset.")
    except Exception as exc:
        st.sidebar.error(f"Could not read uploaded file: {exc}")
        systems_use = systems
else:
    systems_use = systems

filtered = systems_use.copy()
if selected_state != "All":
    filtered = filtered[filtered["state"] == selected_state]
if selected_region != "All":
    filtered = filtered[filtered["region"] == selected_region]
if selected_irrigation != "All":
    filtered = filtered[filtered["irrigation_system"] == selected_irrigation]
if allow_rainfed_only:
    filtered = filtered[filtered["irrigation_system"].str.contains("Rainfed", case=False)]
if require_cover_crop and "cover_crop_fraction" in filtered.columns:
    filtered = filtered[filtered["cover_crop_fraction"] > 0.3]

if "water_use_mm" in filtered.columns:
    filtered = filtered[filtered["water_use_mm"] <= max_water]
if "n_applied_kg_ha" in filtered.columns:
    filtered = filtered[filtered["n_applied_kg_ha"] <= max_n]

if not filtered.empty:
    needed_cols = [
        "net_return_usd_ha",
        "water_use_mm",
        "cover_crop_fraction",
        "yield_cv",
        "erosion_risk_index",
        "ghg_index",
    ]
    if all(col in filtered.columns for col in needed_cols):
        filtered = compute_scores(
            filtered,
            w_profit=w_profit,
            w_water=w_water,
            w_soil=w_soil,
            w_risk=w_risk,
            w_emissions=w_emissions,
        )
    else:
        st.warning("Filtered systems missing some columns needed for scoring; composite_score will not be computed.")

tab_overview, tab_climate, tab_soil, tab_systems, tab_profit, tab_report, tab_ml, tab_about = st.tabs(
    [
        "US Overview",
        "Climate & Water",
        "Soil & SSURGO",
        "Cropping Systems",
        "Profit & Risk",
        "Scenario Report",
        "ML, GRIDMET & NASS",
        "About & Setup",
    ]
)

with tab_overview:
    st.subheader("US Overview - Map & Top Systems")

    st.markdown("### A. Dominant recommended system by county (prototype)")

    color_mode = st.radio(
        "Choropleth coloring mode",
        [
            "Composite score (continuous)",
            "Dominant system cluster (categorical)",
            "Climate baseline (annual precip mm)",
        ],
        index=0,
        help="Switch between continuous score shading and categorical system classes.",
    )

    try:
        counties_geojson = load_us_counties_geojson()
    except Exception as exc:
        st.error(f"Could not load US counties GeoJSON: {exc}")
        counties_geojson = None

    if counties_geojson is None:
        st.info("US counties GeoJSON could not be loaded; map cannot be displayed.")
    else:
        all_fips = [feat.get("id") for feat in counties_geojson.get("features", [])]
        base_df = pd.DataFrame({"fips": all_fips})

        if counties.empty:
            county_map_df = base_df.copy()
        else:
            counties_local = counties.copy()
            if "fips" in counties_local.columns:
                counties_local["fips"] = counties_local["fips"].astype(str).str.zfill(5)
            county_map_df = base_df.merge(counties_local, on="fips", how="left")

        # Merge in dominant systems by county if available
        sys_for_map = systems_use.copy() if "systems_use" in globals() or "systems_use" in locals() else systems.copy()
        if "county_fips" in sys_for_map.columns:
            sys_for_map = sys_for_map.copy()
            sys_for_map["county_fips"] = sys_for_map["county_fips"].astype(str).str.zfill(5)

            # If composite_score available, sort by it; otherwise keep input order
            if "composite_score" in sys_for_map.columns:
                sys_for_map = sys_for_map.sort_values("composite_score", ascending=False)

            # Prefer rows flagged as dominant_flag==1 if present
            if "dominant_flag" in sys_for_map.columns:
                sys_for_map = sys_for_map.sort_values(
                    ["county_fips", "dominant_flag"] + (["composite_score"] if "composite_score" in sys_for_map.columns else []),
                    ascending=[True, False] + ([False] if "composite_score" in sys_for_map.columns else []),
                )

            # Keep only one system per county_fips
            sys_dom = sys_for_map.drop_duplicates(subset=["county_fips"])
            county_map_df = county_map_df.merge(
                sys_dom,
                left_on="fips",
                right_on="county_fips",
                how="left",
                suffixes=("", "_sys"),
            )

        # Decide what to color by
        color_col = None
        color_kwargs = {}
        label_name = None

        if color_mode == "Composite score (continuous)" and "composite_score" in county_map_df.columns and county_map_df["composite_score"].notna().any():
            color_col = "composite_score"
            label_name = "Composite score"
            color_kwargs["color_continuous_scale"] = "Viridis"

        elif color_mode == "Dominant system cluster (categorical)" and "system_name" in county_map_df.columns and county_map_df["system_name"].notna().any():
            # Map each unique system_name to a simple cluster label (System A/B/C/...)
            unique_systems = sorted(county_map_df["system_name"].dropna().unique().tolist())
            cluster_map = {name: f"System {chr(ord('A') + i)}" for i, name in enumerate(unique_systems)}
            county_map_df["system_cluster_code"] = county_map_df["system_name"].map(cluster_map)
            color_col = "system_cluster_code"
            label_name = "Dominant system cluster"
            # Let Plotly pick colors or use a qualitative palette
            # (no continuous scale for categorical)
        else:
            # Climate baseline
            if "annual_precip_mm" in county_map_df.columns:
                color_col = "annual_precip_mm"
                label_name = "Annual precip (mm)"
                color_kwargs["color_continuous_scale"] = "Blues"
            else:
                county_map_df["dummy"] = 1.0
                color_col = "dummy"
                label_name = "All counties"

        try:
            if color_col is None:
                st.info("No suitable color variable found for map.")
            else:
                fig_chor = px.choropleth(
                    county_map_df,
                    geojson=counties_geojson,
                    locations="fips",
                    color=color_col,
                    hover_name=county_map_df.get("county", None),
                    hover_data=[c for c in ["state", "region", "system_name"] if c in county_map_df.columns],
                    scope="usa",
                    labels={color_col: label_name},
                    **color_kwargs,
                )
                fig_chor.update_geos(fitbounds="locations", visible=True, showcountries=True, showcoastlines=True, showland=True)
                fig_chor.update_layout(
                    title=(
                        "Dominant recommended cropping system by county"
                        if color_mode.startswith("Composite score")
                        else f"US county map colored by {label_name}"
                    ),
                    margin=dict(r=0, t=40, l=0, b=0),
                    height=650,
                )
                st.plotly_chart(fig_chor, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not render US choropleth: {exc}")

    st.markdown("---")
    st.markdown("### B. Top recommended cropping systems under current strategy")

    if filtered.empty or ("composite_score" not in filtered.columns and "net_return_usd_ha" not in filtered.columns):
        st.info("No systems available or scores not computed. Check filters and input data.")
    else:
        if "composite_score" in filtered.columns:
            top_systems = filtered.sort_values("composite_score", ascending=False).head(min(10, len(filtered)))
        else:
            top_systems = filtered.sort_values("net_return_usd_ha", ascending=False).head(min(10, len(filtered)))

        if "composite_score" in top_systems.columns:
            fig_rank = px.bar(
                top_systems,
                x="composite_score",
                y="system_name",
                orientation="h",
                hover_data=[
                    "state",
                    "region",
                    "rotation",
                    "net_return_usd_ha" if "net_return_usd_ha" in top_systems.columns else None,
                    "water_use_mm" if "water_use_mm" in top_systems.columns else None,
                    "n_applied_kg_ha" if "n_applied_kg_ha" in top_systems.columns else None,
                    "suitability_tags" if "suitability_tags" in top_systems.columns else None,
                ],
                title="Top cropping systems under current strategy",
            )
            fig_rank.update_layout(yaxis_title="", xaxis_title="Composite score (0-1)")
            st.plotly_chart(fig_rank, use_container_width=True)

        st.dataframe(
            top_systems[[
                c for c in [
                    "state",
                    "region",
                    "system_name",
                    "rotation",
                    "irrigation_system",
                    "net_return_usd_ha",
                    "water_use_mm",
                    "n_applied_kg_ha",
                    "cover_crop_fraction",
                    "yield_cv",
                    "suitability_tags",
                    "composite_score",
                ]
                if c in top_systems.columns
            ]],
            use_container_width=True,
        )

with tab_climate:

    st.subheader("Climate & Water Summary")

    if "climate_df" not in st.session_state:
        st.session_state["climate_df"] = pd.DataFrame()
    if "climate_source" not in st.session_state:
        st.session_state["climate_source"] = "ERA5-Land (Open-Meteo)"

    col_left, col_right = st.columns([2, 1])

    with col_right:
        st.markdown("Climate data source")
        source = st.radio(
            "Select dataset",
            options=["ERA5-Land (Open-Meteo)", "GRIDMET (pygridmet)"],
            index=0,
            help="GRIDMET requires pygridmet; ERA5-Land via Open-Meteo works without extra packages.",
        )

        default_lat, default_lon = 39.0, -96.0
        query_lat = st.number_input("Latitude (deg)", -90.0, 90.0, default_lat, step=0.1)
        query_lon = st.number_input("Longitude (deg)", -180.0, 180.0, default_lon, step=0.1)

        today = date.today()
        start_default = today - timedelta(days=365)

        start_date_input = st.date_input("Start date", start_default)
        end_date_input = st.date_input("End date", today)

        if start_date_input > end_date_input:
            st.error("Start date must be before end date.")
        else:
            if st.button("Fetch climate time series"):
                if source == "GRIDMET (pygridmet)":
                    df_new = fetch_gridmet_daily(
                        query_lat, query_lon,
                        start_date_input.isoformat(),
                        end_date_input.isoformat(),
                    )
                else:
                    df_new = fetch_era5land_daily(
                        query_lat, query_lon,
                        start_date_input.isoformat(),
                        end_date_input.isoformat(),
                    )
                st.session_state["climate_df"] = df_new
                st.session_state["climate_source"] = source

    with col_left:
        climate_df = st.session_state["climate_df"]
        source_used = st.session_state["climate_source"]

        if climate_df.empty:
            st.info("Set the source and dates on the right, then click Fetch climate time series.")
        else:
            st.markdown(
    f"""
**Daily climate for lat {query_lat:.2f}, lon {query_lon:.2f}**  
Source: **{source_used}**
"""
)

            if "temperature_2m_max" in climate_df.columns:
                fig_temp = px.line(
                    climate_df,
                    x="date",
                    y=["temperature_2m_max", "temperature_2m_min"],
                    labels={"value": "Temperature (C)", "date": "Date"},
                    title="Daily Tmax / Tmin (ERA5-Land)",
                )
                st.plotly_chart(fig_temp, use_container_width=True)

                fig_pet = px.line(
                    climate_df,
                    x="date",
                    y=["precipitation_sum", "et0_fao_evapotranspiration"],
                    labels={"value": "mm/day", "date": "Date"},
                    title="Daily precipitation vs ET0 (ERA5-Land)",
                )
                st.plotly_chart(fig_pet, use_container_width=True)
            else:
                y_cols_temp = [c for c in ["tmax_C", "tmin_C"] if c in climate_df.columns]
                if y_cols_temp:
                    fig_temp = px.line(
                        climate_df,
                        x="date",
                        y=y_cols_temp,
                        labels={"value": "Temperature (C)", "date": "Date"},
                        title="Daily Tmax / Tmin (GRIDMET)",
                    )
                    st.plotly_chart(fig_temp, use_container_width=True)

                y_cols_pet = [c for c in ["precip_mm", "et_ref_mm"] if c in climate_df.columns]
                if y_cols_pet:
                    fig_pet = px.line(
                        climate_df,
                        x="date",
                        y=y_cols_pet,
                        labels={"value": "mm/day", "date": "Date"},
                        title="Daily precipitation vs reference ET (GRIDMET)",
                    )
                    st.plotly_chart(fig_pet, use_container_width=True)

            st.dataframe(climate_df.head(), use_container_width=True)

    st.markdown(
        """
Next steps for your own implementation:

- Compute growing-season GDD, rainfall, ET0, and dry-spell metrics.
- Aggregate to county or farm polygons for use in suitability rules or ML features.
"""
    )

with tab_soil:
    st.subheader("Soil & SSURGO (USDA Soil Data Access)")

    st.markdown(
        """
This tab demonstrates how to pull SSURGO attributes live from the USDA
Soil Data Access (SDA) service using a small polygon around latitude/longitude.

You can extend the query to retrieve more horizons, salinity, pH, slope, etc.,
and feed those into your cropping-system suitability rules.
"""
    )

    col1, col2 = st.columns([1.5, 1])

    with col2:
        st.markdown("SSURGO lookup by coordinates")
        lat_soil = st.number_input("Latitude (soil query)", -90.0, 90.0, 39.0, step=0.1)
        lon_soil = st.number_input("Longitude (soil query)", -180.0, 180.0, -96.0, step=0.1)

        soil_df = pd.DataFrame()
        if st.button("Query SSURGO via SDA"):
            soil_df = fetch_ssurgo_by_point(lat_soil, lon_soil)

        if not soil_df.empty:
            st.success("SSURGO mapunit(s) near your location:")
            st.dataframe(soil_df, use_container_width=True)
        else:
            st.info("Press the button to query SSURGO; results show here.")

    with col1:
        if not filtered.empty:
            soil_cols = [
                c for c in [
                    "system_name",
                    "soil_texture",
                    "awc_mm",
                    "erosion_risk_index",
                    "cover_crop_fraction",
                    "suitability_tags",
                ]
                if c in filtered.columns
            ]
            if soil_cols:
                st.markdown("Soil-related indicators for candidate cropping systems:")
                st.dataframe(
                    filtered[soil_cols].sort_values(soil_cols[0]),
                    use_container_width=True,
                )
            else:
                st.info("Filtered systems do not have soil-related columns to display.")
        else:
            st.info("No systems available - adjust filters in the sidebar.")

    st.markdown(
        """
Implementation notes for a full build:

- Replace the simple TOP 10 query with an AOI polygon and full macro usage.
- Join to horizon tables (chorizon, component) for depth-resolved texture,
  organic C, BD, salinity, etc.
- Aggregate to root-zone metrics and expose those as dashboard inputs/constraints.
"""
    )

with tab_systems:
    st.subheader("Cropping System Explorer")

    if filtered.empty:
        st.info("No systems available. Adjust filters in the sidebar.")
    else:
        if "composite_score" in filtered.columns:
            st.markdown("Explore performance of cropping systems under your current context.")
            df_display = filtered[[
                "state",
                "region",
                "system_name",
                "rotation",
                "irrigation_system",
                "net_return_usd_ha",
                "water_use_mm",
                "n_applied_kg_ha",
                "cover_crop_fraction",
                "yield_cv",
                "suitability_tags",
                "composite_score",
            ]].sort_values("composite_score", ascending=False)
        else:
            st.markdown("Composite scores were not computed (missing columns). Showing raw systems.")
            df_display = filtered

        st.dataframe(df_display, use_container_width=True)

        if "suitability_tags" in filtered.columns:
            tag_list = ["All"] + sorted({
                tag
                for tags in filtered["suitability_tags"].dropna().unique()
                for tag in tags.split(", ")
            })
            tag_choice = st.selectbox("Filter by suitability tag", tag_list, index=0)

            filtered_tag = filtered.copy()
            if tag_choice != "All":
                filtered_tag = filtered_tag[filtered_tag["suitability_tags"].str.contains(tag_choice)]
        else:
            filtered_tag = filtered
            tag_choice = "All"

        choices = filtered_tag["system_name"].unique().tolist()
        compare_selection = st.multiselect(
            "Select systems to compare (up to 4):",
            options=choices,
            default=choices[: min(3, len(choices))],
        )

        if compare_selection:
            df_compare = filtered_tag[filtered_tag["system_name"].isin(compare_selection)].copy()
            metric_candidates = [
                "net_return_usd_ha",
                "water_use_mm",
                "n_applied_kg_ha",
                "cover_crop_fraction",
                "yield_cv",
                "composite_score",
            ]
            value_vars = [m for m in metric_candidates if m in df_compare.columns]
            if value_vars:
                metrics_long = df_compare.melt(
                    id_vars=["system_name"],
                    value_vars=value_vars,
                    var_name="metric",
                    value_name="value",
                )
                fig_compare = px.bar(
                    metrics_long,
                    x="metric",
                    y="value",
                    color="system_name",
                    barmode="group",
                    title="Multi-metric comparison of selected systems",
                )
                st.plotly_chart(fig_compare, use_container_width=True)

with tab_profit:
    st.subheader("Profitability & Risk (Partial Budget Prototype)")

    if filtered.empty or "net_return_usd_ha" not in filtered.columns:
        st.info("No systems available for budget analysis or net_return_usd_ha missing.")
    else:
        if "composite_score" in filtered.columns:
            top3 = filtered.sort_values("composite_score", ascending=False).head(3)
        else:
            top3 = filtered.head(3)

        st.markdown("Partial budget summary for top 3 systems (per ha):")
        cols_to_show = [
            "system_name",
            "net_return_usd_ha",
            "variable_cost_usd_ha" if "variable_cost_usd_ha" in top3.columns else None,
            "water_use_mm" if "water_use_mm" in top3.columns else None,
            "n_applied_kg_ha" if "n_applied_kg_ha" in top3.columns else None,
            "yield_cv" if "yield_cv" in top3.columns else None,
            "suitability_tags" if "suitability_tags" in top3.columns else None,
        ]
        cols_to_show = [c for c in cols_to_show if c is not None]
        st.dataframe(top3[cols_to_show], use_container_width=True)

        st.markdown("Simple price/cost sensitivity")

        price_change = st.slider("Crop price change (%)", -50, 50, 0, 5)
        cost_change = st.slider("Input cost change (%)", -50, 50, 0, 5)

        sens_df = top3.copy()
        if "variable_cost_usd_ha" in sens_df.columns:
            sens_df["net_return_adjusted"] = (
                sens_df["net_return_usd_ha"] * (1 + price_change / 100.0) -
                sens_df["variable_cost_usd_ha"] * (cost_change / 100.0)
            )
        else:
            sens_df["net_return_adjusted"] = sens_df["net_return_usd_ha"] * (1 + price_change / 100.0)

        fig_sens = px.bar(
            sens_df,
            x="system_name",
            y="net_return_adjusted",
            title="Adjusted net return under price & cost changes",
        )
        fig_sens.update_layout(xaxis_title="", yaxis_title="Adjusted net return (USD/ha)")
        st.plotly_chart(fig_sens, use_container_width=True)

    st.markdown(
        """
Extensions you can add:

- State-specific enterprise budgets (USDA ERS, Extension).
- Multi-year NPV, downside risk, probability of loss.
- Direct linking of NASS county yields/prices to calibrate net returns.
"""
    )

with tab_report:
    st.subheader("Scenario Summary & Export")

    if filtered.empty:
        st.info("No systems available. Adjust filters in the sidebar.")
    else:
        if "composite_score" in filtered.columns:
            summary = filtered.sort_values("composite_score", ascending=False).head(5).copy()
        else:
            summary = filtered.head(5).copy()

        columns_report = [
            "state",
            "region",
            "system_name",
            "rotation",
            "irrigation_system",
            "soil_texture" if "soil_texture" in summary.columns else None,
            "net_return_usd_ha" if "net_return_usd_ha" in summary.columns else None,
            "water_use_mm" if "water_use_mm" in summary.columns else None,
            "n_applied_kg_ha" if "n_applied_kg_ha" in summary.columns else None,
            "cover_crop_fraction" if "cover_crop_fraction" in summary.columns else None,
            "yield_cv" if "yield_cv" in summary.columns else None,
            "suitability_tags" if "suitability_tags" in summary.columns else None,
            "composite_score" if "composite_score" in summary.columns else None,
        ]
        columns_report = [c for c in columns_report if c is not None]

        st.markdown("Top systems under current scenario:")
        st.dataframe(summary[columns_report], use_container_width=True)

        csv_bytes = summary[columns_report].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download scenario summary as CSV",
            data=csv_bytes,
            file_name="us_cropping_systems_scenario_summary.csv",
            mime="text/csv",
        )

        st.markdown(
            """
Use this as a base to auto-generate PDF or PowerPoint reports, including
narrative text and maps for Extension or policy briefings.
"""
        )

with tab_ml:
    st.subheader("ML Trial Schema, GRIDMET & NASS Quick Stats")

    st.markdown(
        """
1. Multi-crop trial to ML-ready CSV schema

Location & year
- trial_id, location_id, state, county, county_fips
- lat, lon, year, season

Climate summaries (from GRIDMET / ERA5 / PRISM)
- gdd_season_degC, precip_season_mm, et0_season_mm
- heat_days_gt35C, frost_events_gs

Soil & topography (SSURGO)
- soil_series, soil_texture_class
- awc_rootzone_mm, depth_rootzone_cm
- drainage_class, slope_percent, salinity_dS_m

Cropping system / management
- crop, system_name, rotation_code, previous_crop
- tillage_type, cover_crop
- planting_date, harvest_date
- target_population_plants_ha, row_spacing_cm
- irrigation_system, seasonal_irrigation_mm
- n_rate_kg_ha, p_rate_kg_ha, k_rate_kg_ha, manure_applied

Outcomes
- grain_yield_t_ha, biomass_yield_t_ha, protein_percent
- water_use_mm, wue_kg_grain_per_m3, net_return_usd_ha
"""
    )

    template_cols = [
        "trial_id", "location_id", "state", "county", "county_fips",
        "lat", "lon", "year", "season",
        "gdd_season_degC", "precip_season_mm", "et0_season_mm",
        "heat_days_gt35C", "frost_events_gs",
        "soil_series", "soil_texture_class", "awc_rootzone_mm",
        "depth_rootzone_cm", "drainage_class", "slope_percent",
        "salinity_dS_m",
        "crop", "system_name", "rotation_code", "previous_crop",
        "tillage_type", "cover_crop",
        "planting_date", "harvest_date",
        "target_population_plants_ha", "row_spacing_cm",
        "irrigation_system", "seasonal_irrigation_mm",
        "n_rate_kg_ha", "p_rate_kg_ha", "k_rate_kg_ha",
        "manure_applied",
        "grain_yield_t_ha", "biomass_yield_t_ha",
        "protein_percent",
        "water_use_mm", "wue_kg_grain_per_m3",
        "net_return_usd_ha",
    ]
    template_df = pd.DataFrame(columns=template_cols)
    template_csv = template_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download ML-ready multi-crop trial CSV template",
        data=template_csv,
        file_name="us_cropping_trial_template_ml_ready.csv",
        mime="text/csv",
    )

    st.markdown("---")
    st.markdown("2. Optional: Train a simple ML model (RandomForest)")

    if not SKLEARN_AVAILABLE:
        st.info("scikit-learn is not installed. Install it to enable in-app training.")
    else:
        uploaded_trial = st.file_uploader(
            "Upload trial dataset (CSV) - use template columns or a subset",
            type=["csv"],
            key="trial_upload",
        )
        target_var = st.selectbox(
            "Target variable",
            options=["grain_yield_t_ha", "net_return_usd_ha"],
            index=0,
        )

        if uploaded_trial is not None:
            try:
                trial_df = pd.read_csv(uploaded_trial)
            except Exception as exc:
                st.error(f"Could not read trial CSV: {exc}")
                trial_df = None

            if trial_df is not None:
                st.dataframe(trial_df.head(), use_container_width=True)

                if target_var not in trial_df.columns:
                    st.error(f"Target column `{target_var}` not in dataset.")
                else:
                    numeric_cols = trial_df.select_dtypes(include=[np.number]).columns.tolist()
                    if target_var in numeric_cols:
                        numeric_cols.remove(target_var)
                    feature_cols = [
                        c for c in numeric_cols
                        if c not in ["trial_id", "location_id"]
                    ]

                    if len(feature_cols) < 3:
                        st.warning("Need at least 3 numeric predictors to train a usable model.")
                    else:
                        X = trial_df[feature_cols].dropna()
                        y = trial_df.loc[X.index, target_var]

                        if len(X) < 20:
                            st.warning("Very small dataset; ML metrics will be unstable.")
                        else:
                            X_train, X_test, y_train, y_test = train_test_split(
                                X, y, test_size=0.2, random_state=42
                            )
                            model = RandomForestRegressor(n_estimators=200, random_state=42)
                            model.fit(X_train, y_train)
                            r2 = model.score(X_test, y_test)
                            st.success(f"RandomForest R^2 on holdout set: {r2:.2f}")

                            importances = pd.Series(
                                model.feature_importances_, index=feature_cols
                            ).sort_values(ascending=False)
                            fig_imp = px.bar(
                                importances.head(15),
                                labels={"value": "Importance", "index": "Feature"},
                                title="Top predictors of target",
                            )
                            st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("---")
    st.markdown("3. NASS Quick Stats - county yields/prices (live)")

    st.info(
        "To use NASS Quick Stats, you need an API key from the Quick Stats portal. "
        "The key is only used client-side in this app."
    )

    nass_key = st.text_input("NASS Quick Stats API key", type="password")
    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        nass_commodity = st.text_input("Commodity (e.g. CORN)", "CORN")
    with col_b:
        nass_state = st.text_input("State alpha (e.g. KS)", "KS")
    with col_c:
        nass_year = st.number_input("Year", min_value=1980, max_value=date.today().year, value=date.today().year)
    with col_d:
        nass_stat = st.selectbox(
            "Statistic category",
            options=["YIELD", "PRODUCTION", "PRICE RECEIVED"],
            index=0,
        )

    nass_df = pd.DataFrame()
    if st.button("Fetch NASS Quick Stats data"):
        if not nass_key:
            st.error("Please enter your NASS API key first.")
        else:
            nass_df = fetch_nass_quickstats(
                api_key=nass_key,
                commodity=nass_commodity,
                state_alpha=nass_state,
                year=int(nass_year),
                statisticcat=nass_stat,
            )

    if not nass_df.empty:
        st.success(f"NASS records returned: {len(nass_df)}")
        st.dataframe(nass_df.head(50), use_container_width=True)

    st.markdown(
        """
You can join NASS county yields with your GRIDMET/SSURGO features to build
data-driven cropping-system recommendations by county or watershed.
"""
    )

with tab_about:
    st.subheader("About & Setup")
    st.markdown(
        """
This dashboard explores optimal cropping systems across the United States by combining
climate, soils, agronomy, profitability, and risk.

It is wired for:
- live climate (ERA5-Land via Open-Meteo, optional GRIDMET via pygridmet)
- live soils (SSURGO via USDA Soil Data Access)
- economic signals (NASS Quick Stats)
- multi-objective suitability scoring
- ML-ready trial schema and simple RandomForest training
        """
    )

    st.markdown(
        """
Integrations included in this dashboard (Clean v5)

- Climate: ERA5-Land (Open-Meteo) and optional GRIDMET via pygridmet
- Soils: live SSURGO attributes via USDA Soil Data Access (SDA) API
- Economics: optional USDA NASS Quick Stats yields/prices (API key)
- System suitability: Maximum profit, Water saver, High-resilience rotation
- ML tab with a standard multi-crop trial to ML-ready CSV schema
- US counties choropleth (prototype) of dominant recommended system by county

Requirements for full functionality

Install core packages:

    pip install streamlit pandas numpy plotly requests

For ML training and GRIDMET:

    pip install scikit-learn pygridmet

National data files

For a full-national build, populate the data folder with:

1. us_counties_fips_centroids.csv  
   Columns such as:
   fips, state, state_abbr, county, lat, lon, region, gdd, frost_free_days, annual_precip_mm, et0_mm, ...

2. us_cropping_systems_national.csv  
   One row per state/region/system with columns such as:
   system_id, state, region, system_name, rotation, irrigation_system, soil_texture, awc_mm, baseline_yield_t_ha,
   yield_cv, net_return_usd_ha, variable_cost_usd_ha, water_use_mm, n_applied_kg_ha, cover_crop_fraction,
   erosion_risk_index, ghg_index, composite_score, suitability_tags, ...

If those files are not present, the app falls back to a small embedded example
(Kansas, Nebraska, Texas).
"""
    )