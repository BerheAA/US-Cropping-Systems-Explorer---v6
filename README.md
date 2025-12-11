US Cropping Systems Explorer - Clean v5
=========================================

This is a fully wired, clean version of the US Cropping Systems Explorer with:

- US Overview choropleth (all counties, with fallback)
- Climate tab (ERA5-Land / GRIDMET hook)
- SSURGO integration via USDA Soil Data Access
- Suitability engine (profit, water, soil, risk, emissions)
- Cropping systems explorer
- Profit & risk partial budget view
- Scenario summary + CSV export
- ML tab with trial schema, RandomForest training (optional)
- NASS Quick Stats live lookup
- About & Setup tab

To run:

1. Install dependencies:

   pip install streamlit pandas numpy plotly requests

2. Optional, recommended for ML and GRIDMET:

   pip install scikit-learn pygridmet

3. Run the app:

   streamlit run app.py

You can replace the CSVs in data/ with your own national datasets using
the same column structures.
