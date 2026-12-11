
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Tamil Nadu Real Estate Analytics",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_house_prices.csv"
MODEL_PATH = BASE_DIR / "models" / "best_house_price_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.joblib"


# ============================================================
# 3. CUSTOM CSS - EXISTING UI THEME PRESERVED
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #F3F6FA;
    color: #243B53;
    font-family: Arial, sans-serif;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: #173B5E !important;
    font-weight: 750 !important;
}

p, label, .stMarkdown {
    color: #334E68;
}

[data-testid="stCaptionContainer"] {
    color: #627D98 !important;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #102A43 0%,
        #173B5E 55%,
        #1E4B70 100%
    );
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

section[data-testid="stSidebar"] .stRadio label {
    color: #FFFFFF !important;
    font-weight: 600;
}

section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 9px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: 9px 11px;
    border-radius: 9px;
    transition: background-color 0.25s ease;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background-color: rgba(255,255,255,0.14);
}

/* SIDEBAR BRANDING */

.sidebar-brand {
    background: rgba(255,255,255,0.10);
    border: 1px solid rgba(255,255,255,0.17);
    border-radius: 15px;
    padding: 22px 12px;
    text-align: center;
    margin-bottom: 25px;
}

.sidebar-brand-icon {
    font-size: 43px;
    line-height: 1.2;
}

.sidebar-brand-title {
    color: #FFFFFF;
    font-size: 19px;
    font-weight: 800;
    margin-top: 9px;
    letter-spacing: 0.5px;
}

.sidebar-brand-subtitle {
    color: #D9EAF7;
    font-size: 11px;
    margin-top: 7px;
    letter-spacing: 1px;
}

/* METRIC CARDS */

div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DFE8F1;
    border-radius: 15px;
    padding: 20px;
    min-height: 125px;
    box-shadow: 0 4px 12px rgba(20, 50, 80, 0.05);
    transition: transform 0.30s ease, box-shadow 0.30s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-7px);
    box-shadow: 0 13px 25px rgba(20, 50, 80, 0.13);
}

div[data-testid="stMetricLabel"] {
    color: #52677D !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}

div[data-testid="stMetricValue"] {
    color: #123B60 !important;
    font-size: 29px !important;
    font-weight: 800 !important;
}

/* INPUT LABELS */

div[data-testid="stWidgetLabel"] p {
    color: #263F58 !important;
    font-weight: 650 !important;
}

/* INPUT FIELDS */

.stTextInput input,
.stNumberInput input,
.stDateInput input {
    background-color: #FFFFFF !important;
    color: #183653 !important;
    border-radius: 9px !important;
}

.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"] {
    background-color: #FFFFFF !important;
    border-radius: 9px !important;
}

.stSelectbox div[data-baseweb="select"] *,
.stMultiSelect div[data-baseweb="select"] * {
    color: #183653 !important;
}

.stMultiSelect span[data-baseweb="tag"] {
    background-color: #DCEFEA !important;
    border: 1px solid #B9DED4 !important;
    border-radius: 6px !important;
}

.stMultiSelect span[data-baseweb="tag"] * {
    color: #145B50 !important;
}

/* BUTTONS */

.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg, #087F8C, #13A89E);
    color: #FFFFFF !important;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 700;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    transform: translateY(-3px);
    box-shadow: 0 7px 16px rgba(8, 127, 140, 0.25);
}

/* TABLES AND CONTAINERS */

div[data-testid="stDataFrame"] {
    border: 1px solid #DFE8F1;
    border-radius: 12px;
}

div[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #DFE8F1;
    border-radius: 10px;
}

/* PREDICTION RESULT */

.prediction-panel {
    background: linear-gradient(120deg, #123B60, #087F8C);
    border-radius: 17px;
    padding: 28px;
    text-align: center;
    color: #FFFFFF;
    margin-top: 18px;
    box-shadow: 0 8px 22px rgba(18, 59, 96, 0.15);
}

.prediction-label {
    color: #D8F3EF;
    font-size: 16px;
    font-weight: 600;
}

.prediction-value {
    color: #FFFFFF;
    font-size: 38px;
    font-weight: 850;
    margin-top: 8px;
}

/* RESPONSIVE */

hr {
    border-color: #D9E2EC;
}

@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    div[data-testid="stMetric"] {
        padding: 15px;
    }

    .prediction-value {
        font-size: 29px;
    }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. LOAD DATA AND MODEL
# ============================================================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    if METADATA_PATH.exists():
        return joblib.load(METADATA_PATH)

    return {}


try:
    df = load_data()
    model = load_model()
    metadata = load_metadata()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.info(
        "Check the cleaned dataset and trained model folders."
    )
    st.stop()


# ============================================================
# 5. CHECK DATA COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "district",
    "property_type",
    "built_area_sqft",
    "plot_area_sqft",
    "bedrooms",
    "bathrooms",
    "age_of_property_yrs",
    "sale_price_rs",
    "latitude",
    "longitude",
    "ownership_type",
    "distance_to_city_center_km",
    "nearest_school_distance_km",
    "metro_distance_km",
    "flood_risk_score",
    "road_access_width_ft",
    "district_taluk"
]

missing_columns = [
    column for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:
    st.error(
        "Missing dataset columns: "
        + ", ".join(missing_columns)
    )
    st.stop()


df["district"] = df["district"].astype(str)
df["property_type"] = df["property_type"].astype(str)
df["ownership_type"] = df["ownership_type"].astype(str)
df["district_taluk"] = df["district_taluk"].astype(str)


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def format_rupees(value):
    value = float(value)

    if abs(value) >= 10000000:
        return f"₹{value / 10000000:.2f} Cr"

    if abs(value) >= 100000:
        return f"₹{value / 100000:.2f} L"

    return f"₹{value:,.0f}"


def format_full_rupees(value):
    return f"₹{float(value):,.0f}"


def section_heading(title, description=None):
    st.markdown(f"## {title}")

    if description:
        st.caption(description)


def show_metric(label, value, help_text=None):
    st.metric(
        label=label,
        value=value,
        help=help_text
    )


sns.set_theme(
    style="whitegrid",
    palette=["#087F8C", "#173B5E", "#56B4A9", "#6C8EAD"]
)


# ============================================================
# 7. SIDEBAR AND NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-icon">🏠</div>
        <div class="sidebar-brand-title">TN PROPERTY</div>
        <div class="sidebar-brand-subtitle">
            REAL ESTATE ANALYTICS
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### NAVIGATION")

    page = st.radio(
        "Choose a page",
        [
            "Dashboard Overview",
            "Predict House Price",
            "District Analysis"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("""
    <div style="font-size:12px; color:#D9EAF7;">
        <b>PROJECT</b><br>
        Tamil Nadu Property Price Prediction System
        <br><br>
        
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 8. MAIN HEADER
# ============================================================

st.markdown("""
<div style="margin-bottom:25px;">
    <h1 style="
        font-size:36px;
        color:#173B5E;
        margin-bottom:5px;
    ">
        Tamil Nadu Real Estate Analytics
    </h1>
    <p style="
        font-size:16px;
        color:#627D98;
        margin-top:0;
    ">
        Property insights | District comparisons |
        Intelligent property price estimation
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 9. DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":

    section_heading(
        "Dashboard Overview",
        
    )

    st.markdown("### Property Filters")

    filter_col1, filter_col2, filter_col3 = st.columns(3)

    all_districts = sorted(df["district"].dropna().unique().tolist())
    all_types = sorted(df["property_type"].dropna().unique().tolist())
    all_ownership = sorted(df["ownership_type"].dropna().unique().tolist())

    with filter_col1:
        selected_districts = st.multiselect(
            "Select Districts",
            options=all_districts,
            default=all_districts,
            key="dashboard_district_filter"
        )

    with filter_col2:
        selected_types = st.multiselect(
            "Property Type",
            options=all_types,
            default=all_types,
            key="dashboard_type_filter"
        )

    with filter_col3:
        selected_ownership = st.multiselect(
            "Ownership Type",
            options=all_ownership,
            default=all_ownership,
            key="dashboard_ownership_filter"
        )

    filtered_df = df[
        df["district"].isin(selected_districts)
        & df["property_type"].isin(selected_types)
        & df["ownership_type"].isin(selected_ownership)
    ].copy()

    if filtered_df.empty:
        st.warning(
            "No properties match the selected filters. "
            "Please select at least one option in each filter."
        )
        st.stop()

    # KPI STATISTICS

    section_heading("Property Statistics")

    metric_row1 = st.columns(4)

    with metric_row1[0]:
        show_metric("Total Properties", f"{len(filtered_df):,}")

    with metric_row1[1]:
        show_metric(
            "Districts Covered",
            f"{filtered_df['district'].nunique()}"
        )

    with metric_row1[2]:
        show_metric(
            "Average Price",
            format_rupees(filtered_df["sale_price_rs"].mean())
        )

    with metric_row1[3]:
        show_metric(
            "Median Price",
            format_rupees(filtered_df["sale_price_rs"].median())
        )

    metric_row2 = st.columns(4)

    with metric_row2[0]:
        show_metric(
            "Minimum Price",
            format_rupees(filtered_df["sale_price_rs"].min())
        )

    with metric_row2[1]:
        show_metric(
            "Maximum Price",
            format_rupees(filtered_df["sale_price_rs"].max())
        )

    with metric_row2[2]:
        show_metric(
            "Average Built Area",
            f"{filtered_df['built_area_sqft'].mean():,.0f} sqft"
        )

    with metric_row2[3]:
        show_metric(
            "Average Bedrooms",
            f"{filtered_df['bedrooms'].mean():.1f}"
        )

    st.markdown("---")

    # DISTRICT PRICE CHART

    section_heading(
        "District-wise Average Property Prices",
        
    )

    district_avg = (
        filtered_df.groupby("district")["sale_price_rs"]
        .mean()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(13, 7))

    district_avg.sort_values().plot(
        kind="barh",
        ax=ax,
        color="#087F8C"
    )

    ax.set_xlabel("Average Price (₹)")
    ax.set_ylabel("District")
    ax.set_title("Average Property Price by District")

    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(
            lambda x, pos: f"₹{x / 100000:.0f} L"
        )
    )

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # TOP AND BOTTOM DISTRICTS

    top_col, bottom_col = st.columns(2)

    with top_col:
        st.markdown("### Top 10 Districts by Average Price")

        top_districts = district_avg.head(10).reset_index()
        top_districts.columns = ["District", "Average Price (₹)"]

        top_districts["Average Price (₹)"] = (
            top_districts["Average Price (₹)"].apply(format_full_rupees)
        )

        st.dataframe(
            top_districts,
            use_container_width=True,
            hide_index=True
        )

    with bottom_col:
        st.markdown("### 10 Districts with Lowest Average Price")

        bottom_districts = (
            district_avg.tail(10)
            .sort_values()
            .reset_index()
        )

        bottom_districts.columns = ["District", "Average Price (₹)"]

        bottom_districts["Average Price (₹)"] = (
            bottom_districts["Average Price (₹)"].apply(format_full_rupees)
        )

        st.dataframe(
            bottom_districts,
            use_container_width=True,
            hide_index=True
        )

    st.markdown("---")

    # PROPERTY TYPE ANALYSIS

    section_heading("Property Type Analysis")

    type_col1, type_col2 = st.columns(2)

    with type_col1:

        st.markdown("#### Property Type Distribution")

        type_counts = filtered_df["property_type"].value_counts()

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.pie(
            type_counts.values,
            labels=type_counts.index,
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={
                "edgecolor": "white",
                "linewidth": 2
            }
        )

        ax.set_title("Property Type Distribution")
        st.pyplot(fig)
        plt.close(fig)

    with type_col2:

        st.markdown("#### Average Price by Property Type")

        type_avg = (
            filtered_df.groupby("property_type")["sale_price_rs"]
            .mean()
            .sort_values(ascending=False)
        )

        fig, ax = plt.subplots(figsize=(7, 5))

        type_avg.plot(
            kind="bar",
            ax=ax,
            color="#13A89E"
        )

        ax.set_ylabel("Average Price (₹)")
        ax.set_xlabel("Property Type")
        ax.set_title("Average Price by Property Type")

        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(
                lambda x, pos: f"₹{x / 100000:.0f} L"
            )
        )

        plt.xticks(rotation=25)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # PRICE DISTRIBUTION

    st.markdown("---")
    section_heading("Property Price Distribution")

    fig, ax = plt.subplots(figsize=(12, 5))

    sns.histplot(
        filtered_df["sale_price_rs"] / 100000,
        bins=30,
        kde=True,
        color="#087F8C",
        ax=ax
    )

    ax.set_xlabel("Sale Price (₹ Lakhs)")
    ax.set_ylabel("Number of Properties")
    ax.set_title("Distribution of Property Prices")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # BEDROOM ANALYSIS

    residential_df = filtered_df[
        filtered_df["property_type"].str.lower().isin(["house", "flat"])
    ]

    if not residential_df.empty:

        section_heading("Bedroom-wise Average Price")

        bedroom_avg = (
            residential_df.groupby("bedrooms")["sale_price_rs"]
            .mean()
            .sort_index()
        )

        fig, ax = plt.subplots(figsize=(10, 5))

        bedroom_avg.plot(
            kind="bar",
            color="#173B5E",
            ax=ax
        )

        ax.set_xlabel("Number of Bedrooms")
        ax.set_ylabel("Average Price (₹)")
        ax.set_title("Average Residential Price by Bedrooms")

        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(
                lambda x, pos: f"₹{x / 100000:.0f} L"
            )
        )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # PROPERTY AGE ANALYSIS

    section_heading("Property Age Analysis")

    age_bins = [-1, 5, 10, 20, 50, float("inf")]

    age_labels = [
        "0–5 years",
        "6–10 years",
        "11–20 years",
        "21–50 years",
        "Above 50 years"
    ]

    age_df = filtered_df.copy()

    age_df["property_age_group"] = pd.cut(
        age_df["age_of_property_yrs"],
        bins=age_bins,
        labels=age_labels
    )

    age_counts = (
        age_df["property_age_group"]
        .value_counts()
        .reindex(age_labels, fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    age_counts.plot(
        kind="bar",
        ax=ax,
        color="#13A89E"
    )

    ax.set_title("Number of Properties by Age Group")
    ax.set_xlabel("Property Age")
    ax.set_ylabel("Number of Properties")

    plt.xticks(rotation=20)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # FILTERED RECORDS

    st.markdown("---")

    with st.expander("View Filtered Property Records"):

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = filtered_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Filtered Data",
            data=csv_data,
            file_name="tamil_nadu_filtered_properties.csv",
            mime="text/csv"
        )


# ============================================================
# 10. PREDICT PROPERTY PRICE
# ============================================================

elif page == "Predict House Price":

    section_heading(
        "Predict House Price",
        
    )


        

    # DISTRICT AND PROPERTY TYPE

    input_col1, input_col2 = st.columns(2)

    with input_col1:
        selected_district = st.selectbox(
            "Select District",
            sorted(df["district"].unique()),
            key="prediction_district"
        )

    with input_col2:
        selected_property_type = st.selectbox(
            "Property Type",
            sorted(df["property_type"].unique()),
            key="prediction_property_type"
        )

    district_rows = df[
        df["district"] == selected_district
    ]

    taluk_options = sorted(
        district_rows["district_taluk"].dropna().unique().tolist()
    )

    if not taluk_options:
        taluk_options = sorted(
            df["district_taluk"].dropna().unique().tolist()
        )

    selected_taluk = st.selectbox(
        "Select Taluk",
        taluk_options,
        key="prediction_taluk"
    )

    st.markdown("---")
    st.markdown("### Property Details")

    # ALL INPUTS ARE INSIDE THE FORM

    with st.form("house_price_prediction_form"):

        # ORIGINAL PROPERTY DETAILS

        area_col1, area_col2 = st.columns(2)

        with area_col1:
            built_area = st.number_input(
                "Built Area (sqft)",
                min_value=1.0,
                max_value=100000.0,
                value=1500.0,
                step=50.0
            )

        with area_col2:
            plot_area = st.number_input(
                "Plot Area (sqft)",
                min_value=1.0,
                max_value=200000.0,
                value=2000.0,
                step=50.0
            )

        age_col1, age_col2 = st.columns(2)

        with age_col1:
            property_age = st.number_input(
                "Property Age (years)",
                min_value=0,
                max_value=150,
                value=5
            )

        with age_col2:
            ownership = st.selectbox(
                "Ownership Type",
                sorted(df["ownership_type"].unique())
            )

        # BEDROOMS AND BATHROOMS FOR HOUSE AND FLAT

        property_type_lower = selected_property_type.lower()

        if property_type_lower in ["house", "flat"]:

            bedroom_col, bathroom_col = st.columns(2)

            with bedroom_col:
                bedrooms = st.number_input(
                    "Number of Bedrooms",
                    min_value=0,
                    max_value=30,
                    value=2
                )

            with bathroom_col:
                bathrooms = st.number_input(
                    "Number of Bathrooms",
                    min_value=0,
                    max_value=30,
                    value=2
                )

        else:
            bedrooms = 0
            bathrooms = 0

        # ====================================================
        # HOUSE - 10 ADDITIONAL DETAILS
        # ====================================================

        if property_type_lower == "house":

            st.markdown("#### Additional House Details")

            house_col1, house_col2 = st.columns(2)

            with house_col1:

                balconies = st.number_input(
                    "Number of Balconies",
                    min_value=0,
                    max_value=20,
                    value=1
                )

                garden_area = st.number_input(
                    "Garden Area (sqft)",
                    min_value=0.0,
                    value=0.0,
                    step=50.0
                )

                lawn_area = st.number_input(
                    "Lawn Area (sqft)",
                    min_value=0.0,
                    value=0.0,
                    step=50.0
                )

                car_parking = st.number_input(
                    "Number of Car Parking Spaces",
                    min_value=0,
                    max_value=20,
                    value=1
                )

                total_floors = st.number_input(
                    "Total Floors in House",
                    min_value=1,
                    max_value=100,
                    value=1
                )

            with house_col2:

                which_floor = st.number_input(
                    "Which Floor",
                    min_value=0,
                    max_value=100,
                    value=0
                )

                compound_wall = st.selectbox(
                    "Compound Wall",
                    ["Available", "Not Available"]
                )

                water_supply = st.selectbox(
                    "Water Supply",
                    ["Corporation", "Borewell", "Both", "Other"]
                )

                furnishing = st.selectbox(
                    "Furnishing Status",
                    [
                        "Unfurnished",
                        "Semi-Furnished",
                        "Fully Furnished"
                    ]
                )

                terrace = st.selectbox(
                    "Terrace Availability",
                    ["Available", "Not Available"]
                )

            extra_details = {
                "Number of Balconies": balconies,
                "Garden Area (sqft)": garden_area,
                "Lawn Area (sqft)": lawn_area,
                "Car Parking Spaces": car_parking,
                "Total Floors": total_floors,
                "Which Floor": which_floor,
                "Compound Wall": compound_wall,
                "Water Supply": water_supply,
                "Furnishing Status": furnishing,
                "Terrace": terrace
            }

        # ====================================================
        # FLAT - 10 ADDITIONAL DETAILS
        # ====================================================

        elif property_type_lower == "flat":

            st.markdown("#### Additional Flat Details")

            flat_col1, flat_col2 = st.columns(2)

            with flat_col1:

                balconies = st.number_input(
                    "Number of Balconies",
                    min_value=0,
                    max_value=20,
                    value=1
                )

                garden_area = st.number_input(
                    "Garden Area (sqft)",
                    min_value=0.0,
                    value=0.0,
                    step=50.0
                )

                car_parking = st.number_input(
                    "Number of Car Parking Spaces",
                    min_value=0,
                    max_value=20,
                    value=1
                )

                which_floor = st.number_input(
                    "Which Floor",
                    min_value=0,
                    max_value=100,
                    value=1
                )

                total_floors = st.number_input(
                    "Total Floors in Building",
                    min_value=1,
                    max_value=100,
                    value=5
                )

            with flat_col2:

                lifts = st.number_input(
                    "Number of Lifts",
                    min_value=0,
                    max_value=30,
                    value=1
                )

                security = st.selectbox(
                    "Security Availability",
                    ["Available", "Not Available"]
                )

                furnishing = st.selectbox(
                    "Furnishing Status",
                    [
                        "Unfurnished",
                        "Semi-Furnished",
                        "Fully Furnished"
                    ]
                )

                power_backup = st.selectbox(
                    "Power Backup",
                    ["Available", "Not Available"]
                )

                maintenance = st.number_input(
                    "Monthly Maintenance Charges (₹)",
                    min_value=0,
                    value=2000,
                    step=500
                )

            extra_details = {
                "Number of Balconies": balconies,
                "Garden Area (sqft)": garden_area,
                "Car Parking Spaces": car_parking,
                "Which Floor": which_floor,
                "Total Floors": total_floors,
                "Number of Lifts": lifts,
                "Security": security,
                "Furnishing Status": furnishing,
                "Power Backup": power_backup,
                "Monthly Maintenance (₹)": maintenance
            }

        # ====================================================
        # COMMERCIAL - 10 ADDITIONAL DETAILS
        # ====================================================

        elif property_type_lower == "commercial":

            st.markdown("#### Additional Commercial Property Details")

            commercial_col1, commercial_col2 = st.columns(2)

            with commercial_col1:

                total_floors = st.number_input(
                    "Total Floors",
                    min_value=1,
                    max_value=100,
                    value=1
                )

                which_floor = st.number_input(
                    "Which Floor",
                    min_value=0,
                    max_value=100,
                    value=0
                )

                car_parking = st.number_input(
                    "Number of Car Parking Spaces",
                    min_value=0,
                    max_value=100,
                    value=2
                )

                frontage_width = st.number_input(
                    "Frontage Width (ft)",
                    min_value=0.0,
                    value=20.0,
                    step=1.0
                )

                road_facing = st.selectbox(
                    "Road Facing",
                    ["Yes", "No"]
                )

            with commercial_col2:

                washrooms = st.number_input(
                    "Number of Washrooms",
                    min_value=0,
                    max_value=100,
                    value=1
                )

                power_backup = st.selectbox(
                    "Power Backup",
                    ["Available", "Not Available"]
                )

                lift_availability = st.selectbox(
                    "Lift Availability",
                    ["Available", "Not Available"]
                )

                loading_access = st.selectbox(
                    "Loading / Unloading Access",
                    ["Available", "Not Available"]
                )

                furnishing = st.selectbox(
                    "Furnishing Status",
                    [
                        "Unfurnished",
                        "Semi-Furnished",
                        "Fully Furnished"
                    ]
                )

            extra_details = {
                "Total Floors": total_floors,
                "Which Floor": which_floor,
                "Car Parking Spaces": car_parking,
                "Frontage Width (ft)": frontage_width,
                "Road Facing": road_facing,
                "Number of Washrooms": washrooms,
                "Power Backup": power_backup,
                "Lift Availability": lift_availability,
                "Loading / Unloading Access": loading_access,
                "Furnishing Status": furnishing
            }

        # ====================================================
        # PLOT - 10 ADDITIONAL DETAILS
        # ====================================================

        elif property_type_lower == "plot":

            st.markdown("#### Additional Plot Details")

            plot_col1, plot_col2 = st.columns(2)

            with plot_col1:

                frontage = st.number_input(
                    "Plot Frontage (ft)",
                    min_value=0.0,
                    value=30.0,
                    step=1.0
                )

                corner_plot = st.selectbox(
                    "Corner Plot",
                    ["Yes", "No"]
                )

                road_access = st.selectbox(
                    "Road Access Type",
                    [
                        "Tar Road",
                        "Concrete Road",
                        "Mud Road",
                        "Other"
                    ]
                )

                compound_wall = st.selectbox(
                    "Compound Wall",
                    ["Available", "Not Available"]
                )

                water_connection = st.selectbox(
                    "Water Connection",
                    ["Available", "Not Available"]
                )

            with plot_col2:

                electricity = st.selectbox(
                    "Electricity Connection",
                    ["Available", "Not Available"]
                )

                drainage = st.selectbox(
                    "Drainage Availability",
                    ["Available", "Not Available"]
                )

                approval = st.selectbox(
                    "Land Approval Type",
                    [
                        "DTCP",
                        "CMDA",
                        "Panchayat",
                        "Unapproved",
                        "Other"
                    ]
                )

                soil_type = st.selectbox(
                    "Soil Type",
                    [
                        "Red Soil",
                        "Black Soil",
                        "Sandy Soil",
                        "Clay Soil",
                        "Other"
                    ]
                )

                plot_shape = st.selectbox(
                    "Plot Shape",
                    [
                        "Rectangular",
                        "Square",
                        "Irregular"
                    ]
                )

            extra_details = {
                "Plot Frontage (ft)": frontage,
                "Corner Plot": corner_plot,
                "Road Access Type": road_access,
                "Compound Wall": compound_wall,
                "Water Connection": water_connection,
                "Electricity Connection": electricity,
                "Drainage": drainage,
                "Land Approval Type": approval,
                "Soil Type": soil_type,
                "Plot Shape": plot_shape
            }

        # ====================================================
        # LOCATION AND ACCESSIBILITY
        # ====================================================

        st.markdown("---")
        st.markdown("### Location and Accessibility")

        location_col1, location_col2 = st.columns(2)

        with location_col1:

            city_distance = st.number_input(
                "Distance to City Centre (km)",
                min_value=0.0,
                max_value=500.0,
                value=5.0,
                step=0.5
            )

            school_distance = st.number_input(
                "Nearest School Distance (km)",
                min_value=0.0,
                max_value=100.0,
                value=2.0,
                step=0.5
            )

        with location_col2:

            metro_distance = st.number_input(
                "Metro Distance (km)",
                min_value=0.0,
                max_value=200.0,
                value=5.0,
                step=0.5
            )

            road_width = st.number_input(
                "Road Access Width (ft)",
                min_value=0.0,
                max_value=300.0,
                value=30.0,
                step=1.0
            )

        flood_risk = st.slider(
            "Flood Risk Score",
            min_value=0,
            max_value=10,
            value=2,
            help="Use the same 0–10 scale as the training dataset."
        )

        # SUBMIT BUTTON

        st.markdown("---")

        predict_button = st.form_submit_button(
            "Predict Property Price",
            use_container_width=True
        )

    # ========================================================
    # PREDICTION LOGIC
    # ========================================================

    if predict_button:

        # Approximate coordinates using the selected district median.

        district_latitude = district_rows["latitude"].median()
        district_longitude = district_rows["longitude"].median()

        # Original model input features.
        # New additional property fields are not model features yet.

        input_data = pd.DataFrame([{
            "built_area_sqft": built_area,
            "plot_area_sqft": plot_area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_of_property_yrs": property_age,
            "latitude": district_latitude,
            "longitude": district_longitude,
            "distance_to_city_center_km": city_distance,
            "nearest_school_distance_km": school_distance,
            "metro_distance_km": metro_distance,
            "flood_risk_score": flood_risk,
            "road_access_width_ft": road_width,
            "district": selected_district,
            "property_type": selected_property_type,
            "ownership_type": ownership,
            "district_taluk": selected_taluk
        }])

        try:

            predicted_price = float(
                model.predict(input_data)[0]
            )

            st.markdown(
                f"""
                <div style="
                    background: linear-gradient(135deg, #153e63, #087f8c);
                    padding: 30px;
                    border-radius: 18px;
                    text-align: center;
                    margin: 25px 0;
                    box-shadow: 0 8px 25px rgba(0,0,0,0.12);
                ">
                    <div style="
                        color: #ffffff;
                        font-size: 20px;
                        font-weight: 600;
                        margin-bottom: 15px;
                    ">
                        Estimated Property Price
                    </div>
                    <div style="
                        color: #ffffff;
                        font-size: 42px;
                        font-weight: 800;
                    ">
                        ₹{predicted_price:,.0f}
                    </div>
                    <div style="
                        color: #e0f7fa;
                        font-size: 18px;
                        margin-top: 10px;
                    ">
                        ₹{predicted_price / 100000:.2f} L
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            

            st.markdown("### Prediction Summary")

            summary_col1, summary_col2, summary_col3 = st.columns(3)

            with summary_col1:
                show_metric(
                    "District",
                    selected_district
                )

            with summary_col2:
                show_metric(
                    "Property Type",
                    selected_property_type.title()
                )

            with summary_col3:
                show_metric(
                    "Built Area",
                    f"{built_area:,.0f} sqft"
                )

            

            # DISPLAY ALL ENTERED DETAILS

            with st.expander(
                "View submitted prediction details"
            ):

                st.markdown(
                    "#### Original Property and Location Details"
                )

                st.dataframe(
                    input_data,
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown(
                    "#### Additional Property Details"
                )

                extra_details_df = pd.DataFrame(
                    list(extra_details.items()),
                    columns=[
                        "Property Feature",
                        "Selected Value"
                    ]
                )

                st.dataframe(
                    extra_details_df,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

            st.info(
                "Check that the model was trained using the same "
                "feature names and preprocessing pipeline."
            )


# ============================================================
# 11. DISTRICT ANALYSIS
# ============================================================

elif page == "District Analysis":

    section_heading(
        "District Analysis",
    )

    selected_analysis_district = st.selectbox(
        "Choose a District",
        sorted(df["district"].unique()),
        key="district_analysis_selection"
    )

    district_df = df[
        df["district"] == selected_analysis_district
    ].copy()

    if district_df.empty:
        st.warning(
            "No records are available for this district."
        )
        st.stop()

    # DISTRICT KPIs

    section_heading(
        f" {selected_analysis_district} - Property Statistics"
    )

    district_metric1, district_metric2, district_metric3, district_metric4 = (
        st.columns(4)
    )

    with district_metric1:
        show_metric(
            "Total Properties",
            f"{len(district_df):,}"
        )

    with district_metric2:
        show_metric(
            "Average Price",
            format_rupees(district_df["sale_price_rs"].mean())
        )

    with district_metric3:
        show_metric(
            "Median Price",
            format_rupees(district_df["sale_price_rs"].median())
        )

    with district_metric4:
        show_metric(
            "Average Built Area",
            f"{district_df['built_area_sqft'].mean():,.0f} sqft"
        )

    st.markdown("---")

    # PRICE BY PROPERTY TYPE

    analysis_col1, analysis_col2 = st.columns(2)

    with analysis_col1:

        st.markdown("### Average Price by Property Type")

        district_type_avg = (
            district_df.groupby("property_type")["sale_price_rs"]
            .mean()
            .sort_values(ascending=False)
        )

        fig, ax = plt.subplots(figsize=(7, 5))

        district_type_avg.plot(
            kind="bar",
            color="#087F8C",
            ax=ax
        )

        ax.set_xlabel("Property Type")
        ax.set_ylabel("Average Price (₹)")
        ax.set_title("Average Property Price")

        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(
                lambda x, pos: f"₹{x / 100000:.0f} L"
            )
        )

        plt.xticks(rotation=25)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with analysis_col2:

        st.markdown("### Property Type Distribution")

        district_type_counts = (
            district_df["property_type"].value_counts()
        )

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.pie(
            district_type_counts.values,
            labels=district_type_counts.index,
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={
                "edgecolor": "white",
                "linewidth": 2
            }
        )

        ax.set_title("Property Type Distribution")

        st.pyplot(fig)
        plt.close(fig)

    # BEDROOM DISTRIBUTION

    residential_district = district_df[
        district_df["property_type"].str.lower().isin(
            ["house", "flat"]
        )
    ]

    if not residential_district.empty:

        st.markdown("---")
        st.markdown("### Residential Bedroom Distribution")

        bedroom_counts = (
            residential_district["bedrooms"]
            .value_counts()
            .sort_index()
        )

        fig, ax = plt.subplots(figsize=(10, 4))

        bedroom_counts.plot(
            kind="bar",
            color="#13A89E",
            ax=ax
        )

        ax.set_xlabel("Number of Bedrooms")
        ax.set_ylabel("Number of Properties")
        ax.set_title("Bedroom Distribution")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # BUILT AREA VS PRICE

    st.markdown("---")
    st.markdown("### Built Area vs Property Price")

    fig, ax = plt.subplots(figsize=(11, 5))

    sns.scatterplot(
        data=district_df,
        x="built_area_sqft",
        y="sale_price_rs",
        hue="property_type",
        s=75,
        alpha=0.8,
        ax=ax
    )

    ax.set_xlabel("Built Area (sqft)")
    ax.set_ylabel("Sale Price (₹)")
    ax.set_title(
        "Built Area and Sale Price Relationship"
    )

    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(
            lambda x, pos: f"₹{x / 100000:.0f} L"
        )
    )

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # TALUK STATISTICS

    st.markdown("---")
    st.markdown("### Taluk-wise Statistics")

    taluk_stats = (
        district_df.groupby("district_taluk")
        .agg(
            Property_Count=("sale_price_rs", "count"),
            Average_Price=("sale_price_rs", "mean"),
            Median_Price=("sale_price_rs", "median"),
            Average_Built_Area=("built_area_sqft", "mean")
        )
        .reset_index()
        .sort_values(
            "Average_Price",
            ascending=False
        )
    )

    display_taluk_stats = taluk_stats.copy()

    display_taluk_stats["Average_Price"] = (
        display_taluk_stats["Average_Price"]
        .apply(format_full_rupees)
    )

    display_taluk_stats["Median_Price"] = (
        display_taluk_stats["Median_Price"]
        .apply(format_full_rupees)
    )

    display_taluk_stats["Average_Built_Area"] = (
        display_taluk_stats["Average_Built_Area"]
        .round(0)
        .astype(int)
    )

    st.dataframe(
        display_taluk_stats,
        use_container_width=True,
        hide_index=True
    )

    # DISTRICT PROPERTY RECORDS

    st.markdown("---")

    with st.expander(
        "View Property Records for this District"
    ):

        st.dataframe(
            district_df,
            use_container_width=True,
            hide_index=True
        )

        district_csv = (
            district_df.to_csv(index=False).encode("utf-8")
        )

        st.download_button(
            "⬇Download District Data",
            data=district_csv,
            file_name=(
                f"{selected_analysis_district}_property_data.csv"
            ),
            mime="text/csv"
        )


# ============================================================
# 12. FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div style="
    text-align:center;
    padding:12px;
    color:#627D98;
    font-size:13px;
">
    <b style="color:#173B5E;">
        Tamil Nadu Real Estate Analytics
    </b>
    <br>
    Property Price Prediction and District-wise Property Analysis
    
</div>
""", unsafe_allow_html=True)
