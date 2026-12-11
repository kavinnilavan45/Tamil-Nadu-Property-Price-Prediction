
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = PROJECT_DIR / "data" / "raw" / "modified_dataset.csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = PROCESSED_DIR / "cleaned_house_prices.csv"

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(RAW_PATH)

print("\n========== DATA CLEANING ==========\n")

print("Original records:", len(df))

# --------------------------------------------------
# 3. CHECK INVALID VALUES
# --------------------------------------------------

numeric_columns = [
    "built_area_sqft",
    "plot_area_sqft",
    "bedrooms",
    "bathrooms",
    "age_of_property_yrs",
    "sale_price_rs",
    "latitude",
    "longitude",
    "distance_to_city_center_km",
    "nearest_school_distance_km",
    "metro_distance_km",
    "flood_risk_score",
    "road_access_width_ft"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

print("\nMissing values after numeric conversion:")
print(df[numeric_columns].isnull().sum())

# --------------------------------------------------
# 4. REMOVE MISSING TARGET AND INVALID VALUES
# --------------------------------------------------

df = df.dropna(
    subset=[
        "district",
        "property_type",
        "sale_price_rs",
        "built_area_sqft"
    ]
)

invalid_conditions = (
    (df["sale_price_rs"] <= 0) |
    (df["built_area_sqft"] <= 0) |
    (df["plot_area_sqft"] <= 0) |
    (df["bedrooms"] <= 0) |
    (df["bathrooms"] <= 0) |
    (df["age_of_property_yrs"] < 0) |
    (df["distance_to_city_center_km"] < 0) |
    (df["nearest_school_distance_km"] < 0) |
    (df["metro_distance_km"] < 0) |
    (df["road_access_width_ft"] <= 0) |
    (df["flood_risk_score"] < 0) |
    (df["flood_risk_score"] > 1)
)

invalid_count = invalid_conditions.sum()

print("\nInvalid records found:", invalid_count)

df = df.loc[~invalid_conditions].copy()

# --------------------------------------------------
# 5. CHECK TAMIL NADU COORDINATE RANGE
# Approximate screening bounds only
# --------------------------------------------------

coordinate_conditions = (
    df["latitude"].between(7.5, 13.7) &
    df["longitude"].between(76.0, 80.5)
)

outside_coordinates = (~coordinate_conditions).sum()

print("Records outside approximate Tamil Nadu bounds:",
      outside_coordinates)

# Do not automatically delete them until reviewed.

# --------------------------------------------------
# 6. REMOVE EXACT DUPLICATES
# --------------------------------------------------

duplicate_count = df.duplicated().sum()

print("Duplicate records found:", duplicate_count)

df = df.drop_duplicates().copy()

# --------------------------------------------------
# 7. CHECK REMAINING MISSING VALUES
# --------------------------------------------------

print("\nRemaining missing values:")
print(df.isnull().sum())

# Keep remaining feature missing values for
# later model-pipeline imputation.

# --------------------------------------------------
# 8. DISTRICT COVERAGE
# --------------------------------------------------

print("\nDistricts remaining:", df["district"].nunique())

print("\nRecords per district:")
print(df["district"].value_counts().sort_index())

# --------------------------------------------------
# 9. SAVE CLEANED DATASET
# --------------------------------------------------

df.to_csv(OUTPUT_PATH, index=False)

print("\nOriginal records: ", len(pd.read_csv(RAW_PATH)))
print("Cleaned records:  ", len(df))
print("Removed records:  ",
      len(pd.read_csv(RAW_PATH)) - len(df))

print("\nCleaned dataset saved to:")
print(OUTPUT_PATH)

print("\n========== DATA CLEANING COMPLETED ==========\n")
