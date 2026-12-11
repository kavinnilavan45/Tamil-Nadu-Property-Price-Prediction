
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "raw" / "modified_dataset.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== HOUSE PRICE DATASET INSPECTION ==========\n")

# --------------------------------------------------
# 2. BASIC INFORMATION
# --------------------------------------------------

print("1. DATASET INFORMATION")
print("-" * 50)

print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

# --------------------------------------------------
# 3. MISSING VALUES
# --------------------------------------------------

print("\n2. MISSING VALUES")
print("-" * 50)

missing = df.isnull().sum()

missing_report = pd.DataFrame({
    "Missing_Count": missing,
    "Missing_Percentage": (missing / len(df) * 100).round(2)
})

print(missing_report)

# --------------------------------------------------
# 4. DUPLICATE RECORDS
# --------------------------------------------------

print("\n3. DUPLICATE RECORDS")
print("-" * 50)

print("Duplicate rows:", df.duplicated().sum())

# --------------------------------------------------
# 5. DISTRICT ANALYSIS
# --------------------------------------------------

print("\n4. DISTRICT COVERAGE")
print("-" * 50)

district_counts = df["district"].value_counts()

print("Number of districts:", df["district"].nunique())

print("\nProperties by district:")
print(district_counts.to_string())

# --------------------------------------------------
# 6. PROPERTY TYPE ANALYSIS
# --------------------------------------------------

print("\n5. PROPERTY TYPE DISTRIBUTION")
print("-" * 50)

print(df["property_type"].value_counts())

# --------------------------------------------------
# 7. HOUSE PRICE ANALYSIS
# --------------------------------------------------

print("\n6. HOUSE PRICE STATISTICS")
print("-" * 50)

print(df["sale_price_rs"].describe())

print("\nLowest property price:",
      df["sale_price_rs"].min())

print("Highest property price:",
      df["sale_price_rs"].max())

print("Average property price:",
      round(df["sale_price_rs"].mean(), 2))

print("Median property price:",
      round(df["sale_price_rs"].median(), 2))

# --------------------------------------------------
# 8. AREA ANALYSIS
# --------------------------------------------------

print("\n7. PROPERTY AREA STATISTICS")
print("-" * 50)

print(df[[
    "built_area_sqft",
    "plot_area_sqft"
]].describe())

# --------------------------------------------------
# 9. NUMERICAL DATA SUMMARY
# --------------------------------------------------

print("\n8. NUMERICAL DATA SUMMARY")
print("-" * 50)

print(df.describe().round(2).to_string())

# --------------------------------------------------
# 10. SAVE REPORTS
# --------------------------------------------------

REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

district_counts.to_csv(
    REPORT_DIR / "district_property_counts.csv"
)

missing_report.to_csv(
    REPORT_DIR / "missing_values_report.csv"
)

print("\nInspection reports saved in the reports folder.")

print("\n========== INSPECTION COMPLETED ==========\n")
