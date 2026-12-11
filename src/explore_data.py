
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "raw" / "modified_dataset.csv"
REPORT_DIR = PROJECT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

print("\n========== EXPLORATORY DATA ANALYSIS ==========\n")

# --------------------------------------------------
# 3. HOUSE PRICE DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    df["sale_price_rs"] / 100000,
    bins=30,
    kde=True
)

plt.title("Distribution of House Prices in Tamil Nadu")
plt.xlabel("Sale Price (Lakhs)")
plt.ylabel("Number of Properties")
plt.tight_layout()

plt.savefig(REPORT_DIR / "price_distribution.png", dpi=300)
plt.close()

# --------------------------------------------------
# 4. AVERAGE PRICE BY DISTRICT
# --------------------------------------------------

district_prices = (
    df.groupby("district")["sale_price_rs"]
    .mean()
    .sort_values(ascending=False)
    / 100000
)

plt.figure(figsize=(13, 9))

sns.barplot(
    x=district_prices.values,
    y=district_prices.index
)

plt.title("Average Property Price by District")
plt.xlabel("Average Sale Price (Lakhs)")
plt.ylabel("District")
plt.tight_layout()

plt.savefig(REPORT_DIR / "district_average_prices.png", dpi=300)
plt.close()

district_prices.to_csv(
    REPORT_DIR / "district_average_prices.csv"
)

# --------------------------------------------------
# 5. PROPERTY TYPE DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(8, 6))

sns.countplot(
    data=df,
    x="property_type",
    order=df["property_type"].value_counts().index
)

plt.title("Property Type Distribution")
plt.xlabel("Property Type")
plt.ylabel("Number of Properties")
plt.tight_layout()

plt.savefig(REPORT_DIR / "property_type_distribution.png", dpi=300)
plt.close()

# --------------------------------------------------
# 6. BUILT-UP AREA VS SALE PRICE
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="built_area_sqft",
    y=df["sale_price_rs"] / 100000,
    hue="property_type",
    alpha=0.7
)

plt.title("Built-up Area vs Sale Price")
plt.xlabel("Built-up Area (Square Feet)")
plt.ylabel("Sale Price (Lakhs)")
plt.tight_layout()

plt.savefig(REPORT_DIR / "area_vs_price.png", dpi=300)
plt.close()

# --------------------------------------------------
# 7. CORRELATION HEATMAP
# --------------------------------------------------

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(13, 9))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Between Numerical Features")
plt.tight_layout()

plt.savefig(REPORT_DIR / "correlation_heatmap.png", dpi=300)
plt.close()

# --------------------------------------------------
# 8. AVERAGE PRICE BY PROPERTY TYPE
# --------------------------------------------------

property_prices = (
    df.groupby("property_type")["sale_price_rs"]
    .mean()
    .sort_values(ascending=False)
    / 100000
)

plt.figure(figsize=(9, 6))

sns.barplot(
    x=property_prices.index,
    y=property_prices.values
)

plt.title("Average Price by Property Type")
plt.xlabel("Property Type")
plt.ylabel("Average Price (Lakhs)")
plt.tight_layout()

plt.savefig(REPORT_DIR / "property_type_average_prices.png", dpi=300)
plt.close()

property_prices.to_csv(
    REPORT_DIR / "property_type_average_prices.csv"
)

# --------------------------------------------------
# 9. PRINT SUMMARY
# --------------------------------------------------

print("EDA completed successfully!")

print("\nAverage price by district (Lakhs):")
print(district_prices.round(2))

print("\nAverage price by property type (Lakhs):")
print(property_prices.round(2))

print("\nAll charts and reports saved in:")
print(REPORT_DIR)

print("\n========== EDA COMPLETED ==========\n")
