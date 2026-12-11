
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "processed" / "cleaned_house_prices.csv"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("\n========== HOUSE PRICE MODEL TRAINING ==========\n")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. FEATURES AND TARGET
# --------------------------------------------------

target = "sale_price_rs"

numeric_features = [
    "built_area_sqft",
    "plot_area_sqft",
    "bedrooms",
    "bathrooms",
    "age_of_property_yrs",
    "latitude",
    "longitude",
    "distance_to_city_center_km",
    "nearest_school_distance_km",
    "metro_distance_km",
    "flood_risk_score",
    "road_access_width_ft"
]

categorical_features = [
    "district",
    "property_type",
    "ownership_type",
    "district_taluk"
]

feature_columns = numeric_features + categorical_features

X = df[feature_columns]
y = df[target]


# --------------------------------------------------
# 4. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

# First, separate 15% for final testing.

X_remaining, X_test, y_remaining, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=42
)

# From the remaining 85%, reserve enough data
# to make validation equal to 15% of the full dataset.

validation_fraction = 0.15 / 0.85

X_train, X_validation, y_train, y_validation = train_test_split(
    X_remaining,
    y_remaining,
    test_size=validation_fraction,
    random_state=42
)

print("\nDATA SPLIT")
print("Training records:", len(X_train))
print("Validation records:", len(X_validation))
print("Testing records:", len(X_test))


# --------------------------------------------------
# 5. PREPROCESSING
# --------------------------------------------------

def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])


# --------------------------------------------------
# 6. DEFINE ALGORITHMS
# --------------------------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=10,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}


# --------------------------------------------------
# 7. TRAIN AND VALIDATE
# --------------------------------------------------

validation_results = []
trained_models = {}

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_validation)

    mae = mean_absolute_error(y_validation, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_validation, predictions)
    )

    r2 = r2_score(y_validation, predictions)

    validation_results.append({
        "Model": model_name,
        "Validation_MAE_Rs": mae,
        "Validation_RMSE_Rs": rmse,
        "Validation_R2": r2
    })

    trained_models[model_name] = pipeline

    print("Validation MAE:", round(mae, 2))
    print("Validation RMSE:", round(rmse, 2))
    print("Validation R2:", round(r2, 4))


# --------------------------------------------------
# 8. SELECT BEST MODEL USING VALIDATION MAE
# --------------------------------------------------

validation_df = pd.DataFrame(validation_results)

validation_df = validation_df.sort_values(
    by="Validation_MAE_Rs",
    ascending=True
)

print("\n========== VALIDATION COMPARISON ==========\n")
print(validation_df.to_string(index=False))

validation_df.to_csv(
    REPORT_DIR / "validation_model_comparison.csv",
    index=False
)

best_model_name = validation_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nSelected model:", best_model_name)


# --------------------------------------------------
# 9. FINAL TEST EVALUATION
# --------------------------------------------------

test_predictions = best_model.predict(X_test)

test_mae = mean_absolute_error(y_test, test_predictions)

test_rmse = np.sqrt(
    mean_squared_error(y_test, test_predictions)
)

test_r2 = r2_score(y_test, test_predictions)

print("\n========== FINAL TEST RESULTS ==========\n")
print("Selected model:", best_model_name)
print("Test MAE: ", round(test_mae, 2))
print("Test RMSE:", round(test_rmse, 2))
print("Test R2:  ", round(test_r2, 4))


# --------------------------------------------------
# 10. SAVE FINAL TEST REPORT
# --------------------------------------------------

test_report = pd.DataFrame([{
    "Selected_Model": best_model_name,
    "Test_MAE_Rs": test_mae,
    "Test_RMSE_Rs": test_rmse,
    "Test_R2": test_r2
}])

test_report.to_csv(
    REPORT_DIR / "final_model_test_results.csv",
    index=False
)


# --------------------------------------------------
# 11. SAVE SELECTED MODEL
# --------------------------------------------------

joblib.dump(
    best_model,
    MODEL_DIR / "best_house_price_model.joblib"
)

metadata = {
    "model_name": best_model_name,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "target": target,
    "test_mae_rs": float(test_mae),
    "test_rmse_rs": float(test_rmse),
    "test_r2": float(test_r2)
}

joblib.dump(
    metadata,
    MODEL_DIR / "model_metadata.joblib"
)

print("\nModel saved successfully!")

print("Model path:")
print(MODEL_DIR / "best_house_price_model.joblib")

print("\nReports saved:")
print(REPORT_DIR / "validation_model_comparison.csv")
print(REPORT_DIR / "final_model_test_results.csv")

print("\n========== TRAINING COMPLETED ==========\n")
