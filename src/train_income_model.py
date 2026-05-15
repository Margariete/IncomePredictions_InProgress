import json
import math

import joblib
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_utils import FIGURES_DIR, PROCESSED_DATA_DIR, PROJECT_ROOT, REPORTS_DIR, ensure_output_dirs


MODELS_DIR = PROJECT_ROOT / "models"
MODELING_DATA_PATH = PROCESSED_DATA_DIR / "subgroup_income_modeling_data.csv"
FEATURE_COLUMNS = ["year", "domain", "subgroup", "sex", "population_count_thousands"]
TARGET_COLUMN = "median_value_2024_dollars"


def build_preprocessor() -> ColumnTransformer:
    categorical_features = ["domain", "subgroup", "sex"]
    numeric_features = ["year", "population_count_thousands"]

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            ),
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
        ]
    )


def build_models() -> dict[str, Pipeline]:
    preprocessor = build_preprocessor()
    return {
        "ridge": Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=42)),
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", GradientBoostingRegressor(random_state=42)),
            ]
        ),
    }


def evaluate_models(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, pd.Series]]:
    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]

    fitted_models: dict[str, Pipeline] = {}
    predictions: dict[str, pd.Series] = {}
    rows = []

    for model_name, pipeline in build_models().items():
        pipeline.fit(X_train, y_train)
        pred = pd.Series(pipeline.predict(X_test), index=test_df.index)
        fitted_models[model_name] = pipeline
        predictions[model_name] = pred

        rows.append(
            {
                "model": model_name,
                "test_mae": mean_absolute_error(y_test, pred),
                "test_rmse": math.sqrt(mean_squared_error(y_test, pred)),
                "test_r2": r2_score(y_test, pred),
            }
        )

    comparison = pd.DataFrame(rows).sort_values("test_rmse")
    return comparison, fitted_models, predictions


def save_prediction_plot(actual: pd.Series, predicted: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(actual, predicted, alpha=0.75, color="#ba6b57")
    line_min = min(actual.min(), predicted.min())
    line_max = max(actual.max(), predicted.max())
    ax.plot([line_min, line_max], [line_min, line_max], linestyle="--", color="#1f3c5b")
    ax.set_title("Actual vs Predicted Median Income")
    ax.set_xlabel("Actual Median Income (2024 Dollars)")
    ax.set_ylabel("Predicted Median Income (2024 Dollars)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "actual_vs_predicted_income.png", dpi=200)
    plt.close(fig)


def save_permutation_importance(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    result = permutation_importance(model, X_test, y_test, n_repeats=20, random_state=42, scoring="neg_root_mean_squared_error")
    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    importance_df.to_csv(REPORTS_DIR / "permutation_importance.csv", index=False)
    return importance_df


def main() -> None:
    ensure_output_dirs()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MODELING_DATA_PATH)
    train_df = df.loc[df["year"] <= 2018].copy()
    test_df = df.loc[df["year"] >= 2019].copy()

    comparison, fitted_models, predictions = evaluate_models(train_df, test_df)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    best_model_name = comparison.iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    best_predictions = predictions[best_model_name]

    metrics_summary = {
        "best_model": best_model_name,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "test_year_min": int(test_df["year"].min()),
        "test_year_max": int(test_df["year"].max()),
        "best_test_mae": float(comparison.iloc[0]["test_mae"]),
        "best_test_rmse": float(comparison.iloc[0]["test_rmse"]),
        "best_test_r2": float(comparison.iloc[0]["test_r2"]),
    }
    with open(REPORTS_DIR / "metrics_summary.json", "w", encoding="ascii") as handle:
        json.dump(metrics_summary, handle, indent=2)

    prediction_frame = test_df[["year", "domain", "subgroup", "sex", TARGET_COLUMN]].copy()
    prediction_frame["predicted_median_income_2024_dollars"] = best_predictions.values
    prediction_frame["absolute_error"] = (prediction_frame[TARGET_COLUMN] - prediction_frame["predicted_median_income_2024_dollars"]).abs()
    prediction_frame.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    save_prediction_plot(test_df[TARGET_COLUMN], best_predictions)
    importance_df = save_permutation_importance(best_model, test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN])
    joblib.dump(best_model, MODELS_DIR / "best_income_model.joblib")

    print("Training outputs written to:")
    print(f"- {REPORTS_DIR / 'model_comparison.csv'}")
    print(f"- {REPORTS_DIR / 'metrics_summary.json'}")
    print(f"- {REPORTS_DIR / 'test_predictions.csv'}")
    print(f"- {REPORTS_DIR / 'permutation_importance.csv'}")
    print(f"- {FIGURES_DIR / 'actual_vs_predicted_income.png'}")
    print(f"- {MODELS_DIR / 'best_income_model.joblib'}")
    print("\nModel comparison:")
    print(comparison.round(3).to_string(index=False))
    print("\nPermutation importance:")
    print(importance_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
