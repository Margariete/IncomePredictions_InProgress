import json

import joblib
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_utils import FIGURES_DIR, PROCESSED_DATA_DIR, PROJECT_ROOT, REPORTS_DIR, ensure_output_dirs, load_all_tables


COLORS = {"female": "#ba6b57", "male": "#1f3c5b"}
REGION_ORDER = ["Northeast", "Midwest", "South", "West"]
MODELS_DIR = PROJECT_ROOT / "models"


def get_region_series() -> pd.DataFrame:
    income_df, _ = load_all_tables()
    region_df = income_df.loc[
        (income_df["domain"] == "region")
        & (income_df["subgroup"].isin(REGION_ORDER + ["United States"]))
        & (income_df["sex"].isin(["female", "male"]))
    ].copy()
    return region_df.sort_values(["subgroup", "sex", "year"]).reset_index(drop=True)


def save_single_region_plot(region_df: pd.DataFrame, region_name: str) -> None:
    subset = region_df.loc[region_df["subgroup"] == region_name].copy()

    fig, ax = plt.subplots(figsize=(11, 6))
    for sex in ["female", "male"]:
        group = subset.loc[subset["sex"] == sex]
        ax.plot(
            group["year"],
            group["median_value_2024_dollars"],
            marker="o",
            linewidth=2.5,
            label=sex.title(),
            color=COLORS[sex],
        )

    ax.set_title(f"{region_name}: Median Income vs Year by Sex")
    ax.set_xlabel("Year")
    ax.set_ylabel("Median Income (2024 Dollars)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{region_name.lower()}_income_by_sex.png", dpi=200)
    plt.close(fig)


def save_region_small_multiples(region_df: pd.DataFrame) -> None:
    subset = region_df.loc[region_df["subgroup"].isin(REGION_ORDER)].copy()
    y_min = subset["median_value_2024_dollars"].min()
    y_max = subset["median_value_2024_dollars"].max()
    pad = (y_max - y_min) * 0.05

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    axes = axes.ravel()

    for ax, region_name in zip(axes, REGION_ORDER):
        region_slice = subset.loc[subset["subgroup"] == region_name]
        for sex in ["female", "male"]:
            group = region_slice.loc[region_slice["sex"] == sex]
            ax.plot(
                group["year"],
                group["median_value_2024_dollars"],
                marker="o",
                linewidth=2.2,
                label=sex.title(),
                color=COLORS[sex],
            )

        ax.set_title(region_name)
        ax.set_ylim(y_min - pad, y_max + pad)
        ax.grid(alpha=0.25)

    axes[0].legend(frameon=False, loc="upper left")
    for ax in axes[2:]:
        ax.set_xlabel("Year")
    axes[0].set_ylabel("Median Income (2024 Dollars)")
    axes[2].set_ylabel("Median Income (2024 Dollars)")

    fig.suptitle("Median Income vs Year by Sex Across Census Regions", fontsize=16)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "region_income_by_sex_subplots.png", dpi=200)
    plt.close(fig)


def build_region_model() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                ["subgroup", "sex"],
            ),
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                ["year", "population_count_thousands"],
            ),
        ]
    )

    return {
        "ridge": Pipeline([("preprocessor", preprocessor), ("model", Ridge(alpha=1.0))]),
        "random_forest": Pipeline(
            [("preprocessor", preprocessor), ("model", RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42))]
        ),
        "gradient_boosting": Pipeline([("preprocessor", preprocessor), ("model", GradientBoostingRegressor(random_state=42))]),
    }


def run_region_regression(region_df: pd.DataFrame) -> None:
    subset = region_df.loc[region_df["subgroup"].isin(REGION_ORDER)].copy()
    subset = subset.loc[subset["year"] >= 2000].copy()

    train_df = subset.loc[subset["year"] <= 2018].copy()
    test_df = subset.loc[subset["year"] >= 2019].copy()

    feature_columns = ["year", "subgroup", "sex", "population_count_thousands"]
    target_column = "median_value_2024_dollars"

    rows = []
    fitted_models: dict[str, Pipeline] = {}

    for model_name, model in build_region_model().items():
        model.fit(train_df[feature_columns], train_df[target_column])
        pred = model.predict(test_df[feature_columns])
        rows.append(
            {
                "model": model_name,
                "test_mae": mean_absolute_error(test_df[target_column], pred),
                "test_rmse": mean_squared_error(test_df[target_column], pred) ** 0.5,
                "test_r2": r2_score(test_df[target_column], pred),
            }
        )
        fitted_models[model_name] = model

    comparison = pd.DataFrame(rows).sort_values("test_rmse")
    comparison.to_csv(REPORTS_DIR / "region_model_comparison.csv", index=False)

    best_model_name = comparison.iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    best_pred = best_model.predict(test_df[feature_columns])

    predictions = test_df[["year", "subgroup", "sex", target_column]].copy()
    predictions["predicted_median_income_2024_dollars"] = best_pred
    predictions["absolute_error"] = (predictions[target_column] - predictions["predicted_median_income_2024_dollars"]).abs()
    predictions.to_csv(REPORTS_DIR / "region_test_predictions.csv", index=False)

    with open(REPORTS_DIR / "region_metrics_summary.json", "w", encoding="ascii") as handle:
        json.dump(
            {
                "best_model": best_model_name,
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "best_test_mae": float(comparison.iloc[0]["test_mae"]),
                "best_test_rmse": float(comparison.iloc[0]["test_rmse"]),
                "best_test_r2": float(comparison.iloc[0]["test_r2"]),
            },
            handle,
            indent=2,
        )

    joblib.dump(best_model, MODELS_DIR / "best_region_income_model.joblib")


def main() -> None:
    ensure_output_dirs()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    region_df = get_region_series()
    region_df.to_csv(PROCESSED_DATA_DIR / "region_income_by_sex.csv", index=False)

    save_single_region_plot(region_df, "Northeast")
    save_region_small_multiples(region_df)
    run_region_regression(region_df)

    print(f"Saved: {PROCESSED_DATA_DIR / 'region_income_by_sex.csv'}")
    print(f"Saved: {FIGURES_DIR / 'northeast_income_by_sex.png'}")
    print(f"Saved: {FIGURES_DIR / 'region_income_by_sex_subplots.png'}")
    print(f"Saved: {REPORTS_DIR / 'region_model_comparison.csv'}")
    print(f"Saved: {REPORTS_DIR / 'region_metrics_summary.json'}")
    print(f"Saved: {REPORTS_DIR / 'region_test_predictions.csv'}")
    print(f"Saved: {MODELS_DIR / 'best_region_income_model.joblib'}")


if __name__ == "__main__":
    main()
