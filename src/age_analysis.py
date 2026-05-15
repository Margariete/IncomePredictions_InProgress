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
AGE_ORDER = [
    "15 to 24 Years",
    "25 to 34 Years",
    "35 to 44 Years",
    "45 to 54 Years",
    "55 to 64 Years",
    "65 to 74 Years",
]
AGE_COLORS = {
    "15 to 24 Years": "#d62728",
    "25 to 34 Years": "#ff7f0e",
    "35 to 44 Years": "#2ca02c",
    "45 to 54 Years": "#1f77b4",
    "55 to 64 Years": "#9467bd",
    "65 to 74 Years": "#111111",
}
MODELS_DIR = PROJECT_ROOT / "models"


def get_age_series() -> pd.DataFrame:
    income_df, _ = load_all_tables()
    age_df = income_df.loc[
        (income_df["domain"] == "age_group")
        & (income_df["subgroup"].isin(AGE_ORDER + ["15 Years and Over", "65 Years and Older", "75 Years and Over"]))
        & (income_df["sex"].isin(["female", "male"]))
    ].copy()
    return age_df.sort_values(["subgroup", "sex", "year"]).reset_index(drop=True)


def save_single_age_plot(age_df: pd.DataFrame, subgroup: str) -> None:
    subset = age_df.loc[age_df["subgroup"] == subgroup].copy()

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

    ax.set_title(f"{subgroup}: Median Income vs Year by Sex")
    ax.set_xlabel("Year")
    ax.set_ylabel("Median Income (2024 Dollars)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "age_25_to_34_income_by_sex.png", dpi=200)
    plt.close(fig)


def save_age_small_multiples(age_df: pd.DataFrame) -> None:
    subset = age_df.loc[age_df["subgroup"].isin(AGE_ORDER)].copy()
    y_min = subset["median_value_2024_dollars"].min()
    y_max = subset["median_value_2024_dollars"].max()
    pad = (y_max - y_min) * 0.05

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharex=True, sharey=True)

    for ax, sex in zip(axes, ["female", "male"]):
        sex_df = subset.loc[subset["sex"] == sex]
        for subgroup in AGE_ORDER:
            group = sex_df.loc[sex_df["subgroup"] == subgroup]
            ax.plot(
                group["year"],
                group["median_value_2024_dollars"],
                marker="o",
                linewidth=2.2,
                markersize=4,
                label=subgroup,
                color=AGE_COLORS[subgroup],
            )

        ax.set_title(sex.title())
        ax.set_ylim(y_min - pad, y_max + pad)
        ax.set_xlabel("Year")
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Median Income (2024 Dollars)")
    axes[1].legend(frameon=False, title="Age Group", bbox_to_anchor=(1.02, 1.0), loc="upper left")

    fig.suptitle("Median Income vs Year Across Age Groups", fontsize=16)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "age_income_by_sex_subplots.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_age_models() -> dict[str, Pipeline]:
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


def run_age_regression(age_df: pd.DataFrame) -> None:
    subset = age_df.loc[age_df["subgroup"].isin(AGE_ORDER)].copy()
    subset = subset.loc[subset["year"] >= 2000].copy()

    train_df = subset.loc[subset["year"] <= 2018].copy()
    test_df = subset.loc[subset["year"] >= 2019].copy()

    feature_columns = ["year", "subgroup", "sex", "population_count_thousands"]
    target_column = "median_value_2024_dollars"

    rows = []
    fitted_models: dict[str, Pipeline] = {}

    for model_name, model in build_age_models().items():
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
    comparison.to_csv(REPORTS_DIR / "age_model_comparison.csv", index=False)

    best_model_name = comparison.iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    best_pred = best_model.predict(test_df[feature_columns])

    predictions = test_df[["year", "subgroup", "sex", target_column]].copy()
    predictions["predicted_median_income_2024_dollars"] = best_pred
    predictions["absolute_error"] = (predictions[target_column] - predictions["predicted_median_income_2024_dollars"]).abs()
    predictions.to_csv(REPORTS_DIR / "age_test_predictions.csv", index=False)

    with open(REPORTS_DIR / "age_metrics_summary.json", "w", encoding="ascii") as handle:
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

    joblib.dump(best_model, MODELS_DIR / "best_age_income_model.joblib")


def main() -> None:
    ensure_output_dirs()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    age_df = get_age_series()
    age_df.to_csv(PROCESSED_DATA_DIR / "age_income_by_sex.csv", index=False)

    save_single_age_plot(age_df, "25 to 34 Years")
    save_age_small_multiples(age_df)
    run_age_regression(age_df)

    print(f"Saved: {PROCESSED_DATA_DIR / 'age_income_by_sex.csv'}")
    print(f"Saved: {FIGURES_DIR / 'age_25_to_34_income_by_sex.png'}")
    print(f"Saved: {FIGURES_DIR / 'age_income_by_sex_subplots.png'}")
    print(f"Saved: {REPORTS_DIR / 'age_model_comparison.csv'}")
    print(f"Saved: {REPORTS_DIR / 'age_metrics_summary.json'}")
    print(f"Saved: {REPORTS_DIR / 'age_test_predictions.csv'}")
    print(f"Saved: {MODELS_DIR / 'best_age_income_model.joblib'}")


if __name__ == "__main__":
    main()
