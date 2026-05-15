import pandas as pd
from matplotlib import pyplot as plt

from data_utils import FIGURES_DIR, PROCESSED_DATA_DIR, ensure_output_dirs, load_all_tables


FOCUS_REGION = "South"


def get_region_series() -> pd.DataFrame:
    income_df, _ = load_all_tables()
    region_df = income_df.loc[
        (income_df["domain"] == "region")
        & (income_df["subgroup"] == FOCUS_REGION)
        & (income_df["sex"].isin(["female", "male"]))
    ].copy()
    return region_df.sort_values(["year", "sex"]).reset_index(drop=True)


def main() -> None:
    ensure_output_dirs()

    region_df = get_region_series()
    output_csv = PROCESSED_DATA_DIR / "south_income_by_sex.csv"
    region_df.to_csv(output_csv, index=False)

    fig, ax = plt.subplots(figsize=(11, 6))
    colors = {"female": "#ba6b57", "male": "#1f3c5b"}

    for sex in ["female", "male"]:
        group = region_df.loc[region_df["sex"] == sex]
        ax.plot(
            group["year"],
            group["median_value_2024_dollars"],
            marker="o",
            linewidth=2.5,
            label=sex.title(),
            color=colors[sex],
        )

    ax.set_title("South Region: Median Income vs Year by Sex")
    ax.set_xlabel("Year")
    ax.set_ylabel("Median Income (2024 Dollars)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()
    output_figure = FIGURES_DIR / "south_income_by_sex.png"
    fig.savefig(output_figure, dpi=200)
    plt.close(fig)

    print(f"Focused series written to: {output_csv}")
    print(f"Focused figure written to: {output_figure}")
    print("\nLatest rows:")
    print(
        region_df[["year", "sex", "median_value_2024_dollars", "population_count_thousands"]]
        .tail(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
