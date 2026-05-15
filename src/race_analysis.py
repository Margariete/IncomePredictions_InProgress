import pandas as pd
from matplotlib import pyplot as plt

from data_utils import FIGURES_DIR, PROCESSED_DATA_DIR, ensure_output_dirs, load_all_tables


RACE_PANEL_ORDER = [
    "All Races",
    "White Alone (31)",
    "White Alone, Not Hispanic (31)",
    "Black Alone (33)",
    "Hispanic (any race) (4)",
    "Asian Alone (34)",
]

RACE_COLOR = "#5d8c6f"


def get_race_series() -> pd.DataFrame:
    income_df, _ = load_all_tables()
    race_df = income_df.loc[
        (income_df["domain"] == "race_ethnicity")
        & (income_df["subgroup"].isin(RACE_PANEL_ORDER))
        & (income_df["sex"] == "all")
        & (income_df["year"] >= 2000)
    ].copy()
    return race_df.sort_values(["subgroup", "year"]).reset_index(drop=True)


def save_race_subplots(race_df: pd.DataFrame) -> None:
    y_min = race_df["median_value_2024_dollars"].min()
    y_max = race_df["median_value_2024_dollars"].max()
    pad = (y_max - y_min) * 0.05

    fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex=True, sharey=True)
    axes = axes.ravel()

    for ax, subgroup in zip(axes, RACE_PANEL_ORDER):
        subgroup_df = race_df.loc[race_df["subgroup"] == subgroup]
        ax.plot(
            subgroup_df["year"],
            subgroup_df["median_value_2024_dollars"],
            marker="o",
            linewidth=2.4,
            color=RACE_COLOR,
        )
        ax.set_title(subgroup)
        ax.set_ylim(y_min - pad, y_max + pad)
        ax.grid(alpha=0.25)

    for ax in axes[4:]:
        ax.set_xlabel("Year")
    axes[0].set_ylabel("Median Income (2024 Dollars)")
    axes[2].set_ylabel("Median Income (2024 Dollars)")
    axes[4].set_ylabel("Median Income (2024 Dollars)")

    fig.suptitle("Median Income vs Year Across Selected Race Subgroups", fontsize=16)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "race_income_subplots.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ensure_output_dirs()
    race_df = get_race_series()
    race_df.to_csv(PROCESSED_DATA_DIR / "race_income_selected_groups.csv", index=False)
    save_race_subplots(race_df)

    print(f"Saved: {PROCESSED_DATA_DIR / 'race_income_selected_groups.csv'}")
    print(f"Saved: {FIGURES_DIR / 'race_income_subplots.png'}")


if __name__ == "__main__":
    main()
