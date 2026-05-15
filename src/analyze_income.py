import pandas as pd
from matplotlib import pyplot as plt

from data_utils import FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR, ensure_output_dirs


INCOME_PANEL_PATH = PROCESSED_DATA_DIR / "subgroup_income_panel.csv"


def load_income_panel() -> pd.DataFrame:
    return pd.read_csv(INCOME_PANEL_PATH)


def save_latest_year_rankings(df: pd.DataFrame) -> pd.DataFrame:
    latest_year = int(df["year"].max())
    latest = (
        df.loc[df["year"] == latest_year, ["domain", "subgroup", "sex", "median_value_2024_dollars", "population_count_thousands"]]
        .sort_values("median_value_2024_dollars", ascending=False)
        .reset_index(drop=True)
    )
    latest.to_csv(REPORTS_DIR / "latest_year_rankings.csv", index=False)
    return latest


def save_domain_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("domain")["median_value_2024_dollars"]
        .agg(["count", "mean", "median", "min", "max"])
        .round(2)
        .sort_values("mean", ascending=False)
    )
    summary.to_csv(REPORTS_DIR / "domain_summary.csv")
    return summary


def plot_top_subgroups(latest: pd.DataFrame) -> None:
    top = latest.head(12).sort_values("median_value_2024_dollars")
    labels = top["subgroup"] + " (" + top["sex"].str.title() + ")"

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(labels, top["median_value_2024_dollars"], color="#5d8c6f")
    ax.set_title("Top 2024 Subgroups by Median Income (2024 Dollars)")
    ax.set_xlabel("Median Income")
    for idx, value in enumerate(top["median_value_2024_dollars"]):
        ax.text(value + 600, idx, f"${value:,.0f}", va="center")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "top_2024_subgroups.png", dpi=200)
    plt.close(fig)


def plot_domain_trends(df: pd.DataFrame) -> None:
    recent = df.loc[df["year"] >= 2000].copy()
    trend = (
        recent.groupby(["year", "domain"])["median_value_2024_dollars"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    for domain, group in trend.groupby("domain"):
        ax.plot(group["year"], group["median_value_2024_dollars"], marker="o", linewidth=2, label=domain.replace("_", " ").title())

    ax.set_title("Average Subgroup Median Income by Domain")
    ax.set_xlabel("Year")
    ax.set_ylabel("Median Income (2024 Dollars)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "income_trends_by_domain.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ensure_output_dirs()
    df = load_income_panel()

    latest = save_latest_year_rankings(df)
    summary = save_domain_summary(df)

    plot_top_subgroups(latest)
    plot_domain_trends(df)

    print("Analysis outputs written to:")
    print(f"- {REPORTS_DIR / 'latest_year_rankings.csv'}")
    print(f"- {REPORTS_DIR / 'domain_summary.csv'}")
    print(f"- {FIGURES_DIR / 'top_2024_subgroups.png'}")
    print(f"- {FIGURES_DIR / 'income_trends_by_domain.png'}")
    print("\nDomain summary:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
