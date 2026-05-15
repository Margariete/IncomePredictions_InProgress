import json

from data_utils import PROCESSED_DATA_DIR, REPORTS_DIR, build_income_modeling_frame, ensure_output_dirs, load_all_tables


def main() -> None:
    ensure_output_dirs()

    income_df, earnings_df = load_all_tables()
    modeling_df = build_income_modeling_frame(income_df)

    income_path = PROCESSED_DATA_DIR / "subgroup_income_panel.csv"
    earnings_path = PROCESSED_DATA_DIR / "subgroup_earnings_panel.csv"
    modeling_path = PROCESSED_DATA_DIR / "subgroup_income_modeling_data.csv"

    income_df.to_csv(income_path, index=False)
    earnings_df.to_csv(earnings_path, index=False)
    modeling_df.to_csv(modeling_path, index=False)

    summary = {
        "income_rows": int(len(income_df)),
        "earnings_rows": int(len(earnings_df)),
        "modeling_rows": int(len(modeling_df)),
        "modeling_year_min": int(modeling_df["year"].min()),
        "modeling_year_max": int(modeling_df["year"].max()),
        "domains_used_for_income_model": sorted(modeling_df["domain"].unique().tolist()),
        "note": "p20.xlsx is parsed separately as earnings and excluded from the core subgroup income regression target.",
    }

    with open(REPORTS_DIR / "parsing_summary.json", "w", encoding="ascii") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Income panel written to: {income_path}")
    print(f"Earnings panel written to: {earnings_path}")
    print(f"Modeling dataset written to: {modeling_path}")
    print(f"Parsing summary written to: {REPORTS_DIR / 'parsing_summary.json'}")
    print("\nSummary:")
    for key, value in summary.items():
        print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
