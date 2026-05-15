import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

FILE_CONFIG = {
    "p04.xlsx": {
        "domain": "race_ethnicity",
        "metric": "income",
        "layout": "income_summary",
    },
    "p05ar.xlsx": {
        "domain": "region",
        "metric": "income",
        "layout": "sex_split",
    },
    "p08ar.xlsx": {
        "domain": "age_group",
        "metric": "income",
        "layout": "sex_split",
    },
    "p13ar.xlsx": {
        "domain": "marital_status",
        "metric": "income",
        "layout": "sex_split",
    },
    "p20.xlsx": {
        "domain": "education",
        "metric": "earnings",
        "layout": "sex_split",
    },
}


def clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).replace("\n", " ").strip()


def normalize_subgroup_label(value: object) -> str:
    text = clean_text(value)
    text = re.sub(r"^[.\s]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def parse_year(value: object) -> int | None:
    text = clean_text(value)
    match = re.search(r"\b(19|20)\d{2}\b", text)
    return int(match.group(0)) if match else None


def to_number(value: object) -> float | None:
    if pd.isna(value):
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = clean_text(value).replace(",", "")
    if text in {"", "N", "B", "-", "NA"}:
        return None
    if text.endswith("+"):
        text = text[:-1]

    try:
        return float(text)
    except ValueError:
        return None


def get_table_title(df: pd.DataFrame) -> str:
    return clean_text(df.iloc[1, 0])


def find_section_starts(df: pd.DataFrame) -> list[int]:
    starts: list[int] = []

    for row_idx in range(len(df) - 2):
        label = clean_text(df.iloc[row_idx, 0])
        next_label = clean_text(df.iloc[row_idx + 1, 0]).lower()
        if not label:
            continue
        if next_label.endswith("year") or " and year" in next_label:
            starts.append(row_idx)

    return starts


def find_data_start(df: pd.DataFrame, section_start: int) -> int:
    for row_idx in range(section_start + 1, min(section_start + 6, len(df))):
        if parse_year(df.iloc[row_idx, 0]) is not None:
            return row_idx
    raise ValueError(f"Could not locate data rows after section start {section_start}")


def parse_income_summary_block(
    df: pd.DataFrame,
    section_name: str,
    start_row: int,
    data_start: int,
    table_title: str,
    domain: str,
    source_file: str,
) -> tuple[list[dict[str, object]], int]:
    records: list[dict[str, object]] = []
    row_idx = data_start

    while row_idx < len(df) and parse_year(df.iloc[row_idx, 0]) is not None:
        year = parse_year(df.iloc[row_idx, 0])
        records.append(
            {
                "source_file": source_file,
                "table_title": table_title,
                "domain": domain,
                "subgroup": section_name,
                "sex": "all",
                "metric_type": "income",
                "source_row": row_idx,
                "year": year,
                "population_count_thousands": to_number(df.iloc[row_idx, 1]),
                "median_value_current_dollars": to_number(df.iloc[row_idx, 2]),
                "median_value_2024_dollars": to_number(df.iloc[row_idx, 3]),
                "mean_value_current_dollars": to_number(df.iloc[row_idx, 4]),
                "mean_value_2024_dollars": to_number(df.iloc[row_idx, 5]),
            }
        )
        row_idx += 1

    return records, row_idx


def parse_sex_split_block(
    df: pd.DataFrame,
    section_name: str,
    start_row: int,
    data_start: int,
    table_title: str,
    domain: str,
    metric_type: str,
    source_file: str,
) -> tuple[list[dict[str, object]], int]:
    records: list[dict[str, object]] = []
    row_idx = data_start

    while row_idx < len(df) and parse_year(df.iloc[row_idx, 0]) is not None:
        year = parse_year(df.iloc[row_idx, 0])
        for sex, offset in [("male", 1), ("female", 4)]:
            records.append(
                {
                    "source_file": source_file,
                    "table_title": table_title,
                    "domain": domain,
                    "subgroup": section_name,
                    "sex": sex,
                    "metric_type": metric_type,
                    "source_row": row_idx,
                    "year": year,
                    "population_count_thousands": to_number(df.iloc[row_idx, offset]),
                    "median_value_current_dollars": to_number(df.iloc[row_idx, offset + 1]),
                    "median_value_2024_dollars": to_number(df.iloc[row_idx, offset + 2]),
                }
            )
        row_idx += 1

    return records, row_idx


def parse_workbook(path: Path, config: dict[str, str]) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=0, header=None)
    table_title = get_table_title(df)
    section_starts = find_section_starts(df)
    records: list[dict[str, object]] = []

    for section_start in section_starts:
        section_name = normalize_subgroup_label(df.iloc[section_start, 0])
        data_start = find_data_start(df, section_start)

        if config["layout"] == "income_summary":
            block_records, _ = parse_income_summary_block(
                df=df,
                section_name=section_name,
                start_row=section_start,
                data_start=data_start,
                table_title=table_title,
                domain=config["domain"],
                source_file=path.name,
            )
        else:
            block_records, _ = parse_sex_split_block(
                df=df,
                section_name=section_name,
                start_row=section_start,
                data_start=data_start,
                table_title=table_title,
                domain=config["domain"],
                metric_type=config["metric"],
                source_file=path.name,
            )

        records.extend(block_records)

    parsed = pd.DataFrame(records)
    parsed["year"] = parsed["year"].astype(int)
    parsed = parsed.sort_values(["domain", "subgroup", "sex", "year", "source_row"])
    parsed = parsed.drop_duplicates(
        subset=["domain", "subgroup", "sex", "year", "metric_type"],
        keep="last",
    )
    return parsed.reset_index(drop=True)


def load_all_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    parsed_frames = []

    for filename, config in FILE_CONFIG.items():
        parsed_frames.append(parse_workbook(RAW_DATA_DIR / filename, config))

    combined = pd.concat(parsed_frames, ignore_index=True)
    income_df = combined.loc[combined["metric_type"] == "income"].copy()
    earnings_df = combined.loc[combined["metric_type"] == "earnings"].copy()
    return income_df, earnings_df


def build_income_modeling_frame(income_df: pd.DataFrame) -> pd.DataFrame:
    modeling = income_df.copy()
    modeling = modeling.loc[
        (modeling["year"] >= 2000)
        & modeling["median_value_2024_dollars"].notna()
        & modeling["population_count_thousands"].notna()
    ].copy()

    modeling["subgroup_slug"] = (
        modeling["subgroup"]
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return modeling.reset_index(drop=True)


def ensure_output_dirs() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
