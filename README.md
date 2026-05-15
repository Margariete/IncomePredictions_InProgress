# Income Predictors

This project uses Census subgroup tables to model **inflation-adjusted subgroup median income**. The goal is not to predict individual household income; it is to predict subgroup-level median income across demographic categories such as age, region, race/ethnicity, and marital status.

## Can ML predict subgroup median income?

Yes. In this project, each row is a `subgroup x sex x year` observation, and the target is `median_value_2024_dollars`. That makes the task a supervised regression problem.

## At a glance

- Target: subgroup median income in `2024 dollars`
- Modeling window: `2000` to `2024`
- Train years: `2000-2018`
- Test years: `2019-2024`
- Best model: `Random Forest`
- Test MAE: `3011.27`
- Test RMSE: `3706.96`
- Test R²: `0.908`

## Data sources

Raw workbooks are stored in `data/raw/`:

- `p04.xlsx`: race and Hispanic origin by median and mean income
- `p05ar.xlsx`: region by median income and sex
- `p08ar.xlsx`: age by median income and sex
- `p13ar.xlsx`: marital status by median income and sex
- `p20.xlsx`: educational attainment by median earnings and sex

`p20.xlsx` is parsed and saved, but it is excluded from the core income model because it measures **earnings**, not **income**.

## Main outputs

- `data/processed/subgroup_income_panel.csv`
- `data/processed/subgroup_income_modeling_data.csv`
- `reports/model_comparison.csv`
- `reports/metrics_summary.json`
- `reports/permutation_importance.csv`
- `reports/latest_year_rankings.csv`
- `reports/figures/top_2024_subgroups.png`
- `reports/figures/income_trends_by_domain.png`
- `reports/figures/actual_vs_predicted_income.png`

## Key findings

- The best-performing model was **Random Forest**.
- The most important predictors in the final model were `sex`, `population_count_thousands`, and `subgroup`.
- The highest-income 2024 subgroup in this dataset was `45 to 54 Years (male)` at `$74,030`.
- Married male subgroups and prime working-age male subgroups appeared near the top of the 2024 income rankings.

## Visuals

### Top 2024 subgroups

![Top 2024 subgroups](reports/figures/top_2024_subgroups.png)

### Domain trends over time

![Income trends by domain](reports/figures/income_trends_by_domain.png)

### Actual vs predicted

![Actual vs predicted income](reports/figures/actual_vs_predicted_income.png)

## How to run

From the project root:

```bash
python3 src/prepare_data.py
python3 src/analyze_income.py
python3 src/train_income_model.py
```

## Project structure

```text
IncomePredictors/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
│   └── figures/
├── src/
│   ├── analyze_income.py
│   ├── data_utils.py
│   ├── prepare_data.py
│   └── train_income_model.py
├── .gitignore
├── README.md
└── requirements.txt
```
