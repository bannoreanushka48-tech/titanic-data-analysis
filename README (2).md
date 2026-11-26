# Week 2: Real-World Dataset Analysis Using Python

Analysis of the **Titanic passenger dataset** using **Pandas, NumPy and Matplotlib**: importing, cleaning, exploring patterns, grouping, visualizing relationships, and writing up the findings.

## What this project covers
| Objective | Where it is done in `analysis.py` |
|---|---|
| Import, clean and explore a real-world dataset | Sections 1 and 2 |
| Handle missing values and duplicates | Section 2 (median/mode filling, dropping sparse column, `drop_duplicates`) |
| Filter, sort, group and aggregate | Section 3 (`groupby`, `pivot_table`, `sort_values`, boolean filters) |
| Analyze relationships and build visualizations | Sections 4 and 5 (correlation matrix + 7 charts) |
| Write a data analysis summary | Section 6 (`output/analysis_summary.md`) |

## Dataset
Titanic passenger records (891 rows, 15 columns), loaded from the public [seaborn-data](https://github.com/mwaskom/seaborn-data) repository and saved here as `titanic.csv`. Columns include survival, class, sex, age, family members aboard, fare, and embarkation town.

## Data cleaning decisions
- **Age** (19.9% missing): filled with the median age of passengers in the same class and sex.
- **Embark town** (2 missing): filled with the most common town.
- **Deck** (77% missing): dropped rather than guessed.
- **Redundant columns** (`class`, `alive`, `embarked`): dropped because they repeat other columns.
- **Duplicates**: 118 exact duplicate rows removed. The dataset has no passenger ID, so many may be different people with identical details. Removing them changes the overall survival rate from 38.4% to 41.5%, which is noted in the summary.

## Key findings
- Women survived at **73.9%** versus **22.0%** for men.
- First class survival was **64.1%** versus **26.0%** in third class.
- First-class women had the best odds (**96.7%**); third-class men the worst (**16.1%**).
- Children (0-12) survived at **57.4%**; passengers over 60 at **23.8%**.
- Passengers travelling with family survived more often (**51.0%**) than those alone (**34.2%**).
- Fare is positively correlated with survival (0.24), largely because higher fares meant higher classes.

Full write-up: [`output/analysis_summary.md`](output/analysis_summary.md).

## Project structure
```
analysis.py                 # full analysis pipeline
titanic.csv                 # raw dataset
requirements.txt
output/
  analysis_summary.md       # written findings
  console_output.txt        # printed tables from the run
  titanic_cleaned.csv       # cleaned data
  01_missing_values.png
  02_survival_by_sex_class.png
  03_age_distribution.png
  04_fare_by_class.png
  05_survival_by_age_group.png
  06_survival_by_family_size.png
  07_correlation_heatmap.png
```

## How to run
```bash
pip install -r requirements.txt
python analysis.py              # or: python analysis.py your_file.csv
```
In Google Colab: upload `analysis.py` and `titanic.csv`, then run `!python analysis.py`.

## Limitations
- Correlation does not prove causation; class, sex, fare and age are related to each other.
- Filled ages are estimates, so age-based results are approximate.
- The data is a subset of the people aboard, so it may not match the full historical record.
