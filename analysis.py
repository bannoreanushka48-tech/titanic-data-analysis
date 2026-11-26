"""Week 2 - Real-World Dataset Analysis Using Python (Titanic passengers).

Steps: import -> explore -> clean (missing values, duplicates) -> filter/sort/group
-> relationships -> visualizations -> written summary.

Usage:
    python analysis.py                # uses titanic.csv in this folder
    python analysis.py other.csv      # any CSV with the same columns
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # works in Colab, VS Code and headless machines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("titanic.csv")
OUT = Path("output")
OUT.mkdir(exist_ok=True)
CLASS_NAMES = {1: "First", 2: "Second", 3: "Third"}


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def section(title):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


# ------------------------------------------------------------------ 1. IMPORT
section("1. IMPORT & EXPLORE")
raw = pd.read_csv(DATA)
print(f"Shape: {raw.shape[0]} rows x {raw.shape[1]} columns")
print("\nFirst 5 rows:")
print(raw.head().to_string())
print("\nData types:")
print(raw.dtypes.to_string())
print("\nNumeric summary:")
print(raw.describe().round(2).to_string())

# ------------------------------------------------------------------- 2. CLEAN
section("2. CLEANING")
missing = raw.isna().sum()
missing_pct = (missing / len(raw) * 100).round(1)
missing_report = (
    pd.DataFrame({"missing": missing, "percent": missing_pct})
    .query("missing > 0")
    .sort_values("missing", ascending=False)
)
print("Missing values before cleaning:")
print(missing_report.to_string())

df = raw.copy()

# Redundant columns: class == pclass, alive == survived, embarked == embark_town
df = df.drop(columns=["class", "alive", "embarked"], errors="ignore")

# 'deck' is mostly empty -> drop instead of guessing
if "deck" in df.columns and df["deck"].isna().mean() > 0.5:
    print(f"\nDropping 'deck' ({df['deck'].isna().mean():.0%} missing)")
    df = df.drop(columns="deck")

# Age: fill with the median age of passengers in the same class and sex
n_age_missing = df["age"].isna().sum()
df["age"] = df.groupby(["pclass", "sex"])["age"].transform(lambda s: s.fillna(s.median()))
print(f"Filled {n_age_missing} missing ages with the median of each class/sex group")

# Embark town: fill with the most common value
for col in ["embark_town"]:
    if df[col].isna().any():
        print(f"Filled {df[col].isna().sum()} missing '{col}' with mode '{df[col].mode()[0]}'")
        df[col] = df[col].fillna(df[col].mode()[0])

# Duplicates (no passenger ID exists, so identical rows may be coincidences - see README)
n_dups = int(df.duplicated().sum())
print(f"\nExact duplicate rows found: {n_dups}")
df = df.drop_duplicates().reset_index(drop=True)
print(f"Rows after removing duplicates: {len(df)}")
print(f"Missing values remaining: {int(df.isna().sum().sum())}")

# Feature engineering
df["class_name"] = df["pclass"].map(CLASS_NAMES)
df["family_size"] = df["sibsp"] + df["parch"] + 1
df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 12, 18, 35, 60, np.inf],
    labels=["Child (0-12)", "Teen (13-18)", "Young adult (19-35)", "Adult (36-60)", "Senior (60+)"],
)
df.to_csv(OUT / "titanic_cleaned.csv", index=False)

# --------------------------------------------- 3. FILTER / SORT / GROUP / AGG
section("3. FILTER, SORT, GROUP & AGGREGATE")


def survival_by(col):
    t = df.groupby(col, observed=True)["survived"].agg(rate="mean", passengers="count")
    t["rate"] = (t["rate"] * 100).round(1)
    return t


overall = df["survived"].mean() * 100
print(f"Overall survival rate: {overall:.1f}%")
by_sex = survival_by("sex")
by_class = survival_by("class_name").reindex(["First", "Second", "Third"])
by_age = survival_by("age_group")
by_family = survival_by("family_size")
by_town = survival_by("embark_town")
by_alone = survival_by("alone")
for name, t in [("sex", by_sex), ("class", by_class), ("age group", by_age),
                ("embark town", by_town), ("travelling alone", by_alone)]:
    print(f"\nSurvival rate (%) by {name}:")
    print(t.to_string())

pivot = pd.pivot_table(df, values="survived", index="sex", columns="class_name",
                       aggfunc="mean")[["First", "Second", "Third"]].mul(100).round(1)
print("\nSurvival rate (%) by sex and class:")
print(pivot.to_string())

print("\nAverage fare and age by class:")
print(df.groupby("class_name")[["fare", "age"]].mean().round(2)
      .reindex(["First", "Second", "Third"]).to_string())

print("\nFilter: first-class children (age < 13):")
kids_first = df[(df["age"] < 13) & (df["pclass"] == 1)]
print(kids_first[["sex", "age", "fare", "survived"]].to_string())

print("\nSort: 10 highest fares paid:")
print(df.sort_values("fare", ascending=False).head(10)[["sex", "age", "class_name", "fare", "survived"]].to_string())

# ------------------------------------------------------------ 4. RELATIONSHIPS
section("4. RELATIONSHIPS BETWEEN VARIABLES")
num = df[["survived", "pclass", "age", "sibsp", "parch", "fare", "family_size"]].copy()
num["alone"] = df["alone"].astype(int)
corr = num.corr().round(2)
print("Correlation matrix:")
print(corr.to_string())
print("\nCorrelation with survival (strongest first):")
print(corr["survived"].drop("survived").sort_values(key=abs, ascending=False).to_string())

# ----------------------------------------------------------- 5. VISUALIZATIONS
section("5. VISUALIZATIONS")
BLUE, ORANGE, GREEN, RED = "#4C72B0", "#DD8452", "#55A868", "#C44E52"

# 5.1 missing values (before cleaning)
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.barh(missing_report.index[::-1], missing_report["percent"][::-1], color=ORANGE)
ax.bar_label(bars, fmt="%.1f%%", padding=3)
ax.set(title="Missing Values by Column (before cleaning)", xlabel="% of rows missing")
ax.set_xlim(0, max(100, missing_report["percent"].max() + 10))
savefig(fig, "01_missing_values.png")

# 5.2 survival by sex and class
fig, ax = plt.subplots(figsize=(7, 4.5))
x = np.arange(3)
w = 0.38
for i, (sex, color) in enumerate([("female", RED), ("male", BLUE)]):
    vals = pivot.loc[sex].values
    bars = ax.bar(x + (i - 0.5) * w, vals, w, label=sex.title(), color=color)
    ax.bar_label(bars, fmt="%.0f%%", fontsize=9)
ax.set_xticks(x, ["First", "Second", "Third"])
ax.set(title="Survival Rate by Class and Sex", ylabel="Survival rate (%)", ylim=(0, 105))
ax.legend()
savefig(fig, "02_survival_by_sex_class.png")

# 5.3 age distribution by outcome
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(df.loc[df["survived"] == 0, "age"], bins=20, alpha=0.65, color=BLUE, label="Did not survive")
ax.hist(df.loc[df["survived"] == 1, "age"], bins=20, alpha=0.65, color=GREEN, label="Survived")
ax.set(title="Age Distribution by Outcome", xlabel="Age", ylabel="Passengers")
ax.legend()
savefig(fig, "03_age_distribution.png")

# 5.4 fare by class
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.boxplot([df.loc[df["pclass"] == c, "fare"] for c in (1, 2, 3)], showfliers=False)
ax.set_xticklabels(["First", "Second", "Third"])
ax.set(title="Fare by Passenger Class (outliers hidden)", ylabel="Fare")
savefig(fig, "04_fare_by_class.png")

# 5.5 survival by age group
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(by_age.index.astype(str), by_age["rate"], color=GREEN)
ax.bar_label(bars, fmt="%.0f%%")
ax.set(title="Survival Rate by Age Group", ylabel="Survival rate (%)", ylim=(0, 100))
ax.tick_params(axis="x", labelrotation=15)
savefig(fig, "05_survival_by_age_group.png")

# 5.6 survival by family size
fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.bar(by_family.index.astype(str), by_family["rate"], color=ORANGE)
ax.bar_label(bars, fmt="%.0f%%", fontsize=8)
ax.set(title="Survival Rate by Family Size", xlabel="Family size (incl. passenger)",
       ylabel="Survival rate (%)", ylim=(0, 100))
savefig(fig, "06_survival_by_family_size.png")

# 5.7 correlation heatmap
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Correlation Matrix")
savefig(fig, "07_correlation_heatmap.png")
print("Saved 7 charts to ./output/")

# ------------------------------------------------------------------ 6. SUMMARY
section("6. DATA ANALYSIS SUMMARY")
f_rate, m_rate = by_sex.loc["female", "rate"], by_sex.loc["male", "rate"]
c1, c3 = by_class.loc["First", "rate"], by_class.loc["Third", "rate"]
child_rate = by_age.loc["Child (0-12)", "rate"]
senior_rate = by_age.loc["Senior (60+)", "rate"]
alone_rate = by_alone.loc[True, "rate"]
not_alone_rate = by_alone.loc[False, "rate"]
best_family = by_family[by_family["passengers"] >= 10]["rate"].idxmax()
raw_rate = raw["survived"].mean() * 100
fare_corr = corr.loc["fare", "survived"]
class_corr = corr.loc["pclass", "survived"]

summary = f"""# Titanic Dataset - Data Analysis Summary

## Dataset
- Source: Titanic passenger records ({len(raw)} rows, {raw.shape[1]} columns in the raw file).
- After cleaning: {len(df)} passengers, no missing values.

## Data cleaning
- Missing values: age ({missing.get('age', 0)} missing) filled with the median age of the same class and sex; embark_town ({missing.get('embark_town', 0)} missing) filled with the most common town; deck ({missing_pct.get('deck', 0)}% missing) dropped.
- Redundant columns (class, alive, embarked) dropped because they repeat other columns.
- Duplicates: {n_dups} exact duplicate rows removed. The file has no passenger ID, so many of these are probably different people with identical details. Removing them moves the overall survival rate from {raw_rate:.1f}% (all {len(raw)} rows) to {overall:.1f}%, so treat the totals as approximate.

## Key findings
1. **Overall survival rate was {overall:.1f}%.**
2. **Sex was the strongest factor.** {f_rate:.1f}% of women survived versus {m_rate:.1f}% of men.
3. **Class mattered a lot.** First class survival was {c1:.1f}% compared with {c3:.1f}% in third class (correlation of class with survival: {class_corr:.2f}).
4. **Women in first class were the safest group** ({pivot.loc['female', 'First']:.1f}% survived), while men in third class had the lowest chance ({pivot.loc['male', 'Third']:.1f}%).
5. **Age:** children (0-12) survived at {child_rate:.1f}% versus {senior_rate:.1f}% for passengers over 60.
6. **Travelling alone** was linked to lower survival ({alone_rate:.1f}% alone vs {not_alone_rate:.1f}% with family), but the best results were for small families (family size {best_family} had the highest rate among groups with at least 10 passengers).
7. **Fare** is positively correlated with survival ({fare_corr:.2f}), mostly because higher fares meant higher classes.

## Visualizations
Seven charts are saved in the `output/` folder: missing values, survival by sex and class, age distribution, fare by class, survival by age group, survival by family size, and a correlation heatmap.

## Limitations
- Correlation does not prove causation; class, sex, fare and age are linked to each other.
- Filled ages are estimates, so age-based results are approximate.
- The dataset is only a subset of the people aboard, so results may not match the full historical record.
"""
(OUT / "analysis_summary.md").write_text(summary, encoding="utf-8")
print(summary)
