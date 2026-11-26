# Titanic Dataset - Data Analysis Summary

## Dataset
- Source: Titanic passenger records (891 rows, 15 columns in the raw file).
- After cleaning: 773 passengers, no missing values.

## Data cleaning
- Missing values: age (177 missing) filled with the median age of the same class and sex; embark_town (2 missing) filled with the most common town; deck (77.2% missing) dropped.
- Redundant columns (class, alive, embarked) dropped because they repeat other columns.
- Duplicates: 118 exact duplicate rows removed. The file has no passenger ID, so many of these are probably different people with identical details. Removing them moves the overall survival rate from 38.4% (all 891 rows) to 41.5%, so treat the totals as approximate.

## Key findings
1. **Overall survival rate was 41.5%.**
2. **Sex was the strongest factor.** 73.9% of women survived versus 22.0% of men.
3. **Class mattered a lot.** First class survival was 64.1% compared with 26.0% in third class (correlation of class with survival: -0.34).
4. **Women in first class were the safest group** (96.7% survived), while men in third class had the lowest chance (16.1%).
5. **Age:** children (0-12) survived at 57.4% versus 23.8% for passengers over 60.
6. **Travelling alone** was linked to lower survival (34.2% alone vs 51.0% with family), but the best results were for small families (family size 4 had the highest rate among groups with at least 10 passengers).
7. **Fare** is positively correlated with survival (0.24), mostly because higher fares meant higher classes.

## Visualizations
Seven charts are saved in the `output/` folder: missing values, survival by sex and class, age distribution, fare by class, survival by age group, survival by family size, and a correlation heatmap.

## Limitations
- Correlation does not prove causation; class, sex, fare and age are linked to each other.
- Filled ages are estimates, so age-based results are approximate.
- The dataset is only a subset of the people aboard, so results may not match the full historical record.
