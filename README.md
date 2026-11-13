# NYC Housing Price Regression

Predicting the asking price of New York City residential listings from property attributes and location.

The project is a regression practice project focused on the full modeling workflow on messy real-world data: cleaning placeholder values, handling non-random missingness, engineering location features, and comparing linear and tree-based models under different cross-validation schemes.

## Data

[New York Housing Market](https://www.kaggle.com/datasets/nelgiriyewithana/new-york-housing-market) (Kaggle): 4,801 listings, 17 columns, including property type, price, bedrooms, bathrooms, square footage, broker, address fields, and coordinates.

- Prices are **asking prices**, not transaction prices.
- There is no date column, so time trends are out of scope.

The data file is not included in this repository. To run the notebooks, download `NY-House-Dataset.csv` from Kaggle and place it in `data/`:

```
data/NY-House-Dataset.csv
```

## Data quality issues found

| Issue | Example | Handling |
|---|---|---|
| Placeholder values | PRICE = 2,147,483,647 (int32 max); PROPERTYSQFT = 65,535 (uint16 max) | Removed / set to NaN |
| Mean-imputed values disguised as data | BATH = 2.3739 and PROPERTYSQFT = 2,184.21 repeated across unrelated listings (33% of square footage) | Restored to NaN, with missing indicators |
| Listing status mixed into property type | `Pending`, `Contingent`, `Foreclosure` in the TYPE column | Dropped; target limited to listings with a known property type |
| Duplicate listings | Same property listed as both House and Townhouse at the same price | Deduplicated on formatted address + price + bedrooms |
| Non-comparable listings | Likely fractional-ownership units priced far below market | Dropped |
| Misaligned address columns | `STATE` holds "Brooklyn, NY 11235"; `LOCALITY` is often "United States" | Zip code parsed from text; borough derived from zip |

Square footage is missing for 52% of co-ops versus 13% of condos, so missingness is informative and is kept as a feature.

## Project structure

```
├── 00_cleaning_eda.ipynb        # Cleaning decisions and exploratory analysis
├── 01_feature_engineering.ipynb # (planned)
├── 02_modeling.ipynb            # (planned)
└── data/                        # Not tracked; see Data section
```

## Approach

1. **Cleaning and EDA** (done): document each cleaning decision and its row impact; explore price by borough, property type, and size.
2. **Feature engineering** (planned): log-transformed size, distance to Midtown, borough and zip, property type; target encoding for high-cardinality categories (zip, broker).
3. **Modeling** (planned): target is `log(PRICE)`.
   - Baseline → linear regression → Ridge / Lasso → random forest → gradient boosting
   - Compare random K-fold with zip-grouped cross-validation to measure spatial leakage
   - Residual analysis by borough and property type

## Setup

```bash
pip install pandas numpy matplotlib scikit-learn
```
