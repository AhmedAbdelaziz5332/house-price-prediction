# House Price Prediction (California Housing)

Predicting median house value for California census blocks with two regressors: a Random Forest and a Linear Regression baseline. Course project (Intelligent Programming, Option 4).

## Results

Metrics on the 20% hold-out test set (3,205 rows), exactly as printed by the notebook:

| Model | MAE | RMSE | R² |
| --- | --- | --- | --- |
| Random Forest (100 trees) | 26,518.75 | 38,044.44 | **0.8053** |
| Linear Regression | 39,346.26 | 52,149.24 | 0.6342 |

The Random Forest explains about 80.5% of the variance in house value, against 63.4% for the linear baseline.

## Data

`housing.csv` is the California Housing dataset: 20,640 rows, 10 columns (location, housing age, rooms, bedrooms, population, households, median income, ocean proximity) with `median_house_value` as the target. It is the StatLib / Kaggle version of the 1990 census data and is included in this repository.

## Steps

1. Load and inspect the data; `total_bedrooms` has 207 missing values, which are imputed.
2. Remove outliers: drop the capped `median_house_value` rows (>= 500,001) and apply a 1.5 × IQR filter on the numeric columns. The dataset goes from 20,640 to 16,024 rows.
3. Exploratory analysis: correlation heatmap, histograms, and correlation with the target (`median_income` 0.62 is the strongest feature, `ocean_proximity_INLAND` -0.53).
4. Feature engineering: one-hot encode `ocean_proximity`, then `StandardScaler` on the features.
5. Train/test split 80/20 (`random_state=42`): 12,819 train, 3,205 test rows.
6. Train `RandomForestRegressor(n_estimators=100)` and `LinearRegression`; evaluate with MAE, RMSE and R².
7. Feature importance and actual-vs-predicted plots.
8. `house_price_streamlit.py` is a Streamlit app with an English/Arabic interface: it takes house features, predicts with both models and shows the metrics and plots.

## Run it

```
pip install -r requirements.txt
jupyter notebook house_price_prediction.ipynb
```

Streamlit demo (reads `housing.csv` from the working directory):

```
streamlit run house_price_streamlit.py
```

## Files

- `house_price_prediction.ipynb` - the full analysis, from loading the data to the final evaluation.
- `house_price_streamlit.py` - interactive prediction app.
- `housing.csv` - the dataset.
