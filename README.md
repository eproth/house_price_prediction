# California House Price Prediction

An end-to-end regression project that predicts the median house value of a California district using scikit-learn.

## Dataset

[California Housing](https://github.com/ageron/data/raw/main/housing.tgz), based on 1990 census data: 20,640 districts, 9 input features and 1 target (`median_house_value`). The notebook downloads it automatically.

- 8 numerical features and 1 categorical (`ocean_proximity`)
- `total_bedrooms` has 207 missing values
- House age and house value are capped in the source data

## Workflow

1. **Split:** 80/20, stratified by income category
2. **Explore:** geographic plots, correlations, and engineered ratios (exploration only, not used in the final model)
3. **Preprocess:** median imputation and standardization for numerical features; most-frequent imputation and one-hot encoding for the categorical one
4. **Model:** Linear Regression, Decision Tree and Random Forest
5. **Tune:** grid search and randomized search over `max_features`
6. **Evaluate and save:** test set evaluation, then export with `joblib`

## Results

| Model | RMSE (USD) | Measured on |
|---|---|---|
| Linear Regression | 68,233 | Training set |
| Decision Tree | 68,779 | 10-fold CV |
| Random Forest | 48,921 | 10-fold CV |
| **Final model (tuned Random Forest)** | **49,115** | **Test set** |

The 95% confidence interval for the test RMSE is 46,747 to 51,375. The strongest predictors are median income, the `INLAND` category, longitude and latitude.

## Getting Started

Requires Python 3 (developed on 3.11.5) and scikit-learn 1.4 or later.

```bash
pip install "scikit-learn>=1.4" pandas numpy matplotlib scipy joblib packaging notebook
jupyter notebook house_pricing_predict.ipynb
```

Run all cells in order. The trained model is saved as `my_california_housing_model.pkl`.

## Usage

After running the notebook, call `predict_housing()` with all nine features:

```python
predict_housing({
    "longitude": -122.23,
    "latitude": 37.88,
    "housing_median_age": 41,
    "total_rooms": 880,
    "total_bedrooms": 129,
    "population": 322,
    "households": 126,
    "median_income": 8.3252,  # tens of thousands of USD
    "ocean_proximity": "NEAR BAY",
})
```

## Limitations

- The data is from 1990, so predictions do not reflect current prices.
- The capped target limits accuracy for expensive districts.

## Acknowledgements

Dataset and project structure follow Aurélien Géron's *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*.
