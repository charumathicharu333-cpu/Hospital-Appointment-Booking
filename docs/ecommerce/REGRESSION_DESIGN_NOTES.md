

\# Day 15 - Scikit-Learn Regression Design Notes



\## 1. Project Overview

This module predicts e-commerce product prices using Scikit-Learn Linear Regression.



\## 2. Dataset

\- Total records: 15,000

\- Features: product\_name, category, stock, rating, brand

\- Target: price

\- Missing values: 300



\## 3. Model Architecture

\- Algorithm: Linear Regression

\- Train/test split: 80% / 20%

\- Random state: 42

\- Numeric missing values: Median imputation

\- Categorical missing values: Most frequent imputation

\- Categorical encoding: OneHotEncoder

\- Numeric scaling: StandardScaler



\## 4. Evaluation Metrics

\- Mean Squared Error (MSE)

\- Root Mean Squared Error (RMSE)

\- Mean Absolute Error (MAE)

\- R-squared (R2)



\## 5. Performance

\- Training records: 12,000

\- Testing records: 3,000

\- Training time: 0.134313 seconds

\- Prediction time: 0.005275 seconds

\- Total time: 0.147208 seconds



\## 6. Validation and Error Handling

\- Checks required columns.

\- Rejects empty datasets.

\- Checks minimum record count.

\- Rejects invalid, missing and non-positive target prices.

\- Handles missing feature values through preprocessing.

\- Rejects excessive missing values.



\## 7. Testing

10 automated tests passed, including validation, edge cases, model training, report creation and dataset-size verification.



\## 8. Model Storage

The trained model is saved using Joblib:

models/ecommerce/linear\_regression.joblib



Evaluation report:

reports/ecommerce/regression\_report.json



\## 9. Limitations

The synthetic dataset generates product prices independently of the selected input features. Therefore, the model has limited predictive power.



\## 10. Future Improvements

\- Generate realistic relationships between product features and prices.

\- Evaluate Ridge and Random Forest regression.

\- Tune model parameters.

\- Validate performance on real-world product data.



