\# Day 15 - E-commerce Sentiment Classification



\## 1. Objective



Build a machine learning system to classify e-commerce product reviews into three sentiment categories:



\- Positive

\- Negative

\- Neutral



The objective is to analyze customer review text and automatically predict its sentiment.



\## 2. Dataset



A synthetic e-commerce product review dataset was generated.



\- Total records: 15,000

\- Positive reviews: 6,000

\- Negative reviews: 5,250

\- Neutral reviews: 3,750

\- Training records: 12,000

\- Testing records: 3,000

\- Random seed: 42



The dataset contains product review IDs, product names, review text, and sentiment labels.



\*\*Important:\*\* The dataset is synthetically generated using predefined review templates. It does not contain independently collected real customer reviews.



\## 3. Algorithm



The project uses:



\*\*TF-IDF Vectorization + Linear Support Vector Classifier (LinearSVC)\*\*



\### 3.1 TF-IDF Vectorization



TF-IDF converts text reviews into numerical features that a machine learning model can understand.



It gives importance to words based on how frequently they appear in a review and how informative they are across the dataset.



Configuration:

\- Maximum features: 10,000

\- N-gram range: (1, 2)

\- Stop words: English

\- Minimum document frequency: 2

\- Lowercase conversion: Enabled



\### 3.2 LinearSVC



LinearSVC is a supervised machine learning classification algorithm.



It learns patterns from labelled reviews and predicts whether a review is positive, negative, or neutral.



Configuration:

\- Algorithm: LinearSVC

\- C: 1.0

\- Maximum iterations: 2,000

\- Random state: 42



\## 4. Data Splitting



The dataset is divided into training and testing sets.



\- Training percentage: 80%

\- Testing percentage: 20%

\- Training records: 12,000

\- Testing records: 3,000

\- Stratified splitting: Enabled



Stratification helps maintain the sentiment class proportions in both datasets.



\## 5. Model Evaluation



The model was evaluated using accuracy, precision, recall, F1-score, and a confusion matrix.



\### 5.1 Accuracy



\- Test records: 3,000

\- Observed test accuracy: 100%



\### 5.2 Confusion Matrix



| Actual Class | Correct Predictions |

|---|---:|

| Negative | 1,050 |

| Neutral | 750 |

| Positive | 1,200 |

| Total | 3,000 |



Confusion matrix:



```text

\[\[1050    0    0]

&#x20;\[   0  750    0]

&#x20;\[   0    0 1200]]

```



\### 5.3 Classification Metrics



| Metric | Negative | Neutral | Positive |

|---|---:|---:|---:|

| Precision | 1.00 | 1.00 | 1.00 |

| Recall | 1.00 | 1.00 | 1.00 |

| F1-score | 1.00 | 1.00 | 1.00 |



\*\*Evaluation limitation:\*\* The perfect score is obtained on a synthetic dataset with repeated predefined review templates. It does not demonstrate that the model will achieve the same performance on genuine customer reviews. Independent real-world testing is required.



\## 6. Design Trade-offs



\### 6.1 LinearSVC vs Decision Tree



LinearSVC was selected because it works effectively with sparse, high-dimensional TF-IDF text features.



Decision Trees are easier to visualize, but they may not generalize as effectively for this type of text classification task.



\### 6.2 TF-IDF vs Word Embeddings



TF-IDF was selected because it is lightweight, fast, and suitable for CPU-based training.



Word embeddings can capture deeper semantic relationships but may require additional computational resources.



\### 6.3 Synthetic vs Real Dataset



Synthetic data provides reproducible testing and avoids using private customer information.



However, real and diverse customer reviews are necessary to evaluate practical model performance.



\## 7. Security and Input Validation



The implementation includes validation and security measures:



\- Configuration validation

\- Required dataset column validation

\- Missing-value checks

\- Duplicate review ID checks

\- Invalid sentiment label checks

\- Empty review validation

\- Safe file path handling

\- Input validation for predictions

\- Bandit security scanning



\## 8. Testing



The complete project test suite was executed successfully.



\- Total tests passed: 138

\- Failed tests: 0

\- Bandit security issues: 0

\- Python version: 3.11.18



\## 9. Output Files



The project generates the following files:



\- `data/ecommerce/product\_reviews.csv` – Generated review dataset

\- `models/ecommerce/sentiment\_model.joblib` – Trained model artifact

\- `reports/ecommerce/sentiment\_report.json` – Model evaluation report

\- `config/ecommerce/sentiment\_settings.json` – Model and dataset configuration



\## 10. Conclusion



The Day 15 E-commerce Sentiment Classification task successfully demonstrates an end-to-end machine learning pipeline using TF-IDF and LinearSVC.



The implementation includes synthetic data generation, text preprocessing, model training, evaluation, prediction, automated testing, and security scanning.



The project provides a foundation for future sentiment analysis using diverse, independently collected real-world customer reviews
