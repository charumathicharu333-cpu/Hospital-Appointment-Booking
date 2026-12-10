## 🔢 NumPy Vector Calculations – Level 9

This project also implements NumPy vector calculations for hospital appointment data.

### Features
- Multi-dimensional NumPy arrays.
- Matrix multiplication and linear algebra transformations.
- Vector dot product calculations.
- Department-wise vectorized totals.
- Statistical calculations (average, minimum, maximum).
- Input validation and error handling.
- Edge-case testing.

### NumPy Performance

| Metric | Result |
|---|---:|
| NumPy version | 2.4.6 |
| Python version | 3.11.18 |
| Demo execution time (latest run) | 0.013055 seconds |
| NumPy tests | 10 passed |

### Combined Test Results

| Test Module | Passed |
|---|---:|
| Hospital Appointment Booking | 10 |
| NumPy Vector Calculations | 10 |
| **Total** | **20** |

All 20 automated tests passed successfully in 0.88 seconds.

---

## 📊 Day 10 – Exploratory Data Visualizations (Level 10)

This project extends the Hospital Appointment Booking System with Exploratory Data Analysis (EDA) and professional data visualizations using Pandas, Matplotlib, and Seaborn.

### Features

- Patient age distribution with histogram and KDE curve.
- Department-wise appointment distribution.
- Appointment status distribution.
- Feature correlation heatmap.
- Patient age comparison across departments.
- Automatic chart generation and PNG export.
- Dataset validation and error handling.
- Execution time measurement.
- Automated testing using Pytest.
- One-command execution using a Windows batch file.

### Generated Visualizations

All charts are automatically saved in the `charts/` folder.

| Visualization | Output File |
|---|---|
| Age Distribution | `age_distribution.png` |
| Department Distribution | `department_distribution.png` |
| Appointment Status | `status_distribution.png` |
| Correlation Heatmap | `correlation_heatmap.png` |
| Age by Department | `age_department_comparison.png` |

### Technologies Used

- Python 3.11
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Pytest

### How to Run the Project

**Step 1 – Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 2 – Run the complete visualization program**

```bash
run_project.bat
```

**Step 3 – Run automated tests**

```bash
python -m pytest tests -v
```

### Day 10 Test Results

| Test Module | Passed |
|---|---:|
| Hospital Appointment Booking | 10 |
| NumPy Vector Calculations | 10 |
| Visualization Tests | 3 |
| **Total** | **23** |

All 23 automated tests passed successfully.

### Performance

| Metric | Result |
|---|---|
| Dataset Records | 10 |
| Generated Charts | 5 |
| Latest visualization execution time | 2.140783 seconds |
| Latest one-command execution time | 2.392275 seconds |

*Execution times may vary depending on the computer.*

### Project Output

Generated chart images are stored in the `charts/` directory.

**Note:** The current dataset contains 10 sample records. Correlations are exploratory illustrations and should not be treated as reliable medical or operational conclusions.

## Day 11 - Scikit-Learn Linear Regression (Level 11)

### Project Objective
Apply Linear Regression to a Hospital Appointment Booking dataset to predict appointment waiting time in days.

### Technologies
- Python 3.11
- Pandas
- NumPy
- Scikit-Learn
- Joblib
- Pytest

### Dataset
- 10 demonstration records
- 4 columns
- Target: waiting_time_days
- Waiting-time labels are synthetic.

### Model Performance
| Metric | Result |
|---|---:|
| MSE | 13.9274 |
| RMSE | 3.7319 |
| MAE | 3.7018 |
| R2 Score | -0.5475 |
| Execution Time | 0.1584 seconds |

Note: Results are from a tiny synthetic dataset and are not suitable for real hospital predictions.

### Security Improvements
- Input validation
- Missing-value checks
- Age range validation
- Dataset path validation
- Security audit documentation
- Patient data privacy considerations

### Automated Testing
4 regression tests passed.

### Run the Model
```bash
python src/regression/linear_regression.py
```

### Run Tests
```bash
python -m pytest tests/regression/ -v


```

name: Hospital Appointment CI

on:
  push:
    branches: [main, master]
  pull_request:
    branches: [main, master]

jobs:
  test:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Run automated tests
        run: |
          python -m pytest -v

## Day 11 - Task 2: Sentiment Classification using SVM

### Project Overview
Implemented a machine learning sentiment classifier for fictional hospital appointment feedback using TF-IDF and Linear Support Vector Machine (SVM).

### Features
- Classifies feedback into Positive, Negative, and Neutral.
- Converts text into numerical features using TF-IDF.
- Uses LinearSVC for classification.
- Evaluates model using accuracy, precision, recall, and F1-score.
- Saves the trained model using Joblib.
- Provides interactive command-line predictions.
- Validates input text and dataset labels.
- Includes automated tests for edge cases and invalid inputs.

### Dataset
- File: `data/sentiment/appointment_feedback.csv`
- Total records: 60
- Positive: 20
- Negative: 20
- Neutral: 20

The dataset contains fictional examples created for educational purposes.

### Model Evaluation
- Algorithm: Linear Support Vector Machine
- Feature extraction: TF-IDF
- Training records: 45
- Testing records: 15
- Test accuracy: 40%

**Limitation:** The dataset is small and synthetic. The evaluation score is not evidence of real-world performance. More diverse, independently labelled feedback is required before practical use.

### Run the Sentiment Classifier

Train the model:

```bash
python -m src.sentiment.train
```

Start interactive predictions:

```bash
python -m src.sentiment.predict
```

Run sentiment tests:

```bash
python -m pytest tests/sentiment -v
```

Run all project tests:

```bash
python -m pytest -v
```

### Project Structure

```text
config/
    sentiment_settings.json

data/
    sentiment/
        appointment_feedback.csv

src/
    sentiment/
        __init__.py
        train.py
        predict.py

tests/
    sentiment/
        __init__.py
        test_sentiment.py

create_sentiment_dataset.py
```

### Security and Privacy
- Uses fictional feedback only.
- Rejects empty and oversized text.
- Validates sentiment labels.
- Restricts configured file paths to the project directory.
- Keeps the trained model artifact out of Git.
- Does not use feedback for medical decisions.
