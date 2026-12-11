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


---

## Day 12 - PyTorch Multilayer Perceptron for MNIST Digit Classification

### Project Overview

Implemented a Multilayer Perceptron (MLP) using PyTorch to classify handwritten digits from the MNIST dataset.

The model accepts 28 × 28 grayscale images and predicts one of ten digit classes (0–9).

### Model Architecture

| Layer | Configuration |
|---|---|
| Input | 784 features |
| Hidden Layer 1 | 128 neurons + ReLU |
| Dropout | 0.2 |
| Hidden Layer 2 | 64 neurons + ReLU |
| Dropout | 0.2 |
| Output | 10 classes |

**Total trainable parameters:** 109,386

### Training Configuration

- Dataset: MNIST
- Training samples: 60,000
- Testing samples: 10,000
- Batch size: 64
- Epochs: 5
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Cross-Entropy Loss
- Random seed: 42
- Device: CPU

### Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 97.50% |
| Macro Precision | 97.51% |
| Macro Recall | 97.48% |
| Macro F1-Score | 97.49% |
| Correct Predictions | 9,750 / 10,000 |

### Prediction Examples

| Test Image Index | Actual Digit | Predicted Digit |
|---|---:|---:|
| 0 | 7 | 7 |
| 100 | 6 | 6 |

Both example predictions were correct.

### Automated Testing

- Day 12 MLP tests: 19 passed.
- Complete repository tests: 58 passed.
- Model architecture and input validation tested.
- Dataset configuration tested.
- Evaluation metrics tested.
- Prediction input validation tested.

### How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python -m src.mlp.train
```

Evaluate the model:

```bash
python -m src.mlp.evaluate
```

Predict a digit:

```bash
python -m src.mlp.predict --index 0
```

Run MLP tests:

```bash
python -m pytest tests/mlp -v
```

Run all repository tests:

```bash
python -m pytest -v
```

Run the complete Day 12 pipeline on Windows:

```cmd
run_day12.bat
```

### Generated Files

- Model checkpoint: `models/mnist_mlp.pth`
- Training history: `reports/day12_training_history.json`
- Evaluation results: `reports/day12_evaluation.json`
- Detailed project report: `reports/day12_mlp_report.md`

The MNIST dataset and model checkpoint are excluded from Git using `.gitignore`. The dataset is downloaded automatically when required, and the model checkpoint is generated locally during training.

### Key Learning Outcomes

- Building neural networks using PyTorch.
- Understanding forward propagation and nonlinear activation.
- Training an MLP with Adam and Cross-Entropy Loss.
- Loading and normalizing the MNIST dataset.
- Evaluating classification models using precision, recall, F1-score and confusion matrices.
- Writing automated tests for machine learning components.

## Day 12 - Task 2: Transformers Pipeline Usage

### Overview
Implemented a Hugging Face Transformers text-generation pipeline using the `google/flan-t5-small` pretrained model for hospital appointment reminder drafts.

### Technologies
- Python 3.11
- Hugging Face Transformers
- PyTorch
- SentencePiece
- JSON Configuration
- Pytest

### Features
- Local CPU-based model execution
- Lazy model loading
- Appointment input validation
- Maximum input token-length validation
- Safe output validation and template fallback
- Generation time measurement
- Exception handling

### Model Execution Results
| Metric | Result |
|---|---|
| Model | google/flan-t5-small |
| Device | CPU |
| Generation time | 0.9282 seconds |
| Output source | Template fallback |
| Booking confirmed | No |

### Testing
- Transformers tests: 10 passed
- Complete project tests: 68 passed

### Safety
Generated messages are drafts only. The system does not confirm hospital appointments. Unreliable model output is replaced with a safe template that preserves the supplied appointment details.

### Report
See `reports/transformers/day12_transformers_report.md` for implementation details, trade-offs, limitations, and future improvements.


---

# Day 13 - E-commerce Product Catalogue

A Python-based product catalogue processing system using Pandas and JupyterLab.

## Features
- Generate 5,000 product records.
- Clean missing values and duplicate records.
- Validate prices and stock.
- Measure execution time and memory usage.
- Generate JSON performance reports.
- Automated pytest testing.
- One-command execution.

## Technologies
Python 3.11, Conda, JupyterLab, Pandas, NumPy, Matplotlib, Seaborn, Pytest.

## Execution

```cmd
conda activate E:\conda-envs\ecommerce-day13
scripts\ecommerce\run_all.bat
```

## Performance Results

| Metric | Result |
|---|---:|
| Products processed | 5,000 |
| Cleaned records | 5,000 |
| Missing values remaining | 0 |
| Duplicate IDs | 0 |
| Pipeline execution | 0.01865 seconds |
| Tests passed | 8/8 |

## Testing

```cmd
python -m pytest tests\ecommerce -v
```

## Documentation

See `docs/ecommerce/DESIGN_NOTES.md`.

## Day 15 – Scikit-Learn Linear Regression

### Project Overview
Implemented a Linear Regression model to predict e-commerce product prices using Scikit-Learn.

### Dataset
- Total records: 15,000
- Training records: 12,000
- Testing records: 3,000
- Target variable: `price`
- Input features: product name, category, stock, rating and brand

### Machine Learning Pipeline
- Missing-value imputation
- Numerical feature scaling
- Categorical feature encoding
- Linear Regression training
- Model evaluation and performance measurement

### Evaluation Results

| Metric | Result |
|---|---:|
| MSE | 858587061.3379 |
| RMSE | 29301.6563 |
| MAE | 25539.5050 |
| R² | -0.0028 |

### Performance
- Training time: 0.095725 seconds
- Prediction time: 0.007153 seconds
- Total execution time: 0.107165 seconds

### Testing
10 regression tests passed, covering input validation, missing values, edge cases, model training and report generation.

### Generated Artifacts
- `models/ecommerce/linear_regression.joblib`
- `reports/ecommerce/regression_report.json`
- `reports/ecommerce/tradeoffs_report.md`
- `docs/ecommerce/REGRESSION_DESIGN_NOTES.md`

### Limitation
The synthetic dataset generates product prices independently of the selected features. The negative R² score indicates that this model does not predict prices effectively with the current data.

### Execution
Run the complete regression workflow:

```cmd
scripts\ecommerce\run_regression.bat
```


## Day 15 – E-commerce Sentiment Classification

### Objective
Built a machine learning system to classify e-commerce product reviews into:
- Positive
- Negative
- Neutral

### Technologies
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- LinearSVC
- Pytest
- Bandit

### Dataset
- Total reviews: 15,000
- Training reviews: 12,000
- Testing reviews: 3,000
- Dataset: Synthetically generated product reviews

### Model Performance
- Test accuracy: 100%
- Precision: 1.00
- Recall: 1.00
- F1-score: 1.00

**Note:** The dataset uses predefined synthetic review templates. These results do not establish real-world performance. Testing with diverse, independently collected customer reviews is required.

### Run the Project

```bash
python -m src.ecommerce.generate_reviews
python -m src.ecommerce.sentiment
```

### Validation
- Full project tests: 138 passed
- Bandit security scan: No issues identified

### Output Files
- `data/ecommerce/product_reviews.csv`
- `models/ecommerce/sentiment_model.joblib`
- `reports/ecommerce/sentiment_report.json`
- `docs/ecommerce/SENTIMENT_DESIGN_NOTES.md`

---

# Day 16 – PyTorch Multilayer Perceptron: E-commerce Product Category Classification

## Project Overview

Developed a Multilayer Perceptron (MLP) using PyTorch to classify e-commerce products into eight categories based on product information.

The model uses product name, brand, price, stock and rating as input features.

## Dataset

- Total records: 15,000
- Training records: 12,000
- Testing records: 3,000
- Categories: 8
- Product names: 48
- Numerical features: Price, Stock and Rating
- Categorical features: Product Name and Brand
- Missing values: Handled through preprocessing.

**Dataset note:** The Day 16 dataset is synthetically generated for educational model-training purposes. Product names are assigned to predefined categories. The original `products.csv` dataset is preserved separately.

## Model Architecture

| Layer | Configuration |
|---|---|
| Input Layer | 60 features |
| Hidden Layer 1 | 64 neurons + ReLU |
| Dropout | 0.2 |
| Hidden Layer 2 | 32 neurons + ReLU |
| Dropout | 0.2 |
| Output Layer | 8 categories |

## Training Configuration

- Framework: PyTorch
- Optimizer: Adam
- Loss Function: Cross-Entropy Loss
- Learning Rate: 0.001
- Batch Size: 128
- Epochs: 30
- Device: CPU
- Random Seed: 42

## Model Evaluation Results

| Metric | Result |
|---|---:|
| Test Accuracy | 100.00% |
| Test Samples | 3,000 |
| Correct Predictions | 3,000 |
| Incorrect Predictions | 0 |
| Macro Precision | 1.00 |
| Macro Recall | 1.00 |
| Macro F1-Score | 1.00 |

All eight categories achieved an F1-score of 1.00 on the generated test dataset.

**Limitation:** The high accuracy reflects the controlled synthetic dataset, where product names uniquely identify categories. It should not be interpreted as guaranteed performance on real-world product catalogues.

## Technologies Used

- Python 3.11
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Pytest

## Project Features

- Synthetic e-commerce dataset generation.
- Numerical feature scaling.
- Categorical feature encoding.
- Missing-value handling.
- PyTorch MLP architecture.
- Model training and evaluation.
- Classification report and confusion matrix.
- Model checkpoint saving.
- JSON evaluation report.
- Automated unit testing.

## How to Run

Generate the dataset:

```cmd
python -m src.ecommerce.generate_data
```

Train the MLP:

```cmd
python -m src.ecommerce.train_product_mlp
```

Run Day 16 tests:

```cmd
python -m pytest tests/ecommerce/test_product_mlp.py -v
```

Run all project tests:

```cmd
python -m pytest -v
```

## Generated Files

- Dataset: `data/ecommerce/products_labeled.csv`
- Model: `models/ecommerce/product_category_mlp.pth`
- Evaluation report: `reports/ecommerce/product_mlp_report.json`
- Configuration: `config/ecommerce/product_mlp_settings.json`
- Model implementation: `src/ecommerce/product_mlp.py`
- Preprocessing: `src/ecommerce/product_preprocessing.py`
- Training script: `src/ecommerce/train_product_mlp.py`
- Tests: `tests/ecommerce/test_product_mlp.py`

## Testing

Day 16 automated tests: **8 passed**.

Tests cover model output shape, invalid inputs, model validation, preprocessing, missing values and required dataset columns.

## Learning Outcomes

- Understanding Multilayer Perceptrons.
- Building neural networks using PyTorch.
- Applying forward propagation and ReLU activation.
- Training classification models with Adam.
- Using Cross-Entropy Loss.
- Encoding categorical product features.
- Evaluating classification performance.
- Writing automated tests for machine learning projects.
