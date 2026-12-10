

\# E-commerce Product Catalogue - Design Notes



\## 1. Project Overview

This project generates and processes an e-commerce product catalogue containing 5,000 records using Python, Pandas, and Conda.



\## 2. Architecture



\- `config/ecommerce/settings.json` - External project configuration.

\- `src/ecommerce/generate\_data.py` - Generates sample product data.

\- `src/ecommerce/validate.py` - Validates and cleans product records.

\- `src/ecommerce/pipeline.py` - Executes the complete processing pipeline.

\- `data/ecommerce/products.csv` - Original dataset.

\- `data/ecommerce/cleaned\_products.csv` - Cleaned dataset.

\- `tests/ecommerce/` - Automated test cases.

\- `reports/ecommerce/` - Performance reports.

\- `notebooks/ecommerce/` - Jupyter analysis notebook.



\## 3. Data Validation



The pipeline checks:

\- Required columns.

\- Missing product IDs.

\- Numeric price and stock values.

\- Valid price and stock ranges.

\- Duplicate product IDs.



\## 4. Missing Value Handling



\- Missing ratings are replaced with the median rating.

\- Missing brand names are replaced with "Unknown".

\- Invalid price and stock records are removed.



\## 5. Performance Measurement



The pipeline measures:

\- Execution time.

\- Records processed per second.

\- Memory usage before and after processing.



\## 6. Error Handling



The application raises clear errors for:

\- Empty datasets.

\- Missing required columns.

\- Missing product IDs.

\- Invalid input types.

\- Missing input files.



\## 7. Testing



Automated tests use pytest.



Current result: 8 tests passed.



\## 8. Design Trade-offs



\- Pandas provides simple and efficient tabular data processing.

\- CSV provides a portable storage format.

\- JSON keeps configuration separate from application code.

\- Median imputation is used for missing ratings.

\- Invalid price and stock records are removed instead of guessing replacement values.

\- The current pipeline processes the dataset in memory, which is suitable for this 5,000-record dataset. Larger datasets may require chunk-based processing.



\## 9. Future Improvements



\- Add product rating range validation.

\- Add structured logging.

\- Support larger datasets using chunk processing.

\- Add a dashboard for catalogue analysis.


## Day 13 - NumPy Vector Calculations

### Objective
Implement efficient NumPy operations for an
e-commerce catalogue containing 5,000 products.

### Implementation
- Vectorized discount calculations.
- Inventory value calculations.
- NumPy dot product.
- Feature standardization.
- 3x3 linear algebra transformation.
- Three-dimensional tensor operations.
- Repeated performance benchmarking.

### Dataset
- Records: 5,000
- Features: Price, Stock, Rating
- Input: products.csv

### Performance
- Benchmark runs: 10
- Warm-up runs: 2
- Minimum execution time: 0.00039820 seconds
- Average execution time: 0.00045727 seconds
- Median execution time: 0.00043155 seconds
- Maximum execution time: 0.00059560 seconds
- Memory change: 0.01 MB

### Testing
20 existing tests passed.
Additional 5,000-record and edge-case tests are
included in the Day 13 testing stage.

### Design Decision
NumPy vectorization was selected instead of
Python-level loops to perform numerical operations
efficiently.

### Limitations
Benchmark timings depend on hardware, Python,
NumPy version and system load.
