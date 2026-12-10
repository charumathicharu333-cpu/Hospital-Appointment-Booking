

\# Day 13 - Technical Trade-offs Report



\## 1. NumPy Vectorization

Decision: Use NumPy vectorized operations.



Advantage:

\- Fast numerical calculations.

\- Less Python-level looping.

\- Efficient array operations.



Trade-off:

\- Requires understanding array shapes and data types.



\## 2. Matrix Transformation

Decision: Use matrix multiplication.



Advantage:

\- Supports multiple feature transformations.

\- Scales across product records.



Trade-off:

\- Requires compatible matrix dimensions.



\## 3. Memory Management

Decision: Use NumPy arrays instead of repeatedly

creating Python lists.



Advantage:

\- Compact numerical representation.

\- Efficient calculations.



Trade-off:

\- Converting DataFrames to arrays requires memory.



\## 4. Benchmarking

Decision: Use warm-up and repeated measurements.



Advantage:

\- More reliable performance estimates.

\- Provides minimum, maximum, average and median.



Trade-off:

\- Results vary with system load and hardware.



\## 5. Configuration

Decision: Store transformation matrices and

discount settings in JSON.



Advantage:

\- Easier configuration changes.

\- Keeps settings outside source code.



Trade-off:

\- Configuration validation is necessary.



\## Conclusion

NumPy provides efficient numerical processing

for the 5,000-record e-commerce catalogue.



