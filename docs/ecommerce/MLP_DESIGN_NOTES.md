\# Day 16 – PyTorch Multilayer Perceptron Design Notes



\## 1. Project Overview



This project implements a lightweight Multilayer Perceptron (MLP) using PyTorch for handwritten digit classification with the MNIST dataset.



The implementation is part of the E-commerce Product Catalogue learning project.



\## 2. Dataset



\- Dataset: MNIST

\- Training records: 20,000

\- Testing records: 10,000

\- Image dimensions: 28 × 28 pixels

\- Input features: 784

\- Classes: 10 (digits 0–9)

\- Normalization: Mean 0.1307, standard deviation 0.3081



\## 3. Model Architecture



| Layer | Neurons | Activation |

|---|---:|---|

| Input | 784 | None |

| Hidden 1 | 128 | ReLU |

| Hidden 2 | 64 | ReLU |

| Output | 10 | None |



Dropout: 0.2



Total parameters: 109,386.



\## 4. Training Configuration



\- Framework: PyTorch

\- Optimizer: Adam

\- Learning rate: 0.001

\- Loss: CrossEntropyLoss

\- Epochs: 5

\- Batch size: 128

\- Execution device: CPU

\- Random seed: 42



\## 5. Actual Experimental Results



| Metric | Result |

|---|---:|

| Training records | 20,000 |

| Test records | 10,000 |

| Test accuracy | 96.02% |

| Training time | 28.68 seconds |

| Evaluation time | 2.63 seconds |

| Training throughput | 3,486.47 records/second |

| Model parameters | 109,386 |



Training accuracy improved from 79.62% in epoch 1 to 95.30% in epoch 5.



\## 6. Error Handling and Validation



\- Validates model input dimensions.

\- Validates hidden layer sizes and dropout.

\- Checks training and test dataset sizes.

\- Validates configuration values.

\- Prevents dataset paths from escaping the project directory.

\- Handles empty datasets.

\- Saves reports using temporary files and atomic replacement.



\## 7. Testing Strategy



Automated tests cover:



\- Model architecture and output shape.

\- Invalid input dimensions.

\- Invalid model parameters.

\- Training and evaluation.

\- Empty datasets.

\- Confusion matrix dimensions and totals.

\- Report saving and invalid numerical values.

\- Dataset configuration validation.

\- Configuration path validation.



\## 8. Reproducibility



Random seed 42 is used for Python, NumPy and PyTorch. Training data selection is reproducible.



\## 9. Model Output



Trained model:



`models/ecommerce/mnist\_mlp.pth`



Performance report:



`reports/ecommerce/mlp\_report.json`



\## 10. Conclusion



The lightweight PyTorch MLP successfully classified MNIST handwritten digits with 96.02% test accuracy using 20,000 training records.



The implementation provides reproducible training, performance measurements, configuration-driven execution, validation and automated testing.
