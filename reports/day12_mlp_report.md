\# Day 12 – PyTorch Multilayer Perceptron (MLP)



\## 1. Project Overview



Developed a Multilayer Perceptron (MLP) using PyTorch to classify handwritten digits from the MNIST dataset.



The model accepts 28 × 28 grayscale images and predicts one of ten digit classes (0–9).



\## 2. Model Architecture



| Layer | Configuration |

|---|---|

| Input | 784 features |

| Hidden Layer 1 | 128 neurons + ReLU |

| Dropout | 0.2 |

| Hidden Layer 2 | 64 neurons + ReLU |

| Dropout | 0.2 |

| Output | 10 classes |



Total trainable parameters: 109,386.



\## 3. Training Configuration



\- Dataset: MNIST

\- Training samples: 60,000

\- Testing samples: 10,000

\- Batch size: 64

\- Epochs: 5

\- Optimizer: Adam

\- Learning rate: 0.001

\- Loss function: CrossEntropyLoss

\- Random seed: 42

\- Device: CPU



\## 4. Training Results



| Epoch | Training Loss | Training Accuracy |

|---|---:|---:|

| 1 | 0.3414 | 89.61% |

| 2 | 0.1658 | 95.05% |

| 3 | 0.1340 | 95.95% |

| 4 | 0.1145 | 96.54% |

| 5 | 0.1002 | 96.92% |



Total training time: 94.64 seconds.



\## 5. Evaluation Results



| Metric | Result |

|---|---:|

| Test Accuracy | 97.50% |

| Macro Precision | 97.51% |

| Macro Recall | 97.48% |

| Macro F1-score | 97.49% |

| Correct Predictions | 9,750 |

| Incorrect Predictions | 250 |



\## 6. Prediction Verification



Two sample predictions were verified:



\- Image index 0: Actual 7, Predicted 7 – Correct.

\- Image index 100: Actual 6, Predicted 6 – Correct.



\## 7. Testing



All 19 automated tests passed.



Test coverage includes:

\- Model output shape and architecture.

\- Invalid model configurations.

\- Dataset batch-size validation.

\- Evaluation metric calculations.

\- Prediction input validation.



\## 8. Design Trade-offs



\*\*Advantages\*\*

\- Lightweight architecture.

\- Fast training on CPU.

\- Simple implementation and maintenance.

\- Dropout helps reduce overfitting.



\*\*Trade-offs\*\*

\- Flattening images removes their original 2D spatial structure.

\- MLPs may perform less effectively than CNNs on image recognition tasks.

\- Dropout can reduce overfitting but may slow convergence.



\## 9. Limitations



\- Trained specifically on MNIST handwritten digits.

\- Performance may decrease on noisy images or different handwriting styles.

\- Confidence scores are model outputs and are not guaranteed calibrated probabilities.

\- The model has not been validated for real-world production deployment.



\## 10. Future Improvements



\- Compare performance with a CNN.

\- Apply image augmentation.

\- Experiment with learning rates and hidden-layer sizes.

\- Add a graphical user interface for image uploads.

\- Explore model optimization and deployment.



\## 11. Conclusion



Successfully implemented and evaluated a PyTorch MLP for MNIST digit classification, achieving 97.50% test accuracy with all 19 automated tests passing.
