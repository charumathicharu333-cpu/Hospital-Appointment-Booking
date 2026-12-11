\# Day 16 – MNIST MLP Trade-offs Report



\## 1. Project Overview



This project implements a Multi-Layer Perceptron (MLP) using PyTorch to classify handwritten digits from the MNIST dataset.



\## 2. Design Decisions and Trade-offs



| Decision | Benefit | Trade-off |

|---|---|---|

| 20,000 training samples | Faster experimentation | Less training data than the full dataset |

| 128 and 64 hidden neurons | Learns useful patterns | More parameters and computation |

| ReLU activation | Efficient training | May cause inactive neurons |

| Dropout 0.2 | Helps reduce overfitting | Slightly slows training |

| Adam optimizer | Adaptive learning rates | More optimizer memory |

| CPU training | Easy to run without a GPU | Slower than GPU training |

| Batch size 128 | Balanced memory and speed | May affect convergence |

| Five epochs | Reasonable training time | More epochs may improve accuracy |



\## 3. Experimental Results



\- Training records: 20,000

\- Test records: 10,000

\- Epochs: 5

\- Training accuracy after final epoch: 95.30%

\- Test accuracy: 96.02%

\- Training time: 28.68 seconds

\- Evaluation time: 2.63 seconds

\- Training throughput: 3,486.47 processed examples/second



Throughput includes all five training epochs.



\## 4. Limitations



\- The model uses only a subset of the MNIST training dataset.

\- CPU training is slower than GPU training.

\- Results may vary with different random seeds or environments.

\- MNIST is a simple benchmark and does not represent all real-world image classification problems.



\## 5. Future Improvements



\- Experiment with more training samples.

\- Compare different hidden-layer sizes.

\- Tune learning rate and batch size.

\- Compare MLP performance with a CNN.

\- Evaluate GPU performance.



\## 6. Conclusion



The PyTorch MLP successfully classified MNIST handwritten digits with 96.02% test accuracy. The selected architecture provides a practical balance between training speed, model complexity, and classification performance.
