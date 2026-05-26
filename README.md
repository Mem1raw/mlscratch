# mlscratch 🧠

A machine learning library built from scratch using only NumPy. Each algorithm is implemented without using scikit-learn, then benchmarked against it to verify correctness.

## Algorithms Implemented

| Algorithm | Type | Sklearn Accuracy Gap |
|-----------|------|---------------------|
| Linear Regression | Regression | ~0.014 R² |
| Logistic Regression | Classification | 0.000 |
| K-Nearest Neighbors | Classification | 0.000 |
| Decision Tree | Classification | ~0.010 |
| Naive Bayes | Classification | 0.000 |

## Project Structure

    mlscratch/
    ├── mlscratch/
    │   ├── __init__.py
    │   ├── linear_model.py
    │   ├── neighbors.py
    │   ├── tree.py
    │   └── naive_bayes.py
    ├── notebooks/
    │   ├── linear_regression_benchmark.ipynb
    │   ├── logistic_regression_benchmark.ipynb
    │   ├── knn_benchmark.ipynb
    │   ├── decision_tree_benchmark.ipynb
    │   └── naive_bayes_benchmark.ipynb
    ├── outputs/
    ├── requirements.txt
    └── README.md

## Installation

```bash
git clone https://github.com/yourusername/mlscratch.git
cd mlscratch
pip install -r requirements.txt
```

## Usage

```python
from mlscratch.linear_model import LinearRegression

model = LinearRegression(lr=0.01, n_iterations=1000)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(model.score(X_test, y_test))
```

## Results

Each algorithm achieves near-identical performance to scikit-learn, validating the correctness of the implementations.

![Linear Regression](outputs/linear_regression_benchmark.png)
![Logistic Regression](outputs/logistic_regression_benchmark.png)
![KNN](outputs/knn_benchmark.png)
![Decision Tree](outputs/decision_tree_benchmark.png)
![Naive Bayes](outputs/naive_bayes_benchmark.png)