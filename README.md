# ML From Scratch 

A machine learning library implemented from scratch in Python.

**Note**: Since this learning project only includes two algorithms and `train_test_split` 

for now, you should rely on Scikit-learn for everything else, like importing evaluation 

metrics `from sklearn.metrics` to score the models.

## Features

The library features an API similar to that of Scikit-Learn.

For example to fit a *k*-NN algorithm, type:

```python
from ml_from_scratch.neighbors import KNeighborsClassifier
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()

X = data.data
y = data.target

model = KNeighborsClassifier()
model.fit(X, y)
```

## Logo

Here is the logo of the library:

<p align="center">
    <img src="logo/logo.svg" width="300" alt="Logo">
</p>
