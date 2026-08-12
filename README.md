# SMS Spam Detection using PyTorch

A practice project for detecting whether an SMS message is **Spam** or **Not Spam** using PyTorch and text vectorization.

## Tech Stack

* Python
* Pandas
* Scikit-learn
* PyTorch
* CountVectorizer
* Neural Network

## Approach

```text
SMS Dataset
    ↓
Train / Validation Split (80/20)
    ↓
CountVectorizer
    ↓
5000 Features
    ↓
PyTorch Linear Layer
    ↓
BCEWithLogitsLoss
    ↓
SGD Optimizer
    ↓
Sigmoid
    ↓
Spam / Not Spam
```

## Dataset

The project uses the **SMS Spam Collection** dataset containing SMS messages labeled as:

* `spam`
* `ham` (not spam)

## Model

The model uses a simple linear neural network:

```python
model = nn.Linear(5000, 1)
```

For binary classification:

```python
loss_fn = nn.BCEWithLogitsLoss()
```

Predictions are obtained using:

```python
torch.sigmoid(model(x))
```

with a classification threshold of `0.5`.

## Validation Results

| Metric      | Validation |
| ----------- | ---------: |
| Accuracy    | **97.76%** |
| Sensitivity | **84.17%** |
| Specificity | **99.69%** |
| Precision   | **97.50%** |

## Custom Prediction

The model was also tested on custom SMS messages after transforming them using the same trained `CountVectorizer`.

Example:

```text
"We have release a new product, do you want to buy it?"
"Winner! Great deal, call us to get this product for free"
"Tomorrow is my birthday, do you come to the party?"
```

The trained model produces a spam probability using the sigmoid output and classifies the message using a `0.5` threshold.

## What I Practiced

* Text preprocessing with `CountVectorizer`
* Train/validation split
* `fit_transform()` vs `transform()`
* Converting sparse text features to PyTorch tensors
* Binary classification with PyTorch
* `BCEWithLogitsLoss`
* SGD optimization
* Sigmoid activation
* Accuracy, Sensitivity, Specificity and Precision
* Custom/unseen text prediction
* Basic hyperparameter experimentation with vocabulary size

## Status

**Practice / Learning Project**

Built while learning Deep Learning and PyTorch.
