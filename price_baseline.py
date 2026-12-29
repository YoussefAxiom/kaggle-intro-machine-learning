#!/usr/bin/env python3
"""Predict house prices and beat the mean, or say that you did not.

The point of a baseline is to make every later model prove it earns its complexity:
if a decision tree cannot beat "guess the average", the tree is decoration. This runs
both on the same split and prints mean absolute error for each, plus root mean squared
error so the two metrics can be compared on the same predictions.

    python3 price_baseline.py
"""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


def load():
    data = fetch_california_housing(as_frame=True)
    frame = data.frame
    features = frame.drop(columns=["MedHouseVal"])
    target = frame["MedHouseVal"]
    return features, target


def split(features, target, seed=0):
    return train_test_split(features, target, test_size=0.25, random_state=seed)


def mean_baseline(train_target, test_rows):
    """The simplest model there is: predict the training mean for every row."""
    return np.full(len(test_rows), float(np.mean(train_target)))


def evaluate(name, predictions, actual):
    mae = mean_absolute_error(actual, predictions)
    rmse = float(np.sqrt(mean_squared_error(actual, predictions)))
    print(f"{name:<22} MAE {mae:.4f}   RMSE {rmse:.4f}")
    return mae, rmse


def main():
    features, target = load()
    x_train, x_test, y_train, y_test = split(features, target)
    print(f"rows: {len(features)}, train {len(x_train)}, test {len(x_test)}")

    baseline = mean_baseline(y_train, x_test)
    tree = DecisionTreeRegressor(max_depth=8, random_state=0).fit(x_train, y_train)

    baseline_mae, _ = evaluate("predict the mean", baseline, y_test)
    tree_mae, _ = evaluate("decision tree depth 8", tree.predict(x_test), y_test)

    improvement = (baseline_mae - tree_mae) / baseline_mae * 100
    print(f"\nthe tree is {improvement:.1f}% better on MAE than the mean baseline")
    if tree_mae >= baseline_mae:
        print("that is not an improvement: the model has not earned its complexity")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
