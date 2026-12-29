"""First machine learning model: who survived the Titanic?

Built while working through the Kaggle Learn "Intro to Machine Learning"
course. It follows the course's order: look at the data, choose features,
split into training and validation data, fit a model, then measure how wrong
it is on data it has never seen.

Run it with:  python3 titanic_first_model.py
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

DATA = "data/titanic.csv"
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
TARGET = "Survived"


def load_frame(path=DATA):
    frame = pd.read_csv(path)
    # Sex is text, so it becomes a 0/1 column the model can use.
    frame["Sex"] = (frame["Sex"] == "male").astype(int)
    # Age has 177 empty cells; fill them with the median so no rows are lost.
    frame["Age"] = frame["Age"].fillna(frame["Age"].median())
    frame["Fare"] = frame["Fare"].fillna(frame["Fare"].median())
    return frame


def main():
    frame = load_frame()
    X = frame[FEATURES]
    y = frame[TARGET]

    print(f"rows: {len(frame)}  survived: {y.sum()} ({y.mean() * 100:.1f}%)")
    print(f"missing values after cleaning: {int(frame[FEATURES].isna().sum().sum())}")

    train_X, val_X, train_y, val_y = train_test_split(
        X, y, random_state=1, test_size=0.25, stratify=y
    )
    print(f"training rows: {len(train_X)}  validation rows: {len(val_X)}")

    tree = DecisionTreeClassifier(random_state=1)
    tree.fit(train_X, train_y)
    tree_pred = tree.predict(val_X)
    print(f"\ndecision tree accuracy:  {accuracy_score(val_y, tree_pred) * 100:.1f}%")

    forest = RandomForestClassifier(n_estimators=300, random_state=1, min_samples_leaf=2)
    forest.fit(train_X, train_y)
    forest_pred = forest.predict(val_X)
    print(f"random forest accuracy:  {accuracy_score(val_y, forest_pred) * 100:.1f}%")

    matrix = confusion_matrix(val_y, forest_pred)
    print("\nrandom forest confusion matrix on the validation rows")
    print("                 predicted dead  predicted survived")
    print(f"  actually dead  {matrix[0][0]:>14}  {matrix[0][1]:>18}")
    print(f"  actually alive {matrix[1][0]:>14}  {matrix[1][1]:>18}")

    importance = sorted(
        zip(FEATURES, forest.feature_importances_), key=lambda pair: pair[1], reverse=True
    )
    print("\nwhich features the forest leaned on")
    for name, score in importance:
        print(f"  {name:<8} {score:.3f}")


if __name__ == "__main__":
    main()
