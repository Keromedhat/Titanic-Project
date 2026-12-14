"""Train and evaluate a survival model on the Titanic training set.

Usage:  python titanic_model.py
Reads train.csv from the same folder. Prints accuracy for a majority-class
baseline, logistic regression and random forest on a held-out 20% test split.
"""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent / "train.csv"


def load_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])

    # Missing values: median for numbers, mode for the one categorical.
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    df["Sex"] = (df["Sex"] == "male").astype(int)
    # Pclass stays a single ordinal column. Encoding it as dummies as well
    # would give the model the same information twice.
    df = pd.get_dummies(df, columns=["Embarked"], prefix="Embarked", dtype=int)
    return df


def main() -> None:
    df = load_clean(DATA)
    X = df.drop(columns=["Survived"])
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric = ["Age", "Fare", "SibSp", "Parch"]
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    # Fit on the training rows only, so the test split stays unseen.
    X_train[numeric] = scaler.fit_transform(X_train[numeric])
    X_test[numeric] = scaler.transform(X_test[numeric])

    baseline = y_test.value_counts(normalize=True).max()
    print(f"Majority-class baseline: {baseline * 100:.2f}%")

    models = {
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random forest": RandomForestClassifier(n_estimators=300, random_state=42),
    }
    best = None
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)
        print(f"{name}: {acc * 100:.2f}%")
        print("  confusion matrix [[tn, fp], [fn, tp]]:", confusion_matrix(y_test, pred).tolist())
        if best is None or acc > best[1]:
            best = (name, acc)
    print(f"Best: {best[0]} at {best[1] * 100:.2f}%")


if __name__ == "__main__":
    main()
