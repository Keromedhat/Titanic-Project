
---

# 🧠 Titanic Survival Prediction Project

This project aims to predict passenger survival on the Titanic by applying **exploratory data analysis (EDA)** and fundamental **machine learning techniques**. Developed within a **Jupyter Notebook** environment, it primarily utilizes **Pandas**, **NumPy**, and **Matplotlib** for comprehensive data exploration and visualization.

---

## 📁 Project Overview

The core objective is to analyze and visualize the **Titanic dataset** to extract meaningful information, perform statistical operations, and create compelling visual representations that highlight key factors influencing survival.

---

## 🛠️ Tools & Libraries

* **Jupyter Notebook**: An interactive computing environment that provides a flexible platform for iterative data analysis and development.
* **Pandas**: Used for robust data manipulation, cleaning, and advanced data structuring.
* **NumPy**: Employed for high-performance numerical operations and efficient array processing.
* **Matplotlib**: Essential for generating a wide range of static, animated, and interactive data visualizations.

---

## 📌 Key Features

* **Data Cleaning and Preprocessing**: Thorough preparation of raw data, including handling inconsistencies and formatting.
* **Missing Value Imputation**: Strategies for effectively identifying and addressing missing data points to ensure data integrity.
* **Exploratory Data Analysis (EDA)**: In-depth exploration to uncover underlying patterns, relationships, and statistical insights within the dataset.
* **Comprehensive Data Visualization**: Creation of diverse graphical representations, such as histograms, pie charts, and bar graphs, to clearly communicate findings.
* **Basic Statistical Insights**: Derivation of foundational statistical measures to support and validate analytical conclusions.

---
## Illustrative Visualizations

The project includes insightful visualizations that highlight key aspects of the dataset and survival patterns. Examples include:

* **Survival rate by gender**: A clear comparison of survival probabilities between male and female passengers.
* **Passenger class distribution**: An overview of the demographics across different passenger classes.
* **Age distribution of passengers**: A representation of the age demographics aboard the Titanic.

---

## System Requirements

To ensure the proper execution of the project, the following software and libraries are required:

* Python 3.x
* Jupyter Notebook
* pandas
* numpy
* matplotlib

---

---

## Model and Results

The notebook in this repository is the exploratory half: cleaning, missing value handling, encoding and charts. The model lives in `titanic_model.py`, which runs end to end from the command line.

What it does:

- Drops `PassengerId`, `Name`, `Ticket` and `Cabin`, fills missing `Age` and `Fare` with the median and `Embarked` with the mode.
- Encodes `Sex` as 0/1 and one-hot encodes `Embarked`. `Pclass` stays a single ordinal column, so the model does not receive the same information twice.
- Splits 80/20 with `stratify=y` and `random_state=42`, and fits the `StandardScaler` on the training rows only, so the test split stays unseen.

Results on the held-out 20% (178 passengers):

| Model | Accuracy |
|---|---|
| Majority-class baseline | 61.45% |
| Logistic regression | 80.45% |
| Random forest (300 trees) | **82.12%** |

Random forest confusion matrix on the test split: 98 true negatives, 12 false positives, 20 false negatives, 49 true positives. The baseline is included on purpose: 61% of passengers did not survive, so any model below that is not doing anything.

## How to run

```bash
pip install pandas scikit-learn
python titanic_model.py
```

`train.csv` is the standard Kaggle Titanic training set (891 rows). The notebook reads the same file, so it can be run top to bottom in the same folder.
