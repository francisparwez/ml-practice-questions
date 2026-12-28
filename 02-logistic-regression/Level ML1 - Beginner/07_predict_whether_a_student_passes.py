# 7. Predict whether a student passes
#     Given student study hours and pass/fail labels, train a Logistic Regression model.
#     Predict whether a student passes.
#     Display predicted probabilities.
#     Classify students using a threshold of 0.5.
# Concepts:
#     LogisticRegression()
#     classification
#     predict_proba() 

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# 1. Sample dataset (study hours -> 0 = Fail, 1 = Pass)
df = pd.DataFrame({
    "study_hours": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 8.5],
    "passed":      [0,   0,   0,   0,   0,   1,   0,   1,   1,   1,   1,   1,   1,   1],
})

X = df[["study_hours"]]  # 2D feature matrix
y = df["passed"]        # 1D binary target

# 2. Train/test split (stratified to keep pass/fail balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 3. Train Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

# 4. Evaluate
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))

# 5. Predict for new students
new_hours = pd.DataFrame({"study_hours": [2.0, 4.2, 6.5]})
probs = model.predict_proba(new_hours)[:, 1]
preds = model.predict(new_hours)

for hours, prob, pred in zip(new_hours["study_hours"], probs, preds):
    label = "Pass" if pred == 1 else "Fail"
    print(f"{hours:.1f} hrs -> {label} (P(Pass) = {prob:.2%})")
