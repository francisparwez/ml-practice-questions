# 1. Predict student exam scores
# Given:
#     hours_studied = [1, 2, 3, 4, 5, 6]
#     exam_scores = [35, 40, 50, 55, 65, 75]
# Train a Linear Regression model to predict exam scores from study hours.
#     Fit the model.
#     Predict the score for 7 study hours.
#     Display the model's coefficient and intercept.
# Concepts: LinearRegression() , .fit() , .predict() , coefficients.

import numpy as np
from sklearn.linear_model import LinearRegression

hours_studied = [1, 2, 3, 4, 5, 6]
exam_scores = [35, 40, 50, 55, 65, 75]

X = np.array(hours_studied).reshape(-1, 1)
y = np.array(exam_scores)

model = LinearRegression()
model.fit(X, y)

predicted_score = model.predict(np.array[[8]])
print(f"Predicted Exam Score For 8 Study Hours: {predicted_score[0].round(2)}")

print(f"Model Coefficient: {model.coef_[0].round(2)}")
print(f"Model Intercept: {model.intercept_.round(2)}")