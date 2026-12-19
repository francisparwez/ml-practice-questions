# 5. Investigate the effect of outliers
# Train a Linear Regression model using a dataset of study hours and exam scores. Add an unusually high score to one observation.

#     Train models before and after adding the outlier.
#     Compare their coefficients and predictions.
#     Explain how the outlier changes the fitted line.
# Concepts:
#         Outliers,
#         model sensitivity,
#         regression visualization.


import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Original dataset
hours_studied = [1, 2, 3, 4, 5, 6]
exam_scores = [35, 40, 50, 55, 65, 75]

X = np.array(hours_studied).reshape(-1, 1)
y = np.array(exam_scores)

# 2. Train Linear Regression model before adding the outlier
model = LinearRegression()
model.fit(X, y)

predicted_score = model.predict([[7]])[0]

print("BEFORE ADDING THE OUTLIER")
print("-" * 40)
print(f"Coefficient: {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")
print(f"Predicted score for 7 study hours: {predicted_score:.2f}")


# 3. Add an unusually high exam score
hours_with_outlier = hours_studied + [7]
scores_with_outlier = exam_scores + [150]

X_with_outlier = np.array(hours_with_outlier).reshape(-1, 1)
y_with_outlier = np.array(scores_with_outlier)

# 4. Train Linear Regression model after adding the outlier
model_with_outlier = LinearRegression()
model_with_outlier.fit(X_with_outlier, y_with_outlier)

predicted_score_with_outlier = model_with_outlier.predict([[7]])[0]

print("\nAFTER ADDING THE OUTLIER")
print("-" * 40)
print(f"Coefficient: {model_with_outlier.coef_[0]:.2f}")
print(f"Intercept: {model_with_outlier.intercept_:.2f}")
print(
    f"Predicted score for 7 study hours: "
    f"{predicted_score_with_outlier:.2f}"
)


# 5. Compare both models
print("\nMODEL COMPARISON")
print("-" * 65)
print(f"{'Metric':<25}{'Before Outlier':<20}{'After Outlier'}")
print("-" * 65)

print(
    f"{'Coefficient':<25}"
    f"{model.coef_[0]:<20.2f}"
    f"{model_with_outlier.coef_[0]:.2f}"
)

print(
    f"{'Intercept':<25}"
    f"{model.intercept_:<20.2f}"
    f"{model_with_outlier.intercept_:.2f}"
)

print(
    f"{'Prediction (7 hours)':<25}"
    f"{predicted_score:<20.2f}"
    f"{predicted_score_with_outlier:.2f}"
)

print("-" * 65)


# 6. Calculate changes caused by the outlier
coefficient_change = model_with_outlier.coef_[0] - model.coef_[0]
prediction_change = predicted_score_with_outlier - predicted_score

print("\nEFFECT OF THE OUTLIER")
print("-" * 40)
print(f"Coefficient change: {coefficient_change:+.2f}")
print(f"Prediction change: {prediction_change:+.2f}")


# 7. Visualise both regression lines
plt.figure(figsize=(10, 6))

# Original observations
plt.scatter(
    X,
    y,
    color="blue",
    label="Original observations",
    s=70
)

# Highlight the outlier
plt.scatter(
    X_with_outlier[-1],
    y_with_outlier[-1],
    color="red",
    marker="X",
    label="Outlier (7 hours, 150 score)",
    s=150
)

# Generate points for smooth regression lines
X_plot = np.linspace(1, 7, 100).reshape(-1, 1)

# Regression line before adding the outlier
plt.plot(
    X_plot,
    model.predict(X_plot),
    color="green",
    label="Regression line before outlier",
    linewidth=2
)

# Regression line after adding the outlier
plt.plot(
    X_plot,
    model_with_outlier.predict(X_plot),
    color="orange",
    label="Regression line after outlier",
    linewidth=2
)

plt.xlabel("Hours Studied")
plt.ylabel("Exam Scores")
plt.title("Effect of an Outlier on Linear Regression")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

