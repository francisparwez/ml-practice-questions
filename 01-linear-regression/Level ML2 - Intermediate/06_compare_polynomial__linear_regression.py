# 6. Compare polynomial and linear regression
#     Generate data with a curved relationship between advertising expenditure and sales.
#     Train a Linear Regression model.
#     Transform the input features using PolynomialFeatures .
#     Compare the two models' predictions and \(R^2\) scores.
# Concepts:
#     Polynomial features
#     underfitting
#     model evaluation.

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures

# 1. Generate synthetic data with a curved (non-linear) relationship
np.random.seed(42)
# Advertising expenditure ($1000s) - sorted for clean plotting
ad_spend = np.sort(np.random.uniform(1, 20, size=50)).reshape(-1, 1)

# True relationship: diminishing returns (curved), plus random noise
# Formula: sales = 10 + 4*ad_spend - 0.15*(ad_spend^2) + noise
sales = (
    10
    + 4 * ad_spend.flatten()
    - 0.15 * (ad_spend.flatten() ** 2)
    + np.random.normal(0, 1.5, size=50)
)

# 2. Train a standard Linear Regression model
linear_model = LinearRegression()
linear_model.fit(ad_spend, sales)
linear_preds = linear_model.predict(ad_spend)

# 3. Transform features using PolynomialFeatures and train a Polynomial model
poly = PolynomialFeatures(degree=2)
ad_spend_poly = poly.fit_transform(ad_spend)  # Creates [1, x, x^2]

poly_model = LinearRegression()
poly_model.fit(ad_spend_poly, sales)
poly_preds = poly_model.predict(ad_spend_poly)

# 4. Compare R^2 scores
r2_linear = r2_score(sales, linear_preds)
r2_poly = r2_score(sales, poly_preds)

print(f"Linear Regression R² Score:     {r2_linear:.4f}")
print(f"Polynomial Regression R² Score: {r2_poly:.4f}")

# 5. Visualize the comparison
plt.figure(figsize=(8, 5))
plt.scatter(ad_spend, sales, color="gray", alpha=0.7, label="Actual Data")
plt.plot(
    ad_spend,
    linear_preds,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Linear Fit (R² = {r2_linear:.2f})",
)
plt.plot(
    ad_spend,
    poly_preds,
    color="blue",
    linewidth=2,
    label=f"Polynomial Fit (R² = {r2_poly:.2f})",
)

plt.title("Advertising Expenditure vs. Sales: Linear vs. Polynomial Regression")
plt.xlabel("Advertising Expenditure ($1000s)")
plt.ylabel("Sales ($1000s)")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.show()
