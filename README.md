# LinearRegressionStatisticalView

Simple Linear Regression implementation with statistical diagnostics, confidence intervals, F-test, R², and predictor comparison.
## Features

- Estimate regression coefficients (β0, β1)
- Calculate:
  - R²
  - Correlation coefficient (r)
  - F-statistic
  - F-critical value
  - Confidence Intervals
  - Degrees of Freedom
- Compare two predictors using F-statistic

## Installation

```bash
pip install numpy scipy
```

## Example

```python
from linear_regression_statistical_view import LinearRegressionStatisticalView

X = [1,2,3,4,5]
y = [2,4,5,4,5]

model = LinearRegressionStatisticalView()
model.fit(X, y)

print(model.summary())
```

## Output

```python
{
    "f_stat": ...,
    "r_squared": ...,
    "r": ...,
    ...
}
```

## Requirements

- NumPy
- SciPy

## Author

Mo'men Osama
