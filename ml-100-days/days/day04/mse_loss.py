import numpy as np

def linear_forward(X, W, b):
    return X @ W + b

def mse_loss(y_pred, y):
    y_pred, y = np.ravel(y_pred), np.ravel(y)
    assert y_pred.shape == y.shape, f"shape mismatch: {y_pred.shape} vs {y.shape}"
    return np.mean((y_pred - y) ** 2)

def count_params(sizes):
    return sum(d_in * d_out + d_out for d_in, d_out in zip(sizes[:-1], sizes[1:]))

# ---- tests ----
rng = np.random.default_rng(1)
X, W, b = rng.normal(size=(32, 10)), rng.normal(size=(10, 4)), rng.normal(size=4)
assert linear_forward(X, W, b).shape == (32, 4)
assert np.allclose(linear_forward(X, W, b)[5], X[5] @ W + b)
y = np.array([1.0, 2.0, 3.0])
assert np.isclose(mse_loss(y.reshape(-1, 1), y), 0.0)        # the (n, 1) vs (n,) trap
assert np.isclose(mse_loss(np.array([1.0, 2.0, 5.0]), y), 4 / 3)
assert count_params([784, 128, 10]) == 101_770
assert count_params([3, 1]) == 4
print("✅ all tests passed")