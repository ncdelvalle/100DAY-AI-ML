import numpy as np

def f(x):        # lopsided bowl, minimum at (3, -1)
    return (x[0] - 3) ** 2 + 10 * (x[1] + 1) ** 2

def grad_f(x):   # analytic gradient
    return np.array([2 * (x[0] - 3), 20 * (x[1] + 1)])

def numerical_grad(f, x, h=1e-5):
    x = x.astype(float)
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g

def gradient_descent(grad, x0, lr, steps):
    xs = [np.asarray(x0, dtype=float)]
    for _ in range(steps):
        xs.append(xs[-1] - lr * grad(xs[-1]))
    return np.array(xs)

# ---- tests ----
x = np.array([0.5, 2.0])
assert np.allclose(numerical_grad(f, x), grad_f(x), atol=1e-4)
path = gradient_descent(grad_f, np.array([0.0, 0.0]), lr=0.04, steps=300)
assert path.shape == (301, 2)
assert np.allclose(path[-1], [3, -1], atol=1e-3)
bad = gradient_descent(grad_f, np.array([0.0, 0.0]), lr=0.11, steps=50)
assert abs(bad[-1, 1]) > 1e3, "lr=0.11 should blow up along the steep axis"
print("✅ all tests passed")