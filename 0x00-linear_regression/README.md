# 0x00. Linear Regression, Gradient Descent & Normal Equations

> Least squares from scratch: the closed-form solution, the three flavours of gradient descent, and the experiments that show when each one is the right tool.

**3 days** · CS229 Lec 1–2 · Reading: ESL II §2.3.1, §3.1–3.2; FoML §11.3.1

Project 1 of [ml-foundations](../README.md). Everything here is pure NumPy — the point is to write the gradient and the normal equations by hand, verify them against closed-form answers, and watch the learning rate and feature scaling decide whether the thing converges at all.

## What this project covers

The hypothesis is linear in the parameters,

$$h_\theta(x) = \theta^\top x,\qquad \theta \in \mathbb{R}^n,$$

and we fit it by minimising the least-squares cost over $m$ samples:

$$J(\theta) = \frac{1}{2m}\sum_{i=1}^{m}\left(\theta^\top x^{(i)} - y^{(i)}\right)^2 = \frac{1}{2m}\lVert X\theta - y\rVert_2^2 .$$

$J$ is convex and quadratic, so it can be minimised two ways: **solve** $X^\top X\theta = X^\top y$ in one shot, or **descend** the gradient

$$\nabla_\theta J(\theta) = \frac{1}{m}X^\top (X\theta - y)$$

iteratively. This project implements both, plus the per-sample LMS update that gives stochastic gradient descent, and then measures the trade-off between them.

## Learning objectives

- Derive $\nabla_\theta J(\theta)$ for least squares in vector form without looking anything up
- Derive the normal equations and explain why you **solve** rather than invert $X^\top X$
- Explain the difference between batch, stochastic and mini-batch gradient descent, and the trade-offs of each
- Explain why a learning rate that is too large makes gradient descent diverge, and how feature scaling helps
- Show that least squares is the MLE of $\theta$ when $y = \theta^\top x + \epsilon$, $\epsilon \sim \mathcal{N}(0, \sigma^2)$ i.i.d.
- Implement and vectorize all of the above in NumPy with no Python loops over samples (except where SGD requires it)

**Key concepts:** hypothesis $h_\theta(x)=\theta^\top x$ and the cost $J(\theta)$ · batch vs stochastic vs mini-batch gradient descent · learning rate, convergence and divergence · normal equations $X^\top X\theta = X^\top y$ · feature scaling and the intercept term · least squares as maximum likelihood under Gaussian noise

## Requirements

- Python 3.10+ (developed on 3.11), NumPy only — **no** scikit-learn, SciPy, PyTorch, TensorFlow or JAX
- Notebooks may use matplotlib (and pandas for loading data), and are committed **executed**, with outputs visible
- Every file starts with `#!/usr/bin/env python3`, ends with a newline, and has a docstring on every function
- Nothing runs on import: demos go under `if __name__ == "__main__":`
- Vectorized throughout — the only permitted loops over samples are the per-sample update inside SGD and the per-batch loop inside mini-batch GD
- Functions do not modify their inputs (`X`, `y` and any `theta0` passed in come back untouched)

## Files

| File | Task | Contents | Status |
|---|---|---|---|
| [`0-normal_equations.py`](./0-normal_equations.py) | 0 | `normal_equations(X, y)` — closed-form $\theta^\star$ | done |
| `1-cost_gradient.py` | 1 | `mse_cost(X, y, theta)`, `mse_gradient(X, y, theta)` | todo |
| `2-batch_gradient_descent.py` | 2 | `batch_gradient_descent(...)` — full-batch GD with cost history | todo |
| `3-stochastic_gradient_descent.py` | 3 | `stochastic_gradient_descent(...)` — shuffled per-sample LMS | todo |
| `4-feature_scaling.py` | 4 | `standardize(X)`, `add_intercept(X)` | todo |
| `5-convergence.ipynb` | 5 | learning-rate, scaling and batch-vs-SGD experiments | todo |
| `convergence.png` | 5 | cost vs samples processed, batch GD vs SGD | todo |
| `100-minibatch_gradient_descent.py` | 7 (advanced) | `minibatch_gradient_descent(...)` | todo |
| [`written/`](./written) | 6, advanced | derivations and ESL II Chapter 3 exercises | todo |
| `0-main.py` … | — | runnable example per task (see below) | — |

## Setup

```bash
git clone https://github.com/Olagold-hackxx/ml-foundations.git
cd ml-foundations/0x00-linear_regression
python3 -m venv .venv && source .venv/bin/activate
pip install numpy matplotlib pandas jupyter
python3 0-main.py
```

## Tasks

### 0. Normal equations — `0-normal_equations.py`

`normal_equations(X, y)` returns the $\theta^\star$ that minimises $J$, in closed form, for a design matrix `X` of shape `(m, n)` (intercept column included by the caller) and targets `y` of shape `(m,)`.

Use `np.linalg.solve`, `np.linalg.lstsq` or `np.linalg.pinv` — **not** `np.linalg.inv`. Forming the inverse costs more and loses precision; `solve` factorises $X^\top X$ and back-substitutes instead, and `lstsq`/`pinv` go via SVD and still return an answer when $X^\top X$ is singular.

```python
#!/usr/bin/env python3
"""0-main.py"""
import numpy as np
normal_equations = __import__('0-normal_equations').normal_equations

rng = np.random.default_rng(0)
X = np.c_[np.ones(100), rng.normal(size=(100, 2))]
y = X @ np.array([4.0, 3.0, -2.0]) + 0.1 * rng.normal(size=100)

print(normal_equations(X, y).round(2))
```

```
$ python3 0-main.py
[ 3.98  2.99 -1.98]
```

The recovered parameters sit within noise of the true `[4, 3, -2]`.

### 1. Cost and gradient — `1-cost_gradient.py`

Two functions, both fully vectorized, no loops:

- `mse_cost(X, y, theta)` → scalar $J(\theta) = \frac{1}{2m}\lVert X\theta - y\rVert^2$
- `mse_gradient(X, y, theta)` → vector $\frac{1}{m}X^\top (X\theta - y)$, shape `(n,)`

The $\tfrac{1}{2}$ is there so the square cancels when differentiating; the $\tfrac{1}{m}$ keeps both quantities comparable across dataset sizes.

```python
#!/usr/bin/env python3
"""1-main.py — checks the analytic gradient against finite differences"""
import numpy as np
mse_cost = __import__('1-cost_gradient').mse_cost
mse_gradient = __import__('1-cost_gradient').mse_gradient

rng = np.random.default_rng(0)
X = np.c_[np.ones(50), rng.normal(size=(50, 3))]
y = rng.normal(size=50)
theta = rng.normal(size=4)

grad = mse_gradient(X, y, theta)
eps, numeric = 1e-6, np.zeros_like(theta)
for j in range(theta.size):
    step = np.zeros_like(theta)
    step[j] = eps
    numeric[j] = (mse_cost(X, y, theta + step) - mse_cost(X, y, theta - step)) / (2 * eps)

print(np.isscalar(mse_cost(X, y, theta)) or mse_cost(X, y, theta).ndim == 0)
print(grad.shape)
print(np.allclose(grad, numeric, atol=1e-6))
```

```
$ python3 1-main.py
True
(4,)
True
```

Finite differences are the standard check: if the analytic gradient disagrees with a central difference of the cost, one of the two is wrong.

### 2. Batch gradient descent — `2-batch_gradient_descent.py`

`batch_gradient_descent(X, y, alpha=0.01, iterations=1000, theta0=None)` → `(theta, costs)`.

Each iteration applies $\theta := \theta - \alpha\,\nabla_\theta J(\theta)$ over the whole dataset. `theta0` defaults to zeros and is copied, never mutated. `costs` is a `(iterations + 1,)` array: the cost before the first update, then after each one — so the first entry is $J(\theta_0)$ and the curve can be plotted directly.

```python
#!/usr/bin/env python3
"""2-main.py"""
import numpy as np
batch_gradient_descent = __import__('2-batch_gradient_descent').batch_gradient_descent
normal_equations = __import__('0-normal_equations').normal_equations

rng = np.random.default_rng(0)
X = np.c_[np.ones(200), rng.normal(size=(200, 2))]
y = X @ np.array([1.0, -3.0, 2.0]) + 0.05 * rng.normal(size=200)

theta, costs = batch_gradient_descent(X, y, alpha=0.1, iterations=2000)
print(costs.shape)
print(bool(np.all(np.diff(costs) <= 1e-12)))          # monotone for a sane alpha
print(np.allclose(theta, normal_equations(X, y), atol=1e-3))
```

```
$ python3 2-main.py
(2001,)
True
True
```

On a convex quadratic with a small enough step, the cost decreases every iteration and the iterates converge to the closed-form solution. If the cost ever rises, `alpha` is too large.

### 3. Stochastic gradient descent — `3-stochastic_gradient_descent.py`

`stochastic_gradient_descent(X, y, alpha=0.01, epochs=10, seed=0, theta0=None)` → `(theta, costs)`.

Each epoch draws a fresh permutation with `np.random.default_rng(seed).permutation(m)` and applies the LMS update once per sample:

$$\theta_j := \theta_j + \alpha\left(y^{(i)} - h_\theta(x^{(i)})\right)x_j^{(i)}.$$

`costs` has length `epochs + 1` — the full-dataset cost before training and after each epoch, not after each sample. Seeding makes the run reproducible, which is what the tests check.

```python
#!/usr/bin/env python3
"""3-main.py"""
import numpy as np
sgd = __import__('3-stochastic_gradient_descent').stochastic_gradient_descent

rng = np.random.default_rng(0)
X = np.c_[np.ones(500), rng.normal(size=(500, 2))]
y = X @ np.array([0.5, 2.0, -1.0]) + 0.1 * rng.normal(size=500)

theta_a, costs_a = sgd(X, y, alpha=0.01, epochs=20, seed=0)
theta_b, _ = sgd(X, y, alpha=0.01, epochs=20, seed=0)

print(costs_a.shape)
print(bool(costs_a[-1] < costs_a[0]))
print(np.array_equal(theta_a, theta_b))               # same seed, same result
```

```
$ python3 3-main.py
(21,)
True
True
```

SGD makes progress after a single sample instead of a full pass, so it gets close fast; the cost curve is noisy and it hovers around the optimum rather than settling exactly on it.

### 4. Feature scaling and intercept — `4-feature_scaling.py`

- `standardize(X)` → `(X_norm, mu, sigma)`, where `X_norm = (X - mu) / sigma`, using the **population** standard deviation (`ddof=0`). Columns with zero variance get `sigma = 1` so nothing divides by zero. Returning `mu` and `sigma` is the whole point: the same transform has to be reapplied at prediction time.
- `add_intercept(X)` → `X` with a leading column of ones, so the bias rides along as $\theta_0$.

```python
#!/usr/bin/env python3
"""4-main.py"""
import numpy as np
standardize = __import__('4-feature_scaling').standardize
add_intercept = __import__('4-feature_scaling').add_intercept

rng = np.random.default_rng(0)
X = np.c_[rng.normal(5, 2, size=100), rng.normal(0, 100, size=100), np.full(100, 7.0)]

X_norm, mu, sigma = standardize(X)
print(np.allclose(X_norm[:, :2].mean(axis=0), 0.0))
print(np.allclose(X_norm[:, :2].std(axis=0), 1.0))
print(sigma[2])                                       # constant column: left alone
print(add_intercept(X_norm).shape, add_intercept(X_norm)[:, 0].min())
```

```
$ python3 4-main.py
True
True
1.0
(100, 4) 1.0
```

### 5. Convergence experiments — `5-convergence.ipynb`, `convergence.png`

A committed, executed notebook on toy data: `m = 1000`, three features with standard deviations 1, 10 and 100, generated from `np.random.default_rng(0)`. Four parts:

1. **Learning rates.** Batch GD cost curves for at least three values of `alpha` on standardized features, including one large enough to diverge. Plot $J$ against iteration on a log scale.
2. **The stability limit.** The largest stable `alpha` on **unscaled** features, compared against the theoretical bound from $\lambda_{\max}(X^\top X / m)$ — GD on a quadratic converges for $0 < \alpha < 2/\lambda_{\max}$. This is why the unscaled std-100 feature wrecks the step size, and why standardizing fixes it.
3. **Batch vs SGD.** Both plotted as cost against **samples processed** (not iterations), which is the comparison that is actually fair. Saved as `convergence.png`.
4. **Agreement table.** $\theta$ from the normal equations, batch GD and SGD side by side, with wall-clock times, so the accuracy-for-time trade is visible in numbers.

```bash
jupyter nbconvert --to notebook --execute --inplace 5-convergence.ipynb
```

### 6. Derivation: normal equations and the probabilistic view — `written/0-derivations.pdf`

Two pages maximum, Markdown with LaTeX (or `.tex`/`.pdf`), covering:

- the gradient of $J$ in vector form, derived step by step
- the normal equations, when $\theta^\star$ is unique, and why $J$ is convex
- least squares as the MLE under i.i.d. Gaussian noise — and whether the answer depends on $\sigma^2$
- the per-iteration cost of each method: $O(mn^2 + n^3)$ to solve the normal equations once, $O(mn)$ per batch-GD iteration, $O(n)$ per SGD update

### 7. Mini-batch gradient descent (advanced) — `100-minibatch_gradient_descent.py`

`minibatch_gradient_descent(X, y, alpha=0.01, epochs=10, batch_size=32, seed=0, theta0=None)` → `(theta, costs)`.

Shuffle once per epoch, then step on each slice of `batch_size` samples. The two limits are the test: with `batch_size >= m` it must reproduce batch GD exactly, and with `batch_size = 1` it must reproduce SGD exactly.

```python
#!/usr/bin/env python3
"""100-main.py"""
import numpy as np
mbgd = __import__('100-minibatch_gradient_descent').minibatch_gradient_descent
bgd = __import__('2-batch_gradient_descent').batch_gradient_descent
sgd = __import__('3-stochastic_gradient_descent').stochastic_gradient_descent

rng = np.random.default_rng(0)
X = np.c_[np.ones(128), rng.normal(size=(128, 2))]
y = X @ np.array([1.0, 2.0, 3.0]) + 0.1 * rng.normal(size=128)

t_full, _ = mbgd(X, y, alpha=0.05, epochs=5, batch_size=128, seed=0)
t_batch, _ = bgd(X, y, alpha=0.05, iterations=5)
t_one, _ = mbgd(X, y, alpha=0.01, epochs=3, batch_size=1, seed=0)
t_sgd, _ = sgd(X, y, alpha=0.01, epochs=3, seed=0)

print(np.allclose(t_full, t_batch))
print(np.allclose(t_one, t_sgd))
```

```
$ python3 100-main.py
True
True
```

### Advanced written — `written/book_exercises.pdf`

Selected exercises from ESL II Chapter 3.

## How it is verified

- 12 automated Python tests, against reference implementations and closed-form answers
- Gradients checked by central finite differences; iterative solvers checked against `normal_equations`
- The notebook is graded on its committed outputs, so it has to be executed before it is pushed

Run a single task's example directly:

```bash
python3 0-main.py          # or 1-main.py, 2-main.py, …
```

## Resources

- [CS229 main lecture notes — Part I](https://cs229.stanford.edu/main_notes.pdf) — linear regression, LMS, normal equations, probabilistic interpretation
- [Dive into Deep Learning — 3.1 Linear Regression](https://d2l.ai/chapter_linear-regression/linear-regression.html)
- [The Matrix Cookbook](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf) — matrix calculus identities
- [`numpy.linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) · [`numpy.linalg.solve`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html)
- ESL II §2.3.1, §3.1–3.2 · FoML §11.3.1

## Author

**Abdulqoyyum Aileru** — [@Olagold-hackxx](https://github.com/Olagold-hackxx)
