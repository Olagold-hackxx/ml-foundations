# ML Foundations

> Classical machine learning implemented from scratch in NumPy, from least squares to value iteration.

This repository is Phase 1 of my Applied ML track. It follows Stanford **CS229** (Machine Learning) and **CS221** (AI: Principles and Techniques), with chapter readings from *The Elements of Statistical Learning* (ESL II), *Foundations of Machine Learning* (FoML, 2nd ed.) and *Understanding Machine Learning* (SSBD).

Every algorithm here is written by hand in NumPy: no scikit-learn, no SciPy optimisers, no autograd. Each one is checked against a reference implementation or a closed-form answer, then used on a real dataset with a target metric it has to hit. The point is to know exactly what every line of a classical model does before handing that work to a library.

## At a glance

| | |
|---|---|
| Track | Applied ML — Phase 1 — Foundations |
| Projects | 10, about 29 days of work |
| Tasks | 87 (65 code, 22 written; 20 advanced) |
| Verification | 81 automated tests, 22 metric targets |
| Courses | CS229 Machine Learning (Andrew Ng, 2018), CS221 Artificial Intelligence: Principles & Techniques |
| Textbooks | *The Elements of Statistical Learning (2nd ed., 12th printing)* (Hastie, Tibshirani & Friedman); *Foundations of Machine Learning (2nd ed.)* (Mohri, Rostamizadeh & Talwalkar); *Understanding Machine Learning: From Theory to Algorithms* (Shalev-Shwartz & Ben-David) |

## By the end of this repository I will be able to

- Derive and implement linear and logistic regression, GLMs, Gaussian discriminant analysis and Naive Bayes, including Newton's method and the normal equations
- Implement a soft-margin SVM with the SMO algorithm and kernels, and explain the dual
- Diagnose bias and variance with learning curves and fix models with regularisation and validation
- Build decision trees, bagging, random forests and gradient boosting from first principles
- Write backpropagation for a multilayer perceptron in pure NumPy and verify it with gradient checking
- Implement k-means, EM for Gaussian mixtures and PCA, and value iteration for MDPs
- Take three classical models through a full Kaggle-style pipeline with honest evaluation

## Projects

| Directory | Project | Days | Lectures | Tasks | Status |
|---|---|---|---|---|---|
| [`0x00-linear_regression`](./0x00-linear_regression) | [Linear Regression, Gradient Descent & Normal Equations](#0x00-linear_regression--linear-regression-gradient-descent--normal-equations) | 3 | CS229 Lec 1–2 | 7 + 2 advanced | todo |
| [`0x01-logistic_regression`](./0x01-logistic_regression) | [Logistic Regression & Newton's Method](#0x01-logistic_regression--logistic-regression--newtons-method) | 3 | CS229 Lec 3–4 | 7 + 2 advanced | todo |
| [`0x02-generative_learning`](./0x02-generative_learning) | [GLMs, Generative Learning & Naive Bayes](#0x02-generative_learning--glms-generative-learning--naive-bayes) | 3 | CS229 Lec 5–6; CS221 Lec 1 | 7 + 2 advanced | todo |
| [`0x03-svm`](./0x03-svm) | [Kernels & Support Vector Machines (SMO)](#0x03-svm--kernels--support-vector-machines-smo) | 4 | CS229 Lec 7–8 | 6 + 3 advanced | todo |
| [`0x04-bias_variance`](./0x04-bias_variance) | [Bias/Variance, Regularization & ML Debugging](#0x04-bias_variance--biasvariance-regularization--ml-debugging) | 2 | CS229 Lec 9–10 | 6 + 2 advanced | todo |
| [`0x05-trees_ensembles`](./0x05-trees_ensembles) | [Decision Trees & Ensembles](#0x05-trees_ensembles--decision-trees--ensembles) | 2 | CS229 Lec 11–12 | 6 + 2 advanced | todo |
| [`0x06-mlp_numpy`](./0x06-mlp_numpy) | [Neural Networks & Backprop in NumPy](#0x06-mlp_numpy--neural-networks--backprop-in-numpy) | 3 | CS229 Lec 11–13 | 8 + 2 advanced | todo |
| [`0x07-unsupervised`](./0x07-unsupervised) | [Unsupervised Learning: k-means, EM & PCA](#0x07-unsupervised--unsupervised-learning-k-means-em--pca) | 3 | CS229 Lec 14–15; CS221 Unsupervised learning / k-means lecture | 6 + 2 advanced | todo |
| [`0x08-mdp_value_iteration`](./0x08-mdp_value_iteration) | [Search, MDPs & Value Iteration](#0x08-mdp_value_iteration--search-mdps--value-iteration) | 3 | CS221 Search I–II, MDPs I–II; CS229 Lec 16–18 | 7 + 2 advanced | todo |
| [`0x09-classical_miniproject`](./0x09-classical_miniproject) | [Phase 1 Mini-project: Three Classical Models on a Kaggle Dataset](#0x09-classical_miniproject--phase-1-mini-project-three-classical-models-on-a-kaggle-dataset) | 3 | CS229 Lec 9–10 (revisit) | 7 + 1 advanced | todo |

Status moves from `todo` to `in progress` to `done` as each project is submitted and passes its checks.

## Repository layout

```
ml-foundations/
├── README.md
├── 0x00-linear_regression/
│   ├── README.md
│   ├── 0-normal_equations.py
│   ├── 1-cost_gradient.py
│   ├── 2-batch_gradient_descent.py
│   ├── 3-stochastic_gradient_descent.py
│   ├── 4-feature_scaling.py
│   ├── 5-convergence.ipynb
│   └── … 4 more
├── 0x01-logistic_regression/
│   ├── README.md
│   ├── 0-sigmoid.py
│   ├── 1-logistic_cost.py
│   ├── 2-logistic_gd.py
│   ├── 3-newton.py
│   ├── 4-predict.py
│   ├── 5-mnist_01.ipynb
│   └── … 5 more
├── 0x02-generative_learning/
│   ├── README.md
│   ├── 0-softmax_regression.py
│   ├── 1-poisson_regression.py
│   ├── 2-gda.py
│   ├── 3-naive_bayes.py
│   ├── 4-spam_filter.ipynb
│   ├── results.json
│   └── … 5 more
├── 0x03-svm/
│   ├── README.md
│   ├── 0-kernels.py
│   ├── 1-svm_primal.py
│   ├── 2-smo.py
│   ├── 3-svm_predict.py
│   ├── 4-decision_boundaries.ipynb
│   ├── boundaries.png
│   └── … 5 more
├── 0x04-bias_variance/
│   ├── README.md
│   ├── 0-ridge.py
│   ├── 1-polynomial_features.py
│   ├── 2-kfold.py
│   ├── 3-learning_curves.py
│   ├── 4-bias_variance.ipynb
│   ├── results.json
│   └── … 3 more
├── 0x05-trees_ensembles/
│   ├── README.md
│   ├── 0-gini.py
│   ├── 1-decision_tree.py
│   ├── 2-random_forest.py
│   ├── 3-adaboost.py
│   ├── 4-ensembles.ipynb
│   ├── results.json
│   └── … 3 more
├── 0x06-mlp_numpy/
│   ├── README.md
│   ├── 0-activations.py
│   ├── 1-init.py
│   ├── 2-forward.py
│   ├── 3-backward.py
│   ├── 4-gradient_check.py
│   ├── 5-train.py
│   └── … 6 more
├── 0x07-unsupervised/
│   ├── README.md
│   ├── 0-kmeans.py
│   ├── 1-kmeans_plus_plus.py
│   ├── 2-gmm_em.py
│   ├── 3-pca.py
│   ├── 4-mnist_unsupervised.ipynb
│   ├── results.json
│   └── … 5 more
├── 0x08-mdp_value_iteration/
│   ├── README.md
│   ├── 0-ucs.py
│   ├── 1-astar.py
│   ├── 2-gridworld.py
│   ├── 3-value_iteration.py
│   ├── 4-policy_iteration.py
│   ├── 5-gridworld.ipynb
│   └── … 5 more
└── 0x09-classical_miniproject/
    ├── README.md
    ├── 0-eda.ipynb
    ├── 1-features.py
    ├── 2-models.py
    ├── 3-evaluate.ipynb
    ├── results.json
    ├── cv_scores.png
    └── … 3 more
```

## Conventions

- Python 3.10+. Every file starts with `#!/usr/bin/env python3`, ends with a newline, and has a docstring on every function. Nothing runs on import; demos live under `if __name__ == "__main__":`.
- Each task ships a `N-main.py` style example in its project README, so any function can be run on its own.
- Training scripts write their final metrics and configuration to `results.json` in the project directory; notebooks are committed executed, with outputs visible.
- Written answers live in `written/` as Markdown with LaTeX.
- Every project directory has its own `README.md`: what it contains, one line per file, and how to run it.

## Setup

```bash
git clone https://github.com/Olagold-hackxx/ml-foundations.git
cd ml-foundations
python3 -m venv .venv && source .venv/bin/activate
pip install numpy matplotlib pandas jupyter
cd 0x00-linear_regression   # each project README shows how to run its examples
```

## Project details

### 0x00-linear_regression — Linear Regression, Gradient Descent & Normal Equations

**3 days** · CS229 Lec 1–2 · Reading: ESL II §2.3.1, §3.1–3.2; FoML §11.3.1

**Covers:** Intro; linear regression, LMS, batch & stochastic gradient descent, normal equations.

**What gets built**

| Task | Type | Deliverables |
|---|---|---|
| 0. Normal equations | mandatory · code | `0-normal_equations.py` |
| 1. Cost and gradient | mandatory · code | `1-cost_gradient.py` |
| 2. Batch gradient descent | mandatory · code | `2-batch_gradient_descent.py` |
| 3. Stochastic gradient descent | mandatory · code | `3-stochastic_gradient_descent.py` |
| 4. Feature scaling and intercept | mandatory · code | `4-feature_scaling.py` |
| 5. Convergence experiments | mandatory · code | `5-convergence.ipynb`, `convergence.png` |
| 6. Derivation: normal equations and the probabilistic view | mandatory · written | `written/0-derivations.pdf` |
| 7. Mini-batch gradient descent | advanced · code | `100-minibatch_gradient_descent.py` |
| Textbook exercises: ESL II Chapter 3 | advanced · written | `written/book_exercises.pdf` |

**Targets it has to hit**

- 12 automated Python tests against reference implementations and closed-form answers

**What I will be able to do**

- Derive $\nabla_\theta J(\theta)$ for least squares in vector form without looking anything up
- Derive the normal equations and explain why you should solve rather than invert $X^\top X$
- Explain the difference between batch, stochastic and mini-batch gradient descent and the trade-offs of each
- Explain why a learning rate that is too large makes gradient descent diverge, and how feature scaling helps
- Show that least squares is the MLE of $\theta$ when $y = \theta^\top x + \epsilon$, $\epsilon \sim \mathcal N(0,\sigma^2)$
- Implement and vectorize all of the above in NumPy with no loops over samples (except where SGD requires it)

**Key concepts:** Hypothesis $h_\theta(x)=\theta^\top x$ and the least-squares cost $J(\theta)$ · Batch vs stochastic vs mini-batch gradient descent · Learning rate, convergence and divergence · Normal equations $X^\top X\theta = X^\top y$ · Feature scaling and the intercept term · Least squares as maximum likelihood under Gaussian noise

<details><summary>Rules and resources</summary>

Rules:

- Implementation files (`*.py`): Python 3.10+, NumPy only — no scikit-learn, SciPy, PyTorch, TensorFlow or JAX
- Notebooks may use matplotlib (and pandas for loading data); they must be committed **executed** (outputs visible)
- Every function has a docstring; no code runs on import (put demos under `if __name__ == "__main__":`)
- Vectorize: no Python loops over samples, except the per-sample update inside SGD / mini-batch loops

Resources:

- [CS229 main lecture notes — Part I (linear regression, LMS, normal equations, probabilistic interpretation)](https://cs229.stanford.edu/main_notes.pdf)
- [Dive into Deep Learning — 3.1 Linear Regression](https://d2l.ai/chapter_linear-regression/linear-regression.html)
- [The Matrix Cookbook (matrix calculus identities)](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf)
- [NumPy — numpy.linalg.lstsq](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html)

</details>

### 0x01-logistic_regression — Logistic Regression & Newton's Method

**3 days** · CS229 Lec 3–4 · Reading: ESL II §4.4–4.4.1; SSBD §9.3

**Covers:** Locally weighted regression, logistic regression, Newton's method, perceptron, intro to GLMs.

**What gets built**

| Task | Type | Deliverables |
|---|---|---|
| 0. Stable sigmoid | mandatory · code | `0-sigmoid.py` |
| 1. Cross-entropy cost and gradient | mandatory · code | `1-logistic_cost.py` |
| 2. Gradient descent for logistic regression | mandatory · code | `2-logistic_gd.py` |
| 3. Newton's method | mandatory · code | `3-newton.py` |
| 4. Predictions and accuracy | mandatory · code | `4-predict.py` |
| 5. MNIST 0-vs-1: GD vs Newton | mandatory · code | `5-mnist_01.ipynb`, `results.json`, `gd_vs_newton.png` |
| 6. Derivation & report: GD vs Newton | mandatory · written | `written/1-gd_vs_newton.pdf` |
| 7. Locally weighted linear regression | advanced · code | `100-locally_weighted.py` |
| Textbook exercises: ESL II Chapter 4 | advanced · written | `written/book_exercises.pdf` |

**Targets it has to hit**

- 11 automated Python tests against reference implementations and closed-form answers
- `gd_test_accuracy` ≥ 0.99 (MNIST 0-vs-1: GD vs Newton), read from `results.json`
- `newton_test_accuracy` ≥ 0.99 (MNIST 0-vs-1: GD vs Newton), read from `results.json`
- `newton_iterations` ≤ 25 (MNIST 0-vs-1: GD vs Newton), read from `results.json`

**What I will be able to do**

- Derive the gradient and Hessian of the logistic negative log-likelihood
- Explain why the logistic loss is convex and what goes wrong on linearly separable data
- Compare gradient descent and Newton's method: cost per iteration, number of iterations, convergence rate
- Implement a numerically stable sigmoid and cross-entropy that never overflow
- Explain the difference between parametric and non-parametric learning using LWR as the example
- Train and evaluate a binary classifier on real image data (MNIST 0 vs 1)

**Key concepts:** Sigmoid and the Bernoulli likelihood · Cross-entropy / negative log-likelihood and its gradient · Convexity of logistic loss (PSD Hessian) · Newton's method and quadratic convergence · Numerical stability (log-sum-exp, overflow) · Locally weighted regression (non-parametric)

<details><summary>Rules and resources</summary>

Rules:

- Implementation files (`*.py`): Python 3.10+, NumPy only — no scikit-learn, SciPy, PyTorch, TensorFlow or JAX
- Notebooks may use matplotlib (and pandas for loading data); they must be committed **executed** (outputs visible)
- Every function has a docstring; no code runs on import (put demos under `if __name__ == "__main__":`)
- Labels are `0/1` integers or floats, shape `(m,)`; `X` already contains an intercept column when one is wanted

Resources:

- [CS229 main lecture notes — Part II (classification and logistic regression, Newton's method)](https://cs229.stanford.edu/main_notes.pdf)
- [MNIST on OpenML (mnist_784) — data source for the 0-vs-1 experiment](https://www.openml.org/d/554)
- [Boyd & Vandenberghe, Convex Optimization — `9.5 Newton's method (free PDF)](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)
- [NumPy — numpy.logaddexp (stable log(1 + e^z))](https://numpy.org/doc/stable/reference/generated/numpy.logaddexp.html)

</details>

### 0x02-generative_learning — GLMs, Generative Learning & Naive Bayes

**3 days** · CS229 Lec 5–6; CS221 Lec 1 · Reading: ESL II §4.3, §4.4.5, §6.6.3; SSBD Ch 24.1–24.3

**Covers:** Exponential family & GLMs (softmax, Poisson), GDA, Naive Bayes, Laplace smoothing, event models for text; Overview: modeling – inference – learning paradigm.

**What gets built**

| Task | Type | Deliverables |
|---|---|---|
| 0. Softmax regression (multiclass GLM) | mandatory · code | `0-softmax_regression.py` |
| 1. Poisson regression | mandatory · code | `1-poisson_regression.py` |
| 2. Gaussian Discriminant Analysis | mandatory · code | `2-gda.py` |
| 3. Multinomial Naive Bayes with Laplace smoothing | mandatory · code | `3-naive_bayes.py` |
| 4. Spam filter on SMS Spam Collection | mandatory · code | `4-spam_filter.ipynb`, `results.json` |
| 5. Derivations: exponential family and the GDA posterior | mandatory · written | `written/0-glm_gda_derivations.pdf` |
| 6. One-page note: discriminative vs generative | mandatory · written | `written/1-discriminative_vs_generative.md` |
| 7. Learning curves: GDA vs logistic regression | advanced · code | `100-gda_vs_logreg.ipynb`, `gda_vs_logreg.png` |
| Textbook exercises: ESL II Chapter 4 | advanced · written | `written/book_exercises.pdf` |

**Targets it has to hit**

- 8 automated Python tests against reference implementations and closed-form answers
- `test_accuracy` ≥ 0.96 (Spam filter on SMS Spam Collection), read from `results.json`
- `spam_recall` ≥ 0.85 (Spam filter on SMS Spam Collection), read from `results.json`

**What I will be able to do**

- Write the Bernoulli, Gaussian, Poisson and categorical distributions in exponential-family form
- Derive softmax regression and Poisson regression as GLMs and state their gradients
- Derive the GDA maximum-likelihood estimates and show that its posterior $p(y=1\mid x)$ is a logistic function
- Explain the Naive Bayes conditional-independence assumption and why Laplace smoothing is needed
- Argue when a generative model beats a discriminative one and vice versa
- Build a working spam filter from raw text with your own Naive Bayes

**Key concepts:** Exponential family, natural parameter, canonical link · GLM construction: softmax and Poisson regression · Discriminative $p(y\mid x)$ vs generative $p(x\mid y)p(y)$ models · Gaussian Discriminant Analysis and its logistic posterior · Naive Bayes (multinomial event model) and Laplace smoothing · Working in log-space to avoid underflow

<details><summary>Rules and resources</summary>

Rules:

- Implementation files (`*.py`): Python 3.10+, NumPy only — no scikit-learn, SciPy, PyTorch, TensorFlow or JAX
- Notebooks may use matplotlib (and pandas for loading data); they must be committed **executed** (outputs visible)
- Every function has a docstring; no code runs on import (put demos under `if __name__ == "__main__":`)

Resources:

- [CS229 main lecture notes — Part III (GLMs) and Part IV (generative learning algorithms)](https://cs229.stanford.edu/main_notes.pdf)
- [SMS Spam Collection (UCI Machine Learning Repository)](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- [Dive into Deep Learning — 4.1 Softmax Regression](https://d2l.ai/chapter_linear-classification/softmax-regression.html)
- [Bishop, Pattern Recognition and Machine Learning — `4.2 Probabilistic generative models (free PDF)](https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf)
- [CS221 course site](https://stanford-cs221.github.io/autumn2023/)

</details>

### 0x03-svm — Kernels & Support Vector Machines (SMO)

**4 days** · CS229 Lec 7–8 · Reading: ESL II §4.5, §12.1–12.3; FoML Ch 5–6; SSBD Ch 15–16

**Covers:** Optimal margin classifiers, Lagrange duality & KKT, kernels, soft margin, SMO.

**What gets built**

| Task | Type | Deliverables |
|---|---|---|
| 0. Kernel functions | mandatory · code | `0-kernels.py` |
| 1. Primal soft-margin SVM with subgradient descent | mandatory · code | `1-svm_primal.py` |
| 2. Simplified SMO | mandatory · code | `2-smo.py` |
| 3. Decision function, predictions and w | mandatory · code | `3-svm_predict.py` |
| 4. Decision boundaries: linear vs RBF | mandatory · code | `4-decision_boundaries.ipynb`, `boundaries.png`, `results.json` |
| 5. Derivation: the SVM dual and the SMO update | mandatory · written | `written/0-svm_dual_smo.pdf` |
| 6. Kernel ridge regression | advanced · code | `100-kernel_ridge.py` |
| 7. Proof: building valid kernels | advanced · written | `written/100-kernel_validity.pdf` |
| Textbook exercises: FoML Chapter 5 | advanced · written | `written/book_exercises.pdf` |

**Targets it has to hit**

- 8 automated Python tests against reference implementations and closed-form answers
- `rbf_circles_test_accuracy` ≥ 0.95 (Decision boundaries: linear vs RBF), read from `results.json`
- `linear_blobs_test_accuracy` ≥ 0.85 (Decision boundaries: linear vs RBF), read from `results.json`

**What I will be able to do**

- Derive the SVM dual from the primal using the Lagrangian and KKT conditions
- Explain why only support vectors have $\alpha_i > 0$ and how $b$ is recovered
- Explain the kernel trick and check whether a function is a valid kernel
- Implement the simplified SMO algorithm and verify the KKT conditions on its output
- Explain the effect of $C$ and the RBF bandwidth $\gamma$ on the decision boundary
- Relate the soft-margin SVM to L2-regularized hinge loss

**Key concepts:** Functional vs geometric margin · Lagrangian duality, KKT conditions, complementary slackness · Support vectors · Kernel trick and Mercer's condition (PSD Gram matrices) · Soft margin and the box constraint $0\le\alpha_i\le C$ · SMO: coordinate ascent on pairs of dual variables · Hinge loss view of the soft-margin SVM

<details><summary>Rules and resources</summary>

Rules:

- Implementation files (`*.py`): Python 3.10+, NumPy only — no scikit-learn, SciPy, PyTorch, TensorFlow or JAX
- Notebooks may use matplotlib (and pandas for loading data); they must be committed **executed** (outputs visible)
- Every function has a docstring; no code runs on import (put demos under `if __name__ == "__main__":`)
- Labels for SVM code are `-1/+1` floats, shape `(m,)`

Resources:

- [CS229 main lecture notes — Part VI (kernel methods) and Part VII (SVMs, duality, SMO)](https://cs229.stanford.edu/main_notes.pdf)
- [CS229 handout: The Simplified SMO Algorithm](https://cs229.stanford.edu/materials/smo.pdf)
- [Platt (1998), Sequential Minimal Optimization](https://www.microsoft.com/en-us/research/publication/sequential-minimal-optimization-a-fast-algorithm-for-training-support-vector-machines/)
- [Boyd & Vandenberghe, Convex Optimization — Ch. 5 Duality (free PDF)](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)

</details>

### 0x04-bias_variance — Bias/Variance, Regularization & ML Debugging

**2 days** · CS229 Lec 9–10 · Reading: ESL II §2.9, §3.4, §7.1–7.3, §7.10; FoML Ch 4; SSBD Ch 5, 11

**Covers:** Bias/variance, regularization, model selection, cross-validation, advice for applying ML.

**What gets built**

| Task | Type | Deliverables |
|---|---|---|
| 0. Ridge regression (closed form) | mandatory · code | `0-ridge.py` |
| 1. Polynomial features | mandatory · code | `1-polynomial_features.py` |
| 2. k-fold cross-validation | mandatory · code | `2-kfold.py` |
| 3. Learning curves | mandatory · code | `3-learning_curves.py` |
| 4. Bias/variance experiment | mandatory · code | `4-bias_variance.ipynb`, `results.json` |
| 5. ML debugging checklist (Machine Learning Yearning ch. 1–20) | mandatory · written | `written/0-debugging_checklist.md` |
| 6. Monte-Carlo bias–variance decomposition | advanced · code | `100-bias_variance_decomposition.py` |
| Textbook exercises: ESL II Chapter 7 | advanced · written | `written/book_exercises.pdf` |

**Targets it has to hit**

- 8 automated Python tests against reference implementations and closed-form answers
- `test_mse` ≤ 0.13 (Bias/variance experiment), read from `results.json`
- `best_degree` ≥ 3 (Bias/variance experiment), read from `results.json`

**What I will be able to do**

- Derive $E[(y-\hat f(x))^2] = \text{bias}^2 + \text{variance} + \sigma^2$
- Read a learning curve and say whether more data, more features or more regularization will help
- Derive ridge regression in closed form and explain why the intercept is not penalized
- Implement k-fold cross-validation correctly (no leakage between folds)
- Set up dev/test sets and a single-number metric following Machine Learning Yearning
- Run an error analysis and prioritize the next experiment

**Key concepts:** Bias–variance decomposition of expected squared error · Under- vs over-fitting; model capacity · Ridge (L2) regularization and its closed form · Hold-out validation and k-fold cross-validation · Learning curves as a diagnostic · Avoidable bias, variance and the dev/test set discipline (MLY)

<details><summary>Rules and resources</summary>

Rules:

- Implementation files (`*.py`): Python 3.10+, NumPy only — no scikit-learn, SciPy, PyTorch, TensorFlow or JAX
- Notebooks may use matplotlib (and pandas for loading data); they must be committed **executed** (outputs visible)
- Every function has a docstring; no code runs on import (put demos under `if __name__ == "__main__":`)

Resources:

- [CS229 main lecture notes — Part VI (regularization and model selection) and the bias-variance chapter](https://cs229.stanford.edu/main_notes.pdf)
- [Andrew Ng, Machine Learning Yearning (draft, chapters 1–20)](https://github.com/ajaymache/machine-learning-yearning)
- [Hastie, Tibshirani & Friedman, The Elements of Statistical Learning — `3.4 (ridge), `7.3 (bias-variance), `7.10 (CV)](https://hastie.su.domains/ElemStatLearn/)
- [scikit-learn user guide — Cross-validation (concepts and pitfalls; read, don't import)](https://scikit-learn.org/stable/modules/cross_validation.html)

</details>

### 0x05-trees_ensembles — Decision Trees & Ensembles

**2 days** · CS229 Lec 11–12 · Reading: ESL II §9.2, §8.7, §10.1, Ch 15; SSBD Ch 18, 10; FoML Ch 7

**Covers:** Decision trees (greedy splitting, Gini / cross-entropy), bagging, random forests, boosting.

**What gets built**

| Task | Type | Deliverables |
|---|---|---|
| 0. Gini impurity and best split | mandatory · code | `0-gini.py` |
| 1. CART decision tree classifier | mandatory · code | `1-decision_tree.py` |
| 2. Random forest | mandatory · code | `2-random_forest.py` |
| 3. AdaBoost with decision stumps | mandatory · code | `3-adaboost.py` |
| 4. Ensembles on a real dataset | mandatory · code | `4-ensembles.ipynb`, `results.json` |
| 5. Derivation: why bagging and boosting work | mandatory · written | `written/0-ensembles.pdf` |
| 6. Gradient boosting for regression | advanced · code | `100-gradient_boosting.py` |
| Textbook exercises: ESL II Chapter 10 | advanced · written | `written/book_exercises.pdf` |

**Targets it has to hit**

- 8 automated Python tests against reference implementations and closed-form answers
- `rf_test_accuracy` ≥ 0.93 (Ensembles on a real dataset), read from `results.json`
- `adaboost_test_accuracy` ≥ 0.93 (Ensembles on a real dataset), read from `results.json`

**What I will be able to do**

- Compute Gini impurity and information gain by hand for a candidate split
- Explain why greedy tree growing works and why deep trees have high variance
- Derive the variance of an average of correlated predictors and explain why random forests subsample features
- Derive the AdaBoost weight update and $\alpha_t = \frac12\log\frac{1-\epsilon_t}{\epsilon_t}$
- Contrast bagging (variance reduction) with boosting (bias reduction)
- Implement CART, a random forest and AdaBoost from scratch in NumPy

**Key concepts:** Recursive binary splitting and impurity (Gini, entropy) · Stopping criteria and tree depth as capacity · Bootstrap aggregation and decorrelation via feature subsampling · Random forests and out-of-bag error · AdaBoost: sample re-weighting and exponential loss · Gradient boosting as functional gradient descent

<details><summary>Rules and resources</summary>

Rules:

- Implementation files (`*.py`): Python 3.10+, NumPy only — no scikit-learn, SciPy, PyTorch, TensorFlow or JAX
- Notebooks may use matplotlib (and pandas for loading data); they must be committed **executed** (outputs visible)
- Every function has a docstring; no code runs on import (put demos under `if __name__ == "__main__":`)
- `sklearn.datasets` may be used in notebooks **only** to load data

Resources:

- [CS229 notes: Decision Trees & Ensemble Methods (in the main notes / section handouts)](https://cs229.stanford.edu/main_notes.pdf)
- [Hastie, Tibshirani & Friedman, ESL — `9.2 Trees, `8.7 Bagging, `10 Boosting, `15 Random Forests](https://hastie.su.domains/ElemStatLearn/)
- [Freund & Schapire, A Short Introduction to Boosting (1999)](https://cseweb.ucsd.edu/~yfreund/papers/IntroToBoosting.pdf)
- [Breast Cancer Wisconsin (Diagnostic) dataset — UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

</details>

### 0x06-mlp_numpy — Neural Networks & Backprop in NumPy

**3 days** · CS229 Lec 11–13 · Reading: ESL II §11.3–11.5; SSBD Ch 20

**Covers:** Neural networks intro, vectorization, backpropagation, initialization, optimization.

**What gets built**

| Task | Type | Deliverables |
|---|---|---|
| 0. Activations and their derivatives | mandatory · code | `0-activations.py` |
| 1. Parameter initialization | mandatory · code | `1-init.py` |
| 2. Forward pass and loss | mandatory · code | `2-forward.py` |
| 3. Backward pass | mandatory · code | `3-backward.py` |
| 4. Gradient checking utility | mandatory · code | `4-gradient_check.py` |
| 5. Training loop | mandatory · code | `5-train.py` |
| 6. MNIST with your NumPy MLP | mandatory · code | `6-mnist_mlp.ipynb`, `results.json`, `mnist_curves.png` |
| 7. Backprop by hand | mandatory · written | `written/0-backprop_by_hand.pdf` |
| 8. Momentum and Adam | advanced · code | `100-optimizers.py` |
| Textbook exercises: ESL II Chapter 11 | advanced · written | `written/book_exercises.pdf` |

**Targets it has to hit**

- 9 automated Python tests against reference implementations and closed-form answers
- `test_accuracy` ≥ 0.97 (MNIST with your NumPy MLP), read from `results.json`
- `grad_check_rel_error` ≤ 0.000001 (MNIST with your NumPy MLP), read from `results.json`

**What I will be able to do**

- Derive the backward pass of a 2-layer MLP with softmax cross-entropy in matrix form
- Explain why $\partial L/\partial z = p - y$ for softmax + cross-entropy
- Explain why weights cannot be initialized to zero and why He initialization scales by $\sqrt{2/\text{fan\_in}}$
- Verify an analytic gradient with centered finite differences and interpret the relative error
- Train an MLP on MNIST to ≥ 97% test accuracy with NumPy only
- Describe the Adam update and the purpose of bias correction

**Key concepts:** Computational graphs and the chain rule · Forward / backward pass and caching · ReLU, sigmoid, softmax + cross-entropy · He / Xavier initialization · Mini-batch SGD, momentum, Adam · Numerical gradient checking

<details><summary>Rules and resources</summary>

Rules:

- Implementation files (`*.py`): Python 3.10+, NumPy only — no scikit-learn, SciPy, PyTorch, TensorFlow or JAX
- Notebooks may use matplotlib (and pandas for loading data); they must be committed **executed** (outputs visible)
- Every function has a docstring; no code runs on import (put demos under `if __name__ == "__main__":`)
- Convention: samples are rows. `X` is `(m, n_x)`, one-hot `Y` is `(m, n_y)`, `W1` `(n_x, n_h)`, `b1` `(n_h,)`, `W2` `(n_h, n_y)`, `b2` `(n_y,)`; params / grads are dicts with keys `W1, b1, W2, b2` / `dW1, db1, dW2, db2`

Resources:

- [CS229 main lecture notes — Deep learning chapter (backpropagation)](https://cs229.stanford.edu/main_notes.pdf)
- [CS231n notes — Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/)
- [CS231n notes — Putting it together: minimal neural network case study](https://cs231n.github.io/neural-networks-case-study/)
- [CS231n notes — Neural Networks Part 3 (gradient checks, learning)](https://cs231n.github.io/neural-networks-3/)
- [Karpathy — Yes you should understand backprop](https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b)
- [Kingma & Ba (2014), Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)

</details>

### 0x07-unsupervised — Unsupervised Learning: k-means, EM & PCA

**3 days** · CS229 Lec 14–15; CS221 Unsupervised learning / k-means lecture · Reading: ESL II §8.5, §13.2.1, §14.3, §14.5.1; SSBD Ch 22–23, §24.4; FoML Ch 15

**Covers:** k-means, mixture of Gaussians, EM algorithm (Jensen, ELBO), factor analysis, PCA; k-means as alternating minimization (CS221 framing).

**What gets built**

| Task | Type | Deliverables |
|---|---|---|
| 0. k-means (Lloyd's algorithm) | mandatory · code | `0-kmeans.py` |
| 1. k-means++ initialization | mandatory · code | `1-kmeans_plus_plus.py` |
| 2. Gaussian mixture model with EM | mandatory · code | `2-gmm_em.py` |
| 3. Principal Component Analysis | mandatory · code | `3-pca.py` |
| 4. k-means and PCA on MNIST | mandatory · code | `4-mnist_unsupervised.ipynb`, `results.json`, `pca_2d.png` |
| 5. Derivation: EM and PCA | mandatory · written | `written/0-em_pca.pdf` |
| 6. Image compression with k-means | advanced · code | `100-color_quantization.ipynb`, `quantized.png` |
| Textbook exercises: ESL II Chapter 14 | advanced · written | `written/book_exercises.pdf` |

**Targets it has to hit**

- 7 automated Python tests against reference implementations and closed-form answers
- `pca50_explained_variance_ratio` ≥ 0.8 (k-means and PCA on MNIST), read from `results.json`
- `kmeans_purity` ≥ 0.5 (k-means and PCA on MNIST), read from `results.json`

**What I will be able to do**

- Explain why k-means monotonically decreases its objective and why it can get stuck
- Derive the EM updates for a GMM and prove that EM never decreases the log-likelihood
- Explain k-means as the small-variance limit of EM for a GMM with shared isotropic covariance
- Derive PCA from the maximum-variance view and connect it to the SVD of the centered data
- Choose the number of components from an explained-variance curve
- Apply k-means and PCA to MNIST and interpret the 2-D projection

**Key concepts:** k-means as coordinate descent on the distortion · k-means++ seeding · Gaussian mixture models and latent variables · EM: E-step posteriors, M-step, Jensen's inequality / ELBO · PCA: maximum variance = minimum reconstruction error · Eigendecomposition vs SVD; explained variance

<details><summary>Rules and resources</summary>

Rules:

- Implementation files (`*.py`): Python 3.10+, NumPy only — no scikit-learn, SciPy, PyTorch, TensorFlow or JAX
- Notebooks may use matplotlib (and pandas for loading data); they must be committed **executed** (outputs visible)
- Every function has a docstring; no code runs on import (put demos under `if __name__ == "__main__":`)

Resources:

- [CS229 main lecture notes — Part IX–XI (k-means, EM, factor analysis, PCA)](https://cs229.stanford.edu/main_notes.pdf)
- [Shlens (2014), A Tutorial on Principal Component Analysis](https://arxiv.org/abs/1404.1100)
- [Arthur & Vassilvitskii (2007), k-means++: The Advantages of Careful Seeding](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf)
- [Bishop, PRML — Ch. 9 (mixture models and EM), Ch. 12 (PCA) (free PDF)](https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf)

</details>

### 0x08-mdp_value_iteration — Search, MDPs & Value Iteration

**3 days** · CS221 Search I–II, MDPs I–II; CS229 Lec 16–18 · Reading: FoML §17.1–17.4; ESL II §14.7

**Covers:** Tree search, uniform cost search, A* and admissible heuristics; MDPs, policy evaluation, value iteration; ICA (Lec 16, optional), reinforcement learning intro, MDPs, value & policy iteration, continuous-state MDPs.

**What gets built**

| Task | Type | Deliverables |
|---|---|---|
| 0. Uniform cost search | mandatory · code | `0-ucs.py` |
| 1. A* search | mandatory · code | `1-astar.py` |
| 2. Gridworld as an MDP | mandatory · code | `2-gridworld.py` |
| 3. Value iteration and policy extraction | mandatory · code | `3-value_iteration.py` |
| 4. Policy iteration | mandatory · code | `4-policy_iteration.py` |
| 5. Gridworld experiments | mandatory · code | `5-gridworld.ipynb`, `policy.png`, `results.json` |
| 6. Proofs: contraction and A* optimality | mandatory · written | `written/0-contraction_astar.pdf` |
| 7. Independent Component Analysis (optional CS229 Lec 16) | advanced · code | `100-ica.py` |
| Textbook exercises: FoML Chapter 17 | advanced · written | `written/book_exercises.pdf` |

**Targets it has to hit**

- 10 automated Python tests against reference implementations and closed-form answers
- `value_start` ≥ 0.7 (Gridworld experiments), read from `results.json`
- `value_start` ≤ 0.71 (Gridworld experiments), read from `results.json`

**What I will be able to do**

- Implement UCS and A* and explain why A* with a consistent heuristic is optimal and never expands more nodes than UCS
- Formalize a gridworld as an MDP with stochastic transitions
- Write the Bellman optimality equation and implement value iteration and policy extraction
- Prove that the Bellman optimality operator is a $\gamma$-contraction in the sup norm
- Implement policy iteration with exact policy evaluation and compare it with value iteration
- Explain how step reward, noise and discount change the optimal gridworld policy

**Key concepts:** State-space search, frontier and explored set · Uniform cost search (Dijkstra) and A* with admissible/consistent heuristics · Markov decision processes $(S, A, P, R, \gamma)$ · Bellman expectation and optimality equations · Value iteration, policy evaluation, policy iteration · Contraction mapping and convergence of value iteration · Independent Component Analysis (optional)

<details><summary>Rules and resources</summary>

Rules:

- Implementation files (`*.py`): Python 3.10+, NumPy only — no scikit-learn, SciPy, PyTorch, TensorFlow or JAX
- Notebooks may use matplotlib (and pandas for loading data); they must be committed **executed** (outputs visible)
- Every function has a docstring; no code runs on import (put demos under `if __name__ == "__main__":`)
- MDP convention: `P` has shape `(S, A, S)` with `P[s, a, s']` the transition probability, `R` has shape `(S, A)` (expected reward for taking `a` in `s`); a terminal state has all-zero rows in `P`

Resources:

- [CS229 main lecture notes — Reinforcement learning and control (MDPs, value/policy iteration); ICA chapter](https://cs229.stanford.edu/main_notes.pdf)
- [Sutton & Barto, Reinforcement Learning: An Introduction (2nd ed.) — Ch. 3–4](http://incompleteideas.net/book/the-book-2nd.html)
- [Red Blob Games — Introduction to the A* algorithm](https://www.redblobgames.com/pathfinding/a-star/introduction.html)
- [CS221 course site (search & MDP lecture slides)](https://stanford-cs221.github.io/autumn2023/)

</details>

### 0x09-classical_miniproject — Phase 1 Mini-project: Three Classical Models on a Kaggle Dataset

**3 days** · CS229 Lec 9–10 (revisit) · Reading: ESL II §7.10–7.11, Ch 15

**Covers:** Model selection, cross-validation, error analysis, advice for applying ML.

**What gets built**

| Task | Type | Deliverables |
|---|---|---|
| 0. Project README and EDA | mandatory · code | `0-eda.ipynb` |
| 1. Feature pipeline | mandatory · code | `1-features.py` |
| 2. Three models | mandatory · code | `2-models.py` |
| 3. Cross-validated comparison | mandatory · code | `3-evaluate.ipynb`, `results.json`, `cv_scores.png` |
| 4. Public write-up | mandatory · written | — |
| 5. Phase 1 repository README | mandatory · code | `../README.md` |
| 6. The 8-page Phase 1 note | mandatory · written | `written/phase1_notes.pdf` |
| 7. Kaggle submission | advanced · code | `submission.csv`, `results.json` |

**Targets it has to hit**

- `cv.linear_mean` ≥ 0.77 (Cross-validated comparison), read from `results.json`
- `cv.tree_mean` ≥ 0.79 (Cross-validated comparison), read from `results.json`
- `cv.kernel_mean` ≥ 0.78 (Cross-validated comparison), read from `results.json`
- `holdout_accuracy` ≥ 0.78 (Cross-validated comparison), read from `results.json`
- `kaggle_public_score` ≥ 0.77 (Kaggle submission, advanced), read from `results.json`

**What I will be able to do**

- Clean and feature-engineer a real tabular dataset without leaking validation information
- Train and tune three model families (linear, tree-based, kernel) with k-fold CV
- Compare models fairly and pick one using CV only
- Run an error analysis and explain where each model fails
- Write a clear public report of the results and their limitations
- Organize the Phase 1 repository so that every implementation is discoverable

**Key concepts:** End-to-end tabular ML workflow · Feature engineering and missing-value imputation · Leakage-free preprocessing inside cross-validation · Comparing models with mean ± std CV scores · Error analysis on a held-out set · Communicating results in a public write-up

<details><summary>Rules and resources</summary>

Rules:

- Python 3.10+; pandas and matplotlib allowed; scikit-learn allowed **only** for at most two of the three models (at least one model must be your own Phase 1 NumPy implementation) and never for the CV loop (use your `0x04-bias_variance/2-kfold.py`)
- Notebooks may use matplotlib (and pandas for loading data); they must be committed **executed** (outputs visible)
- Raw data is not committed if the license forbids it — document the download step in the README instead

Resources:

- [Kaggle — Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)
- [scikit-learn user guide — Cross-validation: evaluating estimator performance](https://scikit-learn.org/stable/modules/cross_validation.html)
- [scikit-learn user guide — Common pitfalls and recommended practices (data leakage)](https://scikit-learn.org/stable/common_pitfalls.html)
- [Andrew Ng, Machine Learning Yearning (error analysis chapters)](https://github.com/ajaymache/machine-learning-yearning)

</details>

## Part of a larger programme

This repository is one of seven that together cover a Stanford-curriculum machine learning programme, which I am working through alongside a BSc in Applied Mathematics and Computer Science at the University of Lagos:

- [ML Foundations](https://github.com/Olagold-hackxx/ml-foundations) (this repository): Classical machine learning implemented from scratch in NumPy, from least squares to value iteration.
- [ML Deep Learning](https://github.com/Olagold-hackxx/ml-deep-learning): Deep learning from layer internals to a deployed vision application.
- [ML NLP](https://github.com/Olagold-hackxx/ml-nlp): Sequence models and language models, from word2vec to retrieval-augmented agents.
- [ML Generative Models & RL](https://github.com/Olagold-hackxx/ml-generative-rl): Generative models and reinforcement learning, from PixelCNN and DDPM to PPO, RLHF and DPO.
- [ML Frontier](https://github.com/Olagold-hackxx/ml-frontier): Language models from scratch: tokenizers, architectures, training systems, scaling laws, post-training and evaluation.
- [ML Capstone](https://github.com/Olagold-hackxx/ml-capstone): A research-grade capstone project: proposal, milestone and final report.
- [ML Theory](https://github.com/Olagold-hackxx/ml-theory): Statistical learning theory with full proofs, from PAC learning to double descent.

Author: [Abdulqoyyum Aileru](https://github.com/Olagold-hackxx) · [LinkedIn](https://www.linkedin.com/in/abdulqoyyum-aileru/)
