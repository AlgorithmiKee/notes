---
title: "Bayesian Linear Regression"
author: "Ke Zhang"
date: "2025"
fontsize: 12pt
---

# Bayesian Linear Regression

[toc]


**Preliminaries**: linear regression, Bayesian inference.

## Problem Formulation

* Given: training data set $D=\{(\mathbf{x}_i, y_i)\}_{i=1}^n \stackrel{\text{iid}}{\sim} p(\mathbf x, y)$ where $(\mathbf{x}_i, y_i) \in \mathbb R^d \times \mathbb R$.
* Statistical model: $y_i = \mathbf{w}^\top \mathbf{x}_i + \varepsilon_i, \quad \varepsilon_i \stackrel{\text{iid}}{\sim} \mathcal{N}(0, \sigma^2)$
* Additional assumption: $\varepsilon_i$ and $\mathbf{x}_i$ are statistically independent
* Goal: Predict the label for a new data point $\mathbf{x}_*$ using the **full** posterior distribution $p(\mathbf w \mid D)$

### Recap: MAP

* Discriminative model parameterized by $\mathbf{w}$:

$$
\begin{align}
p(y_i \mid \mathbf{x}_i, \mathbf{w})
&= \mathcal{N}(y_i \mid \mathbf{w}^\top \mathbf{x}_i, \sigma^2) \\
&= \frac{1}{\sqrt{2\pi \sigma^2}} \exp\left(-\frac{(y_i - \mathbf{w}^\top \mathbf{x}_i)^2}{2\sigma^2}\right) \nonumber \\
\end{align}
$$

* Resulting log-posterior by assuming Gaussian prior $\mathbf{w} \sim \mathcal N(\mathbf{0}, \sigma^2_0\mathbf{I})$

$$
\begin{align}
\ln p(\mathbf w \mid D)
&= \ln p(D \mid \mathbf{w}) + \ln p(\mathbf{w}) + \text{const} \\
&= \ln \prod_{i=1}^n p(y_i \mid \mathbf{x}_i, \mathbf{w}) + \ln p(\mathbf{w}) + \text{const} \\
&= -\frac{1}{2\sigma^2} \sum_{i=1}^n (y_i - \mathbf{w}^\top \mathbf{x}_i)^2 -
    \frac{1}{2\sigma^2_0} \Vert\mathbf{w}\Vert^2 +
    \text{const} 
\end{align}
$$

* MAP with Gaussian prior $\iff$ ridge regression

$$
\begin{align}
\hat{\mathbf w}_\text{MAP}
&= \argmin_{\mathbf w} \sum_{i=1}^n (y_i - \mathbf{w}^\top \mathbf{x}_i)^2 +
   \frac{\sigma^2}{\sigma^2_0} \Vert\mathbf{w}\Vert^2
\end{align}
$$

* Plug-in predictive distribution on test data point

$$
\begin{align}
p(y_* \mid \mathbf{x}_*, \hat{\mathbf w}_\text{MAP})
&= \mathcal{N}(y_* \mid \hat{\mathbf w}_\text{MAP}^\top \mathbf{x}_*, \sigma^2) \\
\end{align}
$$

**Key observation**: MAP only computes the mode of the posterior $p(\mathbf{w} \mid D)$, disregarding the uncertainty around the mode. Consequently, the plug-in predictive distribution accounts only for the inherent label noise $\sigma^2$ and ignores the uncertainty in $\mathbf{w}$.

## Weight Space View

Bayesian inference uses the full posterior $p(\mathbf w \mid D)$ to account for the contribution of all possible $\mathbf w\in\mathbb R^d$, leading to posterior predictive distribution $p(y_* \mid \mathbf x_*, D)$.

$$
\begin{align}
p(y_* \mid \mathbf x_*, D)
&= \int p(y_* \mid \mathbf x_*, \mathbf w) \cdot p(\mathbf w \mid D) \: \mathrm d \mathbf w \\
&= \mathbb E_{\mathbf w \sim p(\mathbf w \mid D)} \big[ p(y_* \mid \mathbf x_*, \mathbf w) \big]
\end{align}
$$

Remarks:

* Intuitively, we are not committing to any particular line, but considering all possible lines. The importance of each line is quantified by the posterior distribution $p(\mathbf{w} \mid D)$.
* The integral on the RHS averages the conditional density $p(y_* \mid \mathbf x_*, \mathbf w)$ w.r.t. the posterior $p(\mathbf w \mid D)$. In general, this integral is intractable. However, if everything is Gaussian, we indeed have closed-form solution.
* The plug-in predictive can be seen as a special case where we place all probability mass on a single point estimate $\hat{\mathbf{w}}$.
    $$
    \begin{align}
    p(y_* \mid \mathbf x_*, \hat{\mathbf{w}})
    &= \int p(y_* \mid \mathbf x_*, \mathbf w) \cdot \delta(\mathbf w - \hat{\mathbf{w}}) \: \mathrm d \mathbf w \\
    \end{align}
    $$

In the following, we assume a Gaussian prior on $\mathbf{w} \in\mathbb R^d$, i.e.

$$
\begin{align}
p(\mathbf{w}) = \mathcal N(\mathbf{w} \mid \mathbf{w}_0, \boldsymbol{\Sigma}_0)
\end{align}
$$

Remarks:

* $\mathbf{w}_0$ represents our initial estimate of weight vector $\mathbf{w}$.
* $\boldsymbol{\Sigma}_0$ quantifies the uncertainty about $\mathbf{w}$ before we observe any data.
* In standard MAP estimation, the prior is chosen s.t. $\mathbf{w}_0 = \mathbf{0}$ and $\boldsymbol{\Sigma}_0 = \sigma^2_0\mathbf{I}$. Here, we do not restrict the prior to be spherical.

We will show later that the posterior is Gaussian

$$
\begin{align}
p(\mathbf{w} \mid D) = \mathcal N(\mathbf{w} \mid \mathbf{w}_n, \boldsymbol{\Sigma}_n)
\end{align}
$$

Remarks:

* We use the subscript $n$ to highlight the size of our data set $D$.
* $\mathbf{w}_n$ is the MAP estimate of weight vector $\mathbf{w}$ after we observe $D$.
* $\boldsymbol{\Sigma}_n$ quantifies the uncertainty about $\mathbf{w}$ after we observe $D$.

Recall the Bayesian rule

$$
\begin{align}
p(\mathbf{w} \mid D)
&= \frac{p(D \mid \mathbf{w}) \cdot p(\mathbf{w})}{p(D)}
= \frac{p(D \mid \mathbf{w}) \cdot p(\mathbf{w})}{\int p(D \mid \mathbf{w}) \cdot p(\mathbf{w}) \:\mathrm d \mathbf{w}}
\end{align}
$$

Due to Gaussian-ness, we only need to compute $\mathbf{w}_n$ and $\boldsymbol{\Sigma}_n$ to obtain the full posterior rather than evaluating the high-dimensional integral in the denominator.

### The Full Posterior

We now show that the posterior is Gaussian by showing that the log posterior is a quadratic function of $\mathbf{w}$.

Recall the statistical model

$$
\begin{align}
y_i &= \mathbf{w}^\top \mathbf{x}_i + \varepsilon_i, \quad
\varepsilon_i \sim \mathcal N(0, \sigma^2), \quad
i=1,\dots,n
\end{align}
$$

In vector form, it becomes

$$
\begin{align}
\mathbf{y} &= \mathbf{X} \mathbf{w} + \boldsymbol{\varepsilon}, \quad
&\boldsymbol{\varepsilon} \sim \mathcal N(\mathbf{0}, \sigma^2\mathbf{I})
\end{align}
$$

where

$$
\begin{align}
\mathbf{y} =
\begin{bmatrix}
  y_1 \\ \vdots \\ y_n
\end{bmatrix}
\in\mathbb R^{n},
%%%%%%%%%%%%
\quad
%%%%%%%%%%%%
\mathbf{X} =
\begin{bmatrix}
  \mathbf{x}_1^\top \\ \vdots \\ \mathbf{x}_n^\top
\end{bmatrix}
\in\mathbb R^{n \times d},
%%%%%%%%%%%%
\quad
%%%%%%%%%%%%
\boldsymbol{\varepsilon} =
\begin{bmatrix}
  \varepsilon_1 \\ \vdots \\ \varepsilon_n
\end{bmatrix}
\in\mathbb R^{n}
\end{align}
$$

The likelihood is thus

$$
\begin{align*}
p(D \mid \mathbf{w}) 
&= p(\mathbf{x}_{1:n}, y_{1:n} \mid \mathbf{w}) \\
&= p(y_{1:n} \mid \mathbf{x}_{1:n}, \mathbf{w}) \cdot p(\mathbf{x}_{1:n}) \\
&\propto p(y_{1:n} \mid \mathbf{x}_{1:n}, \mathbf{w}) \\
&= \mathcal N(\mathbf{y} \mid \mathbf{X} \mathbf{w}, \sigma^2\mathbf{I})
\end{align*}
$$

The (parameter) posterior is

$$
\begin{align*}
p(\mathbf{w} \mid D)
&\propto p(D \mid \mathbf{w}) \cdot p(\mathbf{w}) \\
&\propto \mathcal N(\mathbf{y} \mid \mathbf{X} \mathbf{w}, \sigma^2\mathbf{I}) \cdot \mathcal N(\mathbf{w} \mid \mathbf{w}_0, \boldsymbol{\Sigma}_0) \\
\end{align*}
$$

Taking the log, we see that the log posterior is a quadratic function of $\mathbf{w}$:

$$
\begin{align*}
\ln p(\mathbf{w} \mid D)
&= -\frac{1}{2\sigma^2} \big\Vert\mathbf{y} - \mathbf{X}\mathbf{w} \big\Vert^2
   -\frac{1}{2} (\mathbf{w} - \mathbf{w}_0)^\top \boldsymbol{\Sigma}_0^{-1} (\mathbf{w} - \mathbf{w}_0) + \text{const.}
\\
&= -\frac{1}{2} \left[
      \sigma^{-2}(\mathbf{y} - \mathbf{X}\mathbf{w})^\top (\mathbf{y} - \mathbf{X}\mathbf{w})
      +(\mathbf{w} - \mathbf{w}_0)^\top \boldsymbol{\Sigma}_0^{-1} (\mathbf{w} - \mathbf{w}_0)
    \right] + \text{const.}
\\
&= -\frac{1}{2} \left[
      \sigma^{-2} \left( \mathbf{w}^\top \mathbf{X}^\top \mathbf{X} \mathbf{w} - 2 \mathbf{w}^\top \mathbf{X}^\top \mathbf{y} \right)
      + \mathbf{w}^\top \boldsymbol{\Sigma}_0^{-1} \mathbf{w} - 2 \mathbf{w}^\top \boldsymbol{\Sigma}_0^{-1} \mathbf{w}_0
    \right] + \text{const.}
\\
&= -\frac{1}{2} \left[
       \mathbf{w}^\top \left( \sigma^{-2} \mathbf{X}^\top \mathbf{X} + \boldsymbol{\Sigma}_0^{-1} \right) \mathbf{w} -
       2 \mathbf{w}^\top \left( \sigma^{-2}\mathbf{X}^\top \mathbf{y} + \boldsymbol{\Sigma}_0^{-1} \mathbf{w}_0 \right)
    \right] + \text{const.}
\\
\end{align*}
$$

Hence, the posterior is also Gaussian (by normalization property of multivariate Gaussian)

> $$
> \begin{align}
> p(\mathbf{w} \mid D) = \mathcal N(\mathbf{w} \mid \mathbf{w}_n, \boldsymbol{\Sigma}_n)
> \end{align}
> $$

The posterior mean and posterior variance can be read off in the log posterior:

> $$
> \begin{align}
> \boldsymbol{\Sigma}_n
> &= \left( \sigma^{-2} \mathbf{X}^\top \mathbf{X} + \boldsymbol{\Sigma}_0^{-1} \right)^{-1}
> \\[6pt]
> \mathbf{w}_n
> &= \boldsymbol{\Sigma}_n \left( \sigma^{-2} \mathbf{X}^\top \mathbf{y} + \boldsymbol{\Sigma}_0^{-1} \mathbf{w}_0 \right)
> \end{align}
> $$

Remarks:

* $\mathbf{X}^\top \mathbf{X}$ is the unnormalized empirical auto-correlation matrix:
  $$
  \mathbf{X}^\top \mathbf{X} = \sum_{i=1}^n \mathbf{x}_i \mathbf{x}_i^\top \in \mathbb R^{d \times d}
  $$
* $\mathbf{X}^\top \mathbf{y}$ is the unnormalized empirical cross-correlation matrix:
  $$
  \mathbf{X}^\top \mathbf{y} = \sum_{i=1}^n \mathbf{x}_i y_i \in \mathbb R^{d}
  $$
* As we increase the size of the training data set, the term $\mathbf{X}^\top \mathbf{X}$ becomes larger. Consequently, the parameter uncertainty $\boldsymbol{\Sigma}_n$ becomes smaller.

The posterior mean $\mathbf{w}_n$ can be reformulated as the prior mean $\mathbf{w}_0$ plus a correction term, or as a weighted sum of  $\mathbf{w}_0$ and $\mathbf{y}$.

> $$
> \begin{align}
> \mathbf{w}_n
> &= \mathbf{w}_0 + \sigma^{-2} \boldsymbol{\Sigma}_n \mathbf{X}^\top \left( \mathbf{y} - \mathbf{X} \mathbf{w}_0 \right)
> \\
> &= \mathbf{w}_0 + \mathbf{K}_n \left( \mathbf{y} - \mathbf{X} \mathbf{w}_0 \right)
> \\
> &= \left( \mathbf{I} - \mathbf{K}_n\mathbf{X} \right) \mathbf{w}_0 + \mathbf{K}_n \mathbf{y}
> \end{align}
> $$

where $\mathbf{K}_n$ is the ***gain*** matrix, defined as:

> $$
> \begin{align}
> \mathbf{K}_n \triangleq \sigma^{-2} \boldsymbol{\Sigma}_n \mathbf{X}^\top \in\mathbb R^{d \times n}
> \end{align}
> $$

Remarks:

* $\mathbf{X} \mathbf{w}_0$ contains label predictions using the prior mean $\mathbf{w}_0$ on $\mathbf{x}_{1:n}$ before we observe $y_{1:n}$.
* $\mathbf{y} - \mathbf{X} \mathbf{w}_0$ is called ***residual***. It reflects the difference between the observed labels and predicted labels based on prior mean. It is similar to the ***innovation*** in Kalman filter.
* The gain matrix $\mathbf{K}_n$ quantifies how strongly we respond to the residual, similar to ***Kalman gain***.
* Computing $\mathbf{X}^\top \mathbf{X}$ requires $O(nd^2)$. Computing $\boldsymbol{\Sigma}_n$ requires inverting a $d\times d$ matrix and thus $O(d^3)$. Hence, the overall complexity is $O(nd^2 + d^3)$.

*Proof*: Recall the definition of $\boldsymbol{\Sigma}_n$:

$$
\begin{align*}
\boldsymbol{\Sigma}_n
&= \left( \sigma^{-2} \mathbf{X}^\top \mathbf{X} + \boldsymbol{\Sigma}_0^{-1} \right)^{-1}
\\
\boldsymbol{\Sigma}_n^{-1}
&= \sigma^{-2} \mathbf{X}^\top \mathbf{X} + \boldsymbol{\Sigma}_0^{-1}
\\
\mathbf{I}
&= \underbrace{\sigma^{-2} \boldsymbol{\Sigma}_n \mathbf{X}^\top}_{\mathbf{K}_n} \mathbf{X} + \boldsymbol{\Sigma}_n \boldsymbol{\Sigma}_0^{-1}
\\
\boldsymbol{\Sigma}_n \boldsymbol{\Sigma}_0^{-1}
&= \mathbf{I} - \mathbf{K}_n \mathbf{X}
\end{align*}
$$

By definition of $\mathbf{w}_n$:

$$
\begin{align*}
\mathbf{w}_n
&= \sigma^{-2} \boldsymbol{\Sigma}_n \mathbf{X}^\top \mathbf{y} + \boldsymbol{\Sigma}_n \boldsymbol{\Sigma}_0^{-1} \mathbf{w}_0 \\
&= \mathbf{K}_n \mathbf{y} + (\mathbf{I} - \mathbf{K}_n \mathbf{X}) \mathbf{w}_0 \\
&= \mathbf{w}_0 + \mathbf{K}_n \left( \mathbf{y} - \mathbf{X} \mathbf{w}_0 \right)
\tag*{$\blacksquare$}
\end{align*}
$$

**Example ($d=1$).** How does the uncertainty about $w$ affect the regression line $f(x)=wx$?

Suppose $w\sim\mathcal N(0,1)$ and $\sigma=0.5$. We observe the data points $(0.5,0.6)$, $(-1,-1.8)$, $(1,1)$ and $(-0.5,-0.4)$ in this order. The posterior variance and mean simplify to

$$
\Sigma_n = \frac{1}{1+4\sum_{i=1}^n x_i^2},
\qquad
w_n = 4\Sigma_n \sum_{i=1}^n x_i y_i.
$$

<img src="./figs/blr_slope_update.svg" alt="The slope density shifts from a prior centered at zero to posteriors centered at 0.6 and 1.2 after one and four observations. The corresponding lines through the origin cluster more tightly around the mean line." width="720" />

Each marked value of $w$ on the left gives rise to a line $f(x)=wx$ on the right. The orange line corresponds to the mean $w_n$ and the blue lines to the 5th, 25th, 75th and 95th percentiles of $w$. The black dots are the observations.

Remarks:

* The line through the origin and the first observation has slope $y_1/x_1=1.2$. Why is the orange line less steep? The prior mean is $w_0=0$. Since $\Sigma_0^{-1}=x_1^2/\sigma^2=1$, the prior and the first observation carry equal weight. Hence, $w_1=0.6$.
* After four observations, $w\mid D\sim\mathcal N(1.2,1/11)$. The standard deviation of $w$ decreases from $1$ to $0.71$ after one observation and to $0.30$ after four observations. Consequently, the blue lines cluster more tightly around the orange line.
* In the last row, the two outer blue lines correspond to the central $90\%$ credible interval for $w$, approximately $[0.70,1.70]$. Why does the observation $(-1,-1.8)$ lie below both lines? The lines describe the uncertainty about $f(x)=wx$. The observed label $y=f(x)+\varepsilon$ also contains label noise.

### The Posterior Predictive Distribution

Having derived the posterior $p(\mathbf{w} \mid D)$, we are ready to derive the posterior predictive $p(y_* \mid \mathbf{x}_*, D)$. Recall the probabilistic model

$$
\begin{align*}
y_* = \mathbf{w}^\top \mathbf{x}_* + \varepsilon_*, \quad
\varepsilon_* \sim \mathcal N(0, \sigma^2)
\end{align*}
$$

Given training data $D$ and new input $\mathbf{x}_*$, the label $y_*$ is Gaussian because it is a sum of two independent Gaussian random variables $\mathbf{w}^\top \mathbf{x}_*$ and $\varepsilon_*$. 

Hence, it is sufficient to compute the mean and variance of $y_*$ (given $\mathbf{x}_*$ and $D$) in order to obtain the posterior predictive.

$$
\begin{align*}
\mathbb E[y_* \mid \mathbf{x}_*, D]
&= \mathbb E[\mathbf{w}^\top \mathbf{x}_* + \varepsilon \mid \mathbf{x}_*, D] \\
&= \mathbb E[\mathbf{w}^\top \mathbf{x}_* \mid \mathbf{x}_*, D] + \mathbb E[\varepsilon \mid \mathbf{x}_*, D] \\
&= \mathbb E[\mathbf{w} \mid D]^\top \mathbf{x}_* + \mathbb E[\varepsilon] \\
&= \mathbf{w}_n^\top \mathbf{x}_*
\end{align*}
$$

$$
\begin{align*}
\mathbb V[y_* \mid \mathbf{x}_*, D]
&= \mathbb V[\mathbf{w}^\top \mathbf{x}_* + \varepsilon \mid \mathbf{x}_*, D] \\
&= \mathbb V[\mathbf{w}^\top \mathbf{x}_* \mid \mathbf{x}_*, D] + \mathbb V[\varepsilon \mid \mathbf{x}_*, D] \\
&= \mathbf{x}_*^\top \mathbb V[\mathbf{w} \mid D] \mathbf{x}_* + \mathbb V[\varepsilon] \\
&= \mathbf{x}_*^\top \boldsymbol{\Sigma}_n \mathbf{x}_* + \sigma^2
\end{align*}
$$

Therefore, the posterior predictive is

> $$
> \begin{align}
> y_* \mid \mathbf{x}_*, D
> \sim \mathcal N(\mathbf{w}_n^\top \mathbf{x}_*, \: \mathbf{x}_*^\top \boldsymbol{\Sigma}_n \mathbf{x}_* + \sigma^2)
> \end{align}
> $$

where

$$
\begin{align}
\mathbf{w}_n^\top \mathbf{x}_*
&= \mathbf{w}_0^\top \mathbf{x}_* +
  \mathbf{x}_*^\top \left( \mathbf{X}^\top \mathbf{X} + \sigma^{2}\boldsymbol{\Sigma}_0^{-1} \right)^{-1} \mathbf{X}^\top
  \left( \mathbf{y} - \mathbf{X} \mathbf{w}_0 \right)
\\
\mathbf{x}_*^\top \boldsymbol{\Sigma}_n \mathbf{x}_* + \sigma^2
&= \sigma^{2} \left[ 1 + \mathbf{x}_*^\top \left( \mathbf{X}^\top \mathbf{X} + \sigma^{2}\boldsymbol{\Sigma}_0^{-1} \right)^{-1} \mathbf{x}_* \right]
\end{align}
$$

Remarks:

* The predictive mean $\mathbf{w}_n^\top \mathbf{x}_*$ coincides with the label predicted by plugging the MAP estimate $\hat{\mathbf{w}}_\text{MAP} = \mathbf{w}_n$ into $\mathbf{w}^\top \mathbf{x}_*$.
* The variance $\mathbf{x}_*^\top \boldsymbol{\Sigma}_n \mathbf{x}_* + \sigma^2$ quantifies the uncertainty about $y_*$, which consists of two parts:
  * ***Epistemic uncertainty*** $\mathbf{x}_*^\top \boldsymbol{\Sigma}_n \mathbf{x}_*$, which arises from limited training data and parameter uncertainty. It also depends on the location of the test data point relative to the training data set. In point estimate of parameter, this term is implicitly ignored.
  * ***Irreducible noise*** $\sigma^2$, which quantifies the inherent uncertainty due to label noise. Also known as ***aleatoric uncertainty***.

**Example ($d=1$, continued).** If the predictive means coincide, what do we gain by computing the full posterior? Recall that $w\mid D\sim\mathcal N(1.2,1/11)$ after four observations. For a new label $y_*$, we obtain

$$
\begin{aligned}
y_* \mid x_*, D &\sim \mathcal N\left(1.2x_*,\, 0.25 + \frac{x_*^2}{11}\right), \\
y_* \mid x_*, \hat w_{\mathrm{MAP}} &\sim \mathcal N(1.2x_*,\, 0.25).
\end{aligned}
$$

<img src="./figs/blr_prediction.svg" alt="The Bayesian and MAP plug-in 95% prediction intervals coincide at zero. At x = 3 the Bayesian density is wider, with both densities centered at 3.6." width="720" />

The left plot shows the pointwise $95\%$ predictive intervals for Bayesian linear regression (blue) and the MAP plug-in (dashed orange). The black line is their common predictive mean. The right plot shows the two predictive densities at $x_*=3$.

Remarks:

* At $x_*=0$, all regression lines pass through the origin. Hence, the uncertainty about $w$ has no effect on the prediction. Both predictive distributions reduce to $\mathcal N(0,0.25)$.
* As $|x_*|$ increases, the regression lines spread apart. The contribution of the slope uncertainty to the predictive variance grows as $x_*^2/11$. The MAP plug-in ignores this term and only captures the aleatoric uncertainty, leading to underestimation of the total uncertainty in $y_*$ for large $|x_*|$.

### Important Special Cases

**Special Case 1: Single Observation**  
If the data set contains only one sample $D = \{ \mathbf x_1, y_1 \}$ (i.e. $n=1$), then the parameter posterior simplifies to

$$
\begin{align*}
\mathbf{w} \mid D
&\sim \mathcal N(\mathbf{w}_1, \boldsymbol{\Sigma}_1)
\end{align*}
$$

where

$$
\begin{align*}
\boldsymbol{\Sigma}_1
&= \left( \sigma^{-2} \mathbf{x}_1 \mathbf{x}_1^\top + \boldsymbol{\Sigma}_0^{-1} \right)^{-1}
\\
&= \boldsymbol{\Sigma}_0 - \frac{\boldsymbol{\Sigma}_0 \mathbf{x}_1 \mathbf{x}_1^\top \boldsymbol{\Sigma}_0}{\sigma^2 + \mathbf{x}_1^\top \boldsymbol{\Sigma}_0 \mathbf{x}_1}
\qquad \text{matrix inversion lemma}
\\
\mathbf{w}_1
&= \mathbf{w}_0 + \sigma^{-2} \boldsymbol{\Sigma}_1 \mathbf{x}_1 \left( y_1 - \mathbf{w}_0^\top \mathbf{x}_1 \right)
\\
&= \mathbf{w}_0 + \frac{\boldsymbol{\Sigma}_0 \mathbf{x}_1}{\sigma^2 + \mathbf{x}_1^\top \boldsymbol{\Sigma}_0 \mathbf{x}_1} (y_1 - \mathbf{w}_0^\top \mathbf{x}_1)
\end{align*}
$$

The posterior predictive distribution simplifies to

$$
\begin{align*}
y_* \mid x_*, D
&\sim \mathcal N(\mu_*, \sigma_*^2)
\end{align*}
$$

where

$$
\begin{align*}
\mu_*
&= \mathbf{w}_1^\top \mathbf{x}_*
= \mathbf{w}_0^\top \mathbf{x}_* + \frac{\mathbf{x}_*^\top \boldsymbol{\Sigma}_0 \mathbf{x}_1}{\sigma^2 + \mathbf{x}_1^\top \boldsymbol{\Sigma}_0 \mathbf{x}_1} (y_1 - \mathbf{w}_0^\top \mathbf{x}_1)
\\
\sigma_*^2
&= \mathbf{x}_*^\top \boldsymbol{\Sigma}_1 \mathbf{x}_* + \sigma^2
= \sigma^2 + \mathbf{x}_*^\top \boldsymbol{\Sigma}_0 \mathbf{x}_*
  -\frac{(\mathbf{x}_*^\top \boldsymbol{\Sigma}_0 \mathbf{x}_1)^2}{\sigma^2 + \mathbf{x}_1^\top \boldsymbol{\Sigma}_0 \mathbf{x}_1}
\end{align*}
$$

This result is useful when deriving [online Bayesian linear regression](#online-bayesian-linear-regression).

**Special Case 2: Spherical Gaussian Prior**  
In standard MAP estimation, we assume $\mathbf{w}_0 = \mathbf{0}$ and $\boldsymbol{\Sigma}_0 = \sigma^2_0 \mathbf{I}$, i.e.

$$
\begin{align}
p(\mathbf{w}) = \mathcal N(\mathbf{w} \mid \mathbf{0}, \sigma_{0}^{2}\mathbf{I})
\end{align}
$$

The parameter posterior becomes

$$
\begin{align*}
\mathbf{w} \mid D
&\sim \mathcal N(\mathbf{w}_n, \boldsymbol{\Sigma}_n)
\end{align*}
$$

where

$$
\begin{align}
\boldsymbol{\Sigma}_n
&= \left( \sigma^{-2} \mathbf{X}^\top \mathbf{X} + \sigma_{0}^{-2} \mathbf{I} \right)^{-1}
= \sigma^2 \left( \mathbf{X}^\top \mathbf{X} + \lambda\mathbf{I} \right)^{-1},
\qquad \lambda \triangleq \frac{\sigma^{2}}{\sigma_{0}^{2}}
\\
\mathbf{w}_n
&= \left( \mathbf{X}^\top \mathbf{X} + \lambda\mathbf{I} \right)^{-1} \mathbf{X}^\top \mathbf{y}
\end{align}
$$

Remarks:

* The posterior mean $\mathbf{w}_n$ is exactly the MAP estimate aka solution of Ridge regression.
* In Bayesian inference, we also compute the parameter uncertainty, quantified by the posterior variance $\boldsymbol{\Sigma}_n$.

The posterior predictive distribution simplifies to

$$
\begin{align*}
y_* \mid x_*, D
&\sim \mathcal N(\mu_*, \sigma_*^2)
\end{align*}
$$

where

$$
\begin{align*}
\mu_*
&= \mathbf{w}_n^\top \mathbf{x}_*
= \mathbf{x}_*^\top \left( \mathbf{X}^\top \mathbf{X} + \lambda\mathbf{I} \right)^{-1} \mathbf{X}^\top \mathbf{y}
\\
\sigma_*^2
&= \mathbf{x}_*^\top \boldsymbol{\Sigma}_n \mathbf{x}_* + \sigma^2
= \sigma^2 \left[ 1 + \mathbf{x}_*^\top \left( \mathbf{X}^\top \mathbf{X} + \lambda\mathbf{I} \right)^{-1} \mathbf{x}_* \right]
\end{align*}
$$

## Function Space View

So far we derived the posterior predictive distribution by first computing the posterior distribution of the weights. Intuitively, this corresponds to averaging the plug-in predictive distribution with respect to the posterior over the weights.

However, our ultimate goal is the posterior predictive distribution itself. Can we derive it directly—without going through the “extra layer” of weight inference?
Directly modeling function values instead of weights leads to the function space view of Bayesian linear regression.

For each training data point $\mathbf{x}_i \in D$, we define the short-hand

$$
\begin{align}
f_i \triangleq \mathbf{w}^\top \mathbf{x}_i
\end{align}
$$

to denote the linear function evaluated at $\mathbf{x}_i$.

Collecting all function evaluations, we define

$$
\begin{align}
\mathbf{f} \triangleq
\begin{bmatrix}
  f_1 \\ \vdots \\ f_n
\end{bmatrix}
\in\mathbb R^n,
\quad
\mathbf{X} \triangleq
\begin{bmatrix}
  \mathbf{x}_1^\top \\ \vdots \\ \mathbf{x}_n^\top
\end{bmatrix}
\in\mathbb R^{n \times d}
\end{align}
$$

It follows immediately that

$$
\begin{align}
\mathbf{f} = \mathbf{X}\mathbf{w}
\end{align}
$$

We assume a Gaussian prior on weights as before

$$
p(\mathbf{w}) = \mathcal N(\mathbf{w} \mid \mathbf{w}_0, \boldsymbol{\Sigma}_0)
$$

Since $\mathbf{f}$ is a linear transformation of $\mathbf{w}$, it is also Gaussian:

$$
\begin{align}
p(\mathbf{f} \mid \mathbf{x}_{1:n})
&= \mathcal N(\mathbf{f} \mid \mathbf{X}\mathbf{w}_0, \, \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top)
\end{align}
$$

Likewise, for a test data point $\mathbf{x}_*$, we define

$$
f_* \triangleq \mathbf{w}^\top \mathbf{x}_*
$$

Again, by closure of Gaussian under linear transformations, we obtain the **prior predictive distribution** for $f_*$

$$
\begin{align}
p(f_* \mid \mathbf{x}_*)
&= \mathcal N(f_* \mid \mathbf{w}_0^\top \mathbf{x}_*, \mathbf{x}_*^\top \boldsymbol{\Sigma}_0 \mathbf{x}_*)
\end{align}
$$

The core idea of function space view is to consider the joint distribution of $\mathbf{f}$ and $f_*$. Define

$$
\begin{align}
\tilde{\mathbf{f}}
= \begin{bmatrix} \mathbf{f} \\ f_* \end{bmatrix}
\in\mathbb R^{n+1},
\quad
\tilde{\mathbf{X}}
= \begin{bmatrix} \mathbf{X} \\ \mathbf{x}_*^\top \end{bmatrix}
\in\mathbb R^{n+1 \times d}
\end{align}
$$

Then,

$$
\begin{align}
\tilde{\mathbf{f}}
&= \tilde{\mathbf{X}} \mathbf{w}
\\
\tilde{\mathbf{f}} \mid  \mathbf{x}_{1:n}, \mathbf{x}_*
&\sim \mathcal N\left(
  \tilde{\mathbf{X}} \mathbf{w}_0,
  \:
  \tilde{\mathbf{X}} \boldsymbol{\Sigma}_0 \tilde{\mathbf{X}}^\top
\right)
\nonumber
\end{align}
$$

Hence, the joint distribution of the noise-free function values

$$
\begin{align}
\begin{bmatrix} \mathbf{f} \\ f_* \end{bmatrix} \mid  \mathbf{x}_{1:n}, \mathbf{x}_*
&\sim \mathcal N\left(
  \begin{bmatrix} \mathbf{X} \mathbf{w}_0 \\ \mathbf{x}_*^\top \mathbf{w}_0 \end{bmatrix},
  \:
  \begin{bmatrix}
  \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top & \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{x}_* \\
  \mathbf{x}_*^\top \boldsymbol{\Sigma}_0 \mathbf{X}^\top & \mathbf{x}_*^\top \boldsymbol{\Sigma}_0 \mathbf{x}_*
  \end{bmatrix}
\right)
\\
\end{align}
$$

The labels are just function values plus independent Gaussian noise:

$$
\begin{bmatrix} \mathbf{y} \\ y_* \end{bmatrix} =
\begin{bmatrix} \mathbf{f} \\ f_* \end{bmatrix} +
\begin{bmatrix} \boldsymbol{\varepsilon} \\ \varepsilon_* \end{bmatrix},
\quad
\begin{bmatrix} \boldsymbol{\varepsilon} \\ \varepsilon_* \end{bmatrix}
\sim \mathcal N(\mathbf{0}, \sigma^2 \mathbf{I}_{n+1})
$$

Therefore, the joint distribution of the noisy labels is

> $$
> \begin{align}
> \begin{bmatrix} \mathbf{y} \\ y_* \end{bmatrix} \mid  \mathbf{x}_{1:n}, \mathbf{x}_*
> &\sim \mathcal N\left(
>   \begin{bmatrix} \mathbf{X} \mathbf{w}_0 \\ \mathbf{x}_*^\top \mathbf{w}_0 \end{bmatrix},
>   \:
>   \begin{bmatrix}
>   \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \sigma^2 \mathbf{I}_n & \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{x}_* \\
>   \mathbf{x}_*^\top \boldsymbol{\Sigma}_0 \mathbf{X}^\top & \mathbf{x}_*^\top \boldsymbol{\Sigma}_0 \mathbf{x}_* + \sigma^2
>   \end{bmatrix}
> \right)
> \\
> \end{align}
> $$

The **posterior predictive distribution** $p(y_* \mid \mathbf{x}_*, y_{1:n}, \mathbf{x}_{1:n})$ can be obtained by conditioning this joint distribution on observed labels $\mathbf{y}$. By Gaussian conditioning formula,

$$
\begin{align}
y_* \mid \mathbf{x}_*, y_{1:n}, \mathbf{x}_{1:n}
&\sim \mathcal N(\mu_*, \sigma_*^2)
\end{align}
$$

where

$$
\begin{align}
\mu_*
&= \mathbf{w}_0^\top \mathbf{x}_* +
  \mathbf{x}_*^\top \boldsymbol{\Sigma}_0 \mathbf{X}^\top
  \left( \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \sigma^2 \mathbf{I}_n \right)^{-1}
  (\mathbf{y} -  \mathbf{X} \mathbf{w}_0)
\\
\sigma_*^2
&= \mathbf{x}_*^\top \boldsymbol{\Sigma}_0 \mathbf{x}_* + \sigma^2 - 
  \mathbf{x}_*^\top \boldsymbol{\Sigma}_0 \mathbf{X}^\top
  \left( \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \sigma^2 \mathbf{I}_n \right)^{-1}
  \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{x}_*
\\
&= \sigma^2 + \mathbf{x}_*^\top
  \left[
    \boldsymbol{\Sigma}_0 - \boldsymbol{\Sigma}_0 \mathbf{X}^\top \left( \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \sigma^2 \mathbf{I}_n \right)^{-1}
  \mathbf{X} \boldsymbol{\Sigma}_0 
  \right]
  \mathbf{x}_*
\end{align}
$$

### Equivalence of both Views

> **Claim**: The weight space view and function space view yield the same posterior predictive distribution.

WARNING: massive math bombing coming.

*Proof*: Recall the mean and variance of the posterior predictive distribution in weight space view:

$$
\begin{align*}
\mathbf{w}_n^\top \mathbf{x}_*
&= \mathbf{w}_0^\top \mathbf{x}_* +
  \mathbf{x}_*^\top \left( \mathbf{X}^\top \mathbf{X} + \sigma^{2}\boldsymbol{\Sigma}_0^{-1} \right)^{-1} \mathbf{X}^\top
  \left( \mathbf{y} - \mathbf{X} \mathbf{w}_0 \right)
\\
\mathbf{x}_*^\top \boldsymbol{\Sigma}_n \mathbf{x}_* + \sigma^2
&= \sigma^{2} \left[ 1 + \mathbf{x}_*^\top \left( \mathbf{X}^\top \mathbf{X} + \sigma^{2}\boldsymbol{\Sigma}_0^{-1} \right)^{-1} \mathbf{x}_* \right]
\end{align*}
$$

To prove the equivalence, we need to show that both views give the same mean and variance:

$$
\begin{align*}
\underbrace{
  \mathbf{w}_0^\top \mathbf{x}_* +
  \mathbf{x}_*^\top \left( \mathbf{X}^\top \mathbf{X} + \sigma^{2}\boldsymbol{\Sigma}_0^{-1} \right)^{-1} \mathbf{X}^\top
  \left( \mathbf{y} - \mathbf{X} \mathbf{w}_0 \right)
}_{\text{mean in weight space view}}
&=
\underbrace{
	\mathbf{w}_0^\top \mathbf{x}_* +
  \mathbf{x}_*^\top \boldsymbol{\Sigma}_0 \mathbf{X}^\top
  \left( \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \sigma^2 \mathbf{I}_n \right)^{-1}
  (\mathbf{y} -  \mathbf{X} \mathbf{w}_0)
}_{\text{mean in function space view}}

\\
\underbrace{
  \sigma^{2} \left[ 1 + \mathbf{x}_*^\top \left( \mathbf{X}^\top \mathbf{X} + \sigma^{2}\boldsymbol{\Sigma}_0^{-1} \right)^{-1} \mathbf{x}_* \right]
}_{\text{variance in weight space view}}
&=
\underbrace{
  \sigma^2 + \mathbf{x}_*^\top
  \left[
    \boldsymbol{\Sigma}_0 - \boldsymbol{\Sigma}_0 \mathbf{X}^\top \left( \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \sigma^2 \mathbf{I}_n \right)^{-1}
  \mathbf{X} \boldsymbol{\Sigma}_0 
  \right]
  \mathbf{x}_*
}_{\text{variance in function space view}}
\end{align*}
$$

Comparing the terms, it suffices to show

$$
\begin{align*}
\left( \mathbf{X}^\top \mathbf{X} + \sigma^{2}\boldsymbol{\Sigma}_0^{-1} \right)^{-1} \mathbf{X}^\top
&=
\boldsymbol{\Sigma}_0 \mathbf{X}^\top
\left( \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \sigma^2 \mathbf{I}_n \right)^{-1}
\tag{$\heartsuit$}
\\
\sigma^{2} \left( \mathbf{X}^\top \mathbf{X} + \sigma^{2}\boldsymbol{\Sigma}_0^{-1} \right)^{-1} 
&=
\boldsymbol{\Sigma}_0 - \boldsymbol{\Sigma}_0 \mathbf{X}^\top \left( \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \sigma^2 \mathbf{I}_n \right)^{-1}
\mathbf{X} \boldsymbol{\Sigma}_0
\tag{$\spadesuit$}
\end{align*}
$$

Applying [matrix inversion lemma](#useful-matrix-identities) to $\left( \mathbf{X}^\top \mathbf{X} + \sigma^{2}\boldsymbol{\Sigma}_0^{-1} \right)^{-1}$ yields

$$
\begin{align*}
\left( \mathbf{X}^\top \mathbf{X} + \sigma^{2}\boldsymbol{\Sigma}_0^{-1} \right)^{-1}
&= \sigma^{-2} \boldsymbol{\Sigma}_0 - \sigma^{-2} \boldsymbol{\Sigma}_0 \mathbf{X}^\top \left( \mathbf{X} \sigma^{-2} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \mathbf{I}_n \right)^{-1} \mathbf{X} \sigma^{-2} \boldsymbol{\Sigma}_0
\\
&= \sigma^{-2} \boldsymbol{\Sigma}_0 - \sigma^{-2} \boldsymbol{\Sigma}_0 \mathbf{X}^\top \left( \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \sigma^2 \mathbf{I}_n \right)^{-1} \mathbf{X} \boldsymbol{\Sigma}_0
\end{align*}
$$

Multiplying both sides by $\sigma^2$ gives $(\spadesuit)$.

To show $(\heartsuit)$, we multiply the above equation both sides by $\mathbf{X}^\top$:

$$
\left( \mathbf{X}^\top \mathbf{X} + \sigma^{2}\boldsymbol{\Sigma}_0^{-1} \right)^{-1} \mathbf{X}^\top
= \sigma^{-2} \boldsymbol{\Sigma}_0 \mathbf{X}^\top -
  \sigma^{-2} \boldsymbol{\Sigma}_0 \mathbf{X}^\top
  \boxed{\left( \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \sigma^2 \mathbf{I}_n \right)^{-1} \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top}
$$

The boxed part can be simplified by the identity $(\mathbf{A} + \mathbf{B})^{-1} \mathbf{A} = \mathbf{I} - (\mathbf{A} + \mathbf{B})^{-1} \mathbf{B}$:

$$
\left( \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \sigma^2 \mathbf{I}_n \right)^{-1} \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top
= \mathbf{I}_n - \sigma^2 \left( \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \sigma^2 \mathbf{I}_n \right)^{-1}
$$

Hence, we conclude the equality $(\heartsuit)$:

$$
\begin{align*}
\left( \mathbf{X}^\top \mathbf{X} + \sigma^{2}\boldsymbol{\Sigma}_0^{-1} \right)^{-1} \mathbf{X}^\top
&= \sigma^{-2} \boldsymbol{\Sigma}_0 \mathbf{X}^\top -
  \sigma^{-2} \boldsymbol{\Sigma}_0 \mathbf{X}^\top
  \left[
    \mathbf{I}_n - \sigma^2 \left( \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \sigma^2 \mathbf{I}_n \right)^{-1}
  \right]
\\
&= \boldsymbol{\Sigma}_0 \mathbf{X}^\top \left( \mathbf{X} \boldsymbol{\Sigma}_0 \mathbf{X}^\top + \sigma^2 \mathbf{I}_n \right)^{-1}
\tag*{$\blacksquare$}
\end{align*}
$$

## Online Bayesian Linear Regression

What if the data is collected sequentially instead of all at once? We can apply ***recursive Bayesian inference*** for $\mathbf{w}$ in our linear model. This procedure is called ***online Bayesian linear regression***. For cleaner notation, we define

$$
\begin{align}
D_{1:t} &\triangleq
\begin{cases}
  \{(\mathbf{x}_i, y_i)\}_{i=1}^{t}, & t\ge 1
  \\
  \varnothing, & t=0
\end{cases}
\end{align}
$$

Before we see any data, we put a prior on $\mathbf{w}$ like before:

$$
p(\mathbf{w}) = \mathcal N(\mathbf{w} \mid \mathbf{w}_0, \boldsymbol{\Sigma}_0)
$$

Remarks:

* Here, we simply write $p(\mathbf{w})$ instead of $p(\mathbf{w} \mid D_{1:0})$ or $p(\mathbf{w} \mid \varnothing)$ to denote the prior before we see any data.
* In practice, we typically choose $\mathbf{w}_0 = \mathbf{0}$ and $\boldsymbol{\Sigma}_0 = \sigma_0^2 \mathbf{I}$ as in standard MAP estimation.

For each $t=1,2,\dots$, we use the old posterior as the current prior:

$$
\begin{align}
p(\mathbf{w} \mid D_{1:t-1}) = \mathcal N(\mathbf{w} \mid \mathbf{w}_{t-1}, \boldsymbol{\Sigma}_{t-1})
\end{align}
$$

Remarks:

* By $y_t = \mathbf{w}^\top \mathbf{x}_t + \varepsilon_t$, the prior predictive distribution is
  > $$
  > \begin{align}
  > p(y_t \mid \mathbf{x}_t, D_{1:t-1}) = \mathcal N(y_t \mid \mathbf{w}_{t-1}^\top \mathbf{x}_{t},\: \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t} + \sigma^2)
  > \end{align}
  > $$
* Namely, we can predict $y_t$ by multiplying the prior mean $\mathbf{w}_{t-1}$ (i.e. old MAP estimate of $\mathbf{w}$) with current input $\mathbf{x}_t$.
* The uncertainty in $y_t$ comes from the uncertainty in $\mathbf{w}$ and the observation noise $\varepsilon_t$.

After observing $y_t$, we update this prior to the posterior:

$$
\begin{align}
p(\mathbf{w} \mid D_{1:t}) = \mathcal N(\mathbf{w} \mid \mathbf{w}_{t}, \boldsymbol{\Sigma}_{t})
\end{align}
$$

where the posterior mean and covariance are updated as

> $$
> \begin{align}
> \boldsymbol{\Sigma}_{t}
> &= \left( \boldsymbol{\Sigma}_{t-1}^{-1} + \sigma^{-2} \mathbf{x}_{t} \mathbf{x}_{t}^\top \right)^{-1}
> \\[6pt]
> \mathbf{w}_{t}
> &= \boldsymbol{\Sigma}_{t} \left(  \boldsymbol{\Sigma}_{t-1}^{-1} \mathbf{w}_{t-1} + \sigma^{-2} \mathbf{x}_{t} y_{t} \right)
> \\
> &= \mathbf{w}_{t-1} + \sigma^{-2} \boldsymbol{\Sigma}_{t} \mathbf{x}_{t} \left( y_{t} - \mathbf{w}_{t-1}^\top \mathbf{x}_{t} \right)
> \end{align}
> $$

Remarks:

* Updating $\boldsymbol{\Sigma}_t \in\mathbb R^{d\times d}$ requires matrix inversion at each step, which costs $O(d^3)$. We will address this issue in the next section.
* $y_{t} - \mathbf{w}_{t-1}^\top \mathbf{x}_{t} \in\mathbb R$ is the residual. It is the difference between observed label $y_{t}$ and the prediction $\mathbf{w}_{t-1}^\top \mathbf{x}_{t}$ based on the prior mean.
* The update to $\mathbf{w}_t$ corrects $\mathbf{w}_{t-1}$ in the direction of the gain $\mathbf{k}_t = \sigma^{-2} \boldsymbol{\Sigma}_{t} \mathbf{x}_{t} \in\mathbb R^{d}$. A larger residual or lower observation noise (i.e. smaller $\sigma$) results in a larger correction.

*Proof*: The update rule follows directly from the offline Bayesian linear regression

$$
\begin{align*}
\boldsymbol{\Sigma}_n
&= \left( \boldsymbol{\Sigma}_0^{-1} + \sigma^{-2} \mathbf{X}^\top \mathbf{X} \right)^{-1}
\\[6pt]
\mathbf{w}_n
&= \boldsymbol{\Sigma}_n \left( \boldsymbol{\Sigma}_0^{-1} \mathbf{w}_0 + \sigma^{-2} \mathbf{X}^\top \mathbf{y} \right)
\\
&= \mathbf{w}_0 + \sigma^{-2} \boldsymbol{\Sigma}_n \mathbf{X}^\top \left( \mathbf{y} - \mathbf{X} \mathbf{w}_0 \right)
\end{align*}
$$

by assuming

$$
\begin{align*}
&\text{prior: }
\cancel{\mathbf{w}_0} \to \mathbf{w}_{t-1}, \quad
\cancel{\boldsymbol{\Sigma}_0} \to \boldsymbol{\Sigma}_{t-1}
\\
&\text{new observation: }
(\mathbf x_t, y_t) \implies n=1, \: \mathbf X = \mathbf x_t^\top, \: \mathbf{y} = y_t
\\
&\text{posterior: }
\cancel{\mathbf{w}_n} \to \mathbf{w}_t, \quad
\cancel{\boldsymbol{\Sigma}_n} \to \boldsymbol{\Sigma}_t
\tag*{$\blacksquare$}
\end{align*}
$$

### Avoiding Matrix Inversion

Can we compute $\boldsymbol{\Sigma}_t \in\mathbb R^{d\times d}$ without matrix inversion which requires $O(d^3)$ at every time step?

Applying the **matrix inversion lemma** (see Appendix) to

$$
\boldsymbol{\Sigma}_{t} = \left( \boldsymbol{\Sigma}_{t-1}^{-1} + \sigma^{-2} \mathbf{x}_{t} \mathbf{x}_{t}^\top \right)^{-1},
$$

we obtain

$$
\begin{align}
\boldsymbol{\Sigma}_{t}
&= \boldsymbol{\Sigma}_{t-1} - \frac{\boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t} \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1}}{\sigma^2 + \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}}
\\
&= \boldsymbol{\Sigma}_{t-1} - \frac{(\boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}) (\boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t})^\top}{\sigma^2 + \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}}
\end{align}
$$

Remarks:

* The 2nd equality follows from the symmetry of the covariance matrix $\boldsymbol{\Sigma}_{t-1}$.
* This update rule only requires computing matrix-vector multiplication, outer product, and scalar division. Hence, the computational complexity is reduced to $O(d^2)$.

### Gain Vector

Recall the gain vector is defined as

$$
\begin{align}
\mathbf{k}_t = \sigma^{-2} \boldsymbol{\Sigma}_{t} \mathbf{x}_{t} \in\mathbb R^{d}
\end{align}
$$

Using the inversion-free update rule for $\boldsymbol{\Sigma}_t$, we can express the gain as

> $$
> \begin{align}
> \mathbf{k}_t = \frac{\boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}}{\sigma^{2} + \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}}
> \end{align}
> $$

Remarks:

* The denominator $\sigma^2 + \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}$ is the variance of the predictive distribution $p(y_t \mid \mathbf{x}_t, D_{1:t-1})$ before we observe $y_t$.
* Comparing both expressions of $\mathbf{k}_t$, we see that the correction direction $\boldsymbol{\Sigma}_{t} \mathbf{x}_{t}$ is the same as $\boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}$.

*Proof*: The 2nd expression follows from some simple algebra:
$$
\begin{align*}
\mathbf{k}_t
&= \sigma^{-2} \left( \boldsymbol{\Sigma}_{t-1} - \frac{\boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t} \, \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1}}{\sigma^2 + \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}} \right) \mathbf{x}_{t}
\\
&= \sigma^{-2} \left( \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t} - \frac{\boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t} \cdot \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}}{\sigma^2 + \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}} \right)
\\
&= \sigma^{-2} \left( 1 - \frac{\mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}}{\sigma^2 + \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}} \right) \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}
\\
&= \frac{1}{\sigma^{2} + \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}} \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}
\tag*{$\blacksquare$}
\end{align*}
$$

Note that the update to $\boldsymbol{\Sigma}_{t}$ requires computing the outer product of $\boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}$, which is just a scalar multitple of the gain $\mathbf{k}_t$. Hence, we can express $\boldsymbol{\Sigma}_{t}$ explicitly in terms of $\mathbf{k}_t$.

> $$
> \begin{align}
> \boldsymbol{\Sigma}_{t}
> &= \boldsymbol{\Sigma}_{t-1} - \left( \sigma^2 + \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t} \right) \mathbf{k}_t \mathbf{k}_t^\top
> \end{align}
> $$

* The correction term is positive semidefinite because it is the outer product $\mathbf{k}_t \mathbf{k}_t^\top$ scaled by the prior predictive variance $\sigma^2 + \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}$ (a non negative number). See Appendix for the positive semidefiniteness of outer product.
* Thus, $\boldsymbol{\Sigma}_{t}$ is computed by subtracting a positive semidefinite matrix from $\boldsymbol{\Sigma}_{t-1}$. Intuitively, this means the uncertainty in $\mathbf{w}$ shrinks over time as more data is assimilated.

### The Complete Algorithm

> Init: $\mathbf{w}_0 \in\mathbb R^{d}, \boldsymbol{\Sigma}_0 \in\mathbb R^{d \times d}$  
> For $t=1,2,\dots$, do:  
> $\qquad$ Prior prediction (mean and variance) of $y_t$:
> $$
> \begin{align}
> \hat{y}_t &=  \mathbf{w}_{t-1}^\top \mathbf{x}_{t} \\
> s^2_{t} &= \sigma^2 + \mathbf{x}_{t}^\top \boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}
> \end{align}
> $$
>
> $\qquad$ Compute the gain vector $\mathbf{k}_t$:  
>
> $$
> \begin{align}
> \mathbf{k}_t = \frac{\boldsymbol{\Sigma}_{t-1} \mathbf{x}_{t}}{s^2_{t}}
> \end{align}
> $$
>
> $\qquad$ Update the posterior mean of $\mathbf{w}$:  
>
> $$
> \begin{align}
> \mathbf{w}_{t}
> &= \mathbf{w}_{t-1} + \mathbf{k}_{t} \left( y_{t} - \hat{y}_t \right)
> \end{align}
> $$
>
> $\qquad$ Update the posterior variance of $\mathbf{w}$:  
>
> $$
> \begin{align}
> \boldsymbol{\Sigma}_{t}
> &= \boldsymbol{\Sigma}_{t-1} - s^2_{t} \, \mathbf{k}_t \mathbf{k}_t^\top
> \end{align}
> $$

Remarks:

* Online Bayesian linear regression requires $O(d^2)$ computation per time step. Over $n$ time steps, the total computational cost is $O(nd^2)$.
* The residual $y_t-\hat y_t$ and the gain vector $\mathbf{k}_t$ correspond to the ***innovation*** and the ***Kalman gain*** in the Kalman filter.

### Connection to the Kalman Filter

Recall that all observations share the same unknown weight vector $\mathbf{w}$. What if we treat $\mathbf{w}$ as the latent state in a Kalman filter?

Denote the state vector at time step $t$ by $\mathbf{z}_t$. Since $\mathbf{z}_t=\mathbf{w}$ for all $t$, we can reformulate our linear regression model as

$$
\begin{align}
\mathbf{z}_t &= \mathbf{z}_{t-1} \\
y_t &= \mathbf{x}_t^\top \mathbf{z}_t + \varepsilon_t, \quad \varepsilon_t \stackrel{\text{iid}}{\sim} \mathcal N(0, \sigma^2)
\end{align}
$$

where $\mathbf{z}_0 = \mathbf{w} \sim \mathcal N(\mathbf{w}_0, \boldsymbol{\Sigma}_0)$.

Remarks:

* The state transition matrix is $\mathbf{I}_d$ and there is no process noise.
* $\mathbf{x}_t^\top$ is the observation matrix and $y_t$ is the scalar observation with noise variance $\sigma^2$.

Hence, online Bayesian linear regression is a special case of the Kalman filter. The ***filtering distribution*** (prediction step of the Kalman filter) coincides with the posterior distribution of $\mathbf{w}$ after observing $(\mathbf x_t, y_t)$.

$$
\begin{align}
p(\mathbf{z}_t \mid D_{1:t}) &= \mathcal N(\mathbf{z}_t \mid \mathbf{w}_t, \boldsymbol{\Sigma}_t)
\end{align}
$$

## Appendix

### Conditional Probability

Let $X,Y,Z$ be random variables. Then,

$$
\begin{align}
p(z \mid x,y) = \frac{p(z \mid x) \cdot p(y \mid z,x)}{p(y \mid x)}
\end{align}
$$

If $X$ and $Y$ are independent, then

$$
\begin{align}
p(z \mid x,y) = \frac{p(z \mid x) \cdot p(y \mid z,x)}{p(y)}
\end{align}
$$

If $X$ and $Y$ are conditionally independent given $Z$ , then

$$
\begin{align}
p(z \mid x,y) = \frac{p(z \mid x) \cdot p(y \mid z)}{p(y \mid x)}
\end{align}
$$

If $X$ and $Y$ are both independent and conditionally independent given $Z$ , then

$$
\begin{align}
p(z \mid x,y) = \frac{p(z \mid x) \cdot p(y \mid z)}{p(y)}
\end{align}
$$

### Useful Matrix Identities

**Inverse of matrix sum**  
Let  $\mathbf{A}, \mathbf{B} \in\mathbb R^{n \times n}$. Suppose $(\mathbf{A} + \mathbf{B})$ is invertible. Then,

$$
\begin{align}
\mathbf{A} (\mathbf{A} + \mathbf{B})^{-1}
&= \mathbf{I} - \mathbf{B} (\mathbf{A} + \mathbf{B})^{-1}
\end{align}
$$

Special case: $\mathbf{B} = \lambda \mathbf{I}$. Then,

$$
\begin{align}
\mathbf{A} (\mathbf{A} + \lambda \mathbf{I})^{-1}
&= \mathbf{I} - \lambda (\mathbf{A} + \lambda \mathbf{I})^{-1}
\end{align}
$$

*Proof*: By assumption,

$$
\begin{align*}
(\mathbf{A} + \mathbf{B}) (\mathbf{A} + \mathbf{B})^{-1}
&= \mathbf{I}
\\
\mathbf{A} (\mathbf{A} + \mathbf{B})^{-1}  + \mathbf{B} (\mathbf{A} + \mathbf{B})^{-1}
&= \mathbf{I}
\\
\mathbf{A} (\mathbf{A} + \mathbf{B})^{-1}
&= \mathbf{I} - \mathbf{B} (\mathbf{A} + \mathbf{B})^{-1}
\tag*{$\blacksquare$}
\end{align*}
$$

**Matrix Inversion Lemma**  
Let $\mathbf{A}\in\mathbb R^{n \times n}$ and $\mathbf{C}\in\mathbb R^{m \times m}$ be invertible. Let $\mathbf{U}\in\mathbb R^{n \times m}$ and $\mathbf{V}\in\mathbb R^{m \times n}$.

$$
\begin{align}
\left( \mathbf{A} + \mathbf{U} \mathbf{C} \mathbf{V} \right)^{-1}
= \mathbf{A}^{-1} - \mathbf{A}^{-1} \mathbf{U} \left( \mathbf{C}^{-1} + \mathbf{V} \mathbf{A}^{-1} \mathbf{U} \right)^{-1} \mathbf{V} \mathbf{A}^{-1}
\end{align}
$$

Special cases:

* Let $\mathbf{C} = \mathbf{I}$. Then,
  $$
  \begin{align}
  \left( \mathbf{A} + \mathbf{U} \mathbf{V} \right)^{-1}
  = \mathbf{A}^{-1} - \mathbf{A}^{-1} \mathbf{U} \left( \mathbf{I} + \mathbf{V} \mathbf{A}^{-1} \mathbf{U} \right)^{-1} \mathbf{V} \mathbf{A}^{-1}
  \end{align}
  $$

* Let $m=1$, $\mathbf{C} = 1$, $\mathbf{U} = \mathbf{u} \in\mathbb R^{n \times 1}$ and $\mathbf{V} = \mathbf{v}^\top \in\mathbb R^{1 \times n}$. Then,

  $$
  \begin{align}
  \left( \mathbf{A} + \mathbf{u} \mathbf{v}^\top \right)^{-1}
  = \mathbf{A}^{-1} - \frac{\mathbf{A}^{-1} \mathbf{u} \mathbf{v}^\top \mathbf{A}^{-1}}{1 + \mathbf{v}^\top \mathbf{A}^{-1} \mathbf{u}}
  \end{align}
  $$

  If $\mathbf{A}$ is symmetric in addition, then,

  $$
  \begin{align}
  \left( \mathbf{A} + \mathbf{u} \mathbf{v}^\top \right)^{-1}
  = \mathbf{A}^{-1} - \frac{(\mathbf{A}^{-1} \mathbf{u}) (\mathbf{A}^{-1} \mathbf{v})^\top}{1 + \mathbf{v}^\top \mathbf{A}^{-1} \mathbf{u}}
  \end{align}
  $$

* Let $m=n$, $\mathbf{C} = \mathbf{B}$, $\mathbf{U} = \mathbf{I}$ and $\mathbf{V} = \mathbf{I}$. Then,

  $$
  \begin{align}
  \left( \mathbf{A} + \mathbf{B} \right)^{-1}
  = \mathbf{A}^{-1} - \mathbf{A}^{-1} \left( \mathbf{A}^{-1} + \mathbf{B}^{-1} \right)^{-1} \mathbf{A}^{-1}
  \end{align}
  $$

**Outer Products**  
The outer product of two vectors $\mathbf u \in\mathbb R^m, \mathbf v \in\mathbb R^n$ is a matrix, defined by $\mathbf u \mathbf v^\top \in\mathbb R^{m \times n}$.

**Fact**: For $\mathbf u = \mathbf v$, the outer product $\mathbf u \mathbf u^\top$ is always positive semidefinite.

*Proof*: For any $\mathbf x \ne \mathbf 0$, we see that the quadratic form is non negative as
$$
\mathbf x^\top (\mathbf u \mathbf u^\top)\mathbf x
= (\mathbf x^\top \mathbf u) (\mathbf u^\top\mathbf x)
= (\mathbf x^\top \mathbf u)^2
\ge 0
\tag*{$\blacksquare$}
$$
