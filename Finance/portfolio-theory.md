---
title: "Portfolio Theory"
author: "Ke Zhang"
date: "2025"
fontsize: 12pt
---

# Portfolio Theory

[toc]

## Asset

### Single Asset

A single **asset** is modeled as a random variable $r$ representing its **rate of return** (typically expressed as a decimal or percentage). We define:

* $\mu = \mathbb{E}[r]$: **expected return** of the asset  
* $\sigma^2 = \mathbb{V}(r)$: **variance** of the asset'  
* $\sigma = \sqrt{\mathbb{V}(r)}$: **volatility** (standard deviation) of the asset  

Given an asset, an investor can take three main positions:

* **Long**: buy the asset expecting its price to rise. This is the standard form of investment.  
* **Short**: Borrow the asset and sell it immediately, expecting its price to fall so it can be repurchased later at a lower price and returned to the lender.  
* **Leverage**: Use borrowed capital to buy more of the asset than he could otherwise afford, amplifying both potential gains and losses.  

### Multiple Assets

Multiple assets are modeled as a random vector

$$
\begin{align}
\mathbf{r} = (r_1, \dots, r_n)^\top
\end{align}
$$

where each $r_i$ represents the return of asset $i$. Analogously, we define

* expected return vector:
  $$
  \begin{align}
  \boldsymbol{\mu} = \mathbb E[\mathbf{r}] = (\mu_1, \dots, \mu_n)^\top
  \end{align}
  $$

* covariance matrix:
  $$
  \begin{align}
  \boldsymbol{\Sigma} &= \mathbb E[\mathbf{r} \mathbf{r}^\top] =
  \begin{bmatrix}
  \sigma_{11} & \dots & \sigma_{1n} \\
  \vdots & \ddots & \vdots \\
  \sigma_{n1} & \dots & \sigma_{nn} 
  \end{bmatrix}
  \\
  \sigma_{ij} &= \mathrm{Cov}(r_i, r_j)
  \end{align}
  $$

* Correlation coefficient:
  $$
  \begin{align}
  \rho_{ij} = \frac{\sigma_{ij}}{\sigma_i \sigma_j}
  \end{align}
  $$

Remarks:

* For each asset $i$, one can take a long, short, or leveraged position.
* The correlation coefficient describes how correlated two assets are. By Cauchy-Schwarz inequality, $-1 \le \rho_{ij} \le 1$.
  * $\rho_{ij} > 0$: two assets are positively correlated. e.g. S&P 500 and Nasdaq indices.
  * $\rho_{ij} = 0$: two assets are uncorrelated. e.g. Fine art and stocks.
  * $\rho_{ij} < 0$: two assets are negatively correlated. e.g. Stocks and Bonds.
  * $\rho_{ij} = \pm 1$: two assets are perfectly pos/neg correlated. Rare in real life.

## Portfolio

A **portfolio** is a collection of assets. Suppose there are $n$ assets; a portfolio assigns each asset a weight $w_i \in \mathbb R$ such that the weights sum to 1.

$$
\begin{align}
\sum_{i=1}^n w_i = 1
\end{align}
$$

Remarks:

* $w_i \in\mathbb{R}$ allows short-selling ($w_i < 0$) or leveraging ($w_i > 1$) asset $i$.
* If we restrict to long-only portfolios, we require $w_i \in [0,1]$ for all $i$.

**Example 1** – No short-selling and no leverage:  
You have \$100. You invest \$60 in Apple and \$40 in Tesla:
$$
w_{\text{Apple}} = 0.6, \quad w_{\text{Tesla}} = 0.4
$$

**Example 2** – Short-selling and leverage:  
You have \$100. You are pessimistic about Tesla, and optimistic about Apple. You borrow \$30 worth of Tesla and short-sell it. Now you have \$130 cash, all invested in Apple:
$$
w_{\text{Apple}} = 1.3, \quad w_{\text{Tesla}} = -0.3
$$

### Formal Setup

Let

* $r_i$ denote the return of $i$-th asset.

* $\mathbf{r}$ denote the random vector consisting of $r_1,\dots,r_n$.

* $\boldsymbol{\mu}$ and $\boldsymbol{\Sigma}$ denote the mean and covariance matrix of $\mathbf{r}$.

A portfolio is then represented by a vector $\mathbf{w} \in \mathbb{R}^n$ on the hyperplane:

$$
\begin{align}
\mathbf{1}^\top \mathbf{w} &= 1
\end{align}
$$

For long-only portfolios, we further require $\mathbf{w} \ge \mathbf{0}$. In this case, the feasible set of portfolio weights is the unit simplex in $\mathbb{R}^n$.

The portfolio return is modeled by the random variable

$$
\begin{align}
r_p
&= \mathbf{w}^\top \mathbf{r}
\end{align}
$$

The expected return and the variance of the portfolio is then

$$
\begin{align}
\mu_p &\triangleq \mathbb E[r_p] = \mathbf{w}^\top \boldsymbol{\mu} \\
\sigma_p^2 &\triangleq \mathbb{V}[r_p] = \mathbf{w}^\top \boldsymbol{\Sigma} \ \mathbf{w}
\end{align}
$$

*Proof*: Here, we derive the expression of $\mathbb{V}[r_p] = \mathbf{w}^\top \boldsymbol{\Sigma}\ \mathbf{w}$.

$$
\begin{align*}
\mathbb{V}[r_p]
&= \mathbb E[r_p^2] - \mathbb E[r_p]^2 \\
&= \mathbb E[\mathbf{w}^\top \mathbf{r} \mathbf{r}^\top \mathbf{w}] - \mathbf{w}^\top \boldsymbol{\mu}  \boldsymbol{\mu}^\top \mathbf{w} \\
&= \mathbf{w}^\top \underbrace{
    \left(\mathbb E[\mathbf{r} \mathbf{r}^\top] - \boldsymbol{\mu}  \boldsymbol{\mu}^\top \right)
    }_{\boldsymbol{\Sigma}} \mathbf{w}
\tag*{$\blacksquare$}
\end{align*}
$$

Equivalent scalar notation:

$$
\begin{align}
r_p &= \sum_{i=1}^n w_i r_i \\
\mu_p &\triangleq \mathbb E[r_p] = \sum_{i=1}^n w_i \mu_i \\
\sigma_p^2 &\triangleq \mathbb{V}[r_p] = \sum_{i=1}^n \sum_{j=1}^n w_i w_j \sigma_{ij}
\end{align}
$$
**Key Observation**: Portfolio variance is **not** simply the weighted sum of individual variances:
$$
\sigma_p^2 = \sum_{k=1}^n w_k^2 \sigma_k^2 + \sum_{i=1}^n \sum_{j \ne i} w_i w_j \sigma_{ij}
$$

### Mean-Variance Analysis

Portfolio theory assumes that investors are rational in the following sense:

* **Profit-seeking**: Given two assets with the same risk, the investor prefers the one with higher expected return.
* **Risk-averse**: Given two assets with the same expected return, the investor prefers the one with lower volatility.

<img src="./figs/portfolio_comparison.pdf" alt="Portfolio Comparison" style="zoom:100%;" />

Consider three portfolio A, B, C in the above figure. A rational investor would

* prefer A over B because they have the same volatility but A has higher expected return
* prefer C over B because they have the same expected return but C has less volatility.

To summarize, a rational investor would like a portfolio located in the top left region of the mean-volatility space.

Remarks:

* For visualization, we often use mean-volatility space since they have the same unit (in %).
* For mathematical derivation, we apply mean-variance analysis because variance is algebraically cleaner to work with.

For long-only portfolio

Fundamental questions in portfolio theory:

1. Which region in the mean-volatility space is feasible?
2. Which part of feasible region represents suboptimal portfolio (and thus should be avoided)?
3. How to specify optimal portfolio?

## Two-Asset Diversification

We now consider portfolio consisting of two assets. For simplicity, we let

$$
w_1 = w, \quad w_2 = 1-w
$$

From [formal setup](#formal-setup), we know

$$
\begin{align}
\mu_p &= \mu_1 w + \mu_2 (1-w) \\
\sigma_p^2 &= \sigma_1^2 w^2 + \sigma_2^2(1-w)^2 + 2\sigma_{12} w(1-w)
\end{align}
$$

Hence, the feasible set is a curve parameterized by $w$.

$$
\begin{align}
\begin{bmatrix}
\sigma_p \\
\mu_p
\end{bmatrix}
=
\begin{bmatrix}
\sqrt{\sigma_1^2 w^2 + \sigma_2^2(1-w)^2 + 2\sigma_{12} w(1-w)} \\
\mu_1 w + \mu_2 (1-w)
\end{bmatrix}
\end{align}
$$

Remarks:

* As $w$ varies, the portfolio moves along the curve in $(\sigma, \mu)$ space. Each $w$ corresponds to a unique portfolio.
* The feasible set always includes the points $(\sigma_1, \mu_1)$ and $(\sigma_2, \mu_2)$, corresponding to going all-in on asset 1 ($w=1$) or asset 2 ($w=0$), respectively.

### Minimum-Risk Portfolio

Which portfolio achieves the lowest volatility? To answer this question, we let the gradient of the variance equal to zero.

$$
\begin{align}
\frac{d\sigma_p^2}{dw} = 2\sigma_1^2 w - 2\sigma_2^2(1-w) + 2\sigma_{12} (1-2w) = 0
\end{align}
$$

Solving this equation, we get

$$
\begin{align}
w^* = \frac{\sigma_2^2 - \sigma_{12}}{\sigma_1^2 + \sigma_2^2 - 2\sigma_{12}}
\end{align}
$$

The minimum variance is then

$$
\begin{align}
\sigma_p^2(w^*) = \frac{\sigma_1^2 \sigma_2^2 - \sigma_{12}^2}{\sigma_1^2 + \sigma_2^2 - 2\sigma_{12}}
\end{align}
$$

The corresponding expected return is
$$
\begin{align}
\mu_p(w^*) = \frac{\sigma_2^2 \mu_1 + \sigma_1^2 \mu_2 - \sigma_{12}(\mu_1 + \mu_2)}{\sigma_1^2 + \sigma_2^2 - 2\sigma_{12}}
\end{align}
$$

It is easy to verify that

$$
\begin{align}
\sigma_p^2(w^*) &\le \min\{\sigma_1^2, \sigma_2^2\}, \quad \forall w \in\mathbb R \\
\mu_p(w^*) &\ge \min\{\mu_1, \mu_2\}, \quad \forall w \in[0,1]
\end{align}
$$

Namely, the minimum variance portfolio

* has no higher volatility than the less risky asset
* gives a return that is no worse than the less rewarding asset.

### Shape of Feasible Set

The shape of the feasible set depends on $\mu_1$, $\mu_2$, $\sigma_1$, $\sigma_2$ and $\rho_{12}$

1. If $\mu_1 = \mu_2$, the feasible set is a horizontal line that is left-bounded by the minimum variance point and unbounded to the right.
2. If $\mu_1 \ne \mu_2$, the shape of feasible set is summarized below.

| Shape | $\rho_{12} = 1$ | $\rho_{12} = -1$ | $\rho_{12} \ne \pm 1$ |
| ----- | --------------- | ---------------- | --------------------- |
| $\sigma_1 = \sigma_2$ | vertical line | V-shaped lines | Hyperbola |
| $\sigma_1 \ne\sigma_2$ | V-shaped lines| V-shaped lines | Hyperbola |

Remarks:

* The summary assumes $w \in \mathbb R$, i.e. short-selling and leverage are possible. See [appendix](#proof-shape-of-two-asset-feasible-set) for a proof.
* If we restrict to long-only portfolios ($w \in [0,1]$), the feasible set becomes a segment of the curve connecting $(\sigma_1, \mu_1)$ and $(\sigma_2, \mu_2)$.

### The Efficient Frontier

Assume

$$
\mu_1 < \mu_2, \: \sigma_1 < \sigma_2
$$

This reflects the typical tradeoff that assets with higher expected returns also tend to have higher risk.

Consider the case where $\rho_{12} \ne 1$. Suppose we start by allocating the entire portfolio to asset 1 (the less risky asset). If we shift a small fraction from asset 1 to asset 2 (the riskier asset), the portfolio’s expected return $\mu_p$ increases while volatility $\sigma_p$ actually decreases. Namely,

> **Diversification help reduce volatility**.

This is counterintuitive at first glance:

* Adding a bit of riskier asset **reduces** overall portfolio volatility.
* Going all-in on the less risky asset is strictly worse (lower return and higher risk).

When assets are not perfectly positively correlated ($\rho_{12} \ne 1$), their return fluctuations tend to offset each other. This diversification effect reduces overall variance. The reduction of variance is even higher if two assets are negatively correlated ($\rho_{12} < 0$).

Therefore, on the hyperbola:

* All points below the minimum variance point are strictly dominated—they offer lower returns for higher risk. The corresponding portfolios are suboptimal.
* The segment above the minimum variance point is known as the ***efficient frontier***. Portfolios on this frontier cannot be improved in both risk and return simultaneously. Moving upward along the frontier means accepting more risk in exchange for higher expected return.

## Multi-Asset Diversification

Now, consider a portfolio consisting of $n \ge 3$ assets. We assume in the following that

1. $\boldsymbol{\mu} \notin \operatorname{span}(\mathbf{1})$. i.e. not all assets have the same expected return.
2. $\boldsymbol{\Sigma}$ is positive definite. i.e. no asset is a linear combination of other assets.

The feasible set of portfolio returns and volatilities is

$$
\begin{align}
\begin{bmatrix}
  \sigma_p \\ \mu_p
\end{bmatrix}
&=
\begin{bmatrix}
  \sqrt{\mathbf{w}^\top \boldsymbol{\Sigma} \ \mathbf{w}} \\
  \mathbf{w}^\top \boldsymbol{\mu}  \\
\end{bmatrix}
\quad
\text{s.t.} \quad \mathbf{1}^\top \mathbf{w} = 1
\end{align}
$$

Remarks:

* Unless otherwise specified, we allow short-selling and leverage. i.e., $\mathbf{w}$ can take any value on the hyperplane $\mathbf{1}^\top \mathbf{w} = 1$.

* Unlike the two-asset case, the feasible set is no longer a curve but an area in $(\sigma, \mu)$ space when $n>2$. In fact, the portfolio variance is unbounded when we allow short selling and leverage.  
$\to$ See [appendix](#proof-unbounded-variance-of-multi-asset-portfolio) for a proof.

### Mean-Variance Optimization

To balance the portfolio return and volatilities, we fix the target expected return $\mu_p$ and minimize the portfolio variance. Formally, we solve the optimization problem

$$
\begin{align}
\min_{\mathbf{w}} & \quad \frac{1}{2}\, \mathbf{w}^\top \boldsymbol{\Sigma} \, \mathbf{w} \\
\text{s.t.} & \quad \boldsymbol{\mu}^\top \mathbf{w} = \mu_p, \quad \mathbf{1}^\top \mathbf{w} = 1
\end{align}
$$

The corresponding Lagrangian is

$$
\begin{align}
L(\mathbf{w}, \alpha, \beta) =
\frac{1}{2}\, \mathbf{w}^\top \boldsymbol{\Sigma} \ \mathbf{w} - \alpha(\boldsymbol{\mu}^\top \mathbf{w} - \mu_p) - \beta(\mathbf{1}^\top \mathbf{w} - 1)
\end{align}
$$

The stationarity condition $\nabla_{\mathbf{w}} L = \mathbf{0}$ gives

$$
\mathbf{w}
= \boldsymbol{\Sigma}^{-1} (\alpha\boldsymbol{\mu} + \beta\mathbf{1})
= \boldsymbol{\Sigma}^{-1} \begin{bmatrix} \boldsymbol{\mu} & \mathbf{1} \end{bmatrix}
  \begin{bmatrix}  \alpha \\ \beta \end{bmatrix}
$$

Combining with the primal feasibility constraints,

$$
\begin{align*}
\begin{bmatrix} \boldsymbol{\mu}^\top \\ \mathbf{1}^\top \end{bmatrix} \mathbf{w}
&= \begin{bmatrix} \mu_p \\ 1 \end{bmatrix}
\\
\begin{bmatrix} \boldsymbol{\mu}^\top \\ \mathbf{1}^\top \end{bmatrix}
\boldsymbol{\Sigma}^{-1} \begin{bmatrix} \boldsymbol{\mu} & \mathbf{1} \end{bmatrix}
\begin{bmatrix}  \alpha \\ \beta \end{bmatrix}
&= \begin{bmatrix} \mu_p \\ 1 \end{bmatrix}
\end{align*}
$$

we obtain a linear system of equations in Lagrange multipliers $\alpha$ and $\beta$:

$$
\begin{align}
\underbrace{
\begin{bmatrix}
  \langle \boldsymbol{\mu}, \boldsymbol{\mu} \rangle_{\boldsymbol{\Sigma}^{-1}} & \langle \boldsymbol{\mu}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}}  \\
  \langle \mathbf{1}, \boldsymbol{\mu} \rangle_{\boldsymbol{\Sigma}^{-1}} & \langle \mathbf{1}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}} 
\end{bmatrix}
}_{\mathbf{G}}
\begin{bmatrix}
  \alpha \\ \beta
\end{bmatrix}
=
\begin{bmatrix}
  \mu_p \\ 1
\end{bmatrix}
\end{align}
$$

where $\langle \cdot, \cdot \rangle_{\boldsymbol{\Sigma}^{-1}}$ is the inner product induced by $\boldsymbol{\Sigma}^{-1}$, i.e. $\langle \mathbf{x}, \mathbf{y} \rangle_{\boldsymbol{\Sigma}^{-1}} = \mathbf{x}^\top \boldsymbol{\Sigma}^{-1} \mathbf{y}$.

By Cauchy-Schwarz inequality,

$$
\det(\mathbf{G})
= \langle \boldsymbol{\mu}, \boldsymbol{\mu} \rangle_{\boldsymbol{\Sigma}^{-1}} \langle \mathbf{1}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}} - \langle \boldsymbol{\mu}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}}^2
\ge 0
$$

with equality iff $\boldsymbol{\mu}$ is a scalar multiple of $\mathbf{1}$, which is ruled out by assumption. Hence, $\mathbf{G}$ is invertible and the Lagrange multipliers are uniquely determined by

$$
\begin{align}
\begin{bmatrix}
  \alpha \\ \beta
\end{bmatrix}
&= \mathbf{G}^{-1} \begin{bmatrix} \mu_p \\ 1 \end{bmatrix}
\\
&= \frac{1}{\det(\mathbf{G})}
  \begin{bmatrix}
    \langle \mathbf{1}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}} & -\langle \boldsymbol{\mu}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}}  \\
    -\langle \mathbf{1}, \boldsymbol{\mu} \rangle_{\boldsymbol{\Sigma}^{-1}} & \langle \boldsymbol{\mu}, \boldsymbol{\mu} \rangle_{\boldsymbol{\Sigma}^{-1}}
  \end{bmatrix}
  \begin{bmatrix}
    \mu_p \\ 1
  \end{bmatrix}
\end{align}
$$

The optimal weight vector is

$$
\begin{align}
\mathbf{w}^\star
&= \boldsymbol{\Sigma}^{-1} \begin{bmatrix} \boldsymbol{\mu} & \mathbf{1} \end{bmatrix} \begin{bmatrix}  \alpha \\ \beta \end{bmatrix} \nonumber
\\
&= \boldsymbol{\Sigma}^{-1} \begin{bmatrix} \boldsymbol{\mu} & \mathbf{1} \end{bmatrix} \mathbf{G}^{-1} \begin{bmatrix} \mu_p \\ 1 \end{bmatrix}
\\
&= \frac{1}{\det(\mathbf{G})} \boldsymbol{\Sigma}^{-1} \begin{bmatrix} \boldsymbol{\mu} & \mathbf{1} \end{bmatrix}
  \begin{bmatrix}
    \langle \mathbf{1}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}} & -\langle \boldsymbol{\mu}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}}  \\
    -\langle \mathbf{1}, \boldsymbol{\mu} \rangle_{\boldsymbol{\Sigma}^{-1}} & \langle \boldsymbol{\mu}, \boldsymbol{\mu} \rangle_{\boldsymbol{\Sigma}^{-1}}
  \end{bmatrix}
  \begin{bmatrix}
    \mu_p \\ 1
  \end{bmatrix}
\end{align}
$$

The corresponding minimum variance is

$$
\begin{align}
\sigma_{\min}^2
&= \mathbf{w}^{\star\top} \boldsymbol{\Sigma} \, \mathbf{w}^\star \nonumber \\
&= \begin{bmatrix} \alpha & \beta \end{bmatrix} \begin{bmatrix} \boldsymbol{\mu}^\top \\ \mathbf{1}^\top \end{bmatrix} \boldsymbol{\Sigma}^{-1} \begin{bmatrix} \boldsymbol{\mu} & \mathbf{1} \end{bmatrix} \begin{bmatrix}  \alpha \\ \beta \end{bmatrix} \nonumber \\
&= \begin{bmatrix} \alpha & \beta \end{bmatrix} \mathbf{G} \begin{bmatrix}  \alpha \\ \beta \end{bmatrix} \nonumber \\
&= \begin{bmatrix} \mu_p & 1 \end{bmatrix} \mathbf{G}^{-1} \begin{bmatrix}  \mu_p \\ 1 \end{bmatrix} \\
&= \frac{1}{\det \mathbf{G}} \left[ \langle \mathbf{1}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}} \mu_p^2 - 2\langle \boldsymbol{\mu}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}} \mu_p + \langle \boldsymbol{\mu}, \boldsymbol{\mu} \rangle_{\boldsymbol{\Sigma}^{-1}} \right]
\end{align}
$$

To summarize, for a fixed target return $\mu_p$, the optimal portfolio weights $\mathbf{w}^\star$ achieves the minimum variance $\sigma_{\min}^2$.

### Global Minimum Variance

The minimum variance $\sigma_{\min}^2$ depends on the target return $\mu_p$. What is the minimum variance across all possible target returns? This is known as the **global minimum variance** (GMV):

$$
\begin{align}
\sigma_{\text{GMV}}^2 = \min_{\mu_p} \sigma_{\min}^2(\mu_p)
\end{align}
$$

Recall that $\sigma_{\min}^2(\mu_p)$ is a quadratic function of $\mu_p$. The minimum occurs at

$$
\begin{align}
\mu_{\text{GMV}} = \frac{\langle \boldsymbol{\mu}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}}}{\langle \mathbf{1}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}}}
\end{align}
$$

The corresponding optimal portfolio weights and GMV itself are

$$
\begin{align}
\mathbf{w}_{\text{GMV}}
&= \frac{\boldsymbol{\Sigma}^{-1} \mathbf{1}}{\langle \mathbf{1}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}}}
\\
\sigma_{\text{GMV}}^2
&= \frac{1}{\langle \mathbf{1}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}}}
\end{align}
$$

Remarks:

* The proof is straightforward by using the fact that
  $$
  \begin{align*}
  \mathbf{w}_{\text{GMV}}
  &= \mathbf{w}^\star(\mu_{\text{GMV}}) = \boldsymbol{\Sigma}^{-1} \begin{bmatrix} \boldsymbol{\mu} & \mathbf{1} \end{bmatrix} \mathbf{G}^{-1} \begin{bmatrix} \mu_{\text{GMV}} \\ 1 \end{bmatrix}
  \\
  \sigma_{\text{GMV}}^2
  &= \sigma_{\min}^2(\mu_{\text{GMV}}) = \begin{bmatrix} \mu_{\text{GMV}} & 1 \end{bmatrix} \mathbf{G}^{-1} \begin{bmatrix}  \mu_{\text{GMV}} \\ 1 \end{bmatrix}
  \end{align*}
  $$
* Not to be confused: $\sigma_{\min}^2$ denotes the minimum variance across all $\mathbf{w}$ for a given $\mu_p$, whereas $\sigma_{\text{GMV}}^2$ denotes the minimum variance across all $\mu_p$.
* GMV quantities depend only on the covariance matrix $\boldsymbol{\Sigma}$, not on expected returns $\boldsymbol{\mu}$.

### Efficient Frontier

The **minimum variance frontier** is the set of all portfolios in $(\sigma, \mu)$ space that achieve the minimum variance for their respective target return:

$$
\begin{align}
\mathcal{F}_{\text{MV}}
&= \left\{ (\sigma, \mu): \sigma^2= \frac{1}{\det \mathbf{G}} \left[ \langle \mathbf{1}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}} \mu^2 - 2\langle \boldsymbol{\mu}, \mathbf{1} \rangle_{\boldsymbol{\Sigma}^{-1}} \mu + \langle \boldsymbol{\mu}, \boldsymbol{\mu} \rangle_{\boldsymbol{\Sigma}^{-1}} \right], \mu \in \mathbb R \right\} \\
\end{align}
$$

To determine the shape of $\mathcal{F}_{\text{MV}}$, we can rewrite the minimum variance equation by completing the square and substituting the GMV quantities:

$$
\begin{align}
\mathcal{F}_{\text{MV}}
&= \left\{ (\sigma, \mu): \sigma^2 = \frac{\left(\mu - \mu_{\text{GMV}}\right)^2}{\sigma_{\text{GMV}}^2 \det \mathbf{G}} + \sigma_{\text{GMV}}^2
, \mu \in \mathbb R \right\} \\
\end{align}
$$

which infers that $\mathcal{F}_{\text{MV}}$ is a hyperbola in $(\sigma, \mu)$ space.

Remarks:

* The leftmost point of the hyperbola corresponds to the GMV portfolio, which dominates all other portfolios lying below it in $(\sigma, \mu)$ space.
* The portfolios represented by the points on $\mathcal{F}_{\text{MV}}$ above the GMV point do not dominate each other.

The portion of $\mathcal{F}_{\text{MV}}$ above the GMV point is called the **efficient frontier**.

$$
\mathcal{F}_{\text{eff}}
= \left\{ (\sigma, \mu) \in \mathcal{F}_{\text{MV}}: \mu \ge \mu_{\text{GMV}} \right\}
$$

### Equivalent Mean–Variance Optimization Problem

Instead of fixing a target return $\mu_p$ and minimizing variance, we can equivalently solve

$$
\begin{align}
\max_{\mathbf{w}} & \quad
\mathbf{w}^\top \boldsymbol{\mu} - \frac{\lambda}{2} \mathbf{w}^\top \boldsymbol{\Sigma} \ \mathbf{w}
\\
\text{s.t.} & \quad \quad \mathbf{1}^\top \mathbf{w} = 1
\end{align}
$$

Remarks:

* The objective is a concave quadratic function. The feasible region is a convex set.
* The quadratic term penalizes large portfolio weights, discouraging extreme short selling and leverage.
* $\lambda > 0$ is the ***risk-aversion parameter***. It governs the trade-off between return and risk:
  * A large $\lambda$ prioritizes minimizing the volatility (risk)
  * A small $\lambda$ prioritizes maximizing the expected return

Connection to the old mean-variance optimization problem:

1. The Lagrangian of the new problem shares the same form as the old one.
1. Solving the new problem with a given $\lambda$ produces the same family of portfolios as solving the old problem with different choices of $\mu_p$.
1. Varying $\lambda \in (0, \infty)$ traces out the efficient frontier just as varying $\mu_p$ does in the old problem.

## Summary

### Pros of Portfolio Theory

* Provides a clear mathematical framework for diversification.
* Introduces the concept of the efficient frontier and the risk–return trade-off.
* Foundational for modern asset pricing (CAPM, multi-factor models) and widely used in practice as a starting point.

### Criticism and Limitation

* **Estimation Error**: The computation of portfolio weights depends on $\boldsymbol{\mu}$ and $\boldsymbol{\Sigma}$, which need to be estimated in practice. Small estimation errors can lead to drastically different weights.
* **Stationarity Assumption**: Asset correlations are not stable; they often increase during crises, reducing diversification benefits.
* **Risk ≠ Variance**: Portfolio theory uses variance (or volatility) as the measure of risk. Real investors often care more about downside risk than upside volatility.
* **Heavy Tails**: Real returns have heavy tails (higher probability of extreme events), so variance underestimates true risk.

## Appendix

### Non-negativity of Variance

Let $\sigma_X^2$ , $\sigma_Y^2$ be the variance of random variables $X$, $Y$ respectively. Let $\sigma_{XY}$ be the covariance between $X$ and $Y$. Then, it holds that

$$
\begin{align}
\sigma_X^2 + \sigma_Y^2 - 2\sigma_{XY}
&\ge 0
\end{align}
$$

where the equality holds iff $Y = X + b$ for some constant $b$.

*Proof*: By AM–GM inequality and Cauchy-Schwarz inequality, we have
$$
\begin{align*}
\sigma_X^2 + \sigma_Y^2 - 2\sigma_{XY}
&\ge 2 \sigma_X \sigma_Y - 2\sigma_{XY}
&& \text{eq.}\iff \sigma_X = \sigma_Y
\\
&\ge 0
&& \text{eq.}\iff \rho_{XY} = 1
\end{align*}
$$

The 1st condition $\rho_{XY} = 1$ is equivalent to that $Y$ and $X$ are perfectly linearly dependent:
$$
Y = aX + b, \quad a > 0, b \in\mathbb R
$$

The 2nd condition says that $a$ can only be 1. $\:\blacksquare$

*Proof (alt.)*: Using the fact that

$$
\begin{align*}
\mathrm{Var}(X-Y)
&= \mathrm{Var}(X) + \mathrm{Var}(Y) - 2\mathrm{Cov}(X,Y) \\
&= \sigma_X^2 + \sigma_Y^2 - 2\sigma_{XY}
\\
&\ge 0
\end{align*}
$$

The equality holds iff $X-Y = \mathbb E[X-Y]$ almost surely. Namely, the constant $b$ in the previous proof is uniquely determined, not arbitrary. $\:\blacksquare$

### Proof: Shape of Two-Asset Feasible Set

If $\mu_1 = \mu_2 = \mu$, the feasible set simplifies to a horizontal line

$$
\begin{align}
\begin{bmatrix}
\sigma_p \\
\mu_p
\end{bmatrix}
=
\begin{bmatrix}
\sqrt{\sigma_1^2 w^2 + \sigma_2^2(1-w)^2 + 2\sigma_{12} w(1-w)} \\
\mu
\end{bmatrix}
\end{align}
$$

Remarks:

* The portfolio return is a constant
* The portfolio variance is still lower bounded by
  $$
  \sigma_p^2(w^*) = \frac{\sigma_1^2 \sigma_2^2 - \sigma_{12}^2}{\sigma_1^2 + \sigma_2^2 - 2\sigma_{12}}
  $$

From now on, assume $\mu_1 \ne \mu_2$. We can eliminate parameter $w$ by
$$
\begin{align*}
\mu_p = \mu_1 w + \mu_2 (1-w)
\implies
w = \frac{\mu_p - \mu_2}{\mu_1 - \mu_2}, \:
1-w = \frac{\mu_1 - \mu_p}{\mu_1 - \mu_2}
\end{align*}
$$
Plugging into the expression of $\sigma_p^2$, we obtain the equation of feasible set:
$$
\begin{align*}
-A\sigma_p^2 + B\mu_p^2 - 2C \mu_p + D = 0
\end{align*}
$$

where

$$
\begin{align*}
A &= (\mu_1 - \mu_2)^2 \\
B &= \sigma_1^2 + \sigma_2^2 - 2\sigma_{12} \\
C &= \sigma_1^2 \mu_2 + \sigma_2^2 \mu_1 - \sigma_{12}(\mu_1 + \mu_2) \\
D &= \sigma_1^2 \mu_2^2 + \sigma_2^2 \mu_1^2 - 2\sigma_{12}\mu_1 \mu_2
\end{align*}
$$

First notice that

$$
B = \sigma_1^2 + \sigma_2^2 - 2\sigma_{12} \ge 0
$$

with the equality holds iff $\sigma_1 = \sigma_2$ and $\rho_{12} = 1$. i.e. Two assets have the same variance and are perfectly linearly correlated. ($\to$ See [Appendix](#non-negativity-of-variance) for proof)

If $B=0$, it can be verified that $C=0$ and $D=\sigma^2A$ where $\sigma_1 = \sigma_2 = \sigma$. The equation becomes

$$
\begin{align*}
-A\sigma_p^2 + \sigma^2A &= 0 \\
\sigma_p^2 &= \sigma^2 \\
\sigma_p &= \sigma
\end{align*}
$$

The resulting feasible set is a vertical line in $(\sigma, \mu)$ space.

If $B>0$, completing the square gives
$$
-A\sigma_p^2 + B\left( \mu_p - \frac{C}{B} \right)^2 + D - \frac{C^2}{B} = 0
$$

It can be verified that $D - \frac{C^2}{B} \ge 0$ with the equality iff $\rho_{12} = \pm 1$, i.e. Two assets are perfectly correlated (with different variances). Hence,

1. If $D - \frac{C^2}{B} = 0$ or equivalently $\rho_{12} = \pm 1$, the feasible set is intersecting lines.
1. If $D - \frac{C^2}{B} > 0$ or equivalently $\rho_{12} \ne \pm 1$, the feasible set is hyperbola.

**Case 1**: $\rho_{12} = 1$ and $\sigma_1 = \sigma_2 = \sigma$. Vertical line:

$$
\sigma_p = \sigma
$$

**Case 2**: $\rho_{12} = 1$ and $\sigma_1 \ne\sigma_2$. V-shaped line:

$$
\sigma_p = \left\vert\frac{\sigma_1 - \sigma_2}{\mu_1 - \mu_2}\right\vert \left\vert \mu_p - \frac{\sigma_1\mu_2 - \sigma_2\mu_1}{\sigma_1 - \sigma_2}\right\vert
$$

If we restrict $w\in[0,1]$, then the feasible set becomes a **single** line segment between $(\sigma_1, \mu_1)$ and $(\sigma_2, \mu_2)$.

*Proof*: Consider the turning point

$$
\begin{align*}
\tilde\mu
&\triangleq \frac{\sigma_1\mu_2 - \sigma_2\mu_1}{\sigma_1 - \sigma_2} \\
&= \frac{\sigma_1}{\sigma_1 - \sigma_2} \mu_2 + \frac{-\sigma_2}{\sigma_1 - \sigma_2} \mu_1 \\
&= \lambda \mu_2 + (1-\lambda) \mu_1
\end{align*}
$$

where $\lambda = \frac{\sigma_1}{\sigma_1 - \sigma_2}$. It is easy to verify that $\lambda<0$ or $\lambda>1$. Hence,

$$
\begin{align*}
\tilde\mu < \min\{\mu_1, \mu_2\}
\quad\lor\quad
\tilde\mu > \max\{\mu_1, \mu_2\}
\tag*{$\blacksquare$}
\end{align*}
$$

**Case 3**: $ \rho_{12} = -1$: V-shaped line:

$$
\sigma_p = \left\vert\frac{\sigma_1 + \sigma_2}{\mu_1 - \mu_2}\right\vert \left\vert \mu_p - \frac{\sigma_1\mu_2 + \sigma_2\mu_1}{\sigma_1 + \sigma_2}\right\vert
$$

If we restrict $w\in[0,1]$, then the feasible set becomes a **V-shaped** line segments between $(\sigma_1, \mu_1)$ and $(\sigma_2, \mu_2)$.

*Proof*: Consider the turning point

$$
\begin{align*}
\tilde\mu
&\triangleq \frac{\sigma_1\mu_2 + \sigma_2\mu_1}{\sigma_1 + \sigma_2} \\
&= \frac{\sigma_1}{\sigma_1 + \sigma_2} \mu_2 + \frac{\sigma_2}{\sigma_1 + \sigma_2} \mu_1 \\
&= \lambda \mu_2 + (1-\lambda) \mu_1
\end{align*}
$$

where $\lambda = \frac{\sigma_1}{\sigma_1 + \sigma_2}$. It is easy to verify that $0 < \lambda < 1$. Hence,

$$
\begin{align*}
\min\{\mu_1, \mu_2\} < \tilde\mu < \max\{\mu_1, \mu_2\}
\tag*{$\blacksquare$}
\end{align*}
$$

**Case 4**: $\rho_{12} \ne \pm 1$. Hyperbola:

$$
A\sigma_p^2 - B\left( \mu_p - \frac{C}{B} \right)^2 = D - \frac{C^2}{B}
$$

After some algebraic simplification, the hyperbola becomes

$$
\sigma_p^2 - \frac{B}{A}\left( \mu_p - \frac{C}{B} \right)^2 = \frac{\sigma_1^2 \sigma_2^2 - \sigma_{12}^2}{B}
$$

### Proof: Unbounded Variance of Multi-Asset Portfolio

Suppose $\boldsymbol{\mu}$ is not multiple of $\mathbf{1}$. Then:

> For any $m\in\mathbb R$, the variance $\sigma_p^2 = \mathbf{w}^\top \boldsymbol{\Sigma} \ \mathbf{w}$ subject to
>
> $$
> \mathbf{1}^\top \mathbf{w} = 1, \quad \boldsymbol{\mu}^\top \mathbf{w} = m
> $$
>
> is unbounded.

*Proof*: Suppose $\mathbf{w}_0$ satisfies the constraints. Consider the subspace

$$
U = \left\{
  \mathbf{x}\in\mathbb R^n \:|\:
  \mathbf{1}^\top \mathbf{x} = \boldsymbol{\mu}^\top \mathbf{x} = 0
\right\}
$$

For $\forall t\in\mathbb R$ and $\forall\mathbf{d} \in U \setminus \{\mathbf{0}\}$, it is easy to verify that

$$
\mathbf{w}_t \triangleq \mathbf{w}_0 + t\mathbf{d}
$$

also satisfies the constraints.

Plugging $\mathbf{w}_t$ into the objective yields

$$
\begin{align*}
\sigma_p^2(\mathbf{w}_t)
&= \mathbf{w}_t^\top \boldsymbol{\Sigma} \ \mathbf{w}_t \\
&= \mathbf{w}_0^\top \boldsymbol{\Sigma} \ \mathbf{w}_0 + 2t \mathbf{w}_t^\top \boldsymbol{\Sigma} \ \mathbf{d} + t^2 \mathbf{d}^\top \boldsymbol{\Sigma} \ \mathbf{d}
\end{align*}
$$

Since $\boldsymbol{\Sigma}$ is p.d. and $\mathbf{d} \ne \mathbf{0}$. $\implies \mathbf{d}^\top \boldsymbol{\Sigma} \ \mathbf{d} > 0$.

The variance is donimated by the term $t^2 \mathbf{d}^\top \boldsymbol{\Sigma} \ \mathbf{d}$. Letting $t\to\infty$, we conclude

$$
\lim_{t\to\infty} \sigma_p^2(\mathbf{w}_t) =
\lim_{t\to\infty} t^2 \mathbf{d}^\top \boldsymbol{\Sigma} \ \mathbf{d} = \infty
\tag*{$\blacksquare$}
$$