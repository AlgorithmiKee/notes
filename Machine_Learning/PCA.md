---
title: "Principal Component Analysis"
author: "Ke Zhang"
date: "2026"
fontsize: 12pt
---

# Principal Component Analysis

## Motivation

### Point Cloud on a Line

Consider $n$ data points $\mathbf{x}_1, \dots, \mathbf{x}_n$ in high dimensional space $\mathbb{R}^d$ that lie on a straight line through the origin. Each data point requires $d$ numbers to be represented.

Let $\mathbf{w}$ be a unit directional vector along the line. Each data point can then be represented as $\mathbf{x}_i = z_i \mathbf{w}$ for some scalar $z_i$. This reduces the representation of each data point from $d$ numbers to just one number $z_i$. For each $\mathbf{x}_i$, the lower-dimensional representation $z_i$ can be computed by orthogonal projection onto $\mathbf{w}$.

$$
z_i = \mathbf{w}^\top \mathbf{x}_i
$$

Define the data matrix $\mathbf{X} \in \mathbb{R}^{d \times n}$ as

$$
\mathbf{X} = [\mathbf{x}_1 \mid \dots \mid \mathbf{x}_n]
$$

The entire dataset has the low-dimensional representation

$$
\mathbf{z} = [z_1, \dots, z_n] = \mathbf{w}^\top \mathbf{X}
$$

### Point Cloud in a 2D Subspace

Consider $n$ data points $\mathbf{x}_1, \dots, \mathbf{x}_n$ in high dimensional space $\mathbb{R}^d$ that lie in the subspace spanned by two orthonormal (ON) vectors $\mathbf{w}_1$ and $\mathbf{w}_2$. Each data point can then be represented as

$$
\mathbf{x}_i = z_{i1} \mathbf{w}_1 + z_{i2} \mathbf{w}_2
$$

where $z_{i1}$ and $z_{i2}$ are the lower-dimensional representations of $\mathbf{x}_i$ in the 2D subspace. These can be computed by orthogonality principle as

$$
z_{i1} = \mathbf{w}_1^\top \mathbf{x}_i, \quad z_{i2} = \mathbf{w}_2^\top \mathbf{x}_i
$$

In vector form, each $\mathbf{x}_i$ and its lower-dimensional representation $\mathbf{z}_i = [z_{i1}, z_{i2}]^\top$ are related by

$$
\mathbf{x}_i = \mathbf{W} \mathbf{z}_i, \quad \mathbf{z}_i = \mathbf{W}^\top \mathbf{x}_i
$$

where $\mathbf{W} = [\mathbf{w}_1 \mid \mathbf{w}_2]$ is the change-of-basis matrix from the 2D subspace to the original high-dimensional space.

The entire dataset has the low-dimensional representation

$$
\mathbf{Z} = [\mathbf{z}_1, \dots, \mathbf{z}_n] = \mathbf{W}^\top \mathbf{X}
$$

### Towards Principal Component Analysis

In Principal Component Analysis (PCA), the problem setting is more complex:

1. The data points do not necessarily lie exactly on a low-dimensional subspace. Nevertheless, there are still directions along which the data "stretches" the most. These directions are called the principal components.
1. Given a desired dimensionality $k\ll d$, computing the top $k$ principal components is the core task of PCA.
1. Once the top $k$ principal components are found, we can compute the lower-dimensional representation of the data using the same recipe (orthogonal projection) as before.

## Problem Setup

We are given $n$ data points $\mathbf{x}_1, \dots, \mathbf{x}_n \in \mathbb{R}^d$. Without loss of generality, we assume that the data is centered, i.e.,

$$
\sum_{i=1}^n \mathbf{x}_i = \mathbf{0}.
$$

Otherwise, we can center the data by subtracting the empirical mean:

$$
\begin{align*}
\boldsymbol{\mu} &= \frac{1}{n} \sum_{i=1}^n \mathbf{x}_i \\
\mathbf{x}_i &\leftarrow \mathbf{x}_i - \boldsymbol{\mu}, \quad i = 1, \dots, n
\end{align*}
$$

Furthermore, define the data matrix $\mathbf{X} \in \mathbb{R}^{d \times n}$ and the empirical covariance matrix $\mathbf{\Sigma}_{\mathbf{x}} \in \mathbb{R}^{d \times d}$ as

$$
\begin{align}
\mathbf{X} &= [\mathbf{x}_1 \mid \dots \mid \mathbf{x}_n], \\
\mathbf{\Sigma}_{\mathbf{x}} &= \frac{1}{n} \mathbf{X} \mathbf{X}^\top = \frac{1}{n} \sum_{i=1}^n \mathbf{x}_i \mathbf{x}_i^\top.
\end{align}
$$

We will formulate PCA in two ways:

1. **Variance Maximization:** Find the directions along which the data has the maximum total squared 2-norm (variance).
2. **Reconstruction Error Minimization:** Find the low-dimensional subspace that minimizes the reconstruction error of the data.

Later, we will show that these two formulations are equivalent and lead to the same PCA solution.