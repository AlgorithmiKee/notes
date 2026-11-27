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

Furthermore, define the data matrix $\mathbf{X} \in \mathbb{R}^{d \times n}$ and the empirical covariance matrix $\hat{\mathbf{\Sigma}}_{\mathbf{x}} \in \mathbb{R}^{d \times d}$ as

$$
\begin{align}
\mathbf{X} &= [\mathbf{x}_1 \mid \dots \mid \mathbf{x}_n], \\
\hat{\mathbf{\Sigma}}_{\mathbf{x}} &= \frac{1}{n} \mathbf{X} \mathbf{X}^\top = \frac{1}{n} \sum_{i=1}^n \mathbf{x}_i \mathbf{x}_i^\top.
\end{align}
$$

We will formulate PCA in two ways:

1. **Variance Maximization:** Find the directions along which the data has the maximum total squared 2-norm (variance).
2. **Reconstruction Error Minimization:** Find the low-dimensional subspace that minimizes the reconstruction error of the data.

Later, we will show that these two formulations are equivalent and lead to the same PCA solution.

## Orthogonal Projection onto a Subspace

> Let $W$ be a $k$-dimensional subspace of $\mathbb{R}^d$ with an ON basis $\mathbf{w}_1, \dots, \mathbf{w}_k$. Then, for any vector $\mathbf{x} \in \mathbb{R}^d$, its ***orthogonal projection*** onto $W$ is given by
>
> $$
> \tilde{\mathbf{x}} = \sum_{i=1}^k z_i \mathbf{w}_i
> $$
>
> where
> $$
> z_i = \mathbf{w}_i^\top \mathbf{x}, \quad i = 1, \dots, k.
> $$

*Proof*: By orthogonality principle, $ \mathbf{x} - \tilde{\mathbf{x}} $ is orthogonal to the subspace $W$ and thus all its basis vectors:

$$
\langle \mathbf{w}_i, \mathbf{x} - \tilde{\mathbf{x}} \rangle = 0, \quad i = 1, \dots, k.
$$

Substituting $\tilde{\mathbf{x}} = \sum_{j=1}^k z_j \mathbf{w}_j$, we get for each $i = 1, \dots, k$:

$$
\begin{align*}
\langle \mathbf{w}_i, \mathbf{x} - \sum_{j=1}^k z_j \mathbf{w}_j \rangle &= 0
&& \tilde{\mathbf{x}} \in W
\\
\langle \mathbf{w}_i, \mathbf{x} \rangle - \sum_{j=1}^k z_j \langle \mathbf{w}_i, \mathbf{w}_j \rangle &= 0
&& \text{linearity of inner product} \\
\langle \mathbf{w}_i, \mathbf{x} \rangle - z_i &= 0
&& \langle \mathbf{w}_i, \mathbf{w}_j \rangle = \delta_{ij}
\\
z_i &= \mathbf{w}_i^\top \mathbf{x}
\tag*{$\blacksquare$}
\end{align*}
$$

<img src="./figs/pca_ortho_principle.svg" alt="pca_ortho_principle" style="zoom:5%;" />

> Let $\mathbf{W} = [\mathbf{w}_1 \mid \dots \mid \mathbf{w}_k] \in \mathbb{R}^{d \times k}$ be the matrix whose columns are the ON basis vectors of $W$. Then, the orthogonal projection of $\mathbf{x}$ onto $W$ can be computed as:
>
> $$
> \mathbf{z} = \mathbf{W}^\top \mathbf{x}, \quad \tilde{\mathbf{x}} = \mathbf{W} \mathbf{z}
> $$

Remarks:

* $\mathbf{W}^\top$ acts as a linear ***encoder*** that transforms the data point $\mathbf{x}$ from the original data space $\mathbb{R}^d$ to the lower-dimensional latent space $\mathbb{R}^k$.
* We interpret $\mathbf{z} \in \mathbb{R}^k$ as the lower-dimensional representation (or ***latent representation***) of $\mathbf{x} \in \mathbb{R}^d$ in the latent space $\mathbb{R}^k$. Here, $\mathbf{z}$ represents the coordinates of $\mathbf{x}$ w.r.t. the ON basis of $W$. In computer science, we often call $z_i$ the ***score*** of $\mathbf{x}$ along the $\mathbf{w}_i$ direction.
* $\mathbf{W}$ acts as a linear ***decoder*** that maps the latent representation $\mathbf{z}$ back to the original data space $\mathbb{R}^d$.
* The projection $\tilde{\mathbf{x}} \in \mathbb{R}^d$ is the ***reconstruction*** of the original data point $\mathbf{x}$ from its lower-dimensional representation $\mathbf{z}$ in the latent space.
* $\mathbf{W}$ has orthonormal columns $\implies \mathbf{W}^\top \mathbf{W} = \mathbf{I}_k$. However, $\mathbf{W} \mathbf{W}^\top \neq \mathbf{I}_d$ in general.

<img src="./figs/pca_encoder_decoder.svg" alt="pca_encoder_decoder" style="zoom:10%;" />

By above interpretation, we define the reconstruction error of a data point $\mathbf{x} \in \mathbb{R}^d$ as the squared 2-norm:

$$
\ell(\mathbf{x}, \tilde{\mathbf{x}}) = \|\mathbf{x} - \tilde{\mathbf{x}}\|_2^2 = \|\mathbf{x} - \mathbf{W} \mathbf{W}^\top \mathbf{x}\|_2^2
$$

Why introduce latent representations instead of working directly in the originalhigh-dimensional data space?

* In practice, high-dimensional data often contains redundant or irrelevant information. By projecting the data onto a lower-dimensional latent space, we can capture the most informative features.
* High-dimensional data does not always contain useful information. It may contain substantial noise. A lower-dimensional representation can suppress noise and improve the robustness of subsequent analyses.
* Working with high-dimensional data is computationally expensive and more prone to overfitting. Dimensionality reduction helps mitigate both issues.

## Variance Maximization Formulation of PCA

For a desired dimensionality $k$, we aim to find the optimal ON basis $\mathbf{w}_1, \dots, \mathbf{w}_k$ that maximizes the variance of the projected data in the latent space. Let's define the variance more rigorously.

If $\mathbf{x} \in \mathbb{R}^d$ is a zero-mean random vector with covariance matrix $\mathbf{\Sigma}_{\mathbf{x}} = \mathbb{E}[\mathbf{x} \mathbf{x}^\top]$, then:

1. The latent representation $\mathbf{z} = \mathbf{W}^\top \mathbf{x}$ has zero mean and covariance matrix:

$$
\mathbf{\Sigma}_{\mathbf{z}} = \mathbf{W}^\top \mathbf{\Sigma}_{\mathbf{x}} \mathbf{W}.
$$

2. The reconstruction $\tilde{\mathbf{x}} = \mathbf{W} \mathbf{z} = \mathbf{W} \mathbf{W}^\top \mathbf{x}$ has zero mean and covariance matrix:

$$
\mathbf{\Sigma}_{\tilde{\mathbf{x}}} = \mathbf{W} \mathbf{W}^\top \mathbf{\Sigma}_{\mathbf{x}} \mathbf{W} \mathbf{W}^\top.
$$

The total variance of the reconstruction $\tilde{\mathbf{x}}$ is given by the trace of its covariance matrix and coincides with the total variance of the latent representation $\mathbf{z}$.

$$
\operatorname{tr}(\mathbf{\Sigma}_{\tilde{\mathbf{x}}}) = \operatorname{tr}(\mathbf{W}^\top \mathbf{\Sigma}_{\mathbf{x}} \mathbf{W}) = \operatorname{tr}(\mathbf{\Sigma}_{\mathbf{z}}).
$$

Hence, PCA can be formulated as finding a matrix $\mathbf{W}$ with ON columns that maximizes the total variance of the latent representation $\mathbf{z}$:

$$
\max_{\mathbf{W} \in \mathbb{R}^{d \times k}} \operatorname{tr}(\mathbf{W}^\top \mathbf{\Sigma}_{\mathbf{x}} \mathbf{W}) \quad \text{s.t.} \quad \mathbf{W}^\top \mathbf{W} = \mathbf{I}_k.
$$

Remarks:

* Since $\operatorname{tr}(\boldsymbol{\Sigma}_{\mathbf{z}}) = \operatorname{tr}(\boldsymbol{\Sigma}_{\tilde{\mathbf{x}}})$, maximizing the variance of the latent representation $\mathbf{z}$ is equivalent to maximizing the variance of the reconstruction $\tilde{\mathbf{x}}$.
* Why variance maximization? We want to ensure that data points that are far apart in the original space remain well separated in the latent space. Maximizing variance helps preserve the underlying structure and patterns of the data, making the latent representation more meaningful for downstream tasks such as clustering, visualization, and classification.

In practice, the covariance matrix $\mathbf{\Sigma}_{\mathbf{x}}$ is often unknown. Hence, we use the empirical covariance matrix computed from the training data:

$$
\hat{\mathbf{\Sigma}}_{\mathbf{x}} = \frac{1}{n} \mathbf{X}\mathbf{X}^\top = \frac{1}{n} \sum_{i=1}^n \mathbf{x}_i \mathbf{x}_i^\top.
$$

The variance maximization problem then becomes:

$$
\max_{\mathbf{W} \in \mathbb{R}^{d \times k}} \operatorname{tr}(\mathbf{W}^\top \hat{\mathbf{\Sigma}}_{\mathbf{x}} \mathbf{W}) \quad \text{s.t.} \quad \mathbf{W}^\top \mathbf{W} = \mathbf{I}_k.
$$

To solve this optimization problem, we need to revisit the eigenvalue decomposition of the covariance matrix.

### Eigenvalue Decomposition of the Covariance Matrix

Let $\boldsymbol{\Sigma}_{\mathbf{x}} \in \mathbb{R}^{d \times d}$ be the covariance matrix of the zero-mean random vector $\mathbf{x} \in \mathbb{R}^d$. Then, we claim:

1. $\boldsymbol{\Sigma}_{\mathbf{x}}$ is symmetric and positive semi-definite (PSD).
1. All eigenvalues of $\boldsymbol{\Sigma}_{\mathbf{x}}$ are non-negative.
1. The eigenvectors of $\boldsymbol{\Sigma}_{\mathbf{x}}$ can be chosen to form an ON basis of $\mathbb{R}^d$.

*Proof*: Here, we validate the symmetry and PSD-ness of $\boldsymbol{\Sigma}_{\mathbf{x}}$. Properties 2 and 3 follow from standard linear algebra results on symmetric PSD matrices.

$$
\begin{align*}
\boldsymbol{\Sigma}_{\mathbf{x}}^\top
&= \left(\mathbb{E}[\mathbf{x}\mathbf{x}^\top]\right)^\top = \mathbb{E}[(\mathbf{x}\mathbf{x}^\top)^\top] = \mathbb{E}[\mathbf{x}\mathbf{x}^\top] = \boldsymbol{\Sigma}_{\mathbf{x}},
\\
\forall \mathbf{v} \in \mathbb{R}^d, \,
\mathbf{v}^\top \boldsymbol{\Sigma}_{\mathbf{x}} \mathbf{v}
&= \mathbf{v}^\top \mathbb{E}[\mathbf{x}\mathbf{x}^\top] \mathbf{v} = \mathbb{E}[\mathbf{v}^\top \mathbf{x}\mathbf{x}^\top \mathbf{v}] = \mathbb{E}[(\mathbf{v}^\top \mathbf{x})^2] \ge 0.
\tag*{$\blacksquare$}
\end{align*}
$$

> Without loss of generality, the eigenvalue decomposition (EVD) of > $\boldsymbol{\Sigma}_{\mathbf{x}}$ can be written as
>
> $$
> \boldsymbol{\Sigma}_{\mathbf{x}} = \mathbf{U} \mathbf{\Lambda} \mathbf{U}^\top,
> $$
>
> where
>
> * $\mathbf{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_d)$ with $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d \ge 0$.
> * $\mathbf{U} = [\mathbf{u}_1, \dots, \mathbf{u}_d] \in \mathbb{R}^{d \times d}$ with $\boldsymbol{\Sigma}_{\mathbf{x}} \mathbf{u}_i = \lambda_i \mathbf{u}_i$ and $\mathbf{u}_i^\top \mathbf{u}_j = \delta_{ij}$.

So far, we derived the EVD of the covariance matrix using standard linear algebra techniques. Now, we discuss the statistical interpretation of the eigenvalues and eigenvectors of the covariance matrix.

> Suppose $\mathbf{u} \in \mathbb{R}^d$ is a unit eigenvector of $\boldsymbol{\Sigma}_{\mathbf{x}}$ with eigenvalue $\lambda$, i.e.,
>
>$$
>\boldsymbol{\Sigma}_{\mathbf{x}} \mathbf{u} = \lambda \mathbf{u}.
>$$
>
> Let $z$ be the score (coordinate) of $\mathbf{x}$ along the direction of $\mathbf{u}$, and $\tilde{\mathbf{x}}$ be the reconstruction (projection) of $\mathbf{x}$ along $\mathbf{u}$, i.e.,
>
>$$
>z = \mathbf{u}^\top \mathbf{x}, \quad \tilde{\mathbf{x}} = z \mathbf{u}.
>$$
>
> Then, $\lambda$ represents:
>
> 1. The variance of the score $z$ along $\mathbf{u}$:
>    $$
>    \sigma^2_z = \lambda.
>    $$
>
> 1. The total variance of the reconstruction $\tilde{\mathbf{x}}$ along $\mathbf{u}$:
>    $$
>    \operatorname{tr}(\boldsymbol{\Sigma}_{\tilde{\mathbf{x}}}) = \lambda.
>    $$
>
> 1. The expected squared 2-norm of the reconstruction $\tilde{\mathbf{x}}$:
>    $$
>    \mathbb{E}[\|\tilde{\mathbf{x}}\|_2^2] = \lambda.
>    $$

*Proof*: Recall in probability theory: Let $\mu_X$ and $\Sigma_X$ be the mean and covariance matrix of a random vector $X$. Then:
$$
Y = AX \implies \mu_Y = A \mu_X, \quad \Sigma_Y = A \Sigma_X A^\top
$$

Hence, the variance of the score and the covariance matrix of the reconstruction can be computed as:

$$
\begin{align*}
z = \mathbf{u}^\top \mathbf{x}
&\implies \sigma^2_z = \mathbf{u}^\top \boldsymbol{\Sigma}_{\mathbf{x}} \mathbf{u} = \mathbf{u}^\top (\lambda \mathbf{u}) = \lambda.
\\
\tilde{\mathbf{x}} = z \mathbf{u}
&\implies \boldsymbol{\Sigma}_{\tilde{\mathbf{x}}} = \mathbf{u} \sigma^2_z \mathbf{u}^\top = \lambda \mathbf{u} \mathbf{u}^\top
\end{align*}
$$

For the 2nd claim, we have

$$
\operatorname{tr}(\boldsymbol{\Sigma}_{\tilde{\mathbf{x}}})
= \lambda \operatorname{tr}(\mathbf{u} \mathbf{u}^\top)
= \lambda \operatorname{tr}(\underbrace{\mathbf{u}^\top \mathbf{u}}_{1})
= \lambda
$$

The 3rd claim follows from the fact (see [appendix](#trace-of-covariance-matrix) for proof) that

$$
\mathbb{E}[\|\tilde{\mathbf{x}}\|_2^2]
= \underbrace{
    \operatorname{tr}(\boldsymbol{\Sigma}_{\tilde{\mathbf{x}}})
  }_{\lambda} +
  \|\underbrace{\boldsymbol{\mu}_{\tilde{\mathbf{x}}}}_{0}\|_2^2
\tag*{$\quad\blacksquare$}
$$

> The EVD $\boldsymbol{\Sigma}_{\mathbf{x}} = \mathbf{U} \boldsymbol{\Lambda} \mathbf{U}^\top$ can be expressed equivalently as a weighted sum of rank-one matrices formed by its eigenvectors:
>
> $$
> \boldsymbol{\Sigma}_{\mathbf{x}} = \sum_{i=1}^d \lambda_i \mathbf{u}_i \mathbf{u}_i^\top
> $$
>
> where $\lambda_i \mathbf{u}_i \mathbf{u}_i^\top$ represents the covariance matrix along the direction of the eigenvector $\mathbf{u}_i$.

<img src="figs/cov_mtx_EVD.svg" alt="Covariance Matrix EVD">

Indeed, the random vector $\mathbf{x}$ can be expressed w.r.t the ON basis $ \{\mathbf{u}_i\}_{i=1}^d $ with random coefficients $\{z_i\}_{i=1}^d$ as:

$$
\mathbf{x} = \sum_{i=1}^d z_i \mathbf{u}_i, \quad z_i = \mathbf{u}_i^\top \mathbf{x}.
$$

For each direction $\mathbf{u}_i$,

* the variance of the coefficient (score) $z_i$ is given by
    $$
    \sigma^2_{z_i} = \lambda_i.
    $$
* the covariance matrix of the projection onto $\mathbf{u}_i$ is given by
    $$
    \boldsymbol{\Sigma}_{\tilde{\mathbf{x}}_i} = \lambda_i \mathbf{u}_i \mathbf{u}_i^\top.
    $$

### Solution for Variance Maximization

> The optimal solution for the PCA problem
>
> $$
> \max_{\mathbf{W} \in \mathbb{R}^{d \times k}} \operatorname{tr}(\mathbf{W}^\top \mathbf{\Sigma}_{\mathbf{x}} \mathbf{W}) \quad \text{s.t.} \quad \mathbf{W}^\top \mathbf{W} = \mathbf{I}_k.
> $$
>
> is given by the matrix $\mathbf{W}$ whose columns are the top $k$ eigenvectors of $\boldsymbol{\Sigma}_{\mathbf{x}}$ corresponding to the $k$ largest eigenvalues.

## Appendix

### Trace of Covariance Matrix

For a random vector $\mathbf{x}$ with mean $\boldsymbol{\mu}_{\mathbf{x}}$ and covariance matrix $\boldsymbol{\Sigma}_{\mathbf{x}}$, we have
$$
\mathbb{E}\left[ \|\mathbf{x}\|_2^2 \right]
= \operatorname{tr}(\boldsymbol{\Sigma}_{\mathbf{x}}) + \|\boldsymbol{\mu}_{\mathbf{x}}\|_2^2.
$$

*Proof*: We use the fact that the trace of the outer product of a vector with itself equals the squared 2-norm of the vector:

$$
\operatorname{tr}(\mathbf{x} \mathbf{x}^\top)
= \operatorname{tr}(\mathbf{x}^\top \mathbf{x})
= \|\mathbf{x}\|_2^2
$$

Hence, we conclude that

$$
\begin{align*}
\mathbb{E}\left[ \|\mathbf{x}\|_2^2 \right]
&= \mathbb{E}\left[ \operatorname{tr}(\mathbf{x} \mathbf{x}^\top) \right]
\\
&= \operatorname{tr}(\mathbb{E}[\mathbf{x} \mathbf{x}^\top])
\\
&= \operatorname{tr}(\boldsymbol{\Sigma}_{\mathbf{x}} + \boldsymbol{\mu}_{\mathbf{x}} \boldsymbol{\mu}_{\mathbf{x}}^\top)
\\
&= \operatorname{tr}(\boldsymbol{\Sigma}_{\mathbf{x}}) + \operatorname{tr}(\boldsymbol{\mu}_{\mathbf{x}} \boldsymbol{\mu}_{\mathbf{x}}^\top) \\
&= \operatorname{tr}(\boldsymbol{\Sigma}_{\mathbf{x}}) + \|\boldsymbol{\mu}_{\mathbf{x}}\|_2^2.
\tag*{$\quad\blacksquare$}
\end{align*}
$$