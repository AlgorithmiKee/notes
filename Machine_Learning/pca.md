---
title: "Principal Component Analysis"
author: "Ke Zhang"
date: "2026"
fontsize: 12pt
---

# Principal Component Analysis

[toc]

## Motivation

### Point Cloud on a Line

Consider $n$ data points $\mathbf{x}_1, \dots, \mathbf{x}_n$ in high-dimensional space $\mathbb{R}^d$ that lie on a straight line through the origin. Each data point requires $d$ numbers to be represented.

Let $\mathbf{w}$ be a unit direction vector along the line. Each data point can then be represented as $\mathbf{x}_i = z_i \mathbf{w}$ for some scalar $z_i$. This reduces the representation of each data point from $d$ numbers to just one number $z_i$. For each $\mathbf{x}_i$, the lower-dimensional representation $z_i$ can be computed by orthogonal projection onto $\mathbf{w}$.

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

Consider $n$ data points $\mathbf{x}_1, \dots, \mathbf{x}_n$ in high-dimensional space $\mathbb{R}^d$ that lie in the subspace spanned by two orthonormal (ON) vectors $\mathbf{w}_1$ and $\mathbf{w}_2$. Each data point can then be represented as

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

* The data points do not necessarily lie exactly on a low-dimensional subspace. Nevertheless, there are still directions along which the data "stretches" the most. These directions are called the principal directions (or principal axes).
* Given a desired dimensionality $k\ll d$, computing the top $k$ principal directions is the core task of PCA.
* Once the top $k$ principal components are found, we can compute the lower-dimensional representation using the same recipe (orthogonal projection) as before. Unlike the exact subspace case, this representation is only an approximation and subject to reconstruction error.

In the following, we will

1. Revisit the mathematical tools needed for PCA
2. Discuss the population PCA problem assuming access to the true covariance matrix.
3. Discuss the empirical PCA problem based on empirical covariance matrices computed from the training data.

## Preliminaries

### Orthogonal Projection onto a Subspace

> Let $W$ be a $k$-dimensional subspace of $\mathbb{R}^d$ with an ON basis $\mathbf{w}_1, \dots, \mathbf{w}_k$. Then, for any vector $\mathbf{x} \in \mathbb{R}^d$, its ***orthogonal projection*** onto $W$ is given by
>
> $$
> \begin{align}
> \tilde{\mathbf{x}} = \sum_{i=1}^k z_i \mathbf{w}_i
> \end{align}
> $$
>
> where
>
> $$
> \begin{align}
> z_i &= \mathbf{w}_i^\top \mathbf{x}, \quad i = 1, \dots, k.
> \end{align}
> $$

*Proof*: By orthogonality principle, $\mathbf{x} - \tilde{\mathbf{x}}$ is orthogonal to the subspace $W$ and thus all its basis vectors:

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

<img src="./figs/pca_ortho_principle.svg" alt="Orthogonal projection of x onto the plane spanned by w₁ and w₂, with the residual perpendicular to the plane" width="460" />

Let $\mathbf{W} = [\mathbf{w}_1 \mid \dots \mid \mathbf{w}_k] \in \mathbb{R}^{d \times k}$ be the matrix whose columns are the ON basis vectors of $W$. Define $\mathbf{z} = [z_1, \dots, z_k]^\top \in \mathbb{R}^k$. Then, the orthogonal projection of $\mathbf{x}$ onto $W$ can be expressed in matrix form as:
>
> $$
> \begin{align}
> \mathbf{z} &= \mathbf{W}^\top \mathbf{x}, \\
> \tilde{\mathbf{x}} &= \mathbf{W} \mathbf{z} = \mathbf{W} \mathbf{W}^\top \mathbf{x}
> \end{align}
> $$

Remarks:

* $\mathbf{W} \mathbf{W}^\top$ is called the ***orthogonal projection matrix*** onto the column space of $\mathbf{W}$.
* Norm of the projection:
  $$
  \begin{align}
    \| \tilde{\mathbf{x}} \|
    &= \| \mathbf{W} \mathbf{W}^\top \mathbf{x} \| = \| \mathbf{z} \| = \| \mathbf{W}^\top \mathbf{x} \| = \sqrt{\sum_{i=1}^k (\mathbf{w}_i^\top \mathbf{x})^2}
  \end{align}
  $$
* Pythagorean theorem:
  $$
  \begin{align}
    \| \mathbf{x} \|^2
    &= \| \tilde{\mathbf{x}} \|^2 + \| \mathbf{x} - \tilde{\mathbf{x}} \|^2
  \end{align}
  $$

### Encoder-Decoder View of Orthogonal Projection

<img src="./figs/pca_encoder_decoder.svg" alt="The encoder Wᵀ maps five input coordinates to two latent scores. The decoder W reconstructs five coordinates from those scores." width="540" />

Recall the chain:

$$
\mathbf{x} \xrightarrow{\mathbf{W}^\top} \mathbf{z} \xrightarrow{\mathbf{W}} \tilde{\mathbf{x}}
$$

Remarks:

* $\mathbf{W}^\top$ acts as a linear ***encoder*** that transforms the data point $\mathbf{x}$ from the original data space $\mathbb{R}^d$ to the lower-dimensional latent space $\mathbb{R}^k$.
* We interpret $\mathbf{z} \in \mathbb{R}^k$ as the lower-dimensional representation (or ***latent representation***) of $\mathbf{x} \in \mathbb{R}^d$ in the latent space $\mathbb{R}^k$. Here, $\mathbf{z}$ represents the coordinates of $\mathbf{x}$ w.r.t. the ON basis of $W$. In computer science, $z_i$ is called the ***score*** of $\mathbf{x}$ along the $\mathbf{w}_i$ direction.
* $\mathbf{W}$ acts as a linear ***decoder*** that maps the latent representation $\mathbf{z}$ back to the original data space $\mathbb{R}^d$.
* The projection $\tilde{\mathbf{x}} \in \mathbb{R}^d$ is the ***reconstruction*** of the original data point $\mathbf{x}$ from its lower-dimensional representation $\mathbf{z}$ in the latent space.
* $\mathbf{W}$ has orthonormal columns $\implies \mathbf{W}^\top \mathbf{W} = \mathbf{I}_k$. However, $\mathbf{W} \mathbf{W}^\top \neq \mathbf{I}_d$ in general.

By above interpretation, we define the reconstruction error of a data point $\mathbf{x} \in \mathbb{R}^d$ as the squared 2-norm:

$$
\ell(\mathbf{x}, \tilde{\mathbf{x}}) = \|\mathbf{x} - \tilde{\mathbf{x}}\|^2 = \|\mathbf{x} - \mathbf{W} \mathbf{W}^\top \mathbf{x}\|^2
$$

Why introduce latent representations instead of working directly in the originalhigh-dimensional data space?

* In practice, high-dimensional data often contains redundant or irrelevant information. By projecting the data onto a lower-dimensional latent space, we can capture the most informative features.
* High-dimensional data does not always contain useful information. It may contain substantial noise. A lower-dimensional representation can suppress noise and improve the robustness of subsequent analyses.
* Working with high-dimensional data is computationally expensive and more prone to overfitting. Dimensionality reduction helps mitigate both issues.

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
> or equivalently as a weighted sum of rank-one matrices formed by its eigenvectors:
>
> $$
> \boldsymbol{\Sigma}_{\mathbf{x}} = \sum_{i=1}^d \lambda_i \mathbf{u}_i \mathbf{u}_i^\top
> $$
>
> where
>
> * $\mathbf{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_d)$ with $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d \ge 0$.
> * $\mathbf{U} = [\mathbf{u}_1, \dots, \mathbf{u}_d] \in \mathbb{R}^{d \times d}$ with $\boldsymbol{\Sigma}_{\mathbf{x}} \mathbf{u}_i = \lambda_i \mathbf{u}_i$ and $\mathbf{u}_i^\top \mathbf{u}_j = \delta_{ij}$.

So far, we derived the EVD of the covariance matrix using standard linear algebra techniques. Now, we discuss the statistical interpretation of the eigenvalues and eigenvectors of the covariance matrix.

Suppose $\mathbf{u} \in \mathbb{R}^d$ is a unit eigenvector of $\boldsymbol{\Sigma}_{\mathbf{x}}$ with eigenvalue $\lambda$, i.e.,

$$
\boldsymbol{\Sigma}_{\mathbf{x}} \mathbf{u} = \lambda \mathbf{u}.
$$

Let $z$ be the coordinate of $\mathbf{x}$ along the direction of $\mathbf{u}$, and $\tilde{\mathbf{x}}$ be the projection of $\mathbf{x}$ along $\mathbf{u}$, i.e,

$$
z = \mathbf{u}^\top \mathbf{x}, \quad \tilde{\mathbf{x}} = z \mathbf{u}.
$$

From probability theory, we have

$$
\begin{align*}
\sigma^2_z &= \mathbf{u}^\top \boldsymbol{\Sigma}_{\mathbf{x}} \mathbf{u} = \mathbf{u}^\top (\lambda \mathbf{u}) = \lambda.
\\
\boldsymbol{\Sigma}_{\tilde{\mathbf{x}}} &= \mathbf{u} \sigma^2_z \mathbf{u}^\top = \lambda \mathbf{u} \mathbf{u}^\top
\end{align*}
$$

> Therefore, each eigenvalue $\lambda$ of $\boldsymbol{\Sigma}_{\mathbf{x}}$ represents:
>
> 1. The variance of the coordinate $z = \mathbf{u}^\top \mathbf{x}$:
>    $$
>    \sigma^2_z = \lambda.
>    $$
>
> 1. The total variance of the projection of $\mathbf{x}$ onto $\mathbf{u}$:
>    $$
>    \operatorname{tr}(\boldsymbol{\Sigma}_{\tilde{\mathbf{x}}}) = \lambda.
>    $$
>
> 1. The expected squared 2-norm of the projection $\tilde{\mathbf{x}}$:
>    $$
>    \mathbb{E}[\|\tilde{\mathbf{x}}\|_2^2] = \lambda.
>    $$

*Proof*: The 1st claim is already shown. For the 2nd claim, we have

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

Any zero-mean random vector $\mathbf{x} \in \mathbb{R}^d$ can be expressed w.r.t the ON eigenbasis $\{\mathbf{u}_i\}_{i=1}^d$ obtained from the EVD of its covariance matrix $\mathbf{\Sigma}_{\mathbf{x}}$ as:

$$
\mathbf{x} = \sum_{i=1}^d z_i \mathbf{u}_i, \quad z_i = \mathbf{u}_i^\top \mathbf{x}.
$$

For each direction $\mathbf{u}_i$,

* the variance of the coordinate $z_i$ is the eigenvalue of $\mathbf{\Sigma}_{\mathbf{x}}$ associated with $\mathbf{u}_i$:
    $$
    \sigma^2_{z_i} = \lambda_i.
    $$
* the covariance matrix of the projection $\tilde{\mathbf{x}}_i = z_i \mathbf{u}_i$ is
    $$
    \boldsymbol{\Sigma}_{\tilde{\mathbf{x}}_i} = \lambda_i \mathbf{u}_i \mathbf{u}_i^\top.
    $$

For any distinct eigenvectors $\mathbf{u}_i$ and $\mathbf{u}_j$ with $i \ne j$,

* the coordinates $z_i$ and $z_j$ are uncorrelated:
    $$
    \operatorname{Cov}(z_i, z_j) = 0.
    $$
* the projections $\tilde{\mathbf{x}}_i = z_i \mathbf{u}_i$ and $\tilde{\mathbf{x}}_j = z_j \mathbf{u}_j$ are uncorrelated:
    $$
    \operatorname{Cov}(\tilde{\mathbf{x}}_i, \tilde{\mathbf{x}}_j) = \mathbf{0} \in \mathbb{R}^{d \times d}.
    $$

*Proof*: Without loss of generality, consider $i = 1$ and $j = 2$. We apply  bilinearity of covariance ($\blacktriangleright$ see [appendix](#covariance-matrix)):

$$
\begin{align*}
\operatorname{Cov}(z_1, z_2)
&= \operatorname{Cov}(\mathbf{u}_1^\top \mathbf{x}, \mathbf{u}_2^\top \mathbf{x})
&& \text{def. of } z_i \\
&= \mathbf{u}_1^\top \mathbf{\Sigma}_{\mathbf{x}} \mathbf{u}_2
&& \text{bilinearity of covariance}\\
&= \mathbf{u}_1^\top (\lambda_2 \mathbf{u}_2)
&& \boldsymbol{\Sigma}_{\mathbf{x}} \mathbf{u}_i = \lambda_i \mathbf{u}_i \\
&= 0.
&& \mathbf{u}_1^\top \mathbf{u}_2 = 0
\end{align*}
$$

Hence, the coordinates $z_i$ and $z_j$ are uncorrelated. Using the same argument, we can show that the projections $\tilde{\mathbf{x}}_i$ and $\tilde{\mathbf{x}}_j$ are uncorrelated as well. $\quad\blacksquare$

The statistical interpretation of the identity

$$
\mathbf{\Sigma}_{\mathbf{x}} = \sum_{i=1}^d \lambda_i \mathbf{u}_i \mathbf{u}_i^\top.
$$

is that $\mathbf{\Sigma}_{\mathbf{x}}$ is a sum of the covariance matrices obtained by projecting $\mathbf{x}$ onto each eigenvector.

<img src="./figs/cov_mtx_EVD.svg" alt="The rank-one covariances of the projections onto u₁ and u₂ add up to the covariance of the original point cloud." width="720" />

## Population PCA

In population PCA, we assume the first and second-order moments of the data distribution are known. Specifically, we are given:

* $\mathbf{x} \in \mathbb{R}^d$: a zero-mean random vector with covariance matrix $\mathbf{\Sigma}_{\mathbf{x}} = \mathbb{E}[\mathbf{x} \mathbf{x}^\top]$.
* $k$ with $1 \le k \ll d$: the desired dimensionality of the latent space.

The goal of population PCA is to find a $k$-dimensional subspace onto which the orthogonal projection of the random vector $\mathbf{x}$ retains the maximum variance. Equivalently, we seek an ON basis $\mathbf{w}_1, \dots, \mathbf{w}_k$ spanning such an optimal subspace.

Why variance maximization? We want to ensure that data points that are far apart in the original space remain well separated in the latent space. Maximizing variance helps preserve the underlying structure and patterns of the data, making the latent representation more meaningful for downstream tasks such as visualization and clustering.

### Maximum Retained Variance Formulation

Let $\mathbf{x} \in \mathbb{R}^d$ be a zero-mean random vector with covariance matrix $\mathbf{\Sigma}_{\mathbf{x}} = \mathbb{E}[\mathbf{x} \mathbf{x}^\top]$. For any matrix $\mathbf{W} \in \mathbb{R}^{d \times k}$ with ON columns, we have:

1. The latent representation $\mathbf{z} = \mathbf{W}^\top \mathbf{x}$ has zero mean and covariance matrix:

$$
\mathbf{\Sigma}_{\mathbf{z}} = \mathbf{W}^\top \mathbf{\Sigma}_{\mathbf{x}} \mathbf{W}.
$$

2. The reconstruction $\tilde{\mathbf{x}} = \mathbf{W} \mathbf{z} = \mathbf{W} \mathbf{W}^\top \mathbf{x}$ has zero mean and covariance matrix:

$$
\mathbf{\Sigma}_{\tilde{\mathbf{x}}} = \mathbf{W} \mathbf{W}^\top \mathbf{\Sigma}_{\mathbf{x}} \mathbf{W} \mathbf{W}^\top.
$$

The total variance of the reconstruction $\tilde{\mathbf{x}}$ is given by the trace of its covariance matrix and coincides with the total variance of the latent representation $\mathbf{z}$:

$$
\operatorname{tr}(\mathbf{\Sigma}_{\tilde{\mathbf{x}}})
= \operatorname{tr}(\mathbf{W}^\top \mathbf{\Sigma}_{\mathbf{x}} \mathbf{W})
= \operatorname{tr}(\mathbf{\Sigma}_{\mathbf{z}}).
$$

Hence, PCA can be formulated as finding a matrix $\mathbf{W}$ with ON columns that maximizes the total variance of the latent representation $\mathbf{z}$:

> $$
> \max_{\mathbf{W} \in \mathbb{R}^{d \times k}} \operatorname{tr}(\mathbf{W}^\top \mathbf{\Sigma}_{\mathbf{x}} \mathbf{W}) \quad \text{s.t.} \quad \mathbf{W}^\top \mathbf{W} = \mathbf{I}_k.
> $$

Remarks:

* Since $\operatorname{tr}(\boldsymbol{\Sigma}_{\mathbf{z}}) = \operatorname{tr}(\boldsymbol{\Sigma}_{\tilde{\mathbf{x}}})$, maximizing the variance of the latent representation $\mathbf{z}$ is equivalent to maximizing the variance of the reconstruction $\tilde{\mathbf{x}}$.
* The problem can be equivalently formulated as maximizing the projected energy and minimizing the reconstruction error.

### Maximum Projected Energy Formulation

From the [probability theory](#trace-of-covariance-matrix), the total variance of $\mathbf{z} = \mathbf{W}^\top \mathbf{x}$ is equal to its expected squared 2-norm:

$$
\operatorname{tr}(\mathbf{W}^\top \mathbf{\Sigma}_{\mathbf{x}} \mathbf{W})
= \operatorname{tr}(\mathbf{\Sigma}_{\mathbf{z}})
= \mathbb{E}[\|\mathbf{z}\|^2] = \mathbb{E}[\|\mathbf{W}^\top \mathbf{x}\|^2]
$$

Likewise, for the reconstruction $\tilde{\mathbf{x}} = \mathbf{W}\mathbf{W}^\top \mathbf{x}$, we have:
$$
\operatorname{tr}(\mathbf{\Sigma}_{\tilde{\mathbf{x}}})
= \mathbb{E}[\|\tilde{\mathbf{x}}\|^2]
= \mathbb{E}[\|\mathbf{W}\mathbf{W}^\top \mathbf{x}\|^2]
= \mathbb{E}[\| \mathbf{W}^\top \mathbf{x}\|^2].
$$

Hence, the PCA can be formulated as finding a matrix $\mathbf{W}$ with ON columns that maximizes the expected squared norm of the projected data (or equivalently, the expected squared norm of the latent representation), i.e.,

> $$
>\max_{\mathbf{W} \in \mathbb{R}^{d \times k}} \mathbb{E}[\|\mathbf{W}^\top \mathbf{x}\|^2] \quad \text{s.t.} \quad \mathbf{W}^\top \mathbf{W} = \mathbf{I}_k.
> $$

### Minimum Reconstruction Error Formulation

The reconstruction error of PCA satisfies the Pythagorean theorem in expectation:

$$
\mathbb{E}[\|\mathbf{x} \|^2] = \mathbb{E}[\| \tilde{\mathbf{x}}\|^2] + \mathbb{E}[\|\mathbf{x} - \tilde{\mathbf{x}}\|^2].
$$

By the fact that $\tilde{\mathbf{x}} = \mathbf{W}\mathbf{W}^\top \mathbf{x}$ and that $\mathbf{W}$ has ON columns, we have

$$
\underbrace{\mathbb{E}[\|\mathbf{x} \|^2]}_{\text{indep. of } \mathbf{W}}
= \underbrace{\mathbb{E}[\|\mathbf{W}^\top \mathbf{x}\|^2]}_{\uparrow \text{, the better}} + \underbrace{\mathbb{E}[\|\mathbf{x}- \mathbf{W}\mathbf{W}^\top \mathbf{x}\|^2]}_{\downarrow \text{, the better}}.
$$

The LHS does not depend on the choice of $\mathbf{W}$. Hence, maximzing the projected energy $\mathbb{E}[\|\mathbf{W}^\top \mathbf{x}\|^2]$ is equivalent to minimizing the expected reconstruction error $\mathbb{E}[\|\mathbf{x} - \mathbf{W}\mathbf{W}^\top \mathbf{x}\|^2]$.

> $$
> \min_{\mathbf{W} \in \mathbb{R}^{d \times k}} \mathbb{E}[\|\mathbf{x} - \mathbf{W}\mathbf{W}^\top \mathbf{x}\|^2] \quad \text{s.t.} \quad \mathbf{W}^\top \mathbf{W} = \mathbf{I}_k.
> $$

### Optimal Solution of Population PCA

> An optimal solution to the population PCA problem is the matrix $\mathbf{W}$ whose columns are the ON eigenvectors of $\boldsymbol{\Sigma}_{\mathbf{x}}$ corresponding to its $k$ largest eigenvalues.

Let $\lambda_1 \ge \dots \ge \lambda_k$ be the $k$ largest eigenvalues of $\boldsymbol{\Sigma}_{\mathbf{x}}$, and $\mathbf{u}_1, \dots, \mathbf{u}_k$ be the corresponding ON eigenvectors. Then, an optimal solution to the population PCA problem is given by

$$
\mathbf{W}_* = [\mathbf{u}_1, \dots, \mathbf{u}_k].
$$

The optimal subspace is the span of $\{\mathbf{u}_1, \dots, \mathbf{u}_k\}$.

Remarks:

* If $\lambda_k > \lambda_{k+1}$, then the optimal subspace is unique. Otherwise, we can replace some of the eigenvectors corresponding to $\lambda_k$ with those corresponding to $\lambda_{k+1}$ and form another optimal subspace.
* Even if the optimal subspace is unique, the choice of the ON basis for the subspace is not unique, and so the optimal solution $\mathbf{W}_*$ is not unique.

The maximum retained variance by the optimal solution is given by the sum of the $k$ largest eigenvalues of $\boldsymbol{\Sigma}_{\mathbf{x}}$:

$$
\max_{\mathbf{W}^\top \mathbf{W} = \mathbf{I}_k} \operatorname{tr}(\mathbf{W}^\top \boldsymbol{\Sigma}_{\mathbf{x}} \mathbf{W}) = \sum_{i=1}^k \lambda_i,
$$

and so is the maximum projected energy:

$$
\max_{\mathbf{W}^\top \mathbf{W} = \mathbf{I}_k}
\mathbb{E}\left[\|\mathbf{W}^\top \mathbf{x}\|^2\right] = \sum_{i=1}^k \lambda_i.
$$

The minimum reconstruction error is the sum of the remaining eigenvalues of $\boldsymbol{\Sigma}_{\mathbf{x}}$:

$$
\min_{\mathbf{W}^\top \mathbf{W} = \mathbf{I}_k}
\mathbb{E}\left[\|\mathbf{x} - \mathbf{W}\mathbf{W}^\top \mathbf{x}\|^2\right] = \sum_{i=k+1}^d \lambda_i.
$$

*Proof of optimality*: We will show that for all feasible $\mathbf{W}$,

$$
\operatorname{tr}(\mathbf{W}^\top \boldsymbol{\Sigma}_{\mathbf{x}} \mathbf{W}) \le \sum_{i=1}^k \lambda_i,
$$

with equality if $\mathbf{W}$ consists of the top $k$ eigenvectors of $\boldsymbol{\Sigma}_{\mathbf{x}}$. Using the EVD of $\boldsymbol{\Sigma}_{\mathbf{x}}$, we can express the objective as

$$
\begin{align*}
\operatorname{tr}(\mathbf{W}^\top \boldsymbol{\Sigma}_{\mathbf{x}} \mathbf{W})
&= \operatorname{tr}\left(\mathbf{W}^\top \left(\sum_{i=1}^d \lambda_i \mathbf{u}_i \mathbf{u}_i^\top\right) \mathbf{W}\right) \\
&= \sum_{i=1}^d \lambda_i \operatorname{tr}\left(\mathbf{W}^\top \mathbf{u}_i \mathbf{u}_i^\top \mathbf{W}\right) \\
&= \sum_{i=1}^d \lambda_i \|\mathbf{W}^\top \mathbf{u}_i\|^2 \\
\end{align*}
$$

For brevity, let $\alpha_i = \|\mathbf{W}^\top \mathbf{u}_i\|^2$. Then, we claim:

1. $0 \le \alpha_i \le 1$ for all $i = 1, \dots, d$.
2. $\sum_{i=1}^d \alpha_i = k$.

To see the first claim, we apply the Pythagorean theorem by decomposing $\mathbf{u}_i$ into $\operatorname{col}(\mathbf{W})$ and its orthogonal complement:

$$
\begin{align*}
0\le \alpha_i = \|\mathbf{W}^\top \mathbf{u}_i\|^2
&= \|\mathbf{W} \mathbf{W}^\top \mathbf{u}_i\|^2 \\
&= \| \mathbf{u}_i \|^2 - \| (\mathbf{I} - \mathbf{W} \mathbf{W}^\top) \mathbf{u}_i \|^2 \\
&\le \| \mathbf{u}_i \|^2 = 1 \\
\end{align*}
$$

To see the second claim, note that

$$
\begin{align*}
\sum_{i=1}^d \alpha_i = \sum_{i=1}^d \|\mathbf{W}^\top \mathbf{u}_i\|^2
&= \sum_{i=1}^d \operatorname{tr}(\mathbf{W}^\top \mathbf{u}_i \mathbf{u}_i^\top \mathbf{W} ) \\
&= \operatorname{tr}\left(\mathbf{W}^\top \sum_{i=1}^d \mathbf{u}_i \mathbf{u}_i^\top \mathbf{W}\right) \\
&= \operatorname{tr}(\mathbf{W}^\top \underbrace{\mathbf{U} \mathbf{U}^\top}_{\mathbf{I}_d} \mathbf{W}) \\
&= \operatorname{tr}(\underbrace{\mathbf{W}^\top \mathbf{W}}_{\mathbf{I}_k}) = k
\end{align*}
$$

The PCA optimization problem can now be expressed as linear programming over the variables $\alpha_i$:

$$
\max_{\alpha_1, \dots, \alpha_d} \sum_{i=1}^d \lambda_i \alpha_i
\quad \text{s.t.} \quad 0 \le \alpha_i \le 1, \quad \sum_{i=1}^d \alpha_i = k.
$$

Solving this linear program (see [Appendix A](#linear-programming-in-pca)) gives:

$$
\alpha_i^* =
\begin{cases}
1, & i = 1, \dots, k, \\
0, & i = k+1, \dots, d.
\end{cases}
$$

Intuitively, we have a budget of $k$ "dollars" to distribute among $d$ assets, with each asset able to receive at most 1 dollar. Each asset $i$ has a return $\lambda_i$. W.l.o.g., assume $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d$. To maximize the total return, we should allocate exactly 1 dollar to the top $k$ assets and 0 dollars to the rest.

Let

$$
\mathbf{W}^* = [\mathbf{u}_1 \mid \dots \mid \mathbf{u}_k].
$$

Then, we conclude that the optimal $\{\alpha_i^*\}_{i=1}^d$ are attainable under this $\mathbf{W}^*$.

$$
\mathbf{W}^{*\top} \mathbf{u}_i =
\begin{bmatrix}
\mathbf{u}_1^\top \mathbf{u}_i \\ \vdots \\ \mathbf{u}_k^\top \mathbf{u}_i
\end{bmatrix} =
\begin{cases}
\mathbf{e}_i, & i = 1, \dots, k, \\
\mathbf{0}, & i = k+1, \dots, d,
\end{cases}
\tag*{$\blacksquare$}
$$

## Empirical PCA

In practice, the covariance matrix $\mathbf{\Sigma}_{\mathbf{x}}$ is often unknown and must be estimated from the training data. Specifically, we are given:

* high-dimensional training data: $\mathbf{x}_1, \dots, \mathbf{x}_n \in \mathbb{R}^d$.
* desired dimensionality of the subspace: $k$ with $1 \le k \ll d$.

Again, the goal is to find an ON basis $\mathbf{w}_1, \dots, \mathbf{w}_k$ whose span captures the maximum variance of the training data, or equivalently, minimizes the reconstruction error of the training data.

Without loss of generality, we assume that the data is centered, i.e.,

$$
\sum_{i=1}^n \mathbf{x}_i = \mathbf{0}.
$$

Otherwise, we can center the data by subtracting the empirical mean:

$$
\forall i = 1, \dots, n, \quad
\mathbf{x}_i \leftarrow \mathbf{x}_i - \boldsymbol{\mu}, \quad
\boldsymbol{\mu} = \frac{1}{n} \sum_{i=1}^n \mathbf{x}_i
$$

Furthermore, define the data matrix $\mathbf{X} \in \mathbb{R}^{d \times n}$ and the empirical covariance matrix $\hat{\mathbf{\Sigma}}_{\mathbf{x}} \in \mathbb{R}^{d \times d}$ as

$$
\begin{align}
\mathbf{X} &= [\mathbf{x}_1 \mid \dots \mid \mathbf{x}_n], \\
\hat{\mathbf{\Sigma}}_{\mathbf{x}} &= \frac{1}{n} \mathbf{X} \mathbf{X}^\top = \frac{1}{n} \sum_{i=1}^n \mathbf{x}_i \mathbf{x}_i^\top.
\end{align}
$$

The only difference between empirical PCA and the population PCA is that we replace the true covariance matrix $\boldsymbol{\Sigma}_{\mathbf{x}}$ with the empirical covariance matrix $\hat{\mathbf{\Sigma}}_{\mathbf{x}}$. The rest steps remain the same.

For each training sample $\mathbf{x}_i$, the reconstruction error satisfies the Pythagorean theorem:

$$
\|\mathbf{x}_i\|^2 = \|\mathbf{W}\mathbf{W}^\top \mathbf{x}_i\|^2 + \|\mathbf{x}_i - \mathbf{W}\mathbf{W}^\top \mathbf{x}_i\|^2.
$$

The total reconstruction error over the entire training set can be written compactly as:

$$
\sum_{i=1}^n \|\mathbf{x}_i - \mathbf{W}\mathbf{W}^\top \mathbf{x}_i\|^2
= \|\mathbf{X} - \mathbf{W}\mathbf{W}^\top \mathbf{X}\|_F^2.
$$

where $\|\cdot\|_F$ is the Frobenius norm ($\blacktriangleright$ See [Appendix](#frobenius-norm) for details).

### Equivalent Formulations of Empirical PCA

Hence, for any $\mathbf{W} \in \mathbb{R}^{d \times k}$ with ON columns (i.e., $\mathbf{W}^\top \mathbf{W} = \mathbf{I}_k$), we have the following:

* The retained variance of training data projected onto the column space of $\mathbf{W}$ is approximately:
    $$
    \begin{align*}
    \operatorname{tr}(\mathbf{W}^\top \boldsymbol{\Sigma}_{\mathbf{x}} \mathbf{W})
    &\approx \operatorname{tr}(\mathbf{W}^\top \hat{\mathbf{\Sigma}}_{\mathbf{x}} \mathbf{W})
    && \text{MC approx.} \\
    &= \frac{1}{n} \operatorname{tr}(\mathbf{W}^\top \mathbf{X} \mathbf{X}^\top \mathbf{W})
    && \text{def. of } \hat{\mathbf{\Sigma}}_{\mathbf{x}} \\
    &= \frac{1}{n} \sum_{i=1}^n \operatorname{tr}(\mathbf{W}^\top \mathbf{x}_i \mathbf{x}_i^\top \mathbf{W})
    && \text{linearity of } \operatorname{tr}(\cdot)
    \end{align*}
    $$

    Maximizing any of the above RHS quantities over $\mathbf{W}$ subject to $\mathbf{W}^\top \mathbf{W} = \mathbf{I}_k$ gives a valid empirical PCA solution.

* The average energy of the projected training data is:
    $$
    \begin{align*}
    \mathbb{E}\left[\|\mathbf{W}^\top \mathbf{x}\|_2^2\right]
    &\approx \frac{1}{n} \sum_{i=1}^n \|\mathbf{W}^\top \mathbf{x}_i\|_2^2
    && \text{MC approx.} \\
    &= \frac{1}{n} \sum_{i=1}^n \operatorname{tr}(\mathbf{W}^\top \mathbf{x}_i \mathbf{x}_i^\top \mathbf{W})
    && \| \mathbf{v} \|_2^2 = \operatorname{tr}(\mathbf{v} \mathbf{v}^\top) \\
    &= \frac{1}{n} \operatorname{tr}(\mathbf{W}^\top \mathbf{X} \mathbf{X}^\top \mathbf{W})
    && \text{linearity of } \operatorname{tr}(\cdot) \\
    &\triangleq \operatorname{tr}(\mathbf{W}^\top \hat{\mathbf{\Sigma}}_{\mathbf{x}} \mathbf{W})
    \end{align*}
    $$

    Again, maximizing any of the above RHS quantities over $\mathbf{W}$ subject to $\mathbf{W}^\top \mathbf{W} = \mathbf{I}_k$ gives a valid empirical PCA solution.

* The average reconstruction error of the projection is:
    $$
    \begin{align*}
    \mathbb{E}\left[\left\| \mathbf{x} - \mathbf{W}\mathbf{W}^\top \mathbf{x} \right\|_2^2\right]
    \approx \frac{1}{n} \sum_{i=1}^n \left\|\mathbf{x}_i - \mathbf{W}\mathbf{W}^\top \mathbf{x}_i\right\|_2^2
    && \text{MC approx.} \\
    = \frac{1}{n} \left\|\mathbf{X} - \mathbf{W}\mathbf{W}^\top \mathbf{X}\right\|_F^2
    && \text{def. of } \|\cdot\|_F^2
    \end{align*}
    $$

    Minimizing any of the above RHS quantities over $\mathbf{W}$ subject to $\mathbf{W}^\top \mathbf{W} = \mathbf{I}_k$ gives a valid empirical PCA solution.

### Optimal Solution of Empirical PCA

The optimal solution of empirical PCA is obtained by selecting the top $k$ ON eigenvectors of the sample covariance matrix $\hat{\mathbf{\Sigma}}_{\mathbf{x}} = \frac{1}{n} \mathbf{X} \mathbf{X}^\top$ corresponding to the largest $k$ eigenvalues. Formally, let

$$
\hat{\mathbf{\Sigma}}_{\mathbf{x}} \mathbf{u}_i = \lambda_i \mathbf{u}_i, \quad i = 1, \dots, k,
$$

where $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_k$ are the largest $k$ eigenvalues of $\hat{\mathbf{\Sigma}}_{\mathbf{x}}$, and $\mathbf{u}_1, \dots, \mathbf{u}_k$ are the corresponding eigenvectors. The optimal solution is then

$$
\mathbf{W}_* = [\mathbf{u}_1, \dots, \mathbf{u}_k].
$$

The maximum retained variance after projecting onto the column space of $\mathbf{W}_*$ is:
$$
\sum_{i=1}^k \lambda_i
$$

The minimum reconstruction error after projecting onto the column space of $\mathbf{W}_*$ is:

$$
\sum_{i=k+1}^d \lambda_i
$$

Remarks:

* The sample covariance matrix $\hat{\mathbf{\Sigma}}_{\mathbf{x}}$ is rank-deficient (or singular) in general.
* For $n \ge d$, $\hat{\mathbf{\Sigma}}_{\mathbf{x}}$ is full rank iff the training dataset spans $\mathbb{R}^d$.
* For $n < d$, $\hat{\mathbf{\Sigma}}_{\mathbf{x}}$ is always rank-deficient and has at least $d-n+1$ zero eigenvalues.

### Connection to SVD of the Data Matrix

The empirical PCA solution can also be obtained via the singular value decomposition (SVD) of the data matrix $\mathbf{X}$. Let

$$
\mathbf{X} = \mathbf{U} \mathbf{S} \mathbf{V}^\top
$$

be the SVD of $\mathbf{X}$, where

* $\mathbf{U} \in \mathbb{R}^{d \times d}$ is orthogonal and contains the left singular vectors of $\mathbf{X}$.
* $\mathbf{S} \in \mathbb{R}^{d \times n}$ is diagonal and contains the singular values of $\mathbf{X}$.
* $\mathbf{V} \in \mathbb{R}^{n \times n}$ is orthogonal and contains the right singular vectors of $\mathbf{X}$.

Without loss of generality, assume that singular values are sorted in descending order in $\mathbf{S}$:

$$
\begin{align}
\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_p \ge 0, \quad p = \min(d, n)
\end{align}
$$

Then, the empirical covariance matrix $\hat{\mathbf{\Sigma}}_{\mathbf{x}}$ has the EVD:

$$
\hat{\mathbf{\Sigma}}_{\mathbf{x}} = \frac{1}{n} \mathbf{X} \mathbf{X}^\top
= \frac{1}{n} \mathbf{U} \mathbf{S} \mathbf{V}^\top \mathbf{V} \mathbf{S}^\top \mathbf{U}^\top
= \mathbf{U} \left(\frac{1}{n} \mathbf{S} \mathbf{S}^\top\right) \mathbf{U}^\top
$$

where

$$
\mathbf{S} \mathbf{S}^\top =
\operatorname{diag}(\underbrace{\sigma_1^2, \dots, \sigma_p^2}_{\#:\ p = \min(d, n)}, \underbrace{0, \dots, 0}_{\#:\ d - p})
\in \mathbb{R}^{d \times d}
$$

Thus each column $\mathbf{u}_i$ of $\mathbf{U}$ is an eigenvector of $\hat{\mathbf{\Sigma}}_{\mathbf{x}}$ corresponding to the eigenvalue $\lambda_i$.

$$
\hat{\mathbf{\Sigma}}_{\mathbf{x}} \mathbf{u}_i = \lambda_i \mathbf{u}_i,
\qquad
\lambda_i =
\begin{cases}
\sigma_i^2/n, & 1 \le i \le p,\\
0, & p < i \le d.
\end{cases}
$$

For any $1 \le k \ll d$, the first $k$ columns of $\mathbf{U}$ give an optimal basis $\mathbf{W}_* = [\mathbf{u}_1, \dots, \mathbf{u}_k]$. Each selected direction with $\lambda_i = 0$ has zero contribution to the optimization objectives.

The maximum retained variance after projecting onto $\operatorname{span}(\mathbf{u}_1, \dots, \mathbf{u}_k)$ is:

$$
\operatorname{tr}(\mathbf{W}_*^\top \hat{\mathbf{\Sigma}}_{\mathbf{x}} \mathbf{W}_*)
= \sum_{i=1}^k \lambda_i = \frac{1}{n}\sum_{i=1}^{\min(k,p)} \sigma_i^2.
$$

The maximum average projected energy onto $\operatorname{span}(\mathbf{u}_1, \dots, \mathbf{u}_k)$ is:

$$
\frac{1}{n}
\sum_{i=1}^n \| \mathbf{W}_*^\top \mathbf{x}_i \|^2
= \sum_{i=1}^k \lambda_i
= \sum_{i=1}^{\min(k,p)} \frac{\sigma_i^2}{n}.
$$

The minimum average reconstruction error after projecting onto $\operatorname{span}(\mathbf{u}_1, \dots, \mathbf{u}_k)$ is:

$$
\frac{1}{n}
\sum_{i=1}^n \| \mathbf{x}_i - \mathbf{W}_* \mathbf{W}_*^\top \mathbf{x}_i \|^2 =
\begin{cases}
\sum_{i=k+1}^d \lambda_i = \sum_{i=k+1}^p \frac{\sigma_i^2}{n} & k < p \\
0 & k \ge p
\end{cases}
$$

## Appendix

### Covariance Matrix

For a random vector $\mathbf{x} \in \mathbb{R}^d$ with mean $\boldsymbol{\mu}_{\mathbf{x}}$ and covariance matrix $\boldsymbol{\Sigma}_{\mathbf{x}}$, we have

1. "Trace trick" identity:
    $$
    \begin{align}
    \mathbb{E}\left[ \|\mathbf{x}\|_2^2 \right]
    = \operatorname{tr}(\boldsymbol{\Sigma}_{\mathbf{x}}) + \|\boldsymbol{\mu}_{\mathbf{x}}\|_2^2.
    \end{align}
    $$

1. Bilinearity of covariance matrix:
    $$
    \begin{align}
    \operatorname{Cov}(\mathbf{A} \mathbf{x}, \mathbf{B} \mathbf{x}) &= \mathbf{A} \boldsymbol{\Sigma}_{\mathbf{x}} \mathbf{B}^\top, &&\forall \mathbf{A} \in \mathbb{R}^{m \times d}, \mathbf{B} \in \mathbb{R}^{n \times d}
    \\
    \operatorname{Cov}(\mathbf{u}^\top \mathbf{x}, \ \mathbf{v}^\top \mathbf{x})
    &= \mathbf{u}^\top \boldsymbol{\Sigma}_{\mathbf{x}} \mathbf{v}, &&\forall \mathbf{u}, \mathbf{v} \in \mathbb{R}^d.
    \end{align}
    $$

*Proof 1*: We use the fact that the trace of the outer product of a vector with itself equals the squared 2-norm of the vector:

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

*Proof 2*: Note that the second identity is a special case of the first identity with $\mathbf{A} = \mathbf{u}^\top$ and $\mathbf{B} = \mathbf{v}^\top$. It is sufficient to prove the first identity.

The first order moments are

$$
\mathbb{E}[\mathbf{A} \mathbf{x}] = \mathbf{A} \boldsymbol{\mu}_{\mathbf{x}}, \quad
\mathbb{E}[\mathbf{B} \mathbf{x}] = \mathbf{B} \boldsymbol{\mu}_{\mathbf{x}}.
$$

Then we have
$$
\begin{align*}
\operatorname{Cov}(\mathbf{A} \mathbf{x}, \mathbf{B} \mathbf{x})
&= \mathbb{E}\left[(\mathbf{A} \mathbf{x} - \mathbf{A} \boldsymbol{\mu}_{\mathbf{x}}) \cdot (\mathbf{B} \mathbf{x} - \mathbf{B} \boldsymbol{\mu}_{\mathbf{x}})^\top\right]
\\
&= \mathbb{E}\left[\mathbf{A} (\mathbf{x} - \boldsymbol{\mu}_{\mathbf{x}}) \cdot (\mathbf{x} - \boldsymbol{\mu}_{\mathbf{x}})^\top \mathbf{B}^\top\right]
\\
&= \mathbf{A} \underbrace{\mathbb{E}\left[(\mathbf{x} - \boldsymbol{\mu}_{\mathbf{x}}) \cdot (\mathbf{x} - \boldsymbol{\mu}_{\mathbf{x}})^\top\right]}_{\boldsymbol{\Sigma}_{\mathbf{x}}} \mathbf{B}^\top
\tag*{$\quad\blacksquare$}
\end{align*}
$$

### Frobenius Norm

The Frobenius norm of a matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$ is defined as:

$$
\|\mathbf{A}\|_F = \sqrt{\sum_{i=1}^m \sum_{j=1}^n |A_{ij}|^2}.
$$

Namely, $\|\mathbf{A}\|_F$ is the 2-norm of the vector obtained by flattening $\mathbf{A}$ into a vector of length $mn$.

Let $\mathbf{a}_1, \mathbf{a}_2, \dots, \mathbf{a}_n$ be the columns of $\mathbf{A}$. Then,

$$
\|\mathbf{A}\|_F^2 = \sum_{j=1}^n \|\mathbf{a}_j\|_2^2.
$$

Relation between the Frobenius norm and the trace:

$$
\|\mathbf{A}\|_F^2
= \operatorname{tr}(\mathbf{A} \mathbf{A}^\top)
= \operatorname{tr}(\mathbf{A}^\top \mathbf{A}).
$$

*Proof*: Recall that $\|\mathbf{A}\|_F^2 = \sum_{j=1}^n \|\mathbf{a}_j\|_2^2$, where $\mathbf{a}_j$ are the columns of $\mathbf{A}$. Then, we have:

$$
\begin{align*}
\|\mathbf{A}\|_F^2
&= \sum_{j=1}^n \operatorname{tr}(\mathbf{a}_j \mathbf{a}_j^\top)
&& \| \mathbf{v} \|_2^2 = \operatorname{tr}(\mathbf{v} \mathbf{v}^\top)
\\
&= \operatorname{tr}\left( \sum_{j=1}^n \mathbf{a}_j \mathbf{a}_j^\top \right)
&& \text{linearity}
\\
&= \operatorname{tr}(\mathbf{A} \mathbf{A}^\top)
&& \text{multiplying out } \mathbf{A} \mathbf{A}^\top
\end{align*}
$$

The second equality follows from $\operatorname{tr}(\mathbf{A} \mathbf{B}) = \operatorname{tr}(\mathbf{B} \mathbf{A})$. $\quad\blacksquare$

### Linear Programming in PCA

Claim: Let $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d \ge 0$ and $1 \le k \le d$. Then, the linear programming

$$
\max_{\alpha_1, \dots, \alpha_d} \sum_{i=1}^d \lambda_i \alpha_i
\quad \text{s.t.} \quad 0 \le \alpha_i \le 1, \quad \sum_{i=1}^d \alpha_i = k.
$$

has an optimal solution given by

$$
\alpha_i^* =
\begin{cases}
1, & i = 1, \dots, k, \\
0, & i = k+1, \dots, d.
\end{cases}
$$

*Proof*: For brevity, let $\boldsymbol{\alpha} = (\alpha_1, \dots, \alpha_d)$ and $f(\boldsymbol{\alpha}) = \sum_{i=1}^d \lambda_i \alpha_i$.

For the proposed optimal solution $\boldsymbol{\alpha}^*$, we have

$$
f(\boldsymbol{\alpha}^*) = \sum_{i=1}^d \lambda_i \alpha_i^* = \sum_{i=1}^k \lambda_i
$$

For any feasible $\boldsymbol{\alpha}$, we have

$$
f(\boldsymbol{\alpha}) = \sum_{i=1}^d \lambda_i \alpha_i
= \sum_{i=1}^k \lambda_i \alpha_i + \sum_{i=k+1}^d \lambda_i \alpha_i
$$

Taking the difference, we obtain

$$
\begin{align*}
f(\boldsymbol{\alpha}^*) - f(\boldsymbol{\alpha})
&= \sum_{i=1}^k \lambda_i - \sum_{i=1}^k \lambda_i \alpha_i - \sum_{i=k+1}^d \lambda_i \alpha_i \\
&= \underbrace{\sum_{i=1}^k \lambda_i (1 - \alpha_i)}_{S_1} - \underbrace{\sum_{i=k+1}^d \lambda_i \alpha_i}_{S_2}
\end{align*}
$$

Since $\{\lambda_i\}_{i=1}^d$ are sorted in descending order and non-negative,

* any $\lambda_i$ in $S_1$ is at least $\lambda_k$,
* any $\lambda_i$ in $S_2$ can not exceed $\lambda_k$.

Therefore, we conclude

$$
\begin{align*}
f(\boldsymbol{\alpha}^*) - f(\boldsymbol{\alpha})
&\ge \lambda_k \sum_{i=1}^k (1 - \alpha_i) - \lambda_k \sum_{i=k+1}^d \alpha_i \\
&= \lambda_k \left( \sum_{i=1}^k 1 - \sum_{i=1}^d \alpha_i \right) \\
&= \lambda_k (k - k) \\
&= 0, \quad \forall \boldsymbol{\alpha} \text{ feasible}
\tag*{$\blacksquare$}
\end{align*}
$$
