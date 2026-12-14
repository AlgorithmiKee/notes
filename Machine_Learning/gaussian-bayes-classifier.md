---
title: "Gaussian Bayes Classifiers"
date: "2024"
author: "Ke Zhang"
---

# Gaussian Bayes Classifiers

[toc]

* $\square_{1:N}$ is short for $\square_1, \dots, \square_N$.
* $\mathbf{x}_{n, j}$ is the $j$-th component of the $n$-th feature vector $\mathbf{x}_n$.
* $j$ iterates over feature components, ranging from $1$ to $d$.
* $n$ iterates over training samples, ranging from $1$ to $N$.
* $k$ iterates over classes, ranging from $1$ to $K$.

## Discriminative vs. Generative Modeling

In [Logistic Regression](logistic-regression.md), we modeled the posterior class probability $p(y \vert \mathbf{x})$ directly. Now, let's take a generative approach to the same classification problem.

Suppose we would like to sort salmon and sea bass according to their length and weight. Let $Y$ denote the species and $\mathbf{X} = (X_1, X_2)^\top$ the feature vector consisting of the length and weight of a fish.

* **Discriminative modeling**. Given the length and weight of a fish, how likely is it to be a salmon? We model $p(y \vert \mathbf{x})$.
* **Generative modeling**. How often do we get a salmon? How are the length and weight distributed among salmon? We ask the same questions for sea bass. Together, we model $p(\mathbf{x}, y) = p(y)p(\mathbf{x} \vert y)$.

Once we know the joint distribution, we can use Bayes' rule to answer the question in the discriminative setting.

We would like to answer the following questions.

1. How do we predict the class label of a test sample?
1. How do we derive the decision boundary? When is it linear?
1. How do we estimate the model parameters from training data?

## Gaussian Generative Model

### Class Prior and Class-Conditional Distribution

How do we generate a sample $(\mathbf{x}, y)$? We proceed in two steps.

1. Draw a class label $y$ from a categorical distribution with class probabilities $\pi_1,\dots,\pi_K$.
   $$
   p(y=k) = \pi_k, \quad \pi_k > 0, \quad \sum_{k=1}^K \pi_k = 1
   $$
1. Given $y=k$, draw a feature vector $\mathbf{x}$ from a Gaussian distribution with mean $\mu_k$ and covariance matrix $\Sigma_k$.
   $$
   p(\mathbf{x} \vert y=k) = \mathcal{N}(\mathbf{x} \vert \mu_k, \Sigma_k)
   $$

### Joint Distribution

By the chain rule, we get

> $$
> \begin{align}
> p(\mathbf{x}, y) = \pi_y \mathcal{N}(\mathbf{x} \vert \mu_y, \Sigma_y),\quad \mathbf{x}\in\mathbb{R}^d,  y\in\{ 1,\dots, K \}
> \end{align}
> $$

For each class $k$, we have a prior probability $\pi_k$, a class centre $\mu_k\in\mathbb{R}^d$ and a symmetric positive definite covariance matrix $\Sigma_k\in\mathbb{R}^{d\times d}$.

In our fish sorting example, the off-diagonal entry of $\Sigma_k$ tells us how length and weight vary together **within** species $k$.

How many free parameters do we have?

$$
\underbrace{K-1}_{\text{class priors}}
+ \underbrace{Kd}_{\text{class centres}}
+ \underbrace{K\frac{d(d+1)}{2}}_{\text{covariance matrices}}
= \mathcal{O}(Kd^2)
$$

## Gaussian Bayes Classifier

### Posterior Probability and Label Prediction

The classifier derived from the Gaussian generative model under $0/1$ loss is called the **Gaussian Bayes Classifier** (GBC). This approach to classification is also called **Gaussian Discriminant Analysis** (GDA). Given a data point $\mathbf{x}$, we calculate the posterior class probability using Bayes' rule.

$$
p(y \vert \mathbf{x})
= \frac{p(\mathbf{x}, y)}{p(\mathbf{x})}
= \frac{ \pi_y \mathcal{N}(\mathbf{x} \vert \mu_y, \Sigma_y)}
       { \sum_{k=1}^K \pi_k \mathcal{N}(\mathbf{x} \vert \mu_k, \Sigma_k)}
$$

By [decision theory](bayes-decision-theory.md), we predict the most probable class under $0/1$ loss. For a fixed $\mathbf{x}$, the denominator is the same for all classes. Hence, maximizing the posterior class probability is equivalent to maximizing the joint density.

> $$
> \hat y = \operatorname*{arg\,max}_{y\in\{ 1,\dots, K \}} p(y \vert \mathbf{x})
>        = \operatorname*{arg\,max}_{y\in\{ 1,\dots, K \}} p(\mathbf{x}, y)
> $$

### Discriminant Function

In practice, we maximize the log of $p(\mathbf{x}, y)$ since it is easier to calculate.

$$
\begin{align*}
\ln p(\mathbf{x}, k)
&= \ln\pi_k + \ln \mathcal{N}(\mathbf{x} \vert \mu_k,\Sigma_k) \\
&= \ln\pi_k - \frac{d}{2}\ln(2\pi) - \frac{1}{2}\ln\vert\Sigma_k\vert
 - \frac{1}{2}(\mathbf{x}-\mu_k)^\top\Sigma_k^{-1}(\mathbf{x}-\mu_k)
\end{align*}
$$

Ignoring the term $-\frac{d}{2}\ln(2\pi)$ which is independent of $k$, we define the ***discriminant function*** of class $k$ as

> $$
> \begin{align}
>   \delta_k(\mathbf{x})
>   & = \ln\pi_k - \frac{1}{2}\ln\vert\Sigma_k\vert - \frac{1}{2} (\mathbf{x} - \mu_k)^\top  \Sigma_k^{-1} (\mathbf{x} - \mu_k) \\
>   \forall k &\in \{ 1,\dots, K \} \nonumber
> \end{align}
> $$

Let's summarize the steps. For a fixed $\mathbf{x}$, maximizing each of the following objectives over $k$ gives the same predicted label.

$$
\boxed{p(k\vert\mathbf{x})}
\xrightarrow{\ \times\,p(\mathbf{x})\ }
p(\mathbf{x},k)
\xrightarrow{\ \ln\ }
\ln p(\mathbf{x},k)
\xrightarrow{\ \text{drop constant}\ }
\boxed{\delta_k(\mathbf{x})}
$$

Hence, the predicted class label is given by

> $$
> \begin{align}
> \hat y = \operatorname*{arg\,max}_{k\in\{ 1,\dots, K \}} \delta_k(\mathbf{x})
> \end{align}
> $$

Remarks:

* A large $\pi_k$ favours class $k$ even before we observe $\mathbf{x}$.
* A small $\vert\Sigma_k\vert$ gives a high density around the class centre $\mu_k$.
* The last term penalizes the squared [Mahalanobis distance](#mahalanobis-distance) between $\mathbf{x}$ and $\mu_k$. For example, a deviation of $1$ cm in length may be quite large for one species and quite small for another.

### Decision Boundary

Where do we switch from favoring class $k$ to favoring class $l$? The two classes have the same posterior probability if and only if

$$
\delta_k(\mathbf{x}) = \delta_l(\mathbf{x})
$$

For two classes, this gives the ***decision boundary***.

> $$
> \begin{align}
>   \mathcal{B}_{kl} = \left\{\mathbf{x}\in\mathbb{R}^d \,\middle\vert\, \delta_k(\mathbf{x}) = \delta_l(\mathbf{x}) \right\}
> \end{align}
> $$

By definition of the discriminant functions, the criterion $\delta_k(\mathbf{x}) = \delta_l(\mathbf{x})$ is equivalent to
$$
\mathbf{x}^\top \mathbf{A} \mathbf{x} + \mathbf{w}^\top \mathbf{x} + b = 0
$$

where

$$
\begin{align*}
\mathbf{A} &= \frac{1}{2} \left(\Sigma_k^{-1}-\Sigma_l^{-1}\right),\\
\mathbf{w} &= \Sigma_l^{-1}\mu_l - \Sigma_k^{-1}\mu_k,\\
b &= \frac{1}{2}\left(\mu_k^\top \Sigma_k^{-1} \mu_k - \mu_l^\top \Sigma_l^{-1} \mu_l + \ln\frac{\vert\Sigma_k\vert}{\vert\Sigma_l\vert}\right) - \ln\frac{\pi_k}{\pi_l}
\end{align*}
$$

Therefore, the decision boundary is generally a quadratic hypersurface in the feature space.

<img src="./figs/qda_plot.png" alt="Quadratic decision boundary for class-specific covariance matrices" style="zoom: 18%;" />

What if we have more than two classes? Is it sufficient to let $\delta_k(\mathbf{x})=\delta_l(\mathbf{x})$ for $\mathbf{x} \in \mathcal{B}_{kl}$?

Suppose we have three classes and the posterior class probabilities at a test point $\mathbf{x}$ are

$$
p(1\vert\mathbf{x})=0.2,\quad p(2\vert\mathbf{x})=0.2,\quad p(3\vert\mathbf{x})=0.6.
$$

Although $\delta_1(\mathbf{x})=\delta_2(\mathbf{x})$, we would predict class $3$. In fact, if we move $\mathbf{x}$ slightly, class $3$ will still have the largest posterior probability. Hence, we do not switch between class $1$ and class $2$ at this point.

Recall that we predict the class with the **largest** discriminant value. Thus, for $K>2$, the decision boundary between class $k$ and class $l$ is given by

> $$
> \mathcal{B}_{kl}
> = \left\{\mathbf{x}\in\mathbb{R}^d \,\middle\vert\,
> \delta_k(\mathbf{x})=\delta_l(\mathbf{x})=\max_{m\in\{1,\dots,K\}}\delta_m(\mathbf{x})
> \right\}.
> $$

Geometrically, we first draw the curve $\delta_k(\mathbf{x})=\delta_l(\mathbf{x})$ in the two-dimensional feature space. We then keep only those parts of the curve where no other class has a larger discriminant value. If a third class also attains the maximum, several decision boundaries can meet at the same point.

### QDA, LDA, and GNB

What happens to the decision boundary if we simplify the covariance matrices?

* **Shared covariance**. Assume $\Sigma_1=\dots=\Sigma_K=\Sigma$. The quadratic term cancels. This gives us **Linear Discriminant Analysis** (LDA). Later, we will see that shared covariance leads to linear decision boundaries.
* **Diagonal covariance**. Assume each $\Sigma_k$ is diagonal. Given the class label, the features are independent, making the ellipses axis-aligned. This gives us **Gaussian Naive Bayes** (GNB). The decision boundary can still be curved.
* Combining both assumptions, we get **LDA with Naive Bayes** (LDA + GNB).

<img src="./figs/gaussian_decision_boundaries.svg" alt="Starting from QDA, sharing covariance gives LDA, taking diagonal covariance gives GNB, and doing both gives diagonal LDA." width="100%" />

## Binary Classification

Before examining the special cases in detail, let's go back to our fish sorting example. Denote salmon by $+$ and sea bass by $-$. To make the notation more concise, we write $p(+\vert\mathbf{x})$ for $p(Y=+1\vert\mathbf{x})$, etc.

### Log-Likelihood Ratio and Posterior Log-Odds

How much evidence does the observation $\mathbf{x}$ provide in favour of salmon? We compare the two class-conditional densities using the ***log-likelihood ratio*** (LLR).

> $$
> \begin{align}
> \mathrm{LLR}(\mathbf{x}) = \ln \frac{p(\mathbf{x} \vert +)}{p(\mathbf{x} \vert -)}
> \end{align}
> $$

The ***posterior log-odds*** (LOR) also take the prior class probabilities into account.

> $$
> \begin{align}
> \mathrm{LOR}(\mathbf{x})
> &= \ln \frac{p(+ \vert \mathbf{x})}{p(- \vert \mathbf{x})} \\
> &= \mathrm{LLR}(\mathbf{x}) + \ln\frac{\pi_+}{\pi_-} \\
> &= \delta_+(\mathbf{x}) - \delta_-(\mathbf{x})
> \end{align}
> $$

*Proof*. By Bayes' rule,

$$
\frac{p(+\vert\mathbf{x})}{p(-\vert\mathbf{x})}
= \frac{p(\mathbf{x},+)}{p(\mathbf{x},-)}
= \frac{p(\mathbf{x}\vert+)}{p(\mathbf{x}\vert-)}\frac{\pi_+}{\pi_-}.
$$

Taking the log, we get the second equality. For the last equality, recall that $\ln p(\mathbf{x},k)$ and $\delta_k(\mathbf{x})$ differ by a constant independent of $k$. $\quad\square$

### Decision Rule and Posterior Probability

* Predict $+$ if $\mathrm{LOR}(\mathbf{x})>0$ and $-$ if $\mathrm{LOR}(\mathbf{x})<0$.
* The decision boundary is given by $\mathrm{LOR}(\mathbf{x})=0$. On the boundary, both decisions have the same conditional risk under $0/1$ loss.
* If $\pi_+=\pi_-$, the posterior log-odds coincide with the LLR.

In fact, we can recover the posterior class probability from the log-odds

> $$
> \begin{align}
> p(+ \vert \mathbf{x}) &= \sigma(\mathrm{LOR}(\mathbf{x})) \\
> p(- \vert \mathbf{x}) &= \sigma(-\mathrm{LOR}(\mathbf{x}))
> \end{align}
> $$

where $\sigma(\cdot)$ is the sigmoid function $\sigma(z) = \frac{1}{1 + e^{-z}}$.

*Proof*. By the law of total probability $p(+\vert\mathbf{x})+p(-\vert\mathbf{x})=1$, we have

$$
\mathrm{LOR}(\mathbf{x}) = \ln \frac{p(+ \vert \mathbf{x})}{1-p(+ \vert \mathbf{x})}
$$

Exponentiating both sides yields

$$
\exp(\mathrm{LOR}(\mathbf{x})) = \frac{p(+ \vert \mathbf{x})}{1-p(+ \vert \mathbf{x})}
$$

Rearranging the terms, we conclude. $\quad\square$

In logistic regression, the class probability is a sigmoid of an affine function of $\mathbf{x}$.

$$
\begin{align*}
p(+ \vert \mathbf{x}) &= \sigma(\mathbf{w}^\top \mathbf{x} + b) \\
p(- \vert \mathbf{x}) &= \sigma(-\mathbf{w}^\top \mathbf{x} - b)
\end{align*}
$$

Could it also happen for a Gaussian Bayes classifier? This leads to LDA.

## Linear Discriminant Analysis

### Shared Covariance across Classes

In LDA, we assume $\Sigma_1=\dots=\Sigma_K=\Sigma$. The model is thus simplified to

> $$
> \begin{align}
> p(\mathbf{x}, y) = \pi_y \mathcal{N}(\mathbf{x} \vert \mu_y, \Sigma)
> \end{align}
> $$

Remarks:

* The contour lines of the class-conditional densities have the same shape and orientation. Only their centres may differ.
* We now have to estimate only one covariance matrix. The number of parameters reduces from $\mathcal{O}(Kd^2)$ to $\mathcal{O}(Kd+d^2)$.
* In the fish sorting example, LDA assumes that the length and weight of salmon vary in the same way as those of sea bass, although their average length and weight may differ.

### Linear Discriminant Function

The discriminant functions of LDA can be simplified to **linear** (more precisely, affine) functions of $\mathbf{x}$.

> $$
> \begin{align}
> \delta_k(\mathbf{x})
> &= \mathbf{x}^\top \Sigma^{-1}\mu_k - \frac{1}{2}\mu_k^\top\Sigma^{-1}\mu_k + \ln\pi_k \\
> \forall k &\in \{ 1,\dots, K \} \nonumber
> \end{align}
> $$

Or equivalently, we can write $\delta_k(\mathbf{x})=\mathbf{x}^\top\mathbf{w}_k+b_k$ with

$$
\mathbf{w}_k=\Sigma^{-1}\mu_k, \quad
b_k=-\frac12\mu_k^\top\Sigma^{-1}\mu_k+\ln\pi_k.
$$

*Proof*. Simply let $\Sigma_k=\Sigma$ in the discriminant function of QDA.

$$
\delta_k(\mathbf{x}) = \ln\pi_k - \frac{1}{2}\ln\vert\Sigma\vert - \frac{1}{2} (\mathbf{x} - \mu_k)^\top  \Sigma^{-1} (\mathbf{x} - \mu_k)
$$

The log determinant is the same for all classes. After dropping this term and expanding the squared Mahalanobis distance, we get

$$
\delta_k(\mathbf{x})
= \ln\pi_k - \frac{1}{2} \left(
 \mathbf{x}^\top \Sigma^{-1} \mathbf{x} -
 \mathbf{x}^\top \Sigma^{-1} \mu_k -
 \mu_k^\top \Sigma^{-1} \mathbf{x} +
 \mu_k^\top \Sigma^{-1} \mu_k
\right)
$$

The term $\mathbf{x}^\top\Sigma^{-1}\mathbf{x}$ depends on $\mathbf{x}$ but is the same for all classes. Hence, we can ignore it when comparing classes. Exploiting the fact that $\mu_k^\top\Sigma^{-1}\mathbf{x}=\mathbf{x}^\top\Sigma^{-1}\mu_k$, we conclude. $\quad\square$

### Linear Decision Boundary

For two classes $k$ and $l$ with distinct class centres, the decision boundary is a **hyperplane**.

>$$
>\mathbf{x}^\top \Sigma^{-1}(\mu_k - \mu_l) - \frac{1}{2}\left(\mu_k^\top\Sigma^{-1}\mu_k - \mu_l^\top\Sigma^{-1}\mu_l \right) + \ln\frac{\pi_k}{\pi_l} = 0
>$$

*Proof*. Plugging the linear discriminant functions into $\delta_k(\mathbf{x})=\delta_l(\mathbf{x})$, we conclude. $\quad\square$

<img src="./figs/lda_plot.png" alt="Linear decision boundary for a shared covariance matrix" style="zoom:18%;" />

Remarks:

* The normal vector of the hyperplane is $\Sigma^{-1}(\mu_k-\mu_l)$. If $\Sigma=\sigma^2 I$, it is parallel to $\mu_k-\mu_l$.
* If $\pi_k=\pi_l$, the hyperplane goes through the midpoint $\frac{\mu_k+\mu_l}{2}$. Is it also perpendicular to the line joining the two class centres? We will come back to this question shortly.

### Connection to Logistic Regression

For two classes $+$ and $-$, we have

$$
\begin{align*}
\mathrm{LOR}(\mathbf{x})
&= \delta_+(\mathbf{x})-\delta_-(\mathbf{x}) \\
&= \mathbf{x}^\top\underbrace{(\mathbf{w}_+-\mathbf{w}_-)}_{\mathbf{w}}
 + \underbrace{(b_+-b_-)}_{b}.
\end{align*}
$$

Hence, the posterior class probability is given by

> $$
> p(+\vert\mathbf{x})=\sigma(\mathbf{x}^\top\mathbf{w}+b).
> $$

This is exactly the same form as in logistic regression! Do we also get the same optimal $\mathbf{w}$ and $b$ from the same training data?

In general, no. In logistic regression, we estimate $\mathbf{w}$ and $b$ directly by maximizing the conditional likelihood. In LDA, we first estimate the class priors, class centres and the shared covariance matrix by maximizing the joint likelihood. We then calculate $\mathbf{w}$ and $b$ from these estimates.

### Transformed Data Space

Let's have a closer look at the geometry of the decision boundary. Recall that $\Sigma^{-1}$ is symmetric positive definite and thus has a symmetric positive definite [matrix square root](#precision-matrix-decomposition).

$$
\exists S\in\mathbb{R}^{d\times d} \text{ s.p.d.} \quad\text{s.t.} \quad \Sigma^{-1} = S^2
$$

Define the linear transformation

$$
\tilde{\mathbf{x}}=S\mathbf{x}, \quad \tilde{\mu}_k=S\mu_k.
$$

Why do we choose this particular transformation? The covariance matrix of the transformed features in each class is $S\Sigma S^\top=I$. Moreover, the [Mahalanobis distance](#mahalanobis-distance) becomes the Euclidean distance.

$$
(\mathbf{x}-\mu_k)^\top\Sigma^{-1}(\mathbf{x}-\mu_k)
=\Vert S\mathbf{x}-S\mu_k\Vert^2
=\Vert\tilde{\mathbf{x}}-\tilde{\mu}_k\Vert^2.
$$

The hyperplane in the transformed data space is thus given by

> $$
> \begin{align}
> \tilde{\mathbf{x}}^\top (\tilde{\mu}_k - \tilde{\mu}_l)
> -\frac{1}{2}\left( \big\Vert \tilde{\mu}_k \big\Vert^2 -  \big\Vert \tilde{\mu}_l \big\Vert^2 \right)
> +\ln\frac{\pi_k}{\pi_l} = 0
> \end{align}
> $$

The normal vector is now $\tilde{\mu}_k-\tilde{\mu}_l$. Hence, the hyperplane is perpendicular to the line joining the **transformed** class centres. In the original data space, this need not be the case.

### Effect of Class Priors and Data Imbalance

In our fish sorting example, we have a **balanced** data set if we have roughly the same number of salmon and sea bass. For an **imbalanced** data set, one species is more frequent than the other. Suppose the observed class proportions reflect the true priors.

Which class do we predict if a fish is equally far away from both class centres in the transformed data space? Rearranging the equation of the hyperplane, we get

$$
\Vert\tilde{\mathbf{x}}-\tilde{\mu}_k\Vert^2
-\Vert\tilde{\mathbf{x}}-\tilde{\mu}_l\Vert^2
= 2\ln\frac{\pi_k}{\pi_l}.
$$

* If $\pi_k=\pi_l$, the decision boundary lies halfway between the two class centres. We simply predict the class with the nearest centre.
* If $\pi_k>\pi_l$, the decision boundary shifts towards class $l$. A fish equally far away from both centres is classified as belonging to the more populous class $k$.

Is this effect good? If the model is correct and both types of misclassification cost the same, taking the true priors into account minimizes the probability of misclassification. However, we may still misclassify a large fraction of the minority class.

What if misclassifying a salmon is more expensive than misclassifying a sea bass? We should then take the costs into account when deciding on the threshold for the log-odds (see [Bayes Decision Theory](bayes-decision-theory.md#binary-classification)).

## Gaussian Naive Bayes

### Conditionally Independent Features

Let's go back to QDA and make the second simplification in the [figure](#simplifying-covariance-assumptions). For each class $k$, assume that

> $$
> \Sigma_k=\operatorname{diag}(\sigma_{k,1}^2,\dots,\sigma_{k,d}^2).
> $$

Recall that for jointly Gaussian random variables, uncorrelatedness implies independence. Hence, given the class label, the feature components are independent.

Remarks:

* In GNB, the covariance matrices of all classes are assumed to be diagonal yet still possibly different across classes.
* In our fish sorting example, once we know that a fish is a salmon, we assume that knowing its length gives us no further information about its weight. This is quite a strong assumption! Also, the variance of the length may still be different for salmon and sea bass.

### Discriminant Function in GNB

By conditional independence, we have

> $$
> \begin{align}
> p(\mathbf{x}\vert k)
> &= \prod_{j=1}^d p(x_j\vert k) \\
> &= \prod_{j=1}^d \mathcal{N}(x_j\vert\mu_{k,j},\sigma_{k,j}^2).
> \end{align}
> $$

We can thus evaluate $d$ one-dimensional Gaussian densities separately. Taking the log turns the product into a sum.

Taking the log of $\pi_k p(\mathbf{x}\vert k)$ and ignoring the term $-\frac{d}{2}\ln(2\pi)$, we get

> $$
> \delta_k(\mathbf{x}) = \ln\pi_k
> -\frac12\sum_{j=1}^d\left[
> \ln\sigma_{k,j}^2 + \frac{(x_j-\mu_{k,j})^2}{\sigma_{k,j}^2}
> \right].
> $$

### Decision Boundary in GNB

Let's start from the general [decision boundary](#decision-boundary) of QDA.

$$
\mathbf{x}^\top\mathbf{A}\mathbf{x}+\mathbf{w}^\top\mathbf{x}+b=0
$$

What happens to $\mathbf{A}$, $\mathbf{w}$ and $b$ if the covariance matrices are diagonal? For each class $k$, we have

$$
\begin{align*}
\Sigma_k^{-1}
&=\operatorname{diag}\left(\frac{1}{\sigma_{k,1}^2},\dots,\frac{1}{\sigma_{k,d}^2}\right), \\
\mu_k^\top\Sigma_k^{-1}\mu_k
&=\sum_{j=1}^d\frac{\mu_{k,j}^2}{\sigma_{k,j}^2}, \\
\ln\vert\Sigma_k\vert
&=\ln\prod_{j=1}^d\sigma_{k,j}^2
=\sum_{j=1}^d\ln\sigma_{k,j}^2.
\end{align*}
$$

Hence, $\mathbf{A}=\frac{1}{2}(\Sigma_k^{-1}-\Sigma_l^{-1})$ is also diagonal. Denoting its $j$-th diagonal entry by $a_j$, we get

$$
\mathbf{x}^\top\mathbf{A}\mathbf{x}
=\sum_{i=1}^d\sum_{j=1}^d A_{ij}x_i x_j
=\sum_{j=1}^d a_j x_j^2.
$$

Substituting the above expressions into the QDA formula, we get

> $$
> \sum_{j=1}^d a_j x_j^2+\mathbf{w}^\top\mathbf{x}+b=0
> $$

where

$$
\begin{align*}
a_j &= \frac{1}{2}\left(\frac{1}{\sigma_{k,j}^2}-\frac{1}{\sigma_{l,j}^2}\right), \\
w_j &= \frac{\mu_{l,j}}{\sigma_{l,j}^2}-\frac{\mu_{k,j}}{\sigma_{k,j}^2}, \\
b &= \frac{1}{2}\sum_{j=1}^d\left[
\frac{\mu_{k,j}^2}{\sigma_{k,j}^2}
-\frac{\mu_{l,j}^2}{\sigma_{l,j}^2}
+\ln\frac{\sigma_{k,j}^2}{\sigma_{l,j}^2}
\right]-\ln\frac{\pi_k}{\pi_l}.
\end{align*}
$$

Remarks:

* For $K>2$, we only keep those points where $\delta_k(\mathbf{x})=\delta_l(\mathbf{x})=\max_{m\in\{1,\dots,K\}}\delta_m(\mathbf{x})$.
* Since $\mathbf{A}$ is diagonal, there are no cross terms $x_i x_j$ for $i\ne j$. However, $a_j$ vanishes only if $\sigma_{k,j}^2=\sigma_{l,j}^2$. Hence, the decision boundary is in general quadratic.

## Diagonal LDA (LDA with Naive Bayes)

Combining both assumptions, we get

$$
\Sigma_{1} = \dots = \Sigma_{K} = \operatorname{diag}(\sigma_{1}^2, \dots, \sigma_{d}^2)
$$

Remarks:

* The variance of length is now the same for salmon and sea bass. The variance of weight is also the same for both species. Of course, we may still have $\sigma_1^2\ne\sigma_2^2$.

Substituting $\Sigma^{-1}=\operatorname{diag}(\sigma_1^{-2},\dots,\sigma_d^{-2})$ into the discriminant function of LDA, we get

$$
\delta_k(\mathbf{x})
=
\sum_{j=1}^d \sigma_j^{-2} \mu_{k,j} x_j
-\frac{1}{2} \sum_{j=1}^d \sigma_j^{-2}\mu_{k,j}^2  + \ln\pi_k
$$

Letting $\delta_k(\mathbf{x})=\delta_l(\mathbf{x})$, we get

$$
\mathbf{w}^\top\mathbf{x} + b = 0
$$

where

$$
w_j = \frac{\mu_{k,j} - \mu_{l,j}}{\sigma_j^2},\quad
b = \ln\frac{\pi_k}{\pi_l} - \frac{1}{2} \sum_{j=1}^d \frac{\mu_{k,j}^2 - \mu_{l,j}^2}{\sigma_j^2}
$$

For the same nonzero difference in class means, a feature with smaller within-class variance receives a larger weight in absolute value.

For two classes, the LLR and LOR become

$$
\begin{align}
\mathrm{LLR}(\mathbf{x})
&= \sum_{j=1}^d
\frac{\mu_{+,j} - \mu_{-,j}}{\sigma_j^2} x_j
-\frac{1}{2}\sum_{j=1}^d
\frac{\mu_{+,j}^2 - \mu_{-,j}^2}{\sigma_j^2} \\
\mathrm{LOR}(\mathbf{x})
&= \mathrm{LLR}(\mathbf{x}) + \ln\frac{\pi_+}{\pi_-}
\end{align}
$$

## Learning Gaussian Bayes Classifiers

So far, we have derived the decision rule assuming that the model parameters are known. In practice, we have to estimate them from training data.

### Maximum Likelihood Estimation

Suppose we are given $N$ training samples $(\mathbf{x}_1,y_1),\dots,(\mathbf{x}_N,y_N)$ drawn i.i.d. from

$$
p(\mathbf{x},y\vert\theta)=\pi_y\mathcal{N}(\mathbf{x}\vert\mu_y,\Sigma_y), \quad
\theta=\{(\pi_k,\mu_k,\Sigma_k)\}_{k=1}^K.
$$

The log-likelihood (LLH) is

> $$
> \begin{align}
> \ln p(\mathbf{x}_{1:N}, y_{1:N} \vert \theta)
> &= \sum_{n=1}^N \ln\pi_{y_n} + \ln \mathcal{N}(\mathbf{x}_{n} \vert \mu_{y_n}, \Sigma_{y_n})
> \end{align}
> $$

*Proof*: Using the iid assumption and Gaussian generative model, we get
$$
\begin{align*}
\ln p(\mathbf{x}_{1:N}, y_{1:N} \vert \theta)
&= \ln \prod_{n=1}^N p(\mathbf{x}_{n}, y_{n} \vert \theta)
&& \text{iid samples}
\\
&= \sum_{n=1}^N \ln  p(\mathbf{x}_{n}, y_{n} \vert \theta)
&& \text{property of log}
\\
&= \sum_{n=1}^N \ln  p(y_{n} \vert \theta) + \ln  p(\mathbf{x}_{n} \vert y_{n}, \theta)
&& \text{chain rule}
\\
&= \sum_{n=1}^N \ln  p(y_{n} \vert \pi_{1:K}) + \ln  p(\mathbf{x}_{n} \vert y_{n}, \mu_{1:K}, \Sigma_{1:K})
&& \text{separate parametrization}
\\
&= \sum_{n=1}^N \ln\pi_{y_n} + \ln \mathcal{N}(\mathbf{x}_{n} \vert \mu_{y_n}, \Sigma_{y_n})
&& \text{plug in PDFs} \quad\quad\quad\quad \square
\end{align*}
$$

TODO: continue reviewing

Now comes the trick. In our fish sorting example, we first collect all terms corresponding to salmon and then all terms corresponding to sea bass. Why? To see which terms depend on the parameters of each species.

Formally, we use the [indicator function](#indicator-function). Let $N_k=\sum_{n=1}^N\mathbb{I}[y_n=k]$ denote the number of training samples in class $k$. We assume $N_k>0$ for all classes.

$$
\begin{align*}
\ln p(\mathbf{x}_{1:N},y_{1:N}\vert\theta)
&= \sum_{n=1}^N \sum_{k=1}^K \mathbb{I}[y_n=k]\left[
\ln\pi_k+\ln\mathcal{N}(\mathbf{x}_n\vert\mu_k,\Sigma_k)\right] \\
&= \underbrace{\sum_{k=1}^K N_k\ln\pi_k}_{\text{class priors}}
+ \underbrace{\sum_{k=1}^K \sum_{n:y_n=k}
\ln\mathcal{N}(\mathbf{x}_n\vert\mu_k,\Sigma_k)}_{\text{Gaussian parameters}}.
\end{align*}
$$

Here $\sum_{n:y_n=k}$ means that we only sum over training samples belonging to class $k$. We can now maximize the two terms separately. For the derivations below, we assume that the covariance estimates are positive definite. We will come back to singular covariance matrices in [Regularization](#regularization).

### Estimating Class Priors and Means

For all four classifiers, the maximum likelihood estimates of the class priors and class centres are the same.

> $$
> \hat\pi_k=\frac{N_k}{N}, \quad
> \hat\mu_k=\frac{1}{N_k}\sum_{n:y_n=k}\mathbf{x}_n.
> $$

*Proof*. We maximize $\sum_{k=1}^K N_k\ln\pi_k$ subject to $\sum_{k=1}^K\pi_k=1$. Using a Lagrange multiplier, we get

$$
\begin{align*}
\mathcal{L}(\pi_{1:K},\lambda)
&=\sum_{k=1}^K N_k\ln\pi_k+\lambda\left(1-\sum_{k=1}^K\pi_k\right) \\
\frac{\partial\mathcal{L}}{\partial\pi_k}
&=\frac{N_k}{\pi_k}-\lambda=0
\quad\implies\quad \hat\pi_k=\frac{N_k}{\lambda}.
\end{align*}
$$

Summing over $k$, we get $1=N/\lambda$, i.e. $\lambda=N$. The objective is strictly concave in the priors. Hence, we have found the maximum.

For the class centre $\mu_k$, only the Gaussian terms of class $k$ matter. Setting the gradient w.r.t. $\mu_k$ to zero yields

$$
\sum_{n:y_n=k}\Sigma_k^{-1}(\mathbf{x}_n-\hat\mu_k)=0
\quad\implies\quad
N_k\hat\mu_k=\sum_{n:y_n=k}\mathbf{x}_n.
\quad\square
$$

### Estimating Covariance Matrices

Where do the four classifiers differ? Let's first calculate the sample covariance matrix of each class using the ML normalization.

$$
C_k=\frac{1}{N_k}\sum_{n:y_n=k}
(\mathbf{x}_n-\hat\mu_k)(\mathbf{x}_n-\hat\mu_k)^\top
$$

* **QDA**. For each class, we have a separate Gaussian estimation problem. Hence, $\hat\Sigma_k=C_k$ (see [MLE for Multivariate Gaussian](../Math/everything-about-gaussian.md#mle-for-multivariate-gaussian)).
* **LDA**. We have one common covariance matrix. After subtracting the respective class centres, we pool all $N$ samples.
  $$
  \hat\Sigma
  =\frac{1}{N}\sum_{n=1}^N
  (\mathbf{x}_n-\hat\mu_{y_n})(\mathbf{x}_n-\hat\mu_{y_n})^\top
  =\sum_{k=1}^K\frac{N_k}{N}C_k.
  $$
* **Gaussian Naive Bayes**. We estimate the variance of each feature separately for each class, i.e. $\hat\sigma_{k,j}^2=(C_k)_{jj}$.
* **Diagonal LDA**. We pool the variances of each feature across classes, i.e. $\hat\sigma_j^2=\sum_{k=1}^K\frac{N_k}{N}(C_k)_{jj}$.

Remarks:

In LDA, why don't we simply calculate the covariance matrix of all fish? Suppose all salmon are much longer than all sea bass. Even if the length varies very little within each species, the variance of the length among all fish can be quite large. Subtracting the respective class centres removes this difference between species.

### Regularization

What happens if we have more features than training samples in a class? Since the centred samples in class $k$ sum to zero, we have

$$
\operatorname{rank}(C_k)\leq\min(d,N_k-1).
$$

If $N_k\leq d$, $C_k$ is singular. In this case, the usual positive definite covariance MLE for QDA does not exist and we cannot calculate $C_k^{-1}$.

One remedy is to add a small positive number to the diagonal entries of the covariance estimate.

$$
\hat\Sigma_{k,\lambda}=C_k+\lambda I,\quad \lambda>0.
$$

Each eigenvalue is increased by $\lambda$. Hence, the regularized covariance matrix is positive definite. The same trick works for a singular pooled covariance matrix in LDA.

## Summary and Model Comparison

| Classifier | Covariance matrices | Decision boundary in general | Number of parameters |
| --- | --- | --- | --- |
| QDA | Class-specific, full | Quadratic | $\mathcal{O}(Kd^2)$ |
| LDA | Shared, full | Linear | $\mathcal{O}(Kd+d^2)$ |
| Gaussian Naive Bayes | Class-specific, diagonal | Quadratic | $\mathcal{O}(Kd)$ |
| Diagonal LDA | Shared, diagonal | Linear | $\mathcal{O}(Kd)$ |

Recall the [four decision boundaries](#simplifying-covariance-assumptions). Sharing the covariance matrix makes the quadratic terms cancel when comparing two classes. Assuming diagonal covariance matrices allows us to evaluate the likelihood one feature at a time.

Once we have estimated the parameters, we plug them into the respective discriminant functions and predict the class with the largest discriminant value.

[Exercises on Gaussian Bayes Classifiers](gaussian-bayes-classifier-exercise.md)

## Appendix

### Precision Matrix Decomposition

Why does the precision matrix $\Sigma^{-1}$ have a symmetric positive definite square root? We need the following results from linear algebra.

1. A real symmetric matrix is orthogonally diagonalizable. All its eigenvalues are real.
    > $$
    > A=A^\top
    > \implies A = Q^\top DQ
    > $$
    > where $Q$ is an orthogonal matrix and $D$ is a real diagonal matrix.
1. The eigenvalues of a symmetric positive definite (s.p.d.) matrix are strictly positive.
1. A real s.p.d. matrix $A$ can be decomposed in two ways
    > $$
    > A=BB^\top, \quad A=R^2 \quad\text{where } R \text{ is s.p.d.}
    > $$
    > We call $R$ the positive definite square root of $A$.

*Proof 1*. Let $A\in\mathbb R^{n\times n}$ be symmetric.

**Step 1**. The eigenvalues of $A$ are real. Let $Av=\lambda v$ with $v\ne 0$. Using the complex inner product $\langle v,w\rangle=w^*v$, we get

$$
\begin{align*}
\boxed{\lambda \langle v, v \rangle}
= \langle \lambda v, v \rangle
= \langle Av, v \rangle
&= \langle v, Av \rangle
= \langle v, \lambda v \rangle
= \boxed{\bar{\lambda} \langle v, v \rangle}
\\
\langle v, v \rangle > 0 \implies \lambda &= \bar{\lambda} \implies \lambda \in\mathbb R
\end{align*}
$$

**Step 2**. Eigenspaces corresponding to distinct eigenvalues are mutually orthogonal. Suppose $Av=\lambda v$, $Aw=\eta w$ and $\lambda\ne\eta$. Then

$$
\begin{align*}
\langle Av, w \rangle &= \langle \lambda v, w \rangle = \lambda \langle v, w \rangle \\
\langle v, Aw \rangle &= \langle v, \eta w \rangle    = \eta \langle v, w \rangle
\end{align*}
$$

Since $A$ is symmetric, $\langle Av,w\rangle=\langle v,Aw\rangle$. Hence,

$$
\begin{align*}
\lambda \langle v, w \rangle = \eta \langle v, w \rangle
&\implies
  (\lambda - \eta) \langle v, w \rangle =0 \\
&\implies
  \langle v, w \rangle =0 && \text{since }\lambda\ne\eta \\
\end{align*}
$$

**Step 3**. How do we obtain an orthonormal basis of eigenvectors even if an eigenvalue occurs several times? Choose a real unit eigenvector $v$ of $A$. For any $w$ perpendicular to $v$, we have

$$
v^\top Aw=(Av)^\top w=\lambda v^\top w=0.
$$

Hence, $Aw$ is again perpendicular to $v$. Restricting $A$ to this $(n-1)$-dimensional subspace gives another symmetric operator. Repeating the argument, we obtain $n$ orthonormal eigenvectors. Taking these vectors as the rows of $Q$, we get $A=Q^\top DQ$. $\quad\square$

*Proof 2*. Let $A$ be s.p.d. and $x$ a real eigenvector corresponding to $\lambda$. Then

$$
x^\top Ax  = \lambda \Vert x \Vert^2 > 0 \implies \lambda > 0 \quad\square
$$

*Proof 3*. Combining the results from 1 and 2, we get the eigendecomposition

$$
A = Q^\top DQ
$$
where

* $Q$ is an orthogonal matrix, i.e. $Q^\top Q = QQ^\top = I$
* $D$ is diagonal with positive diagonal entries.

Let $D^{1/2}$ denote the diagonal matrix obtained by taking the square root of each diagonal entry of $D$. Then

$$
A = \underbrace{Q^\top D^{1/2}}_{B}\underbrace{D^{1/2} Q}_{B^\top}
  = \underbrace{Q^\top D^{1/2}Q}_{R}\underbrace{Q^\top D^{1/2}Q}_{R}.
$$

The matrix $R$ is symmetric and has strictly positive eigenvalues. $\quad\square$

Since $\Sigma$ is s.p.d., so is $\Sigma^{-1}$. Applying the third result to $A=\Sigma^{-1}$ gives the matrix $S$ used in [Transformed Data Space](#transformed-data-space).

### Mahalanobis Distance

Let $\Sigma\in\mathbb R^{d \times d}$ be a positive definite covariance matrix. The Mahalanobis distance between two points $u,v \in\mathbb R^d$ is defined as

$$
\begin{align}
d(u,v) = \sqrt{(u-v)^\top \Sigma^{-1} (u-v)}
\end{align}
$$

$\Sigma^{-1}$ has an s.p.d. matrix square root $S$ (see section [Precision Matrix Decomposition](#precision-matrix-decomposition)). Under the linear transformation defined by $S$, the Mahalanobis distance becomes the standard Euclidean distance between the transformed points.

$$
\begin{align}
d(u,v)
&= \sqrt{(u-v)^\top S^2 (u-v)} && \Sigma^{-1} = S^2 \\
&= \sqrt{(u-v)^\top S^\top \cdot S (u-v)} && S^\top = S \\
&= \Vert S (u-v) \Vert_2 && \text{def. of 2 norm} \\
&= \Vert \tilde u -\tilde v \Vert_2  && \text{where } \tilde u = Su, \tilde v = Sv\\
\end{align}
$$

### Indicator Function

The indicator function $\mathbb{I}[\cdot]$ is defined by

> $$
> \mathbb{I}[\mathrm{assertion}] =
> \begin{cases}
> 1 & \text{if } \mathrm{assertion} \text{ is true}\\
> 0 & \text{if } \mathrm{assertion} \text{ is false}\\
> \end{cases}
> $$

Examples

* $\mathbb{I}[3=5] = 0$.
* $\mathbb{I}[\text{19 is a prime number}] = 1$.

> Let $y\in\{1, \dots, K\}$ and $f(\cdot)$ be any real-valued function on the class labels. Then
> $$
> f(y) = \sum_{k=1}^K \mathbb{I}[y=k] \cdot f(k)
> $$
