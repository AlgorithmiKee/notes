---
title: "Exercises on Gaussian Bayes Classifiers"
date: "2024"
author: "Ke Zhang"
---

# Exercises on Gaussian Bayes Classifiers

[toc]

See [Gaussian Bayes Classifiers](gaussian-bayes-classifier.md) for the corresponding lecture notes.

## Basic Understanding

1. **Multiple Choice**. Which statements hold for Gaussian Naive Bayes as introduced in the lecture notes? Select all that apply.

    * [ ] It is a generative model.
    * [ ] It is a discriminative model.
    * [ ] It is used for supervised learning.
    * [ ] It is used for unsupervised learning.

1. **Quadratic Form**. Let $A\in\mathbb{R}^{d \times d}$ be a symmetric matrix. Show that
    $$
    \forall \mathbf{x}, \mathbf{y}\in\mathbb{R}^d,\quad
    \mathbf{x}^\top A \mathbf{y} = \mathbf{y}^\top A \mathbf{x}
    $$

## Decision Boundaries

1. **Decision Boundary of LDA**. The decision boundary between two classes $k$ and $l$ with distinct class centres is given by
    $$
    \mathbf{x}^\top \Sigma^{-1}(\mu_k - \mu_l) - \frac{1}{2}\left(\mu_k^\top\Sigma^{-1}\mu_k - \mu_l^\top\Sigma^{-1}\mu_l \right) + \ln\frac{\pi_k}{\pi_l} = 0
    $$

    **a)** Verify that the decision boundary goes through the midpoint $\frac{\mu_k+\mu_l}{2}$ if $\pi_k=\pi_l$.

    **b)** Does the above result also hold for a general Gaussian Bayes classifier? Justify your answer.

1. **LDA with Naive Bayes**. Assume that $\Sigma_1=\dots=\Sigma_K=\operatorname{diag}(\sigma_1^2,\dots,\sigma_d^2)$.

    **a)** Derive the discriminant function and the decision boundary from LDA.

    **b)** Verify that you get the same result by starting from Gaussian Naive Bayes.

## Classification

1. **LDA Classifier**. Suppose we have estimated the following parameters for two classes $\{+, - \}$.
    $$
    \pi_+ = \pi_-, \quad
    \mu_+ = \begin{bmatrix} 4 \\ 3 \end{bmatrix}, \quad
    \mu_- = \begin{bmatrix} 0 \\ 1 \end{bmatrix}, \quad
    \Sigma = \begin{bmatrix}1 & 0.5 \\ \sigma_{2,1} & 1\end{bmatrix}.
    $$

    **a)** What is the value of $\sigma_{2,1}$? Justify your answer.

    **b)** Calculate the decision boundary from the above parameters.

    **c)** For the test data point $\mathbf{x}=[2, \, 0]^\top$, compare the two discriminant values. Can you uniquely predict the class label? Justify your answer.

1. **Naive Bayes Classifier**. Suppose you learned a Naive Bayes model for two features $(x_1, x_2)$ and two classes $\{+, - \}$. The features are discrete. The prior probability of the positive class is $p(+) = 0.6$.

    **a)** Calculate the prior class probability of the negative class $p(-)$.

    Now, you would like to classify a data point $(1, 2)$. The class-conditional probabilities for each feature are given by
    $$
    \begin{align*}
    p(X_1 = 1 \,\vert\, + ) &= 0.2 &\quad p(X_1 = 1 \,\vert\, - ) &= 0.5 \\
    p(X_2 = 2 \,\vert\, + ) &= 0.7 &\quad p(X_2 = 2 \,\vert\, - ) &= 0.3 \\
    \end{align*}
    $$

    **b)** Calculate the joint class-conditional probability $p(X_1 = 1, X_2 = 2 \,\vert\, +)$.

    **c)** Calculate the posterior class probability $p(+ \vert X_1=1, X_2=2)$.

    **d)** Would you classify the data point $(1, 2)$ as *positive* or *negative*? Justify your answer.
