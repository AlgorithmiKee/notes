---
title: "Hough Transform"
author: "Ke Zhang"
date: "2024"
fontsize: 12pt
---

# Hough Transform

[toc]

Road map:

1. Intro to Hough space
2. Voting
3. Line detection

The Hough transform is a general voting method for detecting a parametric shape in an image. This note focuses on the standard **2D line Hough transform**, where edge or foreground pixels vote for line parameters.

## Hesse Normal Form of 2D Lines

Recall that a line in $\mathbb R^2$ has the **Hesse normal form**
$$
  L_{\theta,r}
  :=\{(x,y)\in\mathbb R^2 : x\cos\theta+y\sin\theta=r\},
$$
where

* $\mathbf n_\theta=(\cos\theta,\sin\theta)$ is a unit normal to the line;
* $\theta$ is the orientation of $\mathbf n_\theta$;
* $r$ is the **signed distance** from the origin to the line, measured in the direction $\mathbf n_\theta$.

<img src="./figs/hough_hesse_normal_form.svg" alt="Hesse normal form showing the line, its unit normal, the signed distance from the origin, and the normal angle" width="460" />

The ordinary, nonnegative distance from the origin to $L_{\theta,r}$ is $|r|$. The sign is needed because

$$
L_{\theta,r}=L_{\theta+\pi,-r}.
$$

Choosing $\theta\in[0,\pi)$ identifies this pair of equivalent representations and gives a unique parameter pair $(\theta,r)$ for every unoriented line.

Remarks:

* We call $\mathbb R^2$, where the line resides, the **image space**.
* Each pair of parameters $(\theta, r)\in[0, \pi)\times \mathbb R$ uniquely specifies a line in image space.
* We call $\mathcal H := [0, \pi)\times \mathbb R$ the **Hough space** or **parameter space**.

Hesse normal form is preferable to the slope-intercept form $y=mx+b$ because it also represents vertical lines and avoids an unbounded slope.

## Single Point Voting

Consider all straight lines through a single point $(x_0, y_0)$ in image space. Since every line is characterized by its Hesse parameters $\theta$ and $r$, the parameters of all such lines are
$$
\begin{align}
V(x_0, y_0)
&\triangleq \{(\theta,r)\in\mathcal H: (x_0,y_0)\in L_{\theta,r} \} \\
&=\{(\theta,r)\in\mathcal H:r=x_0\cos\theta+y_0\sin\theta\}.
\end{align}
$$

Writing $x_0=\rho_0\cos\phi_0$ and $y_0=\rho_0\sin\phi_0$ gives
$$
r=\rho_0\cos(\theta-\phi_0),
$$
so a point in image space maps to a sinusoidal curve in Hough space.

<img src="./figs/hough_single_point_voting.svg" alt="A dense family of blue lines through one image point corresponds to an orange sinusoidal voting curve, with matching opacity for each line and its parameter pair" width="720" />

The blue lines sample the infinite family through $(x_0,y_0)$. Each line and its corresponding orange point on the voting curve share the same opacity, decreasing as $\theta$ increases. Opacity illustrates the correspondence, not vote weight; every line parameter pair on the curve receives one vote from this image point.

### Point-Line Duality

For every image point $\mathbf p_0=(x_0,y_0)$ and every Hough-space pair $(\theta,r)$,
$$
\mathbf p_0\in L_{\theta,r}
\iff
x_0\cos\theta+y_0\sin\theta=r
\iff
(\theta,r)\in V(x_0,y_0).
$$
Thus a point in image space corresponds to the set of all lines through it, and a point in Hough space corresponds to one line in image space.

We call $V(x_0,y_0)$ the **voting curve** of $(x_0,y_0)$, or its Hough transform. In the continuous formulation, that point contributes one vote to every parameter pair on the curve and zero votes elsewhere.

## Double Point Voting

Consider two distinct image points $(x_1,y_1)$ and $(x_2,y_2)$ with voting curves $V(x_1,y_1)$ and $V(x_2,y_2)$. The curves have exactly one intersection in $[0,\pi)\times\mathbb R$:
$$
V(x_1,y_1)\cap V(x_2,y_2)=\{(\theta^*,r^*)\}.
$$
The pair $(\theta^*,r^*)$ represents the unique line through the two image points.

*Proof.* By point-line duality,
$$
(\theta,r)\in V(x_1,y_1)\cap V(x_2,y_2)
$$
holds if and only if both points lie on $L_{\theta,r}$. A unique line passes through two distinct points, so the intersection contains exactly one parameter pair. \(\blacksquare\)

Equivalently, the true line parameters $(\theta^*,r^*)$ receive two votes.

<img src="./figs/hough_two_point_voting.svg" alt="Two image points define a unique line whose parameters are the intersection of their blue and orange sinusoidal voting curves" width="720" />

## Collinear Point Voting

TODO: review from here

Consider $n$ **collinear** points $(x_1, y_1), \cdots, (x_n, y_n)$ such that
$$
   x_k\cos\theta^* + y_k\sin\theta^* = r^*, \quad k=1,\cdots,n
$$
with unknown parameter $(\theta^*, r^*)$.

Let $V(x_k,y_k)$ denote the voting curve of $(x_k,y_k)$. If $n\ge2$ and at least two of the points are distinct, then collinearity implies

$$
\bigcap_{k=1}^n V(x_k,y_k)=\{(\theta^*,r^*)\},
$$
where $(\theta^*,r^*)$ parametrizes their common line.

*Proof.* Every point $(x_k,y_k)$ lies on $L_{\theta^*,r^*}$, so $(\theta^*,r^*)$ belongs to every voting curve by point-line duality. Conversely, any common intersection $(\theta,r)$ defines a line containing all $n$ points. Since there is a unique line through any two distinct collinear points, this line must be $L_{\theta^*,r^*}$. $\quad\blacksquare$

Thus $n$ collinear points produce $n$ concurrent curves, and their common parameters receive $n$ votes. A different line may contain some of the points, but cannot contain all $n$ unless it is the same line.

## Line Detection

The preceding duality yields a line-detection algorithm. Given bright or edge pixels in a binary image, let every pixel vote in Hough space. After voting, detect **hot spots**—parameter pairs receiving exceptionally many votes. Each hot spot maps back to a candidate line in image space.

>**Detect lines in a binary image with foreground pixels $(x_1,y_1),\ldots,(x_n,y_n)$.**
>
> 1. Initialize a score function $S(\theta,r)=0$ on Hough space.
> 1. For each foreground pixel $k$, compute its voting curve $V(x_k,y_k)$.
> 1. Add one vote to every $(\theta,r)\in V(x_k,y_k)$.
> 1. Threshold and find local maxima of $S$.
> 1. Map each selected maximum $(\hat\theta,\hat r)$ back to $x\cos\hat\theta+y\sin\hat\theta=\hat r$.

In the ideal continuous model, the score is
$$
S(\theta,r)
=\sum_{k=1}^n
\mathbf 1\!\left\{x_k\cos\theta+y_k\sin\theta=r\right\}.
$$
Consequently, if the $n$ pixels are exactly collinear and at least two are distinct, the true parameters attain
$$
S(\theta^*,r^*)=n.
$$
Since every indicator is at most one, $S\le n$ everywhere. Moreover, any parameter pair attaining $n$ would define a line containing all $n$ pixels; by the uniqueness proof above, that pair must be $(\theta^*,r^*)$. Thus the true line is the unique global maximum in the ideal continuous model.

### Discrete Accumulator

A practical implementation cannot represent a continuous curve, so it divides Hough space into bins:
$$
\theta_j=j\Delta\theta,\qquad j=0,\ldots,N_\theta-1,
$$
with $\Delta\theta=\pi/N_\theta$, and
$$
r_i=-R+i\Delta r,\qquad i=0,\ldots,N_r-1,
$$
with $\Delta r=2R/(N_r-1)$, $N_r\ge2$. Thus the sampled angle interval excludes $\pi$, while the sampled radii include both endpoints:
$$
\theta_j\in[0,\pi),\qquad r_i\in[-R,R].
$$

In the usual signed-radius convention, $R$ is large enough to contain every projection of an image pixel onto a sampled normal:
$$
R\ge \max_k\sqrt{x_k^2+y_k^2}.
$$
For example, if the origin is the image corner and coordinates are indexed from $0$ to $W-1$ and $0$ to $H-1$, one may use
$$
R=\sqrt{(W-1)^2+(H-1)^2}.
$$

The score becomes an accumulator matrix $A\in\mathbb Z_{\ge0}^{N_r\times N_\theta}$. For every foreground pixel $k$ and sampled angle $\theta_j$, compute
$$
\rho_{kj}=x_k\cos\theta_j+y_k\sin\theta_j
$$
and increment the nearest radius bin:
$$
i(k,j)=\operatorname{round}
\left(\frac{\rho_{kj}+R}{\Delta r}\right),
\qquad
A_{i(k,j),j}\leftarrow A_{i(k,j),j}+1.
$$
The resulting complexity is $O(nN_\theta)$, with memory $O(N_\theta N_r)$.

### Practical Considerations

* Peak height measures the number of supporting pixels, not line length in physical units; it also depends on sampling and interpolation.
* Coarse bins merge distinct lines, while fine bins spread a noisy line's votes across neighboring bins.
* Due to discretization and image noise, collinear voting curves need not meet exactly in a single numerical bin. Peak thresholding, neighborhood smoothing, non-maximum suppression, and sub-bin peak refinement are commonly used.
* The standard line Hough transform detects supporting infinite lines; it does not by itself determine segment endpoints, thickness, or whether gaps along a line are connected.
* Random image points create incidental intersections. A high accumulator cell is evidence for a supported line, but not proof that a semantically meaningful line exists.

## Examples

### Detecting a Single Line

In the ideal case, the collinear points produce one dominant accumulator peak $(\theta_0,r_0)$.

<img src="./figs/hough_single_line.svg" alt="Single-line points in image space and their concurrent voting curves in Hough space" width="720" />

### Detecting Two Intersecting Lines

Hot spots in Hough space: two peaks $(\theta_1,r_1)$ and $(\theta_2,r_2)$ with $\theta_1\ne\theta_2$.

<img src="./figs/hough_intersecting_lines.svg" alt="Two intersecting lines in image space and their two Hough-space hot spots" width="720" />

### Detecting Two Parallel Lines

Hot spots in Hough space: two points with the same normal orientation but different signed distances:
$$
(\theta_0,r_1),\qquad(\theta_0,r_2).
$$

<img src="./figs/hough_parallel_lines.svg" alt="Two parallel lines in image space and their vertically aligned Hough-space hot spots" width="720" />

### Detecting a Rectangle

<img src="./figs/hough_rectangle.svg" alt="A rectangle in image space and its four Hough-space hot spots" width="720" />

For a rectangle, two pairs of opposite sides have perpendicular normal directions. If
$$
\theta_1\equiv\theta_0+\frac{\pi}{2}\pmod{\pi},
$$
its four ideal peaks have the form
$$
(\theta_0,r_1),\qquad
(\theta_0,r_2),\qquad
(\theta_1,r_3),\qquad
(\theta_1,r_4).
$$
The radii are signed and need not be positive or equal across the two line pairs.
