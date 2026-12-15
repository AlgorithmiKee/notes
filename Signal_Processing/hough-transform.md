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

The Hough transform is a general voting method for detecting a parametric shape in an image. This note focuses on the standard **2D line Hough transform**, where points in the plane vote for line parameters.

## Hesse Normal Form of 2D Lines

Recall that a line in $\mathbb R^2$ has the **Hesse normal form**

> $$
>   L_{\theta,r}
>   :=\{(x,y)\in\mathbb R^2 : x\cos\theta+y\sin\theta=r\},
> $$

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

> $$
> \begin{align}
> V(x_0, y_0)
> &\triangleq \{(\theta,r)\in\mathcal H: (x_0,y_0)\in L_{\theta,r} \} \\
> &=\{(\theta,r)\in\mathcal H:r=x_0\cos\theta+y_0\sin\theta\}.
> \end{align}
> $$

Writing $x_0=\rho_0\cos\phi_0$ and $y_0=\rho_0\sin\phi_0$ gives

$$
r=\rho_0\cos(\theta-\phi_0),
$$

so a point in image space maps to a sinusoidal curve in Hough space.

<img src="./figs/hough_single_point_voting.svg" alt="A dense family of blue lines through one image point corresponds to an orange sinusoidal voting curve, with matching opacity for each line and its parameter pair" width="720" />

The blue lines sample the infinite family through $(x_0,y_0)$. Each line and its corresponding orange point on the voting curve share the same opacity, decreasing as $\theta$ increases. Opacity illustrates the correspondence, not vote weight; every line parameter pair on the curve receives one vote from this image point.

### Point-Line Duality

For every image point $\mathbf p_0=(x_0,y_0)$ and every Hough-space pair $(\theta,r)$,

> $$
> \mathbf p_0\in L_{\theta,r}
> \iff
> x_0\cos\theta+y_0\sin\theta=r
> \iff
> (\theta,r)\in V(x_0,y_0).
> $$

Thus a point in image space corresponds to the set of all lines through it, and a point in Hough space corresponds to one line in image space.

We call $V(x_0,y_0)$ the **voting curve** of $(x_0,y_0)$, or its Hough transform. In the continuous formulation, that point contributes one vote to every parameter pair on the curve and zero votes elsewhere.

## Double Point Voting

Consider two distinct image points $(x_1,y_1)$ and $(x_2,y_2)$ with voting curves $V(x_1,y_1)$ and $V(x_2,y_2)$. The curves have exactly one intersection in $[0,\pi)\times\mathbb R$:

> $$
> V(x_1,y_1)\cap V(x_2,y_2)=\{(\theta^*,r^*)\}.
> $$

The pair $(\theta^*,r^*)$ represents the unique line through the two image points.

*Proof.* By point-line duality,

$$
(\theta,r)\in V(x_1,y_1)\cap V(x_2,y_2)
$$

holds if and only if both points lie on $L_{\theta,r}$. A unique line passes through two distinct points, so the intersection contains exactly one parameter pair. $\quad\blacksquare$

Equivalently, the true line parameters $(\theta^*,r^*)$ receive two votes.

<img src="./figs/hough_two_point_voting.svg" alt="Two image points define a unique line whose parameters are the intersection of their blue and orange sinusoidal voting curves" width="720" />

## Collinear Point Voting

Consider $n$ **collinear** points $(x_1, y_1), \cdots, (x_n, y_n)$ such that

$$
   x_k\cos\theta^* + y_k\sin\theta^* = r^*, \quad k=1,\cdots,n
$$

with unknown parameter $(\theta^*, r^*)$.

Let $V(x_k,y_k)$ denote the voting curve of $(x_k,y_k)$. If $n\ge2$ and at least two of the points are distinct, then collinearity implies

> $$
> \bigcap_{k=1}^n V(x_k,y_k)=\{(\theta^*,r^*)\},
> $$

where $(\theta^*,r^*)$ parametrizes their common line.

*Proof.* Every point $(x_k,y_k)$ lies on $L_{\theta^*,r^*}$, so $(\theta^*,r^*)$ belongs to every voting curve by point-line duality. Conversely, any common intersection $(\theta,r)$ defines a line containing all $n$ points. Since there is a unique line through any two distinct collinear points, this line must be $L_{\theta^*,r^*}$. $\quad\blacksquare$

Thus $n$ collinear points produce $n$ concurrent curves, and their common parameters receive $n$ votes. A different line may contain some of the points, but cannot contain all $n$ unless it is the same line.

<img src="./figs/hough_collinear_point_voting.svg" alt="Five colored points lie on one line. Their voting curves give five distinct distances at π/4 and intersect at the parameters of the shared line." width="720" />

## Line Detection

The preceding duality yields a line-detection algorithm. Each point votes for every line through it. After voting, detect **hot spots**—parameter pairs receiving exceptionally many votes. Each hot spot maps back to a candidate line in image space.

>**Detect lines through subsets of the points $(x_1,y_1),\ldots,(x_n,y_n)$.**
>
> 1. Initialize a score function $S(\theta,r)=0$ on Hough space.
> 1. For each point $(x_k,y_k)$, compute its voting curve $V(x_k,y_k)$.
> 1. Add one vote to every $(\theta,r)\in V(x_k,y_k)$.
> 1. Threshold and find local maxima of $S$.
> 1. Map each selected maximum $(\hat\theta,\hat r)$ back to $x\cos\hat\theta+y\sin\hat\theta=\hat r$.

In the ideal continuous model, the score is

> $$
> S(\theta,r)
> =\sum_{k=1}^n
> \mathbf 1\!\left\{x_k\cos\theta+y_k\sin\theta=r\right\}.
> $$

Consequently, if the $n$ points are exactly collinear and at least two are distinct, the true parameters attain

$$
S(\theta^*,r^*)=n.
$$

Since every indicator is at most one, $S\le n$ everywhere. Moreover, any parameter pair attaining $n$ would define a line containing all $n$ points; by the uniqueness proof above, that pair must be $(\theta^*,r^*)$. Thus the true line is the unique global maximum in the ideal continuous model.

### Discrete Accumulator

**From points to pixels.** Let $I\in\{0,1\}^{H\times W}$ be a binary image with $H$ rows and $W$ columns. Using zero-based indexing, the point $(x,y)$ corresponds to the array entry $I[y,x]$ in row $y$ and column $x$. A **foreground pixel** has value $1$ and casts votes. A background pixel has value $0$ and casts none.

List the coordinates of the $n$ foreground pixels in any order as $(x_1,y_1),\ldots,(x_n,y_n)$. Then

$$
I[y_k,x_k]=1,\qquad k=1,\ldots,n.
$$

The index $k$ gives the pixel's position in this list, not necessarily directly implied by its row and column in the image array.

The continuous score $S(\theta,r)$ counts foreground pixels whose projections equal $r$ exactly. A **discrete accumulator** samples a finite set of normal angles and groups nearby projections into distance bins. Each column represents one angle, and each row represents one signed distance bin.

**1. Bound the signed distance.** To make the computation feasible, we need to limit the range of signed distance $r$ for all foreground pixels and all angles.

The farthest image corner from $(0,0)$ is $(W-1,H-1)$, so it is sufficient to take $R$ as the length of the diagonal of the image.

$$
R=\sqrt{(W-1)^2+(H-1)^2}.
$$

**2. Define the grid.** Choose $N_\theta\ge 1$ angle samples and $N_r\ge 2$ distance bins. Sample the angles uniformly on $[0,\pi)$, excluding $\pi$ to avoid representing the same lines twice.

$$
\Delta\theta=\frac{\pi}{N_\theta},\qquad
\theta_j=j\Delta\theta,\qquad j=0,\ldots,N_\theta-1.
$$

Place the distance bin centers uniformly on $[-R,R]$, including both endpoints. There are $N_r-1$ intervals between the $N_r$ centers.

$$
\Delta r=\frac{2R}{N_r-1},\qquad
r_i=-R+i\Delta r,\qquad i=0,\ldots,N_r-1.
$$

**3. Cast the votes.** Each foreground pixel casts one vote for each sampled angle as follows.

Initialize $A\in\mathbb Z_{\ge 0}^{N_r\times N_\theta}$ with all entries equal to zero.\
For each foreground pixel $(x_k,y_k)$, $k=1,\ldots,n$, do\
$\quad$ For each sampled angle $\theta_j$, $j=0,\ldots,N_\theta-1$, do\
$\quad\quad$ **Compute the signed projection** $\rho_{kj}=x_k\cos\theta_j+y_k\sin\theta_j$.\
$\quad\quad$ **Find the nearest row** $\hat{i}(k,j)=\operatorname{round}\!\left(\dfrac{\rho_{kj}+R}{\Delta r}\right)$.\
$\quad\quad$ **Record the vote** $A_{\hat{i}(k,j),j}\leftarrow A_{\hat{i}(k,j),j}+1$.\
Return $A$.

**Example.** Let $R=5$, $N_r=11$, and $N_\theta=4$. We trace the vote of pixel $(x_k,y_k)=(2,3)$ in accumulator column $j=1$. The grid spacings are

$$
\Delta r=\frac{2R}{N_r-1}=1,
\qquad
\Delta\theta=\frac{\pi}{N_\theta}=\frac{\pi}{4}.
$$

The signed projection of pixel $(x_k,y_k)=(2,3)$ onto the normal corresponding to $\theta_1=\pi/4$ is

$$
\rho_{k1}
=2\cos\frac{\pi}{4}+3\sin\frac{\pi}{4}
\approx 3.54.
$$

Rounding gives

$$
\hat{i}(k,1)
=\operatorname{round}\!\left(\frac{\rho_{k1}+R}{\Delta r}\right)
=9.
$$

Hence, the vote is recorded in the accumulator at row $9$ and column $1$.

$$
A_{9,1}\leftarrow A_{9,1}+1.
$$

**4. Interpret the counts.** After all votes have been cast,

> $$
> A_{i,j}=\sum_{k=1}^n \mathbf 1\!\left\{\hat{i}(k,j)=i\right\}.
> $$

Each foreground pixel votes once in every accumulator column, so each column sums to $n$.

To detect a line with the most votes, let $(i^*,j^*)$ denote a global maximizer of the accumulator over both row and column indices.

> $$
> (i^*,j^*)\in \argmax_{0\le i<N_r,\; 0 \le j < N_\theta}\; A_{i,j}.
> $$

The corresponding candidate line is

> $$
> x\cos\theta_{j^*}+y\sin\theta_{j^*}=r_{i^*}.
> $$

Casting the votes takes $O(nN_\theta)$ time. Storing the accumulator requires $O(N_rN_\theta)$ memory.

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
