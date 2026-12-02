# Method and certificate

## The approximation and update

Let $A:D(A)\subset L^2\to L^2$ be the closed, invertible linear operator of the current PDE with bounded inverse $B$. The benchmark cases use homogeneous Dirichlet data. The exact solution is $u=Bf$. The incumbent $v$ and proposal $b$ satisfy the boundary condition through the basis and use the same finite-dimensional feature space. Set $d=b-v$, $r_v=f-Av$, $r_b=f-Ab$, and $D=\|d\|_2^2$.

For a step $\alpha\in[0,1]$, the squared error change is

$$
G(\alpha)=\|u-v\|_2^2-\|u-v-\alpha d\|_2^2
=2\alpha\langle r_v,B^*d\rangle-\alpha^2D.
$$

A verified positive lower bound on $G$ certifies decrease for the stored step. A nonpositive bound leaves the incumbent in place. The implication holds for any admissible fixed-space readout pair.

## Shared residual information

Let $P$ be the orthogonal projection onto the retained residual tests and $Q=I-P$. Write $h=Qr_v$, $c=QAd$, $z=QB^*d$, and $\mu=\langle Pr_v,B^*d\rangle$. The two certified tail radii $a,b_0$ give

$$
\mathcal U=\{h:\|h\|_2\le a,\quad \|h-c\|_2\le b_0\}.
$$

The common residual ensures feasibility in the experiments. The span of $c,z$ suffices to minimize $\langle h,z\rangle$ over this intersection. Orthogonal projection onto that span preserves the linear objective and weakly decreases the two distances. The continuous support problem has the sharp value for the stated information. The code computes a lower bound by evaluating

$$
S_\theta=(1-\theta)a^2+\theta b_0^2-\theta(1-\theta)\|c\|_2^2,
\qquad
m_\theta=\theta\langle c,z\rangle-\sqrt{S_\theta}\|z\|_2.
$$

Every feasible tail lies within radius $\sqrt{S_\theta}$ of $\theta c$, so each value $m_\theta$ is a lower bound. The implementation samples 17 dyadic weights, applies outward arithmetic, and verifies the gain for the exact stored binary64 step. The finite grid can miss an infeasibility witness between sampled weights. The continuous support value, the loss from sampling, and the omitted-adjoint norm relaxation are quantified in the [support diagnostic](../revision_3/results/support_diagnostics.json).

## Square problems and arithmetic

The square cases use boundary-weighted trigonometric features. Random draws select a dictionary and scattered Sobol points. The strong-residual least-squares incumbent and mixed objective proposal reuse those coordinates. On diagonal operators the residual tests are sine modes. Operator eigenvalues, analytic moments and Parseval tails provide inputs to the certificate. The variable-diffusion calculation bounds the adjoint residual directly and tests minimum-residual adjoints in larger sine blocks.

The primary calculation uses `mpmath.iv` with outward evaluation and exact binary input coordinates. The independent replay reconstructs the archived coefficients, trigonometric moments and gain inequalities with integer-directed dyadic intervals and rational bounds on pi. The arithmetic checks apply to the operations and cases exercised by these scripts. [Interval context documentation](https://mpmath.org/doc/1.2.0/contexts.html#arbitrary-precision-interval-arithmetic-iv)

## L-shaped section

The normalized region is the unit square with the upper-right quarter removed. The duct calculation solves $-\Delta w=1$ with zero trace for the normalized axial velocity. The fixed decoder has 22 polynomial products multiplied by a $C^1$ hard-wall factor. It compares a strong-residual point fit to a continuous Ritz proposal in the same coordinates.

For the weak adjoint $y_\star=A^{-1}d$, take a conforming $y\in H_0^1$ and an equilibrated flux $q\in H(\mathrm{div})$ with $-\mathrm{div}\,q=d$. Testing the weak identity with $y_\star-y$ and using Poincaré gives

$$
\|y_\star-y\|_2\le C_P\|q-\nabla y\|_2=:\delta.
$$

Extending zero-trace fields to the unit square permits $C_P^2\le 1/18$ from its first Dirichlet eigenvalue and $\pi>3$. With the exact fields replaced by this adjoint estimate, each weight gives

$$
\langle r_v,y_\star\rangle
\ge \langle Pr_v,Py\rangle+\theta\langle c,Qy\rangle
     -\sqrt{S_\theta}\|Qy\|_2-\delta\|r_v\|_2.
$$

A Q1 field supplies the weak adjoint. An exact piecewise antiderivative provides the flux divergence and a rotated conforming gradient preserves it. The certificate uses cell averages, rational patch integrals and integer-enclosed square roots. [Weak flux reconstruction background](https://arxiv.org/abs/1907.00440v1)

The independent P1 reference uses a conforming field $w_h$ and a separate equilibrated flux $p$ with $-\mathrm{div}\,p=1$. Exact triangle integrals bound the normalized flow:

$$
2\int_\Omega w_h-\|\nabla w_h\|_2^2
\le \int_\Omega w
\le \|p\|_2^2 .
$$

The difference between the endpoints also bounds $\|\nabla(w-w_h)\|_2^2$. Poincaré converts that to a field-error bound for checking the continuum gain independently.

For width $\ell$, pressure gradient $G_p$ and viscosity $\mu_f$, the dimensional velocity is $U=(G_p\ell^2/\mu_f)w$ and the flow is $(G_p\ell^4/\mu_f)\int_\Omega w$. The protocol uses 2 mm, 250 Pa/m and 0.001 Pa·s. The geometry case models a straight duct with fully developed laminar flow. The certificate controls continuum $L^2$ field error along a specific update. The flow and fixed-space approximation accuracy have their own comparisons.
