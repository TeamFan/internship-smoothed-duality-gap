# Numerical conventions for stationary point searches

[Section 6](../report/main.pdf) uses three search objectives and a
common endpoint test. Indices in the formulas start at 1. NumPy indices
start at 0.

## Fixed instances and initial points

The master seed is `20260709`. Each independent generator is created with
`numpy.random.default_rng(numpy.random.SeedSequence(...))`.

For the affine rank-one instance, the substream `[20260709, 1401]` generates
an 8-by-8 standard Gaussian matrix. NumPy factors the matrix into `Q, R`. Then
each column of `Q` is multiplied by the sign of the corresponding diagonal
entry of `R` (zero signs are replaced by 1). This is the matrix `V`.
The spectrum is `(4, 3.5, 3, 2.5, 2, 1.5, 1, 0.5)`.

The affine starts use substream `[20260709, 1441, 8]`. The code first draws
all 160 Gaussian directions and normalizes them, then draws 160 log-uniform
radii between 0.08 and 3.2, then 160 Gaussian multipliers of standard deviation
1.8. The optimization variables are unbounded. All three methods start from the same arrays.

For the box instance, substream `[20260709, 1414, 7]` perturbs the vector
`(1.1, -2, -2.12, -2.24, 1.25, 1.4, 1.55)` by independent uniform values
in `[-2e-4, 2e-4]`. Set `r[0] = -0.22`. The remaining linear coefficients
are recomputed as `r[i] = -q[i] * a[i]`, where the six prescribed stationary
coordinates are `(0.30, 0.335, 0.370, 0.36, 0.44, 0.52)`.
The box starts use `scipy.stats.qmc.Sobol(d=8, scramble=True, seed=3184245526)`
and `random_base2(m=8)`. That seed is obtained from
`SeedSequence([20260709, 991, 7]).generate_state(1)[0]`.
The first seven coordinates stay in the unit cube. The eighth maps to
`y = -4 + 8*u[7]`. During optimization only the seven primal variables
are box-bounded. The multiplier can move freely.

The arrays in `results/inputs/reported_inputs.npz` preserve `V`, `M`, the
spectrum, `box_q`, `box_r`, and both common initial-point arrays. Their
initial points have been checked elementwise against the retained candidate
tables, including repeated starts across all three methods.

## Local optimizer

All calls use `scipy.optimize.minimize(method="L-BFGS-B", jac=True)`.
The methods use the following options.

| Option | Affine rank one | Box QP |
| --- | --- | --- |
| `maxiter` | 320 | 1000 |
| `maxfun` | 320 | SciPy default |
| `ftol` | `1e-15` | `1e-15` |
| `gtol` | `2e-10` | `2e-10` |
| `maxls` | 40 | 60 |

The remaining options take their defaults from the pinned SciPy version.
The affine run sets `maxfun` as a stopping criterion. The endpoint tables
record the actual callback counts.

## Proximal evaluations and derivatives

For the affine model, let `a = v_1`, `h = a^T x - c`,
`r_p = beta_x*(x-p)`, `ell = grad f(x) + a*y`, and
`H_p = Hessian f(p) + beta_x*I`. The callbacks return

```math
\begin{aligned}
\nabla M_{\rm SDG}
 &= (\ell-r_p+(h/\beta_y)a,\ a^\top(x-p)),\\
\nabla M_{\rm prox}
 &= (\beta_x(r_p-\beta_xH_p^{-1}r_p)+ha,
     \ \beta_xa^\top H_p^{-1}r_p),\\
\nabla M_{\rm KKT}
 &= (\nabla^2f(x)\ell+ha,\ a^\top\ell).
\end{aligned}
```

The proximal residual callback evaluates the inverse action with
`numpy.linalg.solve`. Its cost per call differs from that of the SDG and
KKT callbacks. The comparison measures branch coverage at fixed start
budgets and records merit evaluations separately.

The affine proximal point is computed through the scalar secular equation
in Section 6. Starting from `[0, max(1, ||z||^2)]`, the upper endpoint is
doubled until the secular function is nonpositive. The routine raises an
error if the endpoint overflows. For nonzero centers, `brentq` uses
`xtol=1e-13, rtol=2e-14`. The zero center returns zero directly.

For the box proximal and natural-KKT merits, the scalar clipping derivative
selection is `chi(s)=1` if `0<s<1`, and `chi(s)=0` otherwise, including
`s=0` and `s=1`. The choice at the two kinks specifies a one-sided
derivative. In [box_qp.py](src/box_qp.py), `raw` and `shifted` are
the projection arguments, and the Boolean mask `free` implements `chi`.
The box SC-SDG callback uses the gradient of the smooth extension.

The callbacks subtract objective values directly and retain small negative
values from rounding. Cancellation near zero motivates the independent
residual tests below.

## Endpoint acceptance and matching

Each affine residual must be at most `1e-7`.

```math
\frac{\|Ax-b\|}{1+\|b\|},\qquad
\frac{\|\nabla f(x)+A^\top y\|}
     {1+\|\nabla f(x)\|+\|A^\top y\|},\qquad
\frac{\beta_x\|x-p(x,y)\|}
     {1+\beta_x\|x\|+\|A^\top y\|}.
```

For the box problem, write $g_L=\nabla F(x)+e_1y$ and
$N_B=x-\Pi_B(x-g_L)$. The same threshold is applied to

```math
\begin{aligned}
R_{\rm feas}&=\frac{|x_1-0.37|}{1+0.37},&
R_{\rm stat}&=\frac{\|N_B\|}{1+\|x\|},\\
R_{\rm prox}&=\frac{\beta_x\|x-p_B(x,y)\|}
 {1+\beta_x\|x\|},&
R_{\rm Cprox}&=\frac{\beta_x\|x-P_{1/\beta_x}^{C}(x)\|}
 {1+\beta_x\|x\|}.
\end{aligned}
```

Scaling the box projection residuals by the primal norm prevents a large
multiplier from masking a saturated projection. The box `R_prox` uses the
Lagrangian proximal map over the box. The `R_Cprox` test also imposes the
equality fixing the first coordinate to 0.37.

For each accepted endpoint, the nearest catalog pair is selected using
Euclidean distance in the concatenated primal-multiplier vector. The affine
matching tolerance is `8e-5 * (1 + ||(x,y)||)` at the **computed endpoint**.
The box matching tolerance is the absolute value `2e-5`.
Repeated matches to a catalog identifier increase the accepted endpoint
count and contribute one distinct root in total. Each candidate row stores
the starting point, endpoint, recomputed merit, residuals and catalog
match. Solver status, success flag and message record the stopping reason
separately from the residual test.

## Escape diagnostics

Proposition 6.1 gives analytic expressions for the maximum decrease over
the full ball at `lambda=1/3`. For the IUU, LUU and UUU
representatives, put $h=-q_2$, $a=a_2$, $k=1-\lambda h$. The curves are

```math
\begin{aligned}
m_I(\delta)&=\min\{\delta/k,1-a\},&
m_L(\delta)&=\Pi_{[0,1]}((\delta-\lambda ha)/k),\\
\mathcal R_I(\delta)&=\tfrac h2 m_I(\delta)^2,&
\mathcal R_L(\delta)&=[\tfrac h2m_L(\delta)(m_L(\delta)-2a)]_+,\\
\mathcal R_U(\delta)&=0.
\end{aligned}
```

The other coordinates are at scalar global minima, so spending any part of
the perturbation radius on them cannot improve the value.

For the Hessian-inconclusive radial illustration, `lambda=1/8` and the ten
radii are `delta_j = 10**(-4+j/3)`, `j=0,...,9`, as recorded in
`config/report.json`. The unique scalar proximal root is
computed by `brentq` on `[0, 1-delta]`, with `xtol=1e-14, rtol=2e-14`.
Its derivative is at least `16/5` at the reported step size, and the endpoint
signs bracket the unique root. The CSV also records the stationarity residual.
The direct, polished and envelope decreases use the stable expressions
`(2*delta-delta**2)**3`, `((1-t)*(1+t))**3` and
`polished-4*(t-1+delta)**2`. They measure decrease along one prescribed
direction. The plot omits values below `100*eps*(1+abs(q3(e1)))`.
The analytic direct-decrease identity and proximal optimality establish
positive descent even below that display threshold.

## Environment and scope

The [recorded environment](results/run_metadata.json) used CPython
3.14.0 on Windows 11 with NumPy 2.3.5, SciPy 1.16.3 and Matplotlib
3.10.7. See [requirements.txt](requirements.txt) for these versions.
The counts condition on one master seed and one Sobol scramble.
