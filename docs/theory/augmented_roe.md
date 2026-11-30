# Augmented Roe Solver

The `augmented_roe` well-balancing method (`physics.flow.well_balancing:
augmented_roe`) replaces the cell bed-slope source term with an edge-based
bed source that is folded into an augmented Roe Riemann solver, following the
solver used by SERGHEI (`Solver::roe` in SERGHEI's `src/Solvers.h`). It
preserves a lake at rest exactly, including at stationary shorelines, on
unstructured meshes of triangles, quadrilaterals, or both.

The pointwise solver lives in `src/swe/swe_augmented_roe_flux_petsc.h` and
`src/swe/swe_augmented_roe_flux_ceed.h` (kept identical by
`src/tests/test_augmented_roe.c`).

## Fluctuations across an edge

Consider an edge with unit normal $\vec{n} = (n_x, n_y)$ pointing from its
left cell $L$ to its right cell $R$, with cell states
$\mathbf{U} = [h, hu, hv]^T$ and cell bed elevations $z_L$, $z_R$ (the mean of
each cell's vertex elevations, or the cell elevation read from a file).

**Roe averages.** With $\tilde{h} = (h_L + h_R)/2$, $\tilde{c} = \sqrt{g\tilde{h}}$
and $\sqrt{h}$-weighted velocities $\tilde{u}, \tilde{v}$, the eigenvalues are
$\lambda_{1,2,3} = \tilde{u}_n - \tilde{c},\ \tilde{u}_n,\ \tilde{u}_n + \tilde{c}$ with
eigenvectors

$$
\mathbf{e}_1 = \begin{bmatrix}1\\ \tilde{u} - \tilde{c}n_x\\ \tilde{v} - \tilde{c}n_y\end{bmatrix},\quad
\mathbf{e}_2 = \begin{bmatrix}0\\ -\tilde{c}n_y\\ \tilde{c}n_x\end{bmatrix},\quad
\mathbf{e}_3 = \begin{bmatrix}1\\ \tilde{u} + \tilde{c}n_x\\ \tilde{v} + \tilde{c}n_y\end{bmatrix},
$$

and the wave strengths $\alpha_k$ are computed from the jumps $\delta h$,
$\delta(hu)$, $\delta(hv)$ of the conserved variables.

**Bed source.** With $\delta z = z_R - z_L$, the bed-source strength is

$$
\beta_B = \frac{g}{2\tilde{c}}\left(h_p - \frac{|\delta z_p|}{2}\right)\delta z_p,
$$

where $h_p = h_L$ and $\delta z_p = \delta z$ if $\delta z \ge 0$ (but
$\delta z_p = h_L$ if the left water surface lies below $z_R$), and
symmetrically otherwise. The source enters the outer waves as
$\boldsymbol{\beta} = (\beta_B, 0, -\beta_B)$. For a lake at rest,
$\lambda_k\alpha_k - \beta_k = 0$ for every wave, and at a dry step that the
water does not reach, the edge acts as a wall.

**Entropy fix.** A transonic rarefaction in wave 1 or 3 (for wave 1:
$u_{n,L} - c_L < 0 < u_{n,R} - c_R$) is split into left- and right-going parts
(Harten–Hyman). Unlike RDycore's critical-flow fix, this split never fires at
rest, which keeps the method well-balanced for large depth ratios.

**Fluctuations.** The left- and right-going fluctuations are

$$
\mathbf{D}^\mp = \sum_{\lambda_k \lessgtr 0} (\lambda_k\alpha_k - \beta_k)\,\mathbf{e}_k
+ \text{(entropy-fix parts)},
$$

except at wet/dry fronts where an intermediate depth would be negative, in
which case the whole mass fluctuation goes to the wet side and the momentum
fluctuations vanish. Fluctuations below $10^{-14}$ are zeroed, and depths at or
below `tiny_h` are treated as dry.

## Flux form

RDycore's update is in flux form: the left cell receives
$-(L_e/A_L)\,\mathbf{F}^{\text{left}}$ and the right cell
$+(L_e/A_R)\,\mathbf{F}^{\text{right}}$, where $L_e$ is the edge length and
$A$ the cell areas. The augmented solver supplies different fluxes to the two
cells,

$$
\mathbf{F}^{\text{left}} = \mathbf{F}_n(\mathbf{U}_L) + \mathbf{D}^-,\qquad
\mathbf{F}^{\text{right}} = \mathbf{F}_n(\mathbf{U}_R) - \mathbf{D}^+ ,
$$

with $\mathbf{F}_n(\mathbf{U}) = [h u_n,\ hu\,u_n + \tfrac{1}{2}gh^2 n_x,\ hv\,u_n + \tfrac{1}{2}gh^2 n_y]^T$.
Since $\sum_e L_e\vec{n}_e = 0$ around a closed cell, the
$\mathbf{F}_n(\mathbf{U}_i)$ terms cancel and the update of cell $i$ reduces to
the fluctuation form $\frac{d\mathbf{U}_i}{dt} = -\frac{1}{A_i}\sum_e L_e\mathbf{D}_{i,e}$.
The mass components of $\mathbf{F}^{\text{left}}$ and $\mathbf{F}^{\text{right}}$
are equal, so mass is conserved exactly. Edge lengths and cell areas are
projected onto the $x$-$y$ plane (as for hydrostatic reconstruction), which
makes $\sum_e L_e\vec{n}_e = 0$ hold exactly.

Boundary edges use the standard Roe boundary fluxes (the bed source vanishes
there), and friction remains a cell source term, integrated as configured by
`physics.flow.source.method`.

## Differences from SERGHEI

* Friction is not folded into $\boldsymbol{\beta}$; it stays in the cell
  source.
* SERGHEI's time-step reduction (which caps the time step so that no cell
  loses more water than it holds) is not used: RDycore runs with a time step
  chosen by the user.
* SERGHEI's wet-wet subcritical clamp on $\beta_B$ is written for an
  unstructured mesh, with SERGHEI's $\Delta x$ replaced on each side of the
  edge by $A/L$ (cell area over edge length), and it is applied only in
  explicit runs (see below). Implicit runs use a time-step-free version.
* Divisions by $\lambda_1$ and $\lambda_3$ in the intermediate depths are
  guarded.

## Positivity at bed steps

The wet/dry treatment applies only when the cell receiving a negative
intermediate depth is dry ($h \le$ `tiny_h`). A cell holding a few
millimetres next to a bed step can still have a negative intermediate depth.
In the regular, subcritical case the mass flux leaving the left cell is

$$
G_{L,1} = h_L\,(u_{n,L} - \lambda_1) + \lambda_1 h_L^*,
\qquad h_L^* = h_L + \alpha_1 - \beta_1/\lambda_1 ,
$$

so with $h_L^* < 0$ the term $|\lambda_1|\,|h_L^*|$ drains the cell at a rate
that does not go to zero with its depth. On the Houston1km case this
emptied cells at any time step (negative depths with $\Delta t = 2$ s as
well as 10 s), and later produced spurious velocities and NaN.

The bed-source strength is therefore limited. The choice is made with
`-rdy_augroe_positivity none|dt|speed`:

* `dt` (default for explicit methods): SERGHEI's wet-wet subcritical clamp,
  $\lambda_1\alpha_1 - h_L A_L/(2L\Delta t) \le \beta_1 \le
  -\lambda_3\alpha_3 + h_R A_R/(2L\Delta t)$ when $\lambda_1 < 0 < \lambda_3$,
  $h_L + \alpha_1 > 0$ and both cells are wet. The bed-source part of each wave
  can then remove at most half of a cell's water in one step.
* `speed` (default for implicit methods): the same clamp with
  $A/(2L\Delta t)$ replaced by the wave speeds $|\lambda_1|$ and $\lambda_3$,
  which reduces to $\lambda_1 h^* \le \beta_1 \le \lambda_3 h^*$ with
  $h^* = h_L + \alpha_1$. This keeps both intermediate depths non-negative, so
  the outflow from a cell is bounded by $h(|u_n| + |\lambda|)$ and vanishes with
  its depth. It needs no time step, keeps the lake at rest exact, and its
  derivative is included in the implicit solver's Jacobian. `dt` is rejected
  for implicit methods.
* `none`: no limiting (the behaviour before this option was added).

With `dt`, a cell draining through several edges can still overshoot slightly
(Houston1km keeps depths above $-1.5\times10^{-7}$ m). Cases with moving
shorelines should still be checked for negative depths. The derivation is
given in the RDycore SWE equations document (section "Positivity of the
augmented Roe flux at bed steps").

## Continuous dry switch (implicit methods)

A cell is treated as exactly dry when its depth is at or below `tiny_h`: its
depth is set to zero and the dry-front branches of the solver become available.
This switch is abrupt. When a cell on top of a bed step dries out, the deep
cell below it loses the wall reaction that the regular branch provided, and
its momentum flux jumps (by 0.12 m$^2$/s$^2$ on Houston1km) however little
water the upper cell held. An explicit step simply jumps across this, but
Newton's method cannot converge when the solution of an implicit step lies on
the jump.

Implicit runs therefore blend the edge flux continuously across a thin dry
band $(h_{tiny}, h_{wet})$. Each side of an edge whose depth lies in the band
is evaluated both as it is and as exactly dry, and the (up to four) fluxes are
combined with the C$^1$ wetness weight

$$
w(h) = \begin{cases} 0, & h \le h_{tiny} \\ 3s^2 - 2s^3, &
s = \dfrac{h - h_{tiny}}{h_{wet} - h_{tiny}} \\ 1, & h \ge h_{wet}
\end{cases}
$$

as $G = w_L w_R\, G(U_L, U_R) + w_L (1 - w_R)\, G(U_L, 0) + (1 - w_L) w_R\,
G(0, U_R)$. Each evaluation conserves mass, so the blend does too. Since
$w = 0$ at `tiny_h`, the jump inside $G$ never shows, and the Jacobian
includes the $w'(h)$ terms exactly. States at rest with dry or fully wet cells
are unchanged; only cells with depths inside the band are affected.

The band is set with `-rdy_augroe_dry_band <h_wet>` (in metres). The default is
$10^{-5}$ m for implicit methods and 0 (off) for explicit methods.

## Limitations

The method is currently first order and supports flow without tracers. It is
rejected with `-second_order`, with sediment, salinity or heat, with the
ARK-IMEX temporal method, and with Riemann solvers other than `roe`.
