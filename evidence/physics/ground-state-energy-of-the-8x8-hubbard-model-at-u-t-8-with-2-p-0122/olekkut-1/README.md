# Certified Enclosure for the 8×8 Periodic Hubbard Model at $U/t = 8$ ($N_\uparrow = N_\downarrow = 28$)

This contribution provides a self-contained, independently verifiable Python program (`run.py`) certifying the two-sided enclosure
$$-0.949834000 \le \varepsilon_0 = \frac{E_0}{64} \le -0.662921088$$
for the ground-state energy per site $\varepsilon_0$ of the single-band Hubbard model on the periodic $8 \times 8$ square lattice ($N_s = 64$ sites, $128$ nearest-neighbour bonds, $t = 1$, $U = 8$) in the particle-number sector $N_\uparrow = N_\downarrow = 28$ (12.5% hole doping).

Both endpoints are rigorously proved in `run.py` without statistical sampling or uncertified approximations:
- **Lower bound ($\varepsilon_0 \ge -0.949834000$)**: exact operator decomposition on the $8 \times 8$ periodic torus into coupled $3 \times 3$ square and $2 \times 4 / 4 \times 2$ rectangular clusters linked across all overlapping $6$-site ($2 \times 3$ and $3 \times 2$) windows, certified across every Fock sector by exact Gershgorin diagonal dominance and Rump/Higham certified Cholesky factorization.
- **Upper bound ($\varepsilon_0 \le -0.662921088$)**: variational Rayleigh quotient of an explicit $M = 10$ multi-determinant connected-Gutzwiller trial state $|\Psi\rangle \in \mathcal{H}_{28,28}$, evaluated via the generalized Wick theorem in 100% outward-rounded 110-bit integer dyadic interval arithmetic (zero floating-point trust).

---

## 1. Rigorous Lower Bound

### 1.1 Exact Torus Operator Decomposition

Let $T_{\mathbf{r}}$ denote lattice translation by $\mathbf{r} \in (\mathbb{Z}/8\mathbb{Z})^2$, and let $D: (x, y) \mapsto (y, x)$ denote diagonal reflection. We decompose the grand-canonical Hamiltonian $H - \mu N$ on the full $4^{64}$-dimensional Fock space identically as
$$H - \mu N = \sum_{\mathbf{r} \in (\mathbb{Z}/8\mathbb{Z})^2} T_{\mathbf{r}}(K_{33}) + \sum_{\mathbf{r} \in (\mathbb{Z}/8\mathbb{Z})^2} T_{\mathbf{r}}\!\big(K_{24} + D(K_{24})\big),$$
where:
1. $K_{33}$ acts on the $9$-site $3 \times 3$ square $\{0,\dots,8\}$ with $D_4$ spatial symmetry and spin-flip symmetry, carrying exact rational chemical-potential weights $-\mu_{33,i}$, on-site Hubbard weights $u_{33,i}$, and nearest-neighbour hopping weights $t_{33,\langle ij\rangle}$.
2. $K_{24}$ acts on the $8$-site $2 \times 4$ rectangle $\{0,\dots,7\}$ with $C_{2v}$ spatial symmetry and spin-flip symmetry, carrying exact rational weights $-\mu_{24,i}$, $u_{24,i}$, and $t_{24,\langle ij\rangle}$; its diagonal reflection $D(K_{24})$ acts on the $4 \times 2$ rectangle and is unitarily equivalent to $K_{24}$ (hence has the exact same Fock-space spectrum).
3. The clusters are coupled across all overlapping $6$-site ($2 \times 3$ and $3 \times 2$) windows via three exact Hermitian, particle-number-conserving, spin-flip-even operators $Y, Z, W$ with exact integer-scaled entries ($S_{\mathrm{op}} = 4000$) and definite reflection parities under the window mirrors $(M_x, M_y)$:
   - $Y$ ($M_x$-odd, $M_y$-even) enters $K_{33}$ as $+Y_L - Y_R + Y_B - Y_T$ (on left/right $2 \times 3$ and bottom/top transposed $3 \times 2$ subwindows). Over all 64 lattice translates, each vertical $2 \times 3$ window appears once as $L$ ($+Y$) and once as $R$ ($-Y$), and each horizontal $3 \times 2$ window appears once as $B$ ($+Y$) and once as $T$ ($-Y$), cancelling identically to $0$. Because $Y$ is $M_x$-odd and $M_y$-even, $+Y_L - Y_R + Y_B - Y_T$ preserves the full $D_4$ symmetry of $K_{33}$.
   - $Z$ ($M_x$-even, $M_y$-odd) enters $K_{24}$ as $+Z_B - Z_T$ (on bottom/top $2 \times 3$ subwindows). Over all 64 translates of $K_{24}$ (and $D(K_{24})$), $+Z_B - Z_T$ cancels identically to $0$ while preserving the $C_{2v}$ symmetry of $K_{24}$.
   - $W$ ($M_x$-even, $M_y$-even) enters $K_{33}$ as $+(W_L + W_R + W_B + W_T)$ and $K_{24}$ as $-(W_B + W_T)$. Over all 64 translates, each vertical $2 \times 3$ window receives $+2W$ from $K_{33}$ and $-2W$ from $K_{24}$, and each horizontal $3 \times 2$ window receives $+2W$ from $K_{33}$ and $-2W$ from $D(K_{24})$, cancelling identically to $0$ while preserving $D_4$ on $K_{33}$ and $C_{2v}$ on $K_{24}$.

All base-weight sum rules are asserted in exact `fractions.Fraction` arithmetic inside `run.py`:
$$\sum_{i=0}^{8} u_{33,i} + 2\sum_{i=0}^{7} u_{24,i} = 8, \qquad \sum_{i=0}^{8} (-\mu_{33,i}) + 2\sum_{i=0}^{7} (-\mu_{24,i}) = -\mu,$$
$$\sum_{e \in \text{horiz}(3\times 3)} t_{33,e} + \sum_{e \in \text{horiz}(2\times 4)} t_{24,e} + \sum_{e \in \text{vert}(2\times 4)} t_{24,e} = -1$$
(and symmetrically for vertical bonds), where $\mu = 181808 / 100000 = 1.81808$. Exact Hermiticity, spin-flip invariance, and $(M_x, M_y)$ parities of $Y, Z, W$ are also asserted entry-by-entry in exact integer arithmetic.

Since every state $|\Psi\rangle \in \mathcal{H}_{28,28}$ satisfies $N|\Psi\rangle = 56|\Psi\rangle$, translation invariance and unitary equivalence of $D(K_{24}) \cong K_{24}$ yield the rigorous bound
$$\varepsilon_0 = \frac{E_0}{64} \ge \frac{56}{64}\mu + \lambda_{\min}^{\text{Fock}}(K_{33}) + 2\,\lambda_{\min}^{\text{Fock}}(K_{24}) = \frac{7}{8}\mu + \lambda_{\min}^{\text{Fock}}(K_{33}) + 2\,\lambda_{\min}^{\text{Fock}}(K_{24}).$$

### 1.2 Symmetry Reduction and Certified Positivity (Gershgorin + Rump/Higham Cholesky)

Both $K_{33}$ and $K_{24}$ conserve $(n_\uparrow, n_\downarrow)$ and commute with spin-flip $S_F$, so it suffices to check all sectors $0 \le n_\uparrow \le n_\downarrow \le M$ ($M = 9$ for $K_{33}$, $M = 8$ for $K_{24}$). Each sector is block-diagonalized exactly using $D_4$ ($A_1, B_1, A_2, B_2$, and $E_x$ with multiplicity $2$ since $E_y = D(E_x)$) on $K_{33}$ and $C_{2v}$ on $K_{24}$, further split by spin-flip parity $\pm 1$ whenever $n_\uparrow = n_\downarrow$. Complete dimension coverage ($\sum_b m_b \dim b = \binom{M}{n_\uparrow}\binom{M}{n_\downarrow}$) is asserted on every sector, and zero inter-block matrix leakage ($< 10^{-11}$) is verified directly on sample sectors $(2,2)$ and $(2,3)$.

Each symmetry basis vector $u_r$ is supported on a disjoint orbit of size $k_r \in \{1, 2, 4, 8, 16\}$ with entries $\pm 1/\sqrt{k_r}$, so $U = \tilde{U} D^{-1/2}$ where $\tilde{U}$ has entries in $\{-1, 0, +1\}$ and $D = \mathrm{diag}(k_0, \dots, k_{n-1}) \succeq I$. Thus $U^T(H_{\text{sec}} - \lambda_{\text{lb}} I)U \succ 0$ is equivalent to $B - \lambda_{\text{lb}} D \succ 0$ where $B = \tilde{U}^T H_{\text{sec}} \tilde{U}$ requires no square roots.

For each block ($n \le 3960$ on $K_{33}$, $n \le 980$ on $K_{24}$), `run.py` certifies $B - \lambda_{\text{lb}} D \succ 0$ by one of two rigorous tests:
1. **Strict diagonal dominance (Gershgorin)**: if $\min_i \big(B_{ii} - \lambda_{\text{lb}} D_i - \sum_{j \ne i} |B_{ij}|\big) > 10^{-7}(\max_i \sum_j |B_{ij}| + 1)$, then $B - \lambda_{\text{lb}} D \succ 0$.
2. **Certified Cholesky factorization (Rump 2006, Theorem 2.3; Higham 2002, Theorem 10.3)**: we form $\hat{C} = \mathrm{fl}(B - (\lambda_{\text{lb}} + \delta) D)$ with $\delta = 2 \times 10^{-5}$. If IEEE-754 binary64 Cholesky runs to completion without non-positive pivots (yielding finite $\hat{L}$ with $\min_i \hat{L}_{ii} > 10^{-30}$), then $\hat{L}\hat{L}^T = \hat{C} + \Delta C$ with backward error satisfying $\|\Delta C\|_2 \le \|\Delta C\|_F \le \frac{\gamma}{1-\gamma} \mathrm{tr}(\hat{C})$, where we conservatively use $\gamma = \frac{2(n+1)u}{1 - 2(n+1)u}$ ($u = 2^{-53}$) to cover both unblocked and blocked Cholesky variants. Accounting for float64 matrix-construction rounding $\|E_{\text{const}}\|_2 \le 64 u \|\hat{C}\|_F$ and using $D \succeq I$, we assert for every block:
   $$\frac{\gamma}{1-\gamma}\mathrm{tr}(\hat{C}) + 64 u \|\hat{C}\|_F < \delta = 2 \times 10^{-5},$$
   which proves $B - \lambda_{\text{lb}} D \succeq \hat{L}\hat{L}^T + (\delta - \|\Delta C\|_2 - \|E_{\text{const}}\|_2)I \succ 0$. Across all 498 blocks ($199$ on $K_{24}$ and $299$ on $K_{33}$), the worst-case bound is $\le 3.2 \times 10^{-8} \ll 2 \times 10^{-5}$.

The certified thresholds $\lambda_{33,\text{lb}} = -2.044050$ and $\lambda_{24,\text{lb}} = -0.248302$ give, in exact `Fraction` arithmetic,
$$\varepsilon_0 \ge \frac{7}{8}\left(\frac{181808}{100000}\right) - 2.044050 - 2(0.248302) = -0.949834.$$

---

## 2. Rigorous Upper Bound

### 2.1 Multi-Determinant Connected-Gutzwiller Trial State

We construct an explicit variational state $|\Psi\rangle \in \mathcal{H}_{28,28}$ as a linear combination of $M = 10$ non-orthogonal spin-unrestricted Slater determinants $|\Phi_m\rangle = |\Phi_m^\uparrow\rangle \otimes |\Phi_m^\downarrow\rangle$, each dressed by site-resolved connected double-occupancy correlators:
$$|\Psi\rangle = \sum_{m=1}^{10} \left( c_{m,0} + \sum_{i=0}^{63} g_{m,i}\,(n_{i\uparrow} - a_{m,i})(n_{i\downarrow} - b_{m,i}) \right) |\Phi_m\rangle.$$
All orbital matrices $A_m^\sigma \in \mathbb{Q}^{64 \times 28}$ and shift parameters $a_{m,i}, b_{m,i} \in \mathbb{Q}$ are exact rationals with denominator $10^4$, and all linear coefficients $c_{m,0}, g_{m,i} \in \mathbb{Q}$ are exact rationals with denominator $10^5$. Because $n_{i\sigma}$ preserves particle numbers $(N_\uparrow, N_\downarrow)$, $|\Psi\rangle$ lies strictly inside $\mathcal{H}_{28,28}$.

### 2.2 Generalized Wick Evaluation in 110-Bit Integer Dyadic Interval Arithmetic

For each pair $(a, b)$ of determinants, the spin-$\sigma$ overlap matrix $M^\sigma = (A_a^\sigma)^T A_b^\sigma \in \mathbb{Q}^{28 \times 28}$ is formed exactly in integer arithmetic, and $\det(M^\sigma)$ and $(M^\sigma)^{-1}$ are enclosed via outward-rounded interval Gaussian elimination with partial pivoting, giving the transition one-particle Green's matrix $P^\sigma = A_a^\sigma ((M^\sigma)^{-1})^T (A_b^\sigma)^T$ and hole matrix $Q^\sigma = P^\sigma - I$. Every matrix element of $1$ and $H$ between the dressed basis states reduces by the generalized Wick theorem (Löwdin rules) to $2\times 2$ and $3\times 3$ determinants of $P^\sigma, Q^\sigma$, with the $O(N_s^3)$ hopping and Hubbard contractions algebraically factored into matrix-matrix products.

Every arithmetic operation in the upper-bound verification uses exact Python arbitrary-precision integers representing dyadic intervals $[\ell, u] \cdot 2^{-110}$ with strict outward rounding (`floor` on lower endpoints, `ceil` on upper endpoints, and exact integer `math.sumprod` for midpoint-radius interval matrix multiplication). No floating-point value is trusted anywhere in the upper bound. The program asserts $\langle \Psi | \Psi \rangle_{\text{lo}} > 0$ and encloses $\langle \Psi | H | \Psi \rangle / (64 \langle \Psi | \Psi \rangle)$ to width $< 10^{-25}$, certifying
$$\varepsilon_0 \le -0.662921088.$$

---

## 3. Verification and Runtime Profile

- **CI environment (`python:3.12-slim` + `numpy==2.2.6`, 1 core, 2 GB RAM)**: `run.py` uses vectorized NumPy matrix assembly and `np.linalg.cholesky` for the lower bound (~20–30 s) and pure-Python 110-bit integer dyadic intervals for the upper bound (~40–60 s), completing in roughly 1–1.5 minutes total with peak memory well under 500 MB.
- **No-NumPy fallback**: when NumPy is absent, `run.py` executes the identical mathematical verification using pure-Python zero-copy `math.sumprod` Cholesky.
- **Methods & tools used**: variational orbitals and Gutzwiller shifts were optimized via exact reverse-mode Grassmannian Adam; lower-bound cluster/window parameters were optimized via an exact affine disaggregated proximal bundle solver; parameters were quantized and independently verified by exact C++ dense Cholesky and Python interval verification before packaging into `run.py`.
- **References**:
  - S. M. Rump, *Verification of positive definiteness*, BIT Numerical Mathematics 46(2), 433–452 (2006).
  - N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM (2002), Theorem 10.3.
  - J. P. F. LeBlanc et al., *Solutions of the two-dimensional Hubbard model: Benchmarks and results from a wide range of numerical algorithms*, Phys. Rev. X 5, 041041 (2015), arXiv:1505.02290.
