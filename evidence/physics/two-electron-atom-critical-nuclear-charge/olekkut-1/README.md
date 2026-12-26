# Certified two-sided enclosure for `two-electron-atom-critical-nuclear-charge`

Problem: https://lefttosolve.com/physics/p/two-electron-atom-critical-nuclear-charge

## Summary of Certified Result

Let
$$H_Z = -\frac{1}{2}\Delta_1 - \frac{1}{2}\Delta_2 - \frac{Z}{|\mathbf{r}_1|} - \frac{Z}{|\mathbf{r}_2|} + \frac{1}{|\mathbf{r}_1 - \mathbf{r}_2|}$$
on $L^2(\mathbb{R}^6)$ with form domain $H^1(\mathbb{R}^6)$ (atomic units, infinitely heavy nucleus), and let
$$Z_c = \inf\left\{Z > 0 : \inf\sigma(H_Z) < -\frac{Z^2}{2}\right\}.$$

`run.py` certifies, using **only exact integer and rational arithmetic** in the Python standard library (zero floating-point operations, zero external dependencies, runtime under 1 second), the two-sided enclosure
$$Z_c \in \left[\frac{5}{7},\; \frac{9110282787}{10^{10}}\right] \approx [0.7142857143,\; 0.9110282787].$$

Both endpoints strictly improve the catalogue baseline $[1/2, 0.9111]$:
- The lower bound $Z_c \ge 5/7 \approx 0.7142857$ improves Lieb's bound $Z_c \ge 1/2$ by $+3/14 \approx +0.2142857$ via an elementary 6D gradient-square completion with a 6-parameter rational vector field and a 20-box exact integer Bernstein proof (no index theorems or auxiliary spectral gap estimates).
- The upper bound $Z_c \le 0.9110282787$ improves $0.9111$ by $7.17 \times 10^{-5}$ (within $5.5 \times 10^{-8}$ of the numerical estimate $0.911028224077\ldots$) via an explicit 260-term correlated-exponential variational trial function evaluated in exact perimetric coordinates.

---

## 1. Proof of the Lower Bound $Z_c \ge 5/7$

### 1.1 Scaling and monotonicity in $Z$

For any $Z > 0$, apply the unitary dilation $(U_Z \psi)(\mathbf{r}_1, \mathbf{r}_2) = Z^3 \psi(Z\mathbf{r}_1, Z\mathbf{r}_2)$ on $L^2(\mathbb{R}^6)$:
$$U_Z^* \left(H_Z + \frac{Z^2}{2}\right) U_Z = Z^2 \left(h(\lambda) + \frac{1}{2}\right), \qquad \lambda = \frac{1}{Z},$$
where
$$h(\lambda) = -\frac{1}{2}\Delta_1 - \frac{1}{2}\Delta_2 - \frac{1}{r_1} - \frac{1}{r_2} + \frac{\lambda}{r_{12}}, \qquad r_1 = |\mathbf{r}_1|,\ r_2 = |\mathbf{r}_2|,\ r_{12} = |\mathbf{r}_1 - \mathbf{r}_2|.$$
Since $1/r_{12} > 0$, if $h(\lambda_0) + \frac{1}{2} \ge 0$ on $H^1(\mathbb{R}^6)$ for some $\lambda_0 > 0$, then for every $Z \in (0, 1/\lambda_0]$ we have $1/Z \ge \lambda_0$ and hence
$$h(1/Z) + \frac{1}{2} = \left(h(\lambda_0) + \frac{1}{2}\right) + \frac{1/Z - \lambda_0}{r_{12}} \ge 0,$$
so $\inf\sigma(H_Z) \ge -Z^2/2$ for all $Z \le 1/\lambda_0$, proving $Z_c \ge 1/\lambda_0$. We certify this at $\lambda_0 = 7/5$, yielding $Z_c \ge 5/7$.

### 1.2 Six-dimensional gradient-square completion on a form core

Let $\Sigma = \{(\mathbf{r}_1, \mathbf{r}_2) \in \mathbb{R}^6 : \mathbf{r}_1 = 0 \text{ or } \mathbf{r}_2 = 0 \text{ or } \mathbf{r}_1 = \mathbf{r}_2\}$, a union of three codimension-3 subspaces of $\mathbb{R}^6$.

**Density of $C_c^\infty(\mathbb{R}^6 \setminus \Sigma)$ in $H^1(\mathbb{R}^6)$.** Fix $\chi \in C^\infty([0,\infty))$ with $\chi(s) = 0$ for $s \le 1$, $\chi(s) = 1$ for $s \ge 2$, and $0 \le \chi \le 1$. For any $\psi \in C_c^\infty(\mathbb{R}^6)$, define $\psi_\varepsilon(\mathbf{r}_1, \mathbf{r}_2) = \chi(r_1/\varepsilon)\chi(r_2/\varepsilon)\chi(r_{12}/\varepsilon)\psi(\mathbf{r}_1, \mathbf{r}_2) \in C_c^\infty(\mathbb{R}^6 \setminus \Sigma)$. Because each singular set has codimension $3$,
$$\int_{\varepsilon \le r \le 2\varepsilon} \left|\nabla \chi(r/\varepsilon)\right|^2 d^3r \le \frac{\|\chi'\|_\infty^2}{\varepsilon^2} \cdot 4\pi \int_\varepsilon^{2\varepsilon} r^2\,dr = O(\varepsilon) \to 0 \quad (\varepsilon \to 0),$$
and similarly for $r_2$ and $r_{12}$ (via the linear change of variables $(\mathbf{r}_1 - \mathbf{r}_2, \mathbf{r}_2)$). Thus $\psi_\varepsilon \to \psi$ in $H^1(\mathbb{R}^6)$. By Hardy's inequality in $\mathbb{R}^3$, $1/r_1$, $1/r_2$, and $1/r_{12}$ are relatively form-bounded with respect to $-\Delta_1 - \Delta_2$, so $\langle \psi_\varepsilon, (h(\lambda_0) + \frac{1}{2})\psi_\varepsilon \rangle \to \langle \psi, (h(\lambda_0) + \frac{1}{2})\psi \rangle$. Since $C_c^\infty(\mathbb{R}^6)$ is a form core for $h(\lambda_0)$ on $H^1(\mathbb{R}^6)$, it suffices to prove $\langle \psi, (h(\lambda_0) + \frac{1}{2})\psi \rangle \ge 0$ for every $\psi \in C_c^\infty(\mathbb{R}^6 \setminus \Sigma)$.

**Vector-field identity.** Let $\mathbf{A}_1, \mathbf{A}_2 \in C^\infty(\mathbb{R}^6 \setminus \Sigma; \mathbb{R}^3)$ be real smooth vector fields. For any $\psi \in C_c^\infty(\mathbb{R}^6 \setminus \Sigma)$, expanding the non-negative integral and integrating by parts (with zero boundary terms because $\operatorname{supp}\psi \subset \mathbb{R}^6 \setminus \Sigma$ is compact) gives
$$0 \le \frac{1}{2} \int_{\mathbb{R}^6} \left(|\nabla_1 \psi + \mathbf{A}_1 \psi|^2 + |\nabla_2 \psi + \mathbf{A}_2 \psi|^2\right) d^3r_1\,d^3r_2 = \frac{1}{2} \int_{\mathbb{R}^6} \left(|\nabla_1\psi|^2 + |\nabla_2\psi|^2\right) d^3r_1\,d^3r_2 - \frac{1}{2} \int_{\mathbb{R}^6} \left(\nabla_1 \cdot \mathbf{A}_1 + \nabla_2 \cdot \mathbf{A}_2 - |\mathbf{A}_1|^2 - |\mathbf{A}_2|^2\right)|\psi|^2 d^3r_1\,d^3r_2.$$
Consequently,
$$\left\langle \psi, \left(h(\lambda_0) + \frac{1}{2}\right)\psi \right\rangle \ge \int_{\mathbb{R}^6} Q(\mathbf{r}_1, \mathbf{r}_2) |\psi(\mathbf{r}_1, \mathbf{r}_2)|^2\,d^3r_1\,d^3r_2,$$
where
$$Q = \frac{1}{2}\left(\nabla_1 \cdot \mathbf{A}_1 + \nabla_2 \cdot \mathbf{A}_2 - |\mathbf{A}_1|^2 - |\mathbf{A}_2|^2 + 1\right) - \frac{1}{r_1} - \frac{1}{r_2} + \frac{\lambda_0}{r_{12}}.$$

### 1.3 Explicit 6-parameter rational vector field

Set $u = r_{12}$, $\hat{\mathbf{r}}_1 = \mathbf{r}_1/r_1$, $\hat{\mathbf{r}}_2 = \mathbf{r}_2/r_2$, and $\hat{\mathbf{r}}_{12} = (\mathbf{r}_1 - \mathbf{r}_2)/u$. We choose
$$\mathbf{A}_1 = B_1(r_1, r_2)\hat{\mathbf{r}}_1 - f(u)\hat{\mathbf{r}}_{12}, \qquad \mathbf{A}_2 = B_2(r_1, r_2)\hat{\mathbf{r}}_2 + f(u)\hat{\mathbf{r}}_{12},$$
with the symmetric rational functions (all six parameters strictly positive rationals):
$$B_1(r_1, r_2) = 1 - \frac{q r_1^2}{D_1(r_1, r_2)}, \qquad D_1(r_1, r_2) = q r_1^2 + p r_1(r_2 + c) + (r_2 + c)^2,$$
$$B_2(r_1, r_2) = B_1(r_2, r_1), \qquad D_2(r_1, r_2) = D_1(r_2, r_1), \qquad f(u) = \frac{\alpha}{D_f(u)}, \qquad D_f(u) = 1 + \beta u + \gamma u^2.$$
For $\lambda_0 = 7/5$, we use
$$c = \frac{22}{25},\quad p = \frac{21}{10},\quad q = \frac{37}{20},\quad \alpha = \frac{2}{5},\quad \beta = \frac{2}{5},\quad \gamma = \frac{3}{20}.$$
Clearly $D_1 \ge c^2 > 0$, $D_2 \ge c^2 > 0$, and $D_f \ge 1 > 0$ everywhere on $\mathbb{R}^6 \setminus \Sigma$, so $\mathbf{A}_1, \mathbf{A}_2 \in C^\infty(\mathbb{R}^6 \setminus \Sigma; \mathbb{R}^3)$.

Direct differentiation in $\mathbb{R}^3$ ($\nabla_1 \cdot \hat{\mathbf{r}}_1 = 2/r_1$, $\nabla_1 \cdot \hat{\mathbf{r}}_{12} = 2/u$, $\nabla_2 \cdot \hat{\mathbf{r}}_{12} = -2/u$, $\nabla_1 u = \hat{\mathbf{r}}_{12}$, $\nabla_2 u = -\hat{\mathbf{r}}_{12}$) yields
$$\frac{1}{2}(\nabla_1 \cdot \mathbf{A}_1 + \nabla_2 \cdot \mathbf{A}_2) = \frac{B_1}{r_1} + \frac{B_2}{r_2} + \frac{1}{2}\left(\partial_{r_1} B_1 + \partial_{r_2} B_2\right) - \frac{2 f(u)}{u} - f'(u),$$
$$-\frac{1}{2}(|\mathbf{A}_1|^2 + |\mathbf{A}_2|^2) = -\frac{1}{2}(B_1^2 + B_2^2) - f(u)^2 + f(u)\left(B_1 (\hat{\mathbf{r}}_1 \cdot \hat{\mathbf{r}}_{12}) + B_2 (-\hat{\mathbf{r}}_2 \cdot \hat{\mathbf{r}}_{12})\right).$$
Using $\hat{\mathbf{r}}_1 \cdot \hat{\mathbf{r}}_{12} = \frac{r_1^2 + u^2 - r_2^2}{2 r_1 u}$ and $-\hat{\mathbf{r}}_2 \cdot \hat{\mathbf{r}}_{12} = \frac{r_2^2 + u^2 - r_1^2}{2 r_2 u}$, together with $\frac{B_1 - 1}{r_1} = -\frac{q r_1}{D_1}$ and $\partial_{r_1} B_1 = -\frac{q r_1(p r_1(r_2+c) + 2(r_2+c)^2)}{D_1^2}$, we obtain
$$Q(r_1, r_2, u) = -\frac{q r_1}{D_1} - \frac{q r_2}{D_2} + \frac{1}{2}\left(\partial_{r_1} B_1 + \partial_{r_2} B_2 + 1 - B_1^2 - B_2^2\right) + \frac{\lambda_0 - 2f(u)}{u} - f'(u) - f(u)^2 + f(u)\left(B_1 \frac{r_1^2 + u^2 - r_2^2}{2 r_1 u} + B_2 \frac{r_2^2 + u^2 - r_1^2}{2 r_2 u}\right).$$

### 1.4 Compactification and exact integer Bernstein certification

By symmetry $Q(r_1, r_2, u) = Q(r_2, r_1, u)$ and continuity on $\mathbb{R}^6 \setminus \Sigma$, it suffices to prove $Q(r_1, r_2, u) \ge 0$ on the open dense region $\Omega_+ = \{r_1 > r_2 > 0,\ |r_1 - r_2| < u < r_1 + r_2\}$. Introduce perimetric coordinates $x = r_2 + u - r_1$, $y = r_1 + u - r_2$, $z = r_1 + r_2 - u$, which satisfy $0 < x < y$ and $z > 0$ on $\Omega_+$, with $S = x + y + z = r_1 + r_2 + u > 0$. Parameterize $(x, y, z)$ bijectively by $(a, b, t) \in (0, 1)^3$ via
$$S = \frac{4t}{1 - t}, \qquad x = \frac{S}{2} ab, \qquad y = \frac{S}{2}(2a - ab), \qquad z = S(1 - a),$$
so that
$$r_1 = \frac{S}{2}\left(1 - \frac{ab}{2}\right), \qquad r_2 = \frac{S}{2}\left(1 - a + \frac{ab}{2}\right), \qquad u = \frac{S}{2} a.$$
Multiplying $Q$ by the strictly positive denominator $2 r_1 r_2 u D_1^2 D_2^2 D_f^2$ yields a polynomial $P_{\mathrm{tot}}(a, b, S)$ of degree $(15, 10)$ in $(a, b)$ and powers $S^2$ through $S^{15}$. Dividing by $S^2 > 0$ and multiplying by $(1 - t)^{13} > 0$ produces a polynomial $\widetilde{P}(a, b, t)$ of multidegree $(15, 10, 13)$ on $[0, 1]^3$ whose sign on $(0, 1)^3$ equals the sign of $Q$.

Because $S^k (1 - t)^{13 - k} = (4^k / \binom{13}{k}) B_k^{13}(t)$, `run.py` constructs the exact rational Bernstein tensor of $\widetilde{P}$ on $[0, 1]^3$, clears its common denominator to obtain an exact integer tensor, and applies exact integer De Casteljau midpoint subdivision (scaled by $2^n$ at each step so every operation is exact integer addition and bit-shift). Every leaf box has all $(16 \times 11 \times 14)$ Bernstein coefficients $\ge 0$. Because Bernstein basis functions are non-negative on $[0, 1]^3$, this rigorously certifies $\widetilde{P}(a, b, t) \ge 0$ on all of $[0, 1]^3$ (20 leaves, max depth 10, verified in ~0.2 s), hence $Q \ge 0$ on $\mathbb{R}^6 \setminus \Sigma$, hence $Z_c \ge 5/7$.

---

## 2. Proof of the Upper Bound $Z_c \le 9110282787 / 10^{10}$

### 2.1 Variational principle and form-domain membership

Consider a symmetric $S$-wave trial function built from $M = 260$ correlated exponential pairs:
$$\psi(\mathbf{r}_1, \mathbf{r}_2) = \sum_{k=1}^{M} c_k \phi_k(r_1, r_2, u), \qquad \phi_k(r_1, r_2, u) = e^{-a_k r_1 - b_k r_2 - c'_k u} + e^{-b_k r_1 - a_k r_2 - c'_k u},$$
where $a_k = \tilde{a}_k / D$, $b_k = \tilde{b}_k / D$, $c'_k = \tilde{c}_k / D$ with $D = 10{,}000$, integer exponent numerators $(\tilde{a}_k, \tilde{b}_k, \tilde{c}_k)$, and exact integer coefficients $c_k$.

In perimetric coordinates $(x, y, z) \in [0, \infty)^3$,
$$a_k r_1 + b_k r_2 + c'_k u = \frac{b_k + c'_k}{2} x + \frac{a_k + c'_k}{2} y + \frac{a_k + b_k}{2} z.$$
`run.py` checks explicitly that $\tilde{b}_k + \tilde{c}_k > 0$, $\tilde{a}_k + \tilde{c}_k > 0$, and $\tilde{a}_k + \tilde{b}_k > 0$ for every $k$. Letting $\mu_k = \frac{1}{2}\min(b_k+c'_k, a_k+c'_k, a_k+b_k) > 0$, we have $a_k r_1 + b_k r_2 + c'_k u \ge \mu_k (r_1 + r_2 + u) \ge \mu_k(r_1 + r_2)$, so each $\phi_k$ is globally Lipschitz, smooth away from $\Sigma$, and exponentially decaying together with its first partial derivatives. Hence $\psi \in H^1(\mathbb{R}^6) = Q(H_Z)$.

### 2.2 Exact closed-form perimetric matrix elements

For any $S$-wave integrand $F(r_1, r_2, u)$, the Jacobian from Cartesian $\mathbb{R}^6$ to $(r_1, r_2, u)$ is $8\pi^2 r_1 r_2 u$, and from $(r_1, r_2, u)$ to perimetric $(x, y, z) \in [0, \infty)^3$ is $1/4$, giving
$$\frac{1}{2\pi^2}\int_{\mathbb{R}^6} F(r_1, r_2, u)\,d^3r_1\,d^3r_2 = \int_0^\infty\!\!\int_0^\infty\!\!\int_0^\infty r_1 r_2 u\,F(r_1, r_2, u)\,dx\,dy\,dz.$$
For two single exponentials $f_1 = e^{-a_1 r_1 - b_1 r_2 - c_1 u}$ and $f_2 = e^{-a_2 r_1 - b_2 r_2 - c_2 u}$, set
$$\alpha = \frac{b_1 + b_2 + c_1 + c_2}{2} = \frac{\mathrm{AL}}{2D},\qquad \beta = \frac{a_1 + a_2 + c_1 + c_2}{2} = \frac{\mathrm{BE}}{2D},\qquad \gamma = \frac{a_1 + a_2 + b_1 + b_2}{2} = \frac{\mathrm{GA}}{2D},$$
with positive integers $\mathrm{AL}, \mathrm{BE}, \mathrm{GA}$. Using $\int_{[0,\infty)^3} x^p y^q z^s e^{-\alpha x - \beta y - \gamma z} dx\,dy\,dz = \frac{p!q!s!}{\alpha^{p+1}\beta^{q+1}\gamma^{s+1}}$ and expanding the Dirichlet-form inner product
$$\nabla_1 f_1 \cdot \nabla_1 f_2 + \nabla_2 f_1 \cdot \nabla_2 f_2 = \left[(a_1 a_2 + b_1 b_2 + 2c_1 c_2) + (a_1 c_2 + a_2 c_1)(\hat{\mathbf{r}}_1 \cdot \hat{\mathbf{r}}_{12}) + (b_1 c_2 + b_2 c_1)(-\hat{\mathbf{r}}_2 \cdot \hat{\mathbf{r}}_{12})\right] f_1 f_2$$
in perimetric monomials gives exact closed-form rational formulas with common denominator $\mathrm{AL}^3 \mathrm{BE}^3 \mathrm{GA}^3$:
- $s_{\mathrm{ov}} = \mathrm{BE}\,\mathrm{GA}^2 + \mathrm{AL}\,\mathrm{GA}^2 + \mathrm{BE}^2\mathrm{GA} + \mathrm{AL}\,\mathrm{BE}\,\mathrm{GA} + \mathrm{AL}^2\mathrm{GA} + \mathrm{BE}^2\mathrm{AL} + \mathrm{AL}^2\mathrm{BE}$,
- $s_{c1} = \mathrm{BE}\,\mathrm{GA}^2 + \mathrm{AL}\,\mathrm{GA}^2 - \mathrm{BE}^2\mathrm{GA} + \mathrm{AL}\,\mathrm{BE}\,\mathrm{GA} + \mathrm{AL}^2\mathrm{GA} - \mathrm{BE}^2\mathrm{AL} + \mathrm{AL}^2\mathrm{BE}$,
- $s_{c2} = \mathrm{BE}\,\mathrm{GA}^2 + \mathrm{AL}\,\mathrm{GA}^2 + \mathrm{BE}^2\mathrm{GA} + \mathrm{AL}\,\mathrm{BE}\,\mathrm{GA} - \mathrm{AL}^2\mathrm{GA} + \mathrm{BE}^2\mathrm{AL} - \mathrm{AL}^2\mathrm{BE}$,
- $T_s = (\tilde{a}_1\tilde{a}_2 + \tilde{b}_1\tilde{b}_2 + 2\tilde{c}_1\tilde{c}_2)s_{\mathrm{ov}} + (\tilde{a}_1\tilde{c}_2 + \tilde{a}_2\tilde{c}_1)s_{c1} + (\tilde{b}_1\tilde{c}_2 + \tilde{b}_2\tilde{c}_1)s_{c2}$,
- $V_{r_1,s} = D\bigl(2\mathrm{BE}^2\mathrm{GA}^2 + \mathrm{AL}\,\mathrm{BE}\,\mathrm{GA}(\mathrm{AL} + \mathrm{BE} + \mathrm{GA})\bigr)$, with $V_{r_2,s}$ ($\mathrm{AL}\leftrightarrow\mathrm{BE}$) and $V_{u,s}$ ($\mathrm{BE}\leftrightarrow\mathrm{GA}$),

satisfying, for $Z = Z_n / Z_d$,
$$\frac{\langle f_1 | H_Z + \frac{Z^2}{2} | f_2 \rangle}{16\pi^2 D^4} = \frac{Z_d^2(T_s + V_{u,s}) - Z_n Z_d(V_{r_1,s} + V_{r_2,s}) + Z_n^2 D^2 s_{\mathrm{ov}}}{Z_d^2\,\mathrm{AL}^3\,\mathrm{BE}^3\,\mathrm{GA}^3} =: \frac{N}{K}.$$
By exchange symmetry $\mathbf{r}_1 \leftrightarrow \mathbf{r}_2$,
$$\frac{\langle \psi | H_Z + \frac{Z^2}{2} | \psi \rangle}{32\pi^2 D^4} = \sum_{1 \le i \le j \le M} w_{ij}\left(\frac{N_1(i,j)}{K_1(i,j)} + \frac{N_2(i,j)}{K_2(i,j)}\right),$$
where $w_{ii} = c_i^2$, $w_{ij} = 2 c_i c_j$ ($i < j$), and $(N_1, K_1), (N_2, K_2)$ correspond to the direct and exchanged pairs.

### 2.3 Exact integer ceiling certification

Fix the integer scale $M_{\mathrm{ceil}} = 10^{25}$. For every rational term $w_{ij} N / K$ with $K > 0$, Python's exact integer floor division satisfies
$$-\left((-M_{\mathrm{ceil}} w_{ij} N) \mathbin{//} K\right) = \left\lceil \frac{M_{\mathrm{ceil}} w_{ij} N}{K} \right\rceil \ge \frac{M_{\mathrm{ceil}} w_{ij} N}{K}.$$
Summing these exact integer upper bounds over all $260 \times 261 / 2 = 33{,}930$ unordered pairs (67,860 exact integer divisions) gives a strictly negative integer at $Z = 9110282787 / 10^{10}$ (and `run.py` likewise certifies a strictly positive lower bound on $\langle \psi | \psi \rangle$). Therefore
$$\frac{\langle \psi | H_Z | \psi \rangle}{\langle \psi | \psi \rangle} < -\frac{Z^2}{2},$$
so by the Rayleigh-Ritz variational principle $\inf\sigma(H_Z) < -Z^2/2$, certifying $Z_c \le 9110282787 / 10^{10}$.

---

## 3. Error Analysis and Execution

- **No floating-point trust:** Neither bound uses `float` or `Decimal`. Every arithmetic operation in `run.py` is exact arbitrary-precision Python `int` or `fractions.Fraction`.
- **Lower-bound soundness:** Exact algebraic construction of $\widetilde{P}(a, b, t)$ in `Fraction`, cleared to integers, followed by exact integer De Casteljau subdivision (`2^n`-scaled). Every leaf box covering $[0, 1]^3$ is checked to have all Bernstein coefficients $\ge 0$.
- **Upper-bound soundness:** Exact closed-form rational matrix elements in perimetric coordinates, bounded above term-by-term with exact integer ceiling division, with explicit checks of form-domain decay ($\mathrm{AL}, \mathrm{BE}, \mathrm{GA} > 0$) and strictly positive norm $\langle \psi | \psi \rangle > 0$.
- **Resources:** Pure Python 3.12+ standard library (`fractions`, `json`, `math`, `sys`), runs in `< 1 s` on one core using `< 30 MB` RAM.

## References

- E. H. Lieb, *Bound on the maximum negative ionization of atoms and molecules*, Phys. Rev. A **29**, 3018 (1984).
- V. I. Korobov, *Coulomb three-body bound-state problem: Variational calculations of nonrelativistic energies*, Phys. Rev. A **61**, 064503 (2000).
- C. S. Estienne, M. Busuttil, A. Moini, and G. W. F. Drake, *Critical nuclear charge for two-electron atoms*, Phys. Rev. Lett. **112**, 173001 (2014).
