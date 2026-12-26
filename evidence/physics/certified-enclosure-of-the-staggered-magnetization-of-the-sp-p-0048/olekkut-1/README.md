# Certified Upper Bound on the Staggered Magnetization of the 2D Spin-1/2 Square-Lattice Heisenberg Antiferromagnet

## Claimed Enclosure

$$\underline{\mu} \ge 0, \qquad \overline{\mu} \le \frac{16420833}{250000000} = 0.065683332 < \frac{1}{12} \approx 0.083333333$$

Equivalently, $\limsup_{L \to \infty} \sqrt{3\mu_L} \le 0.443903138 < \frac{1}{2}$, improving the trivial upper bound $\overline{\mu} \le 1/12$ by more than $21\%$. The lower endpoint $0$ is the trivial nonnegativity bound $\mu_L = \langle \Omega_L, M_L^2 \Omega_L \rangle / L^4 \ge 0$ (permitted for a one-sided upper claim). No claim is made about the exact value of $\mu$ or existence of the limit beyond this certified enclosure.

`run.py` uses only the Python standard library (`json`, `math`, `fractions`), runs in under $0.3$ seconds on one core, and checks every inequality in exact Python integer or `Fraction` arithmetic.

---

## Proof of the Reduction to Finite Exact Computations

Let $L \ge 4$ be even, $\Lambda_L = (\mathbb{Z}/L\mathbb{Z})^2$, $N = L^2$, and
$$H_L = \sum_{x \in \Lambda_L} \sum_{i=1}^2 \mathbf{S}_x \cdot \mathbf{S}_{x+e_i}, \qquad \mathbf{S}_x = \tfrac{1}{2}\boldsymbol{\sigma}_x.$$
By the Lieb–Mattis theorem, $H_L$ has a unique ground state $\Omega_L$ with eigenvalue $E_0(L) = N e_L$, and $\Omega_L$ is a global $SU(2)$ spin singlet ($\mathbf{S}_{\mathrm{tot}} \Omega_L = 0$). By global $SU(2)$ invariance of $H_L$ and $\Omega_L$,
$$\mu_L = \frac{\langle \Omega_L, (M_L^1)^2 \Omega_L \rangle}{N^2} = \frac{\langle \Omega_L, (M_L^3)^2 \Omega_L \rangle}{N^2}, \qquad M_L^3 := \sum_{x \in \Lambda_L} (-1)^{x_1+x_2} S_x^3.$$
Let $e_{\min, L}(h) := \frac{1}{N} \lambda_{\min}(H_L - h M_L^3)$ for $h > 0$.

### Theorem 1 (Staggered-Field Variational Bound on $\overline{\mu}$)

**Statement.** Suppose $h > 0$ and there exist constants $e_{\mathrm{var}}, e_{\mathrm{lb}}(h) \in \mathbb{R}$ such that for every even $L \ge 6$,
$$e_L \le e_{\mathrm{var}} \qquad \text{and} \qquad e_{\min, L}(h) \ge e_{\mathrm{lb}}(h).$$
Then
$$\overline{\mu} = \limsup_{L \to \infty} \mu_L \le \frac{1}{3} \left( \frac{e_{\mathrm{var}} - e_{\mathrm{lb}}(h)}{h} \right)^2.$$

**Proof.** Fix an even $L \ge 6$ and partition $\Lambda_L = A \sqcup B$ into the even and odd sublattices, $|A| = |B| = N/2$ (even). Define $\mathbf{S}_A = \sum_{x \in A} \mathbf{S}_x$ and $\mathbf{S}_B = \sum_{x \in B} \mathbf{S}_x$. Then $[\mathbf{S}_A, \mathbf{S}_B] = 0$, $\mathbf{S}_{\mathrm{tot}} = \mathbf{S}_A + \mathbf{S}_B$, and $M_L^3 = S_A^3 - S_B^3$.

1. **Exact spectral distribution of $M_L^3$ in $\Omega_L$.**
   Because $\mathbf{S}_{\mathrm{tot}} \Omega_L = 0$ and $[\mathbf{S}_A, \mathbf{S}_B] = 0$, we have $(\mathbf{S}_A^2 - \mathbf{S}_B^2)\Omega_L = (\mathbf{S}_A - \mathbf{S}_B)\cdot\mathbf{S}_{\mathrm{tot}} \Omega_L = 0$. Decompose $\mathcal{H}_A = \bigoplus_{J=0}^{N/4} \bigoplus_{\alpha} V_{A,J,\alpha}$ and $\mathcal{H}_B = \bigoplus_{J=0}^{N/4} \bigoplus_{\gamma} V_{B,J,\gamma}$ into irreducible spin-$J$ representations of $SU(2)$. Each tensor product $V_{A,J,\alpha} \otimes V_{B,J,\gamma}$ contains a unique (up to phase) normalized singlet vector:
   $$|J; \alpha, \gamma; 0\rangle = \frac{1}{\sqrt{2J+1}} \sum_{m=-J}^{J} (-1)^{J-m} |J, m; \alpha\rangle_A \otimes |J, -m; \gamma\rangle_B.$$
   Hence $\Omega_L = \sum_{J,\alpha,\gamma} c_{J,\alpha,\gamma} |J; \alpha, \gamma; 0\rangle$ with weights $p_J := \sum_{\alpha,\gamma} |c_{J,\alpha,\gamma}|^2$ satisfying $\sum_{J=0}^{N/4} p_J = 1$. Since $M_L^3 = S_A^3 - S_B^3$ preserves every $(J, \alpha, \gamma)$ block and acts on $|J, m; \alpha\rangle_A \otimes |J, -m; \gamma\rangle_B$ with eigenvalue $2m$, for every function $f : \mathbb{R} \to \mathbb{R}$ we have
   $$\langle \Omega_L, f(M_L^3) \Omega_L \rangle = \sum_{J=0}^{N/4} p_J \frac{1}{2J+1} \sum_{m=-J}^{J} f(2m).$$
   Taking $f(t) = t^2$ gives
   $$N^2 \mu_L = \sum_{J=0}^{N/4} p_J \frac{4}{3} J(J+1) \implies \sum_{J=0}^{N/4} p_J (2J+1)^2 = \sum_{J=0}^{N/4} p_J (4J(J+1) + 1) = 3 N^2 \mu_L + 1.$$
   Taking $f(t) = e^{2\beta t}$ for $\beta > 0$ and summing the geometric progression gives
   $$Z(\beta) := \langle \Omega_L, e^{2\beta M_L^3} \Omega_L \rangle = \sum_{J=0}^{N/4} p_J \frac{\sinh(2\beta(2J+1))}{(2J+1)\sinh(2\beta)} = \frac{2\beta}{\sinh(2\beta)} \sum_{J=0}^{N/4} p_J \, g((2J+1)^2),$$
   where $g(y) := \sum_{k=0}^{\infty} \frac{(2\beta)^{2k}}{(2k+1)!} y^k$ equals $\frac{\sinh(2\beta\sqrt{y})}{2\beta\sqrt{y}}$ for $y > 0$. Since every term for $k \ge 2$ has positive coefficient, $g''(y) > 0$ on $[0, \infty)$, so $g$ is convex. By Jensen's inequality,
   $$Z(\beta) \ge \frac{2\beta}{\sinh(2\beta)} \, g(3 N^2 \mu_L + 1) = \frac{2\beta}{\sinh(2\beta)} \frac{\sinh\!\left(2\beta\sqrt{3 N^2 \mu_L + 1}\right)}{2\beta\sqrt{3 N^2 \mu_L + 1}}.$$

2. **Exact tilted energy identity.**
   For $\beta > 0$, set $F := e^{\beta M_L^3}$ and define the normalized state $|\Phi_\beta\rangle := F |\Omega_L\rangle / \sqrt{Z(\beta)}$. Write $H_L = H_z + H_{xy}$, where $H_z = \sum_{\langle x,y\rangle} S_x^3 S_y^3$ and $H_{xy} = \sum_{\langle x,y\rangle} \frac{1}{2}(S_x^+ S_y^- + S_x^- S_y^+)$ with $x \in A, y \in B$ on each of the $2N$ bonds. Because $[M_L^3, H_z] = 0$, $[M_L^3, S_x^+ S_y^-] = 2 S_x^+ S_y^-$, and $[M_L^3, S_x^- S_y^+] = -2 S_x^- S_y^+$, we have
   $$F H_L F^{-1} + F^{-1} H_L F - 2 H_L = (e^{2\beta} + e^{-2\beta} - 2) H_{xy} = 4 \sinh^2(\beta) H_{xy}.$$
   Multiplying on left and right by $F$ gives $F^2 H_L + H_L F^2 - 2 F H_L F = 4 \sinh^2(\beta) F H_{xy} F$. Taking expectation in $\Omega_L$ (using $H_L \Omega_L = E_0(L) \Omega_L$) and dividing by $-2 Z(\beta)$ yields the exact identity
   $$\langle \Phi_\beta, (H_L - E_0(L)) \Phi_\beta \rangle = -2 \sinh^2(\beta) \langle \Phi_\beta, H_{xy} \Phi_\beta \rangle.$$
   Each bond term $\frac{1}{2}(S_x^+ S_y^- + S_x^- S_y^+)$ has eigenvalues $\{\pm \tfrac{1}{2}, 0, 0\}$, so $\|H_{xy}\| \le 2N \cdot \frac{1}{2} = N$. Hence
   $$\frac{1}{N} \langle \Phi_\beta, H_L \Phi_\beta \rangle \le e_L + 2 \sinh^2(\beta).$$

3. **Variational bound and thermodynamic limit.**
   Since $\frac{d}{d\beta} \log Z(\beta) = 2 \langle \Phi_\beta, M_L^3 \Phi_\beta \rangle$, applying the variational principle for $H_L - h M_L^3$ to $|\Phi_\beta\rangle$ gives, for every $\beta > 0$,
   $$e_{\min, L}(h) \le \frac{1}{N} \langle \Phi_\beta, (H_L - h M_L^3) \Phi_\beta \rangle \le e_L + 2 \sinh^2(\beta) - \frac{h}{2N} \frac{d}{d\beta} \log Z(\beta).$$
   Integrating over $\beta \in [0, \beta_0]$ (using $Z(0) = 1$) and dividing by $h \beta_0 > 0$:
   $$\frac{1}{2 N \beta_0} \log Z(\beta_0) \le \frac{e_L - e_{\min, L}(h)}{h} + \frac{2}{h \beta_0} \int_0^{\beta_0} \sinh^2(\beta)\, d\beta \le \frac{e_{\mathrm{var}} - e_{\mathrm{lb}}(h)}{h} + \frac{2 \sinh^2(\beta_0)}{h}.$$
   Set $\beta_0 = L^{-1}$ (so $\beta_0 \to 0$ and $N \beta_0 = L \to \infty$). If $\overline{\mu} = 0$, the claimed bound holds trivially; otherwise choose an even subsequence $L_k \to \infty$ with $\mu_{L_k} \to \overline{\mu} > 0$, and let $r_k := \sqrt{3\mu_{L_k} + L_k^{-4}} \ge \sqrt{3\mu_{L_k}}$. Then $2 L_k r_k \to \infty$, and our Jensen bound gives
   $$\frac{1}{2 L_k} \log Z(L_k^{-1}) \ge \frac{1}{2 L_k} \log \left(\frac{2/L_k}{\sinh(2/L_k)} \cdot \frac{\sinh(2 L_k r_k)}{2 L_k r_k}\right) \xrightarrow{k \to \infty} \sqrt{3\overline{\mu}},$$
   while the error term $2 \sinh^2(L_k^{-1})/h \to 0$. Thus $\sqrt{3\overline{\mu}} \le (e_{\mathrm{var}} - e_{\mathrm{lb}}(h))/h$, proving Theorem 1. $\square$

---

### Theorem 2 (Exact Variational Upper Bound $e_L \le e_{\mathrm{var}}$ for All Even $L \ge 6$)

Tile $\Lambda_L$ ($L \ge 6$ even) by $L^2/4$ disjoint even $2 \times 2$ plaquettes $p_{2x, 2y} = \{(2x,2y), (2x+1,2y), (2x,2y+1), (2x+1,2y+1)\}$ and $L^2/4$ disjoint shifted (odd) $2 \times 2$ plaquettes $q_{2x+1,2y+1} = \{(2x+1,2y+1), (2x+2,2y+1), (2x+1,2y+2), (2x+2,2y+2)\}$ (indices modulo $L$). Every bond of $\Lambda_L$ belongs to a unique even or odd plaquette ($4 \cdot L^2/4 + 4 \cdot L^2/4 = 2L^2$ bonds).

Define the normalized trial state
$$|\Psi_L\rangle = \left(\bigotimes_{q \text{ odd}} V_q\right) \left(\bigotimes_{p \text{ even}} |\psi_p\rangle\right),$$
where:
- $|\psi_p\rangle$ is a normalized $S_z = 0$ state on 4 spins (with integer unnormalized amplitudes $a = 9508$ on $|1001\rangle$, $c = 663$ on $|0110\rangle$, and $b = -1513$ on $|0011\rangle, |0101\rangle, |1010\rangle, |1100\rangle$, divided by $\sqrt{a^2 + 4b^2 + c^2}$).
- $V_q = (I - K)(I + K)^{-1}$ is the Cayley transform of an explicit $16 \times 16$ skew-symmetric rational matrix $K$ (`K_UPPER` over `K_DENOM = 10000`). `run.py` computes $V_q$ by exact `Fraction` Gauss–Jordan elimination and asserts $V_q^T V_q = I_{16}$ identically, certifying exact unitarity.

For every even $L \ge 6$:
1. **Odd-plaquette bonds:** The 4 sites of an odd plaquette $q$ belong to 4 distinct even plaquettes (since $2x \not\equiv 2x+2 \pmod L$ and $2y \not\equiv 2y+2 \pmod L$ for $L \ge 4$). Hence the reduced density matrix of $\bigotimes_p |\psi_p\rangle$ on $q$ is $\rho_A \otimes \rho_B \otimes \rho_B \otimes \rho_A$, where $\rho_A, \rho_B$ are exact rational diagonal single-site reduced density matrices of $|\psi_p\rangle$ (verified diagonal in `run.py`).
2. **Even-plaquette bonds:** Each bond $e$ of an even plaquette $p$ connects two adjacent odd plaquettes $q_1, q_2$ whose 8 sites belong to 6 **pairwise distinct** even plaquettes whenever $L \ge 6$ (since $-2, 0, 2 \pmod L$ are pairwise distinct for $L \ge 6$). Two of those even plaquettes share 2 sites each with $q_1 \cup q_2$ (contributing exact rational $4 \times 4$ two-site reduced density matrices $\rho_2$ of $|\psi_p\rangle$), while the other four share 1 site each (contributing $\rho_A$ or $\rho_B$).

Thus $\langle \Psi_L, H_L \Psi_L \rangle / L^2$ is independent of $L$ for all even $L \ge 6$ and equals the exact rational average of all 4 odd-bond energies and all 4 even-bond energies (`top`, `bot`, `right`, `left`), which `run.py` evaluates in exact `Fraction` arithmetic:
$$e_L \le e_{\mathrm{var}} \approx -0.659107332850 \qquad (\text{exact for all even } L \ge 6).$$

---

### Theorem 3 (Telescoping $3 \times 3$ Cluster Lower Bound $e_{\min, L}(17/20) \ge -1.036425$ for All Even $L \ge 4$)

Fix $h = 17/20 = 0.85$. On the $3 \times 3$ cluster $\{0,1,2\}^2$ (indexed $u = 3y + x$, center site $4 = (1,1)$), define:
$$H_{3\times 3}^{\mathrm{base}}(h) = \frac{1}{2}\Big(\mathbf{S}_3\cdot\mathbf{S}_4 + \mathbf{S}_4\cdot\mathbf{S}_5 + \mathbf{S}_1\cdot\mathbf{S}_4 + \mathbf{S}_4\cdot\mathbf{S}_7\Big) - h S_4^3,$$
and let $A$ be the explicit $64 \times 64$ real symmetric, $S_z$-conserving rational matrix on 6 spins (with denominator $Q = 10^6$) reconstructed from `A_PARAMS_Q1E6`. Let $U_{\mathrm{flip}} = \bigotimes_z \sigma_z^x$ be the global spin flip (which preserves $\mathbf{S}_u \cdot \mathbf{S}_v$, flips $S_u^3 \mapsto -S_u^3$, and preserves $S_z$-conservation of $A$). Define on the $3 \times 3$ cluster:
$$H_{3\times 3}^{\mathrm{cert}}(h) := H_{3\times 3}^{\mathrm{base}}(h) + \big(A_{\mathrm{Bot}} - (U_{\mathrm{flip}} A U_{\mathrm{flip}})_{\mathrm{Top}}\big) + \big(A_{\mathrm{Left}} - (U_{\mathrm{flip}} A U_{\mathrm{flip}})_{\mathrm{Right}}\big),$$
where $\mathrm{Top} = \mathrm{Bot} + e_2$ and $\mathrm{Right} = \mathrm{Left} + e_1$ (verified explicitly in `run.py`).

For any even $L \ge 4$, the $3 \times 3$ cluster embeds injectively in $\Lambda_L$, and the parity $(-1)^{x_1+x_2}$ is well-defined on $(\mathbb{Z}/L\mathbb{Z})^2$. Define the unitary conjugation $P_x(\cdot) := U_{\mathrm{flip}}^{x_1+x_2} T_x(\cdot) U_{\mathrm{flip}}^{x_1+x_2}$. Summing $P_x(H_{3\times 3}^{\mathrm{cert}}(h))$ over all $x \in \Lambda_L$:
- $P_x(H_{3\times 3}^{\mathrm{base}}(h))$ sums to $H_L - h M_L^3$ (each horizontal bond and vertical bond appears twice with weight $1/2$; site $(1,1)$ has $(-1)^{x_1+x_2} = (-1)^{(x_1+1)+(x_2+1)}$).
- $\sum_x P_x((U_{\mathrm{flip}} A U_{\mathrm{flip}})_{\mathrm{Top}}) = \sum_x U_{\mathrm{flip}}^{x_1+x_2+1} T_{x+e_2}(A_{\mathrm{Bot}}) U_{\mathrm{flip}}^{x_1+x_2+1} = \sum_y P_y(A_{\mathrm{Bot}})$, so the vertical telescoping pair cancels identically.
- Similarly, substituting $y = x + e_1$, the horizontal telescoping pair cancels identically.

Hence, for every even $L \ge 4$,
$$H_L - h M_L^3 = \sum_{x \in \Lambda_L} P_x\!\left(H_{3\times 3}^{\mathrm{cert}}(h)\right).$$
Therefore, if $H_{3\times 3}^{\mathrm{cert}}(h) - \lambda_0 I_{512} \succeq 0$, then $P_x(H_{3\times 3}^{\mathrm{cert}}(h)) \succeq \lambda_0 I$ for every $x$, so $e_{\min, L}(h) \ge \lambda_0$ for all even $L \ge 4$.

---

## Exact Verification and Error Analysis in `run.py`

1. **Exactness of $e_{\mathrm{var}}$:** Every step of `exact_variational_energy()` uses exact `fractions.Fraction` arithmetic (no floating point). It explicitly checks skew-symmetry of $K$, exact orthogonality $V^T V = I_{16}$, exact diagonality and unit trace of all four single-site RDMs of $|\psi_p\rangle$, and sums all 4 odd-bond and all 4 even-bond energies.
2. **Exact integer PSD certification of $H_{3\times 3}^{\mathrm{cert}}(17/20) - \lambda_0 I_{512} \succeq 0$:**
   - `run.py` verifies exact symmetry and $S_z$-conservation of the reconstructed $64 \times 64$ integer matrix $Q A$ ($Q = 10^6$). Because $H_{3\times 3}^{\mathrm{base}}(h)$, $A$, and $U_{\mathrm{flip}} A U_{\mathrm{flip}}$ all conserve total $S_z$, the $512 \times 512$ matrix $M := Q(H_{3\times 3}^{\mathrm{cert}}(17/20) - \lambda_0 I_{512})$ with $\lambda_0 = -1036425 / 10^6$ is strictly block-diagonal across the 10 $S_z$ sectors ($k = 0, \ldots, 9$, dimensions $1, 9, 36, 84, 126, 126, 84, 36, 9, 1$, sum $= 512$), with exact integer entries ($Q = 10^6$ is divisible by $8$ and $40$).
   - For each block $M^{(k)}$, `certify_psd_integer_cholesky()` uses floating-point Cholesky strictly as an **untrusted oracle** on $M^{(k)} - 1.5 I$ and rounds the lower-triangular factor to an exact integer matrix $L$ at scale $S = 10^7$.
   - It then computes the exact symmetric integer residual $R := S^2 M^{(k)} - L L^T$ in arbitrary-precision Python `int` arithmetic and verifies exact diagonal dominance $R_{ii} \ge \sum_{j \ne i} |R_{ij}|$ for every row $i$ (passing with slack $> 1.49 \times 10^{14}$ on every multi-dimensional block, and $M^{(k)} > 1.3 \times 10^6$ on both $1\times 1$ blocks).
   - By Gershgorin's theorem (equivalently $v^T R v = \sum_i (R_{ii} - \sum_{j \ne i}|R_{ij}|) v_i^2 + \sum_{i < j} |R_{ij}|(v_i + \operatorname{sgn}(R_{ij}) v_j)^2 \ge 0$), $R \succeq 0$, so $S^2 M^{(k)} = L L^T + R \succeq 0$ and thus $M^{(k)} \succeq 0$.
3. **Final rounding:** From exact `Fraction` values $e_{\mathrm{var}}$, $e_{\mathrm{lb}} = -1036425/10^6$, and $h = 17/20$, `run.py` computes the exact rational $\mu_{\mathrm{ub}} = \frac{1}{3}((e_{\mathrm{var}} - e_{\mathrm{lb}})/h)^2$, rounds strictly upward via integer ceiling to denominator $10^9$ (`16420833/250000000 = 0.065683332`), asserts `hi >= mu_ub` and `hi < 1/12`, and prints `{"interval": ["0", "16420833/250000000"]}`.

---

## Independent Verification Performed During Development

- The telescoping identity $\sum_{x \in \Lambda_4} P_x(H_{3\times 3}^{\mathrm{cert}}) = H_4 - \frac{17}{20} M_4^3$ was verified identically (zero integer discrepancy) on 24 computational basis states of the $4 \times 4$ torus.
- The tilted energy identity and Jensen bound of Theorem 1 were verified numerically to $< 10^{-14}$ on the exact singlet ground state of the $2 \times 4$ torus.
- All 4 even-bond energies (`top`, `bot`, `right`, `left`) of Theorem 2 were cross-checked against direct 12-qubit lightcone state-vector simulations (agreement to $2.22 \times 10^{-16}$).

## References

- E. Lieb and D. Mattis, *Ordering energy levels of interacting spin systems*, J. Math. Phys. 3, 749–751 (1962).
- P. W. Anderson, *Limits on the energy of the antiferromagnetic ground state*, Phys. Rev. 83, 1260 (1951).
- Problem statement and context: https://lefttosolve.com/physics/p/certified-enclosure-of-the-staggered-magnetization-of-the-sp-p-0048
