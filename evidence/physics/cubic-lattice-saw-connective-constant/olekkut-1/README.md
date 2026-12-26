# Certified enclosure for the simple cubic lattice SAW connective constant $\mu_3$

Problem: https://lefttosolve.com/physics/p/cubic-lattice-saw-connective-constant

## Claimed Result

We certify the rigorous two-sided rational enclosure
$$\mu_3 \in \left[\frac{463677}{100000},\; \frac{474753}{100000}\right] = [4.63677,\; 4.74753].$$
Specifically, `run.py` certifies from scratch (using only the Python standard library, with zero reliance on floating-point arithmetic in the proof):
- **Lower bound:** $\mu_3 \ge \frac{46367801}{10000000} = 4.6367801$, improving the published rigorous lower bound $\mu_3 \ge 4.572140$ (Hara, Slade & Sokal, *J. Stat. Phys.* 72 (1993) 479; erratum 78 (1995) 1187) by $+0.06464$ (closing 57.8% of the gap to the numerical estimate $\mu_3 \approx 4.68404$).
- **Upper bound:** $\mu_3 \le \frac{47475251}{10000000} = 4.7475251$, independently certifying the exact memory-12 finite-automaton bound (forbidding all loops of length $\le 12$, improving Alm 1993's $4.756$; the best published upper bound remains Pönitz & Tittmann 2000's $\mu_3 \le 4.7387$, so progress over the state of the art is on the lower bound) from the same transition graph.

The claimed interval `[4.63677, 4.74753]` rounds outward conservatively (by $\sim 10^{-5}$ below and $\sim 5 \times 10^{-6}$ above) to absorb any minor cross-platform floating-point variation in the untrusted witness-proposal heuristics; the exact verification inside `run.py` guarantees that its printed rational interval provably contains $\mu_3$. This contribution certifies a rigorous bound on $\mu_3$; the exact value of $\mu_3$ remains open.

---

## Mathematical Proof and Error Analysis

### 1. Turn-Weighted Non-Backtracking Walk and Exact 1D Green Function Reduction

Consider the turn-weighted non-backtracking Markov chain on directed edges of $\mathbb{Z}^3$ with exact rational transition weights
$$x = \frac{197}{997} \text{ (straight)}, \qquad y = \frac{200}{997} \text{ (90-degree turn)}, \qquad 0 \text{ (backtrack)},$$
which satisfies $x + 4y = 1$ exactly. For any $\lambda \in (0, 1)$, the total weight of all finite non-backtracking walks of length $n \ge 1$ starting from the origin is
$$\sum_{n=1}^{\infty} 6\lambda^n (x + 4y)^{n-1} = \frac{6\lambda}{1-\lambda} \xrightarrow{\lambda \uparrow 1^-} \infty.$$
The $6 \times 6$ Fourier transition matrix $T(k)$ ($k = (k_x, k_y, k_z) \in [-\pi, \pi]^3$) decomposes as a block-diagonal matrix plus a rank-1 perturbation:
$$T(k) = B(k) + y\,\mathbf{1}\,\mathbf{p}(k)^T, \qquad \mathbf{p}(k)_e = e^{i k \cdot e},$$
where $B(k)$ consists of three $2\times 2$ axis blocks $B^{(\alpha)}(\theta)$ ($\theta = k_\alpha$) with
$$\det(I - B^{(\alpha)}(\theta)) = \Delta(\theta) := c - b\cos\theta, \qquad c = 1 + x^2 - 2xy, \quad b = 2(x - y) = -\frac{6}{997}.$$
Since $c > |b|$, $\Delta(\theta) \in [\Delta_{\min}, \Delta_{\max}] \subset [0.9537, 0.9658]$ is strictly positive everywhere. By the Sherman–Morrison formula, for $k \neq 0$,
$$(I - T(k))^{-1} = D(k) + \frac{y\,u(k)\,w(k)^T}{h(k_x) + h(k_y) + h(k_z)},$$
where $D(k) = (I - B(k))^{-1}$ is block-diagonal, $u^{(\alpha)}(\theta) = \Delta(\theta)^{-1}(1 - xe^{-i\theta}, 1 - xe^{i\theta})^T$, $w^{(\alpha)}(\theta)^T = \Delta(\theta)^{-1}(e^{i\theta} - x, e^{-i\theta} - x)$, and (using $x + 4y = 1$)
$$h(\theta) = \frac{1}{3} - y\frac{2\cos\theta - 2x}{\Delta(\theta)} = \frac{\frac{1+x}{3}(1 - \cos\theta)}{\Delta(\theta)} \ge \alpha_{\min}\,\theta^2 \quad \forall \theta \in [0,\pi], \quad \alpha_{\min} = \frac{2(1+x)}{3\pi^2\Delta_{\max}}.$$
Therefore, by Schwinger's identity $\big(\sum_{\alpha=1}^3 h(k_\alpha)\big)^{-1} = \int_0^\infty \prod_{\alpha=1}^3 e^{-t h(k_\alpha)}\,dt$, every entry of the exact Green matrix $G(v; i, j) = \lim_{\lambda\uparrow 1^-} G_\lambda(v; i, j)$ splits into:
1. **Local term $D_0(v)$ (closed form):** Nonzero only when $i, j$ share an axis $\alpha$ and the other two coordinates of $v$ vanish. The exact Fourier integrals satisfy
   $$\frac{1}{\pi}\int_0^\pi \frac{\cos(m\theta)}{c - b\cos\theta}\,d\theta = \frac{\rho^{|m|}}{\sqrt{c^2 - b^2}}, \qquad \rho = \frac{b}{c + \sqrt{c^2 - b^2}},$$
   evaluated rigorously in `Decimal` interval arithmetic (`ROUND_FLOOR` / `ROUND_CEILING`, 30-digit precision).
2. **Schwinger 1D integral $y \int_0^\infty F^{(x)}(t) F^{(y)}(t) F^{(z)}(t)\,dt$:** Each 1D factor $F^{(\alpha)}(t)$ is an exact linear combination of $J_{m,k}(t) = \frac{1}{\pi}\int_0^\pi \frac{\cos(m\theta)}{\Delta(\theta)^k} e^{-t h(\theta)}\,d\theta$ for $k \in \{0, 1, 2\}$ and $0 \le m \le R + 2$ ($R = 9$).
   - **Inner $\theta$-integral:** Computed via the $2N$-point periodic midpoint rule on $[-\pi, \pi]$ (exploiting evenness), with analytic strip width $\sigma(t) = \min(\tfrac{1}{4}, t^{-1/2})$ and $N \ge \lceil 20/\sigma(t)\rceil$ so $2N\sigma \ge 40$. On $|\operatorname{Im} z| \le \sigma(t)$ we prove algebraically $\operatorname{Re}(h(z)) \ge -c_{\mathrm{re}} (\operatorname{Im} z)^2$ and $|\Delta(z)| \ge c - |b|\cosh(0.25) > 0.95$, yielding an explicit Poisson summation error bound $2M/(e^{40}-1)$. Terms with $\theta_j > 21/\sqrt{t}$ are bounded by $e^{-441\alpha_{\min}}/\Delta_{\min}^2$. All interval bounds are computed strictly outward in 30-digit `Decimal` directed-rounding arithmetic (`+`, `-`, `*`, `/` only, with `math.floor`/`math.ceil` for integer conversions, `Fraction`-verified `iv_sqrt`, and zero calls to `Decimal.exp()`): total inner error $\le 1.91 \times 10^{-16}$. All trigonometric values use Machin's alternating series for $\pi$, degree-36 alternating Taylor bounds for $\cos\theta$, and clamped $[-1, 1]$ interval Chebyshev recurrences; all exponentials use range-reduced degree-24 Taylor enclosures (`iv_exp`, remainder $\le 2/(4^{25}\cdot 25!)$) plus a certified $e^{-a} e^{-b/256} e^{-r}$ degree-6 alternating integer Taylor evaluator in the inner loop ($S_{\mathrm{work}}(1/256)^7/7! < 1$).
   - **Outer $t$-integral on $[0, 2^{30}]$:** Split into 31 dyadic panels $[0, 1], [1, 2], \dots, [2^{29}, 2^{30}]$ and evaluated with composite Simpson's rule. Since $|\frac{d^r}{dt^r} J_{m,k}(t)| \le \Delta_{\min}^{-k}\min\!\big(H_{\max}^r, (\frac{r}{\gamma e t})^r\big)\min\!\big(1, \frac{1}{2\sqrt{\pi\alpha_{\min}(1-\gamma)t}}\big)$ (with $\gamma = \frac{2r}{2r+1}$) is non-increasing in $t$, the Leibniz product rule gives an explicit uniform upper bound $M_4(a)$ on $|g^{(4)}(t)|$ over each panel $[a, b]$, and the composite Simpson error $\frac{(b-a)^5}{2880 n_S^4} M_4(a)$ is summed strictly upward in `Decimal(ROUND_CEILING)` (total $\le 8.59 \times 10^{-9}$).
   - **Infinite tail $[2^{30}, \infty)$:** Under $u = t^{-1/2} \in [0, 2^{-15}]$ and $\theta = u z$, the factor $u^3 \cdot 2u^{-3}$ cancels identically: $2y\int_0^{2^{-15}} \Psi^{(x)}(u)\Psi^{(y)}(u)\Psi^{(z)}(u)\,du$. For $z \in [0, 21]$, elementary bounds on $\cos(muz)$, $\Delta(uz)$, and $(1-\cos(uz))/u^2$ yield an exact closed-form Gaussian enclosure via $\frac{1}{\pi}\int_0^\infty e^{-Az^2}\,dz = \frac{1}{2\sqrt{\pi A}}$, with the $z > 21$ cutoff bounded by $\frac{e^{-441\alpha_{\min}}}{2\pi \cdot 21 \cdot \alpha_{\min} \Delta_{\min}^k}$.

We compute the 53 canonical triples $0 \le v_x \le v_y \le v_z$ with $v_x + v_y + v_z \le 9$, expand by $O_h$ symmetry to all 1,159 lattice vectors with $\|v\|_1 \le 9$ (rounded outward to integer fixed-point scale $S_G = 10^{12}$), and explicitly assert the exact lattice Green equation $G(v; i, j) - \sum_e T_{i,e} G(v - e; e, j) = \delta_{v,0}\delta_{i,j}$ on every entry with $\|v\|_1 \le 8$.

---

### 2. Last-Exit Loop-Erasure Decomposition and Hölder Bound

Every finite non-backtracking walk $\gamma$ decomposes uniquely via last-exit times $t_k = \max\{t : \gamma_t = \omega_k\}$ into a self-avoiding walk $\omega = (\omega_0, \dots, \omega_l)$ and closed non-backtracking loops $L_k = \gamma[t_{k-1}+1 .. t_k]$ at $\omega_k$ that avoid $\{\omega_0, \dots, \omega_{k-1}\}$. Because the Markov state upon entering $\omega_k$ is uniquely determined by $e_k = \omega_k - \omega_{k-1}$, the total weight $R(\omega; \lambda)$ of walks erasing to $\omega$ factors step-by-step:
$$R(\omega; \lambda) = F_0(\omega; \lambda) \left(\prod_{k=1}^{l-1} F_k(\omega_0, \dots, \omega_k; e_{k+1}; \lambda)\right) F_{\mathrm{end}}(\omega; \lambda),$$
where $F_k \le F(H_k, e_{k+1})$ for any subset $H_k \subseteq \{\omega_0 - \omega_k, \dots, \omega_{k-1} - \omega_k\}$ (by monotonicity in $\lambda \le 1$ and in the taboo set). By transience of the 3D walk, $F_0$, $F_1, \dots, F_8$, $F_{\mathrm{end}}$, and the total weight of all walks with erased length $l \le 9$ are uniformly bounded independent of $\lambda \in (0, 1)$. For any $q > 1$ (we use integer $q = 14$), Hölder's inequality gives for every $l \ge 10$:
$$\sum_{\omega \in \mathrm{SAW}_l} R(\omega; \lambda) \le C_0\, c_l^{1 - 1/q} \left(\sum_{\omega \in \mathrm{SAW}_l} \prod_{k=9}^{l-1} F(H_k, e_{k+1})^q\right)^{1/q}.$$

---

### 3. Selective Finite-Memory Automaton ($N = 91{,}518$ States)

We construct a deterministic $D_4$-symmetry-reduced finite automaton whose states are canonical histories $(d_0, \dots, d_{\ell-1})$ with $d_0 = +x$ and $\ell \in \{9, 10, 11\}$: all 9-step histories are retained, and a transition extends to $\ell = 10$ if $\|v_{10}\|_2^2 \le 6$ and to $\ell = 11$ if $\|v_{11}\|_2^2 \le 1$. Because trimming only discards older past vertices, every remembered vertex is a genuine past vertex of any SAW $\omega$ reaching that state, and every $l$-step SAW ($l \ge 10$) follows a valid $(l - 9)$-step path in the automaton (counting step multiplicities across all 5 non-backtracking directions). Moreover, every closed loop of length $\le 12$ is forbidden (at $\ell = 11$, closing a 12-loop requires $\|v_{11}\|_2^2 = 1$), and every pairwise vertex difference $v_b - v_a$ and offset $v_a$ in every state satisfies $\|v\|_1 \le 9 = R$.

---

### 4. Exact Integer Residual Certification of $F(S, e)$

For each canonical taboo vertex set $S$ (78,357 unique sets across the 91,518 states), let $E = \{(v, d) : v \in S,\; v - e_d \notin S\}$ be the boundary entrance states, $M = G(E, E)$, $b = G((0, +x), E)$, and $g^{(j)} = G(E, (0, j))$. Since $0 \notin S$, any walk from $(0, +x)$ hitting $S$ enters $S$ for the first time at a state in $E$, so avoiding $S$ is equivalent to avoiding $E$. By first-visit decomposition,
$$G_{\mathrm{avoid}\,S}((0, +x) \to (0, j)) = G(0; +x, j) - f^* \cdot g^{(j)}, \qquad f^* M = b.$$
Because $M = (I - \mathcal{R}_E)^{-1}$ where $\mathcal{R}_E \ge 0$ is the substochastic first-return matrix on $E$, every walk from $a \in E$ to $(0, j)$ decomposes uniquely at its first return to $E$ (if any), proving
$$0 \le \big((I - \mathcal{R}_E) g^{(j)}\big)_a \le g^{(j)}_a \qquad \forall a \in E,\; j \in \{0, \dots, 5\}.$$
Hence, for **any** non-negative integer witness vector $\tilde{f} \ge 0$ (proposed by untrusted float Gauss–Seidel) with true residual $r = b - \tilde{f} M \ge r^{\mathrm{lo}} := b^{\mathrm{lo}} - \tilde{f} M^{\mathrm{hi}}$,
$$G_{\mathrm{avoid}\,S}((0, +x) \to (0, j)) \le G^{\mathrm{hi}}(0; +x, j) - \sum_{a \in E} \tilde{f}_a g^{(j),\mathrm{lo}}_a + \sum_{a \in E} \max(-r^{\mathrm{lo}}_a, 0)\, g^{(j),\mathrm{hi}}_a.$$
This inequality is evaluated in 100% exact arbitrary-precision integer arithmetic. Since $(-1, 0, 0) \in S$, no non-empty loop avoiding $S$ can end with step $+x$ at $0$, so $G_{\mathrm{avoid}\,S}((0,+x)\to(0,+x)) = 1$ exactly (we also assert the residual bound is $\ge 1$). From $\overline{G}_{\mathrm{avoid}\,S}$, we obtain certified integer upper bounds $W_{\mathrm{int}}(u, e) \ge \overline{F}(u, e)^{14} \cdot S_Q$ ($S_Q = 10^{18}$).

---

### 5. Exact Integer Collatz–Wielandt Certification

Using untrusted float power iteration to propose positive integer witness vectors $v_{\mathrm{int}}, v_{u,\mathrm{int}} \in \mathbb{Z}_{>0}^N$, we compute in exact arbitrary-precision integer arithmetic:
1. **Lower bound:** $\Lambda = \max_u \frac{\sum_{e} W_{\mathrm{int}}(u, e)\,v_{\mathrm{int}}[\mathrm{adj}[u][e]]}{S_Q\,v_{\mathrm{int}}[u]} \in \mathbb{Q}_{>0}$. Because all 5 non-backtracking outgoing slots are summed with multiplicity, the map from $l$-step SAWs with a fixed 9-step prefix to $(l-9)$-step slot-paths in the automaton is injective, so induction gives $\sum_{\omega \in \mathrm{SAW}_l} \prod_{k=9}^{l-1} F(H_k, e_{k+1})^q \le C_1 \Lambda^{l-9}$. Since $\sum_{l \ge 1} \sum_{\omega \in \mathrm{SAW}_l} R(\omega; \lambda) \to \infty$ as $\lambda \uparrow 1^-$ (while the $l \le 9$ contribution stays bounded), $\sum_{l \ge 10} c_l^{1-1/q} \Lambda^{l/q}$ must diverge, forcing $\mu_3^{q-1} \Lambda \ge 1$. We assert in exact integer arithmetic that $\mathrm{lo}^{13} \cdot \Lambda_{\mathrm{num}} \le \Lambda_{\mathrm{den}}$ for $\mathrm{lo} = 46367801/10000000$.
2. **Upper bound:** $U = \max_u \frac{\sum_e v_{u,\mathrm{int}}[\mathrm{adj}[u][e]]}{v_{u,\mathrm{int}}[u]} \in \mathbb{Q}_{>0}$, giving $c_l \le C_2 U^{l-9}$ and $\mu_3 \le U \le 47475251/10000000$.

---

## Parameters and Runtime

- **Dependencies:** Python 3.12+ standard library only (`decimal`, `fractions`, `json`, `math`, `operator`, `sys`, `time`). No external libraries, no network access.
- **Parameters:** $x = 197/997$, $y = 200/997$, $q = 14$, $m_{\min} = 9$, squared-norm extension caps $(6, 1)$ ($N = 91{,}518$ states, $78{,}357$ unique canonical taboo sets), Green table radius $R = 9$, dyadic Simpson cutoff $T = 2^{30}$.
- **Measured local run (1 core, `python3 -I`):** ~105 seconds wall time (Green table ~14.3 s, automaton ~7.8 s, exact residual certification ~65.7 s, Collatz–Wielandt certification ~17.0 s), peak RSS ~145 MB (well within the 600 s and 2 GB sandbox limits).
