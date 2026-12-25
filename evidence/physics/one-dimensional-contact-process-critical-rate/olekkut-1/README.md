# Certified Rigorous Enclosure for the 1D Contact Process Critical Rate

Problem: `one-dimensional-contact-process-critical-rate` ([problem page](https://lefttosolve.com/physics/p/one-dimensional-contact-process-critical-rate))

## Result and Scope

`run.py` verifies in 100% exact arbitrary-precision integer and rational arithmetic a rigorous lower bound on the critical infection rate $\lambda_c$ of the basic one-dimensional nearest-neighbour contact process on $\mathbb{Z}$ (recovery rate $1$, infection rate $\lambda$ to each of the two nearest neighbours), yielding the certified rational enclosure

$$\lambda_c \in \left[\frac{79}{50},\ \frac{971}{500}\right] = [1.58,\ 1.942].$$

- **Lower bound (certified directly by `run.py`):** $\lambda_c \ge \lambda_0 = 79/50 = 1.58$, strictly improving the published rigorous lower bound $1.5517$ (Sudbury, *J. Appl. Probab.* 38, 2001) by $+0.0283$.
- **Upper bound (published literature):** $\lambda_c \le 971/500 = 1.942$ (Liggett, *Improved upper bounds for the contact process critical value*, *Ann. Probab.* 23, 1995, pp. 697–723), cited as permitted for one-sided improvements by the problem specification.
- **Scope note:** This contribution establishes a rigorous certified enclosure containing $\lambda_c$. It does **not** resolve the exact value of $\lambda_c$ (which remains open; numerical estimates give $\lambda_c \approx 1.6489\text{--}1.6491$).

---

## 1. Model, Graphical Representation, and Half-Line Reduction

Let $(A_t^C)_{t \ge 0}$ be the basic contact process on $\mathbb{Z}$ started from $A_0^C = C \subseteq \mathbb{Z}$, constructed via the standard Harris graphical representation on $\mathbb{Z} \times [0, \infty)$:

- For each $x \in \mathbb{Z}$, an independent rate-$1$ Poisson point process of recovery marks $\times$ at $x$.
- For each $x \in \mathbb{Z}$ and $e \in \{+1, -1\}$, an independent rate-$\lambda$ Poisson point process of directed infection arrows $x \to x + e$.

A site $y$ belongs to $A_t^C$ if and only if there is an active (upward in time, crossing arrows in their directed orientation and avoiding recovery marks) path from some $(x, 0)$ with $x \in C$ to $(y, t)$. The survival probability from a single infected site is $\rho(\lambda) = \mathbb{P}(A_t^{\{0\}} \neq \emptyset\ \forall t \ge 0)$, which is nondecreasing in $\lambda$, and $\lambda_c = \inf\{\lambda > 0 : \rho(\lambda) > 0\}$.

By monotonicity (attractiveness) of the graphical construction, $A_t^{\{0\}} \subseteq A_t^{(-\infty, 0]}$ and $A_t^{\{0\}} \subseteq A_t^{[0, \infty)}$ for every $t \ge 0$. If $A_t^{\{0\}} \neq \emptyset$, pick any $x \in A_t^{\{0\}}$: either $x \ge 0$ (so $\sup A_t^{(-\infty, 0]} \ge x \ge 0$) or $x \le 0$ (so $\inf A_t^{[0, \infty)} \le x \le 0$). By reflection symmetry $x \mapsto -x$ of the basic contact process,

$$\mathbb{P}\!\left(A_t^{\{0\}} \neq \emptyset\right) \le \mathbb{P}\!\left(\sup A_t^{(-\infty, 0]} \ge 0\right) + \mathbb{P}\!\left(\inf A_t^{[0, \infty)} \le 0\right) = 2\,\mathbb{P}\!\left(\sup A_t^{(-\infty, 0]} \ge 0\right).$$

Therefore, showing $\mathbb{P}(\sup A_t^{(-\infty, 0]} \ge 0) \to 0$ as $t \to \infty$ at $\lambda = \lambda_0$ proves $\rho(\lambda_0) = 0$, and hence $\lambda_c \ge \lambda_0$.

---

## 2. Truncated Right-Edge Dominating Process

Fix a window length $m \ge 3$ (here $m = 28$). Let $\Omega_1 := \{w = (w_0, \dots, w_{m-1}) \in \{0, 1\}^m : w_0 = 1\}$ (cardinality $2^{m-1}$). Define the continuous-time Markov chain $(r_t, w_t)$ on $\mathbb{Z} \times \Omega_1$ starting from $(r_0, w_0) = (0, (1, \dots, 1))$, encoding the subset

$$\xi_t := (-\infty, r_t - m] \cup \{r_t - p : 0 \le p < m,\ w_t(p) = 1\} \subseteq \mathbb{Z}$$

whose rightmost occupied site is $\max \xi_t = r_t$ and where all sites $\le r_t - m$ are permanently forced occupied (`1`). Its transition rates from $(r, w) \in \mathbb{Z} \times \Omega_1$ are:

1. **Rightward edge growth (rate $\lambda$):** $(r, w) \mapsto (r + 1, \tau(w))$, where $\tau(w) := (1, w_0, w_1, \dots, w_{m-2}) \in \Omega_1$. (The site $r - m + 1$ now sits at distance $m$ from $r + 1$ and is forced occupied.)
2. **Rightmost-site recovery (rate $1$):** Let $w^{(0)} := (0, w_1, \dots, w_{m-1})$, define the left-shift $\sigma(u) := (u_1, \dots, u_{m-1}, 1)$ on $\{0, 1\}^m$, and let
   $$k(w) := \min\big(\{1 \le p < m : w_p = 1\} \cup \{m\}\big) \in \{1, \dots, m\}.$$
   Then $(r, w) \mapsto (r - k(w), \sigma^{k(w)}(w^{(0)}))$, where $\sigma^{k(w)}(w^{(0)}) \in \Omega_1$ and the newly exposed sites at the left of the $m$-window are occupied (`1`).
3. **Interior recovery (rate $1$ for each $p \in \{1, \dots, m-1\}$ with $w_p = 1$):** $(r, w) \mapsto (r, w^{(p)})$, flipping bit $w_p$ from $1$ to $0$.
4. **Interior infection (rate $\lambda(w_{p-1} + w_{p+1})$ for each $p \in \{1, \dots, m-1\}$ with $w_p = 0$, using boundary convention $w_m \equiv 1$):** $(r, w) \mapsto (r, w^{(p)})$, flipping bit $w_p$ from $0$ to $1$.

### Coupling Lemma ($A_t^{(-\infty, 0]} \subseteq \xi_t$ a.s.)

Couple $\xi_t$ with $A_t^{(-\infty, 0]}$ using the same Harris graphical marks on $\{r_t - m + 1, \dots, r_t + 1\}$ (and the arrows $(r_t - m) \to (r_t - m + 1)$). Fix any $T > 0$. Since total jump rates of $(r_t, w_t)$ are uniformly bounded by $R_{\max} := 1 + (2m - 1)\lambda$ (as $\lambda > 1/2$, each interior site $p \in \{1, \dots, m-1\}$ has rate $1$ if $w_p = 1$ and at most $2\lambda$ if $w_p = 0$, plus rate $1 + \lambda$ at site $0$) and each jump changes $r_t$ by at most $m$, $(r_t, w_t)$ is non-explosive and $\min_{t \in [0,T]} r_t > -\infty$, $\max_{t \in [0,T]} r_t < \infty$ almost surely.

For each $n \in \mathbb{Z}$, the event that no infection arrow crosses between $n$ and $n+1$ during $[0, T]$ has probability $e^{-2\lambda T} > 0$, independently across $n$. Hence almost surely there exist integers $L < \min_{t \in [0, T]} (r_t - m)$ and $R > \max_{t \in [0, T]} (r_t + 1)$ across which no infection arrow passes during $[0, T]$. On $[L, R] \times [0, T]$, only finitely many graphical marks occur. At $t = 0$, $A_0^{(-\infty, 0]} = (-\infty, 0] = \xi_0$. Inducting chronologically over the finitely many marks in $[L, R] \times [0, T]$:

- Every recovery mark at $x \in [r_t - m + 1, r_t]$ acts identically on both processes; recovery marks at $x \le r_t - m$ are ignored by $\xi_t$ (only enlarging $\xi_t$).
- Every infection arrow inside $[r_t - m, r_t + 1]$ acts identically on both processes, except that if $r_t$ jumps right by $+1$ the site $r_t - m + 1$ is forced into $\xi_t$ (only enlarging $\xi_t$).
- All sites $\le L$ remain in $(-\infty, r_t - m] \subseteq \xi_t$, and no active path crosses $L$ or $R$ during $[0, T]$.

Hence $A_t^{(-\infty, 0]} \subseteq \xi_t$ for all $t \in [0, T]$ almost surely, and therefore $\sup A_t^{(-\infty, 0]} \le r_t$ for all $t \ge 0$ almost surely.

---

## 3. MPS Potential and Exact Telescoping Reduction

Let $h : \{0, 1\}^m \to \mathbb{Q}$ be a real-valued potential defined on **all** $2^m$ binary words (both $s_0 = 0$ and $s_0 = 1$) in Matrix Product State (MPS) form:

$$h(s_0, \dots, s_{m-1}) := S_A^{-m} \prod_{t=0}^{m-1} \hat{A}^{(t)}_{s_t},$$

where $S_A = 2^{22}$ and $\hat{A}^{(t)}_b \in \mathbb{Z}^{d_t \times d_{t+1}}$ are the exact integer matrices embedded in `run.py` ($d_0 = d_m = 1$, $\max_t d_t = \chi$).

Define two purely local drift functions:

1. **Drop sector ($s_0 = 0$):**
   $$d_{\text{drop}}(s) := h(\sigma(s)) - h(s) - 1.$$
2. **Occupied sector ($s_0 = 1$):**
   $$d_{\text{occ}}(s) := \lambda_0 + \lambda_0\big(h(\tau(s)) - h(s)\big) + \big(h(s^{(0)}) - h(s)\big) + (Q_{\text{int}} h)(s),$$
   where $(Q_{\text{int}} h)(s)$ is the exact sum over interior transitions at sites $p = 1, \dots, m - 1$:
   $$(Q_{\text{int}} h)(s) := \sum_{p=1}^{m-1} \Big[\mathbf{1}_{s_p=1} + \lambda_0(s_{p-1} + s_{p+1})\mathbf{1}_{s_p=0}\Big]\big(h(s^{(p)}) - h(s)\big), \qquad s_m \equiv 1.$$

### Exact Telescoping Lemma

Let $Q$ be the generator of the finite-window chain $(w_t)$ on $\Omega_1$. For every $w \in \Omega_1$ with edge-recovery jump size $k = k(w) \in \{1, \dots, m\}$, set $u^{(j)} := \sigma^j(w^{(0)})$ for $j = 0, \dots, k$. By definition of $k(w)$, the leading bit of $u^{(j)}$ is $u^{(j)}_0 = w_j = 0$ for every $0 \le j \le k - 1$ (with $u^{(0)}_0 = 0$), and $u^{(k)} = \sigma^k(w^{(0)}) \in \Omega_1$ is the exact post-recovery window state. Summing $d_{\text{drop}}(u^{(j)})$ telescopes exactly:

$$\sum_{j=0}^{k(w)-1} d_{\text{drop}}(u^{(j)}) = \sum_{j=0}^{k(w)-1} \Big(h(u^{(j+1)}) - h(u^{(j)}) - 1\Big) = h\!\left(\sigma^{k(w)}(w^{(0)})\right) - h(w^{(0)}) - k(w).$$

Adding this to $d_{\text{occ}}(w)$ cancels $h(w^{(0)})$ and yields the exact linear generator drift of $r_t + h(w_t)$:

$$(\lambda_0 - k(w)) + (Q h)(w) = d_{\text{occ}}(w) + \sum_{j=0}^{k(w)-1} d_{\text{drop}}(u^{(j)}).$$

**Consequence:** If there exists $\delta > 0$ such that

$$d_{\text{drop}}(s) \le -\delta \quad (\forall s \in \{0,1\}^m,\ s_0 = 0) \qquad\text{and}\qquad d_{\text{occ}}(s) \le -\delta \quad (\forall s \in \{0,1\}^m,\ s_0 = 1),$$

then for every $w \in \Omega_1$, since $k(w) \ge 1$,

$$(\lambda_0 - k(w)) + (Q h)(w) \le -(1 + k(w))\,\delta \le -2\delta.$$

---

## 4. Exact Transfer Matrices and Integer Ellipsoid Certification

Both $d_{\text{drop}}(0, s_1, \dots, s_{m-1})$ and $d_{\text{occ}}(1, s_1, \dots, s_{m-1})$ are represented **exactly** (zero approximation) as matrix products over the $n = m - 1$ trailing bits $b_k = s_{k+1} \in \{0, 1\}$ ($k = 0, \dots, n - 1$):

$$f(b_0, \dots, b_{n-1}) = \prod_{k=0}^{n-1} T_{k, b_k}, \qquad T_{k, b} := \frac{\hat{T}_{k, b}}{D_{T, k}} \in \mathbb{Q}^{\dim_k \times \dim_{k+1}}, \qquad \dim_0 = \dim_n = 1.$$

- **Drop MPO (`build_drop_transfer_int`):** Three parallel channels `(S, H, C)` of dimension $d_k + d_{k+1} + 1$: `S` carries the shifted cores $A^{(k)}_{s_{k+1}}$ terminated by $A^{(m-1)}_1$, `H` carries $-A^{(0)}_0 \prod_{p=1}^{m-1} A^{(p)}_{s_p}$, and `C` carries the constant $-1$.
- **Occupied MPO (`build_occ_transfer_int`):** Six channels `(PRE, SAW1, F0, POST, TAU, C)` of dimension $4 d_{k+1} + d_{k+2} + 1$, where $\Delta_p := A^{(p)}_1 - A^{(p)}_0$:
  - `PRE` carries the unflipped prefix $A^{(0)}_1 A^{(1)}_{s_1} \cdots A^{(p-1)}_{s_{p-1}}$;
  - `SAW1` carries the same prefix conditioned on $s_{p-1} = 1$ (initialized with `SAW10` $= A^{(0)}_1$ since $s_0 = 1$), enabling an infection flip $\lambda_0 \Delta_p$ into `POST` whenever $s_p = 0$;
  - `F0` records a pending infection flip $\lambda_0 \Delta_{p-1}$ at a zero site $s_{p-1} = 0$, which transitions into `POST` via $A^{(p)}_1$ if and only if the left neighbour $s_p = 1$;
  - Recovery at $s_p = 1$ transitions directly from `PRE` to `POST` via $-\Delta_p$;
  - At the left boundary $p = m - 1$ ($k = m - 2$), since $s_m \equiv 1$, an empty site $s_{m-1} = 0$ receives rate $\lambda_0$ from $s_m = 1$ (via `PRE` $\to$ output with $+\lambda_0 \Delta_{m-1}$) plus rate $\lambda_0$ from $s_{m-2} = 1$ (via `SAW1` $\to$ output with $+\lambda_0 \Delta_{m-1}$);
  - `POST` finishes the remaining unflipped suffix (initialized with `POST0` $= A^{(0)}_0 - (1 + \lambda_0) A^{(0)}_1$ to include $h(s^{(0)}) - (1+\lambda_0)h(s)$);
  - `TAU` accumulates $\lambda_0 h(\tau(s)) = \lambda_0 A^{(0)}_1 A^{(1)}_1 A^{(2)}_{s_1} \cdots A^{(m-1)}_{s_{m-2}}$ (dropping $s_{m-1}$ at $k = m-2$);
  - `C` carries the constant $+\lambda_0$.
- `run.py` additionally cross-checks `eval_transfer_exact` against the direct `Fraction` definitions `direct_d_drop_exact` and `direct_d_occ_exact` on $64$ deterministic configurations (all-zeros, all-ones, alternating, and seeded pseudorandom words) with exact equality (`0` error).

### Backward Dual-Ellipsoid Invariant (100% Exact Integer Arithmetic)

For each transfer automaton $(T_{k,b})_{k=0}^{n-1}$, define the exact suffix vectors $v(u) := \left(\prod_{j=k}^{n-1} T_{j, u_{j-k}}\right) (1) \in \mathbb{Q}^{\dim_k}$ for $u \in \{0, 1\}^{n-k}$. We construct exact rational centers $c_k = \hat{c}_k / D_c$ and symmetric matrices $E_k = \hat{E}_k / D_E$ ($D_c = 2^{36}$, $D_E = 2^{50}$) satisfying, for every $k = n, n-1, \dots, 0$ and every $u \in \{0, 1\}^{n-k}$,

$$\forall x \in \mathbb{R}^{\dim_k}, \qquad \left|x^T (v(u) - c_k)\right| \le \sqrt{x^T E_k x}. \tag{$\star$}$$

- **Base case ($k = n$):** $v(\emptyset) = (1) = c_n$ and $E_n = (0)$, so $(\star)$ holds identically.
- **Inductive step ($k + 1 \to k$):** For $b \in \{0, 1\}$ and $u = b u'$, set $d_{k, b} := T_{k, b} c_{k+1} - c_k$. By the triangle inequality and $(\star)$ at $k + 1$ applied to $T_{k, b}^T x$,
  $$|x^T (v(u) - c_k)| \le |x^T d_{k, b}| + \sqrt{x^T T_{k, b} E_{k+1} T_{k, b}^T x}.$$
  For $k = n - 1$, $E_n = 0$ so the square is $x^T d_{k,b} d_{k,b}^T x$. For $k < n - 1$ and any positive rational $\gamma = p_g / q_g > 0$, AM-GM gives $(\alpha + \beta)^2 \le (1 + \gamma^{-1})\alpha^2 + (1 + \gamma)\beta^2$, hence $(\star)$ holds at level $k$ provided
  $$E_k - (1 + \gamma^{-1}) d_{k, b} d_{k, b}^T - (1 + \gamma) T_{k, b} E_{k+1} T_{k, b}^T \succeq 0 \qquad (b \in \{0, 1\}).$$
  Clearing positive denominators yields an exact symmetric integer matrix $\hat{M}_{\text{slack}}$. `certify_psd_exact_int` verifies $\hat{M}_{\text{slack}} = \hat{M}_{\text{slack}}^T$ and certifies $\hat{M}_{\text{slack}} \succeq 0$ strictly in exact Python `int` arithmetic by forming an integer lower-triangular factor $\hat{L}$ (scaled by $S_L \in \{2^{48}, 2^{64}\}$) and checking exact Gershgorin diagonal dominance of $R := S_L^2 \hat{M}_{\text{slack}} - \hat{L}\hat{L}^T$:
  $$R_{ii} \ge \sum_{j \neq i} |R_{ij}| \ge 0 \qquad (\forall i).$$
  Because $R$ is symmetric diagonally dominant with nonnegative diagonal, $R \succeq 0$, so $S_L^2 \hat{M}_{\text{slack}} = \hat{L}\hat{L}^T + R \succeq 0$.

### Exact Integer Prefix Cover

Starting from $(k=0, x=(1), S_x=1)$, a depth-first search propagates exact scaled prefix vectors $x_{\text{exact}} = x / S_x$. At an internal node $(k, x, S_x)$, setting $m_{\text{int}} := -(q_\delta x^T \hat{c}_k + p_\delta S_x D_c)$, the exact integer inequalities

$$m_{\text{int}} \ge 0 \qquad \text{and} \qquad (q_\delta D_c)^2 (x^T \hat{E}_k x) \le D_E m_{\text{int}}^2$$

imply $x_{\text{exact}}^T c_k + \sqrt{x_{\text{exact}}^T E_k x_{\text{exact}}} \le -p_\delta / q_\delta = -\delta$, certifying all $2^{n-k}$ completions $u \in \{0, 1\}^{n-k}$ at once and adding $2^{n-k}$ to `covered`. At a leaf $k = n$, `run.py` checks $q_\delta x_0 \le -p_\delta S_x$ and adds $1$ to `covered`. Finally, `run.py` asserts `covered == 2^{m-1}` in both the `DROP` and `OCC` sectors.

---

## 5. Exponential Supermartingale Extinction Proof

From the integer MPS cores, `exact_uniform_bound` computes an exact rational constant $M \ge \max_{s \in \{0, 1\}^m} |h(s)|$ by nonnegative entrywise propagation $u_0 = (1)$, $u_{t+1}[j] = \max_{b \in \{0, 1\}} \sum_i u_t[i]\,|\hat{A}^{(t)}_b[i, j]|$, $M = u_m[0] / S_A^m$.

For every transition $(r, w) \to (r', w')$ of the dominating chain, $|\Delta r + \Delta h| \le m + 2M =: B$, and total jump rate out of $w$ is at most $R_{\max} := 1 + (2m - 1)\lambda_0$. Define $Z(r, w) := e^{s(r + h(w))}$ with the explicit positive rational tilt verified in `run.py`:

$$s := \min\!\left(\frac{1}{B},\ \frac{2\delta}{3 R_{\max} B^2}\right) > 0.$$

Because $s B \le 1$ and $e < 3$, the elementary inequality $e^u - 1 \le u + \frac{1}{2} u^2 e^{|u|}$ gives, for every $(r, w) \in \mathbb{Z} \times \Omega_1$,

$$\frac{(\mathcal{L} Z)(r, w)}{Z(r, w)} = \sum_{(r', w')} q\big((r, w) \to (r', w')\big)\big(e^{s(\Delta r + \Delta h)} - 1\big) \le s\big((\lambda_0 - k(w)) + (Q h)(w)\big) + \frac{1}{2} R_{\max} s^2 B^2 e^{sB} \le -2\delta s + \frac{3}{2} R_{\max} B^2 s^2 \le -\delta s.$$

Let $\tau_n$ be the time of the $n$-th jump of $(r_t, w_t)$. Since jump rates are uniformly bounded by $R_{\max}$, $\tau_n \to \infty$ almost surely. For each fixed $n$, the stopped process $M^{(n)}_t := e^{s\delta(t \wedge \tau_n)} Z_{t \wedge \tau_n}$ is uniformly bounded (by $e^{s\delta t + s(n m + M)}$) and has nonpositive generator drift before $\tau_n$, so Dynkin's formula gives $\mathbb{E}[M^{(n)}_t] \le \mathbb{E}[M^{(n)}_0] = Z_0$. Letting $n \to \infty$, Fatou's lemma yields $\mathbb{E}[e^{s\delta t} Z_t] \le Z_0 = e^{s h(w_0)} \le e^{sM}$, whence

$$\mathbb{P}(r_t \ge 0) = \mathbb{P}\!\left(Z_t \ge e^{-sM}\right) \le e^{sM}\,\mathbb{E}[Z_t] \le e^{2sM - s\delta t}.$$

Combining with the coupling and reflection symmetry from Sections 1–2,

$$\mathbb{P}\!\left(A_t^{\{0\}} \neq \emptyset\right) \le 2\,\mathbb{P}(r_t \ge 0) \le 2\,e^{2sM - s\delta t} \xrightarrow{t \to \infty} 0.$$

Thus $\rho(\lambda_0) = 0$, proving $\lambda_c \ge \lambda_0$.

---

## 6. Error Analysis, Parameters, and Runtime

- **Zero floating-point trust:** Floating-point arithmetic (optionally accelerated by `numpy.linalg.eigh` when NumPy is installed, with an identical pure-Python Jacobi fallback otherwise) is used **solely** as an untrusted oracle to propose candidate matrices $(\hat{c}_k, \hat{E}_k)$ and Cholesky factors $\hat{L}$. Every algebraic transfer check, matrix symmetry check, PSD slack certification, prefix-cover inequality, leaf check, coverage count, uniform bound $M$, and supermartingale tilt $s$ is verified strictly in exact arbitrary-precision Python `int` / `Fraction` arithmetic.
- **Certificate parameters:**
  - Window length: $m = 28$ ($2^{27} = 134{,}217{,}728$ states in each sector)
  - MPS bond dimension: $\chi = 19$, scaling $S_A = 2^{22}$
  - Certified infection rate: $\lambda_0 = 79/50 = 1.58$, margin $\delta = 10^{-6}$
  - Uniform potential bound verified in exact rational arithmetic: $|h(s)| \le 3853.7610$
  - Exact integer DFS cover: `3,405` nodes (`DROP`) and `23,193` nodes (`OCC`), covering all `134,217,728` configurations in each sector
- **Runtime and memory:** ~75 seconds in pure Python (no NumPy), ~30 seconds with NumPy (`python:3.12-slim` + `tools/physics_requirements.txt`), peak memory < 150 MB (well within the 10-minute / 2 GB sandbox limits).
