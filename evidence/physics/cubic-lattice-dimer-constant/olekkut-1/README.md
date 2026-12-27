# Certified enclosure for the dimer constant of the simple cubic lattice

Problem: https://lefttosolve.com/physics/p/cubic-lattice-dimer-constant

## Summary of Result

We prove the rigorous two-sided enclosure for the close-packed dimer constant $\ell_3 = \lim_{n \to \infty,\, n \text{ even}} \frac{\log M(\Lambda_n)}{n^3}$ of $\mathbb{Z}^3$:

$$0.449815 \le \ell_3 \le 0.452994$$

(`run.py` certifies the tighter exact rational enclosure `[0.4498155643, 0.4529936914]`; `claim.json` rounds outward slightly to `["0.449815", "0.452994"]` for cross-platform safety margin in the float-initialized integer Collatz–Wielandt trial vectors).

- **Lower bound (`0.449815`):** Improves upon the published refereed lower bound $\frac{1}{2}\log(5^5/6^4) + 0.001 \approx 0.441075$ (Csikvári, *Israel J. Math.* 2016) by $+0.008740$. It combines a correlated 1-layer boundary transfer operator $B(\lambda, w)$ with rational parameters $\sqrt{\lambda} = 14/13$ ($\lambda = 196/169$) and $w = 9/50$, an exact integer-certified $\chi = 64$ symmetric Matrix Product State (MPS) lower bound on the 8-layer slab ($H = 8$), and an exact integer Collatz–Wielandt upper bound on the $k = 9$ bipartite helical 2-lift quotient of the 2-layer boundary slab.
- **Upper bound (`0.452994`):** A completely self-contained exact integer Collatz–Wielandt upper bound from the 19-site hexagonal $(1,1,1)$ diagonal transfer layer $L = \langle (19, 0), (8, 1) \rangle$, verified across all 10 Hamming-weight sectors $k \in \{0, 1, \dots, 9\}$ via Csikvári's 2-lift inequality (improving upon Lundow's 2001 refereed bound $0.457547$ without relying on any external citation).
- **Zero floating-point trust:** `run.py` uses only the Python 3.12+ standard library (`base64`, `fractions`, `itertools`, `json`, `math`, `operator`, `sys`, `time`, `zlib`). Every mathematical inequality—strict positive definiteness, Rayleigh quotient, Collatz–Wielandt spectral-radius upper bounds, and natural logarithm bounds—is verified in exact arbitrary-precision integer/rational arithmetic. Floating-point iteration is used solely to propose positive integer trial vectors $q \in \mathbb{Z}_{>0}^N$ for the Collatz–Wielandt checks, which hold rigorously for *any* strictly positive integer vector.

---

## 1. Proof of the Certified Lower Bound

### 1.1 Correlated 1-Layer Boundary Spectral Reduction

Fix an even integer $n \ge 4$ (so $\mathbb{T}_n^2 = (\mathbb{Z}/n\mathbb{Z})^2$ and $\Lambda_n = (\mathbb{Z}/n\mathbb{Z})^3$ are simple graphs without parallel edges) and let $T_{n,n}$ be the 1-layer dimer transfer matrix along the $z$-direction on $\mathbb{T}_n^2$: for subsets $S, S' \subseteq \mathbb{T}_n^2$ of sites occupied by vertical dimers entering from below and exiting above,
$$(T_{n,n})_{S, S'} = \begin{cases} \operatorname{pm}\!\bigl(\mathbb{T}_n^2 \setminus (S \cup S')\bigr) & \text{if } S \cap S' = \emptyset, \\ 0 & \text{otherwise.} \end{cases}$$
Clearly $T_{n,n}$ is real symmetric, so it has real eigenvalues $\mu_1, \dots, \mu_D$ and an orthonormal eigenbasis $\{u_i\}$. Since $n$ is even, $\mu_i^n \ge 0$ for every $i$, and therefore
$$M(\Lambda_n) = \operatorname{Tr}(T_{n,n}^n) = \sum_{i=1}^D \mu_i^n \ge \rho(T_{n,n})^n.$$

Now fix positive rational parameters $\lambda = (14/13)^2 = 196/169$ and $w = 9/50$, and define the real boundary vector $\mathbf{v}_n \in \mathbb{R}_{\ge 0}^{\{0,1\}^{n^2}}$ by
$$\mathbf{v}_n[S] := \sum_{M \text{ matching of } \mathbb{T}_n^2 \setminus S} \lambda^{|M|} \, w^{n^2 - |S| - 2|M|}.$$
Physically, $\mathbf{v}_n$ is the result of applying one correlated boundary layer (with horizontal dimer weight $\lambda$, outer monomer weight $w$, and inner vertical bond weight $1$) to mimic integrating out a half-space of $\mathbb{Z}^3$. Because $T_{n,n}$ is real symmetric and $6$ is even:
$$\langle \mathbf{v}_n, T_{n,n}^6 \mathbf{v}_n \rangle = \sum_{i=1}^D \langle \mathbf{v}_n, u_i \rangle^2 \mu_i^6 \le \rho(T_{n,n})^6 \sum_{i=1}^D \langle \mathbf{v}_n, u_i \rangle^2 = \rho(T_{n,n})^6 \langle \mathbf{v}_n, \mathbf{v}_n \rangle.$$

Combining the two inequalities gives, for every even $n \ge 4$:
$$\frac{\log M(\Lambda_n)}{n^3} \ge \frac{\log \rho(T_{n,n})}{n^2} \ge \frac{\log Z_{\lambda, w}(n, n; 8) - \log Z_{\lambda, w}(n, n; 2)}{6 n^2}, \tag{1}$$
where:
- $Z_{\lambda, w}(n, n; 2) := \langle \mathbf{v}_n, \mathbf{v}_n \rangle$ is the monomer-dimer partition function on the 2-layer periodic torus $\mathbb{T}_n^2 \times \{0, 1\}$ with horizontal bond weight $\lambda$ on both layers, vertical bond weight $1$ between $z=0$ and $z=1$, and monomer weight $w$ on every site;
- $Z_{\lambda, w}(n, n; 8) := \langle \mathbf{v}_n, T_{n,n}^6 \mathbf{v}_n \rangle$ is the monomer-dimer partition function on the 8-layer slab $\mathbb{T}_n^2 \times \{0, 1, \dots, 7\}$ with horizontal bond weight $\lambda$ on the outer layers $z \in \{0, 7\}$, horizontal bond weight $1$ on interior layers $z \in \{1,\dots,6\}$, vertical bond weight $1$ on all bonds $(z, z+1)$, monomer weight $w$ on $z \in \{0, 7\}$, and no monomers on interior layers.

### 1.2 Exact Integer MPS Lower Bound on $Z_{\lambda, w}(n, n; 8)$

Rewrite $Z_{\lambda, w}(n, n; 8) = \operatorname{Tr}(W_n^n)$, where $W_n$ is the $x$-direction column-to-column transfer matrix acting on states $(s_1, \dots, s_n) \in (\{0,1\}^8)^n$ describing the $x$-dimers crossing a cut between $x$ and $x+1$. Splitting the boundary horizontal bond weight $\lambda = (\sqrt{\lambda})^2$ symmetrically as $\sqrt{\lambda} = 14/13$ at each endpoint column gives the 1-column MPO tensor
$$B_{t, t'}(s, s') = \begin{cases} \mathrm{cw}\!\bigl(\{0,\dots,7\} \setminus (s \cup s' \cup t \cup t')\bigr) & \text{if } s, s', t, t' \text{ are pairwise disjoint,} \\ 0 & \text{otherwise,} \end{cases}$$
where for $U = s \cup s' \cup t \cup t'$ and $\mathrm{rem} = \{0,\dots,7\} \setminus U$,
$$\mathrm{cw}(\mathrm{rem}) = (\sqrt{\lambda})^{|\{0, 7\} \cap U|} \cdot c_{\mathrm{vert}}(\mathrm{rem}),$$
and $c_{\mathrm{vert}}(\mathrm{rem})$ is the 1D monomer-dimer partition function of the column subset $\mathrm{rem}$ with monomer weight $w = 9/50$ at $z \in \{0, 7\}$ and vertical edge weight $1$. Every horizontal $x$- or $y$-bond on $z \in \{0, 7\}$ belongs to $U$ at both endpoint columns and thus receives total weight $(\sqrt{\lambda})^2 = \lambda$. Because $B_{t,t'}(s,s')$ is symmetric in $(s, s')$ and in $(t, t')$, $W_n$ is real symmetric.

Hence for even $n \ge 4$ and any real vector $\psi_n$ with $\langle \psi_n, W_n \psi_n \rangle > 0$ (which in particular forces $\psi_n \ne 0$ and $\langle \psi_n, \psi_n \rangle > 0$),
$$Z_{\lambda, w}(n, n; 8) = \operatorname{Tr}(W_n^n) \ge \rho(W_n)^n \ge \left(\frac{\langle \psi_n, W_n \psi_n \rangle}{\langle \psi_n, \psi_n \rangle}\right)^n.$$

Take $\psi_n$ to be the translation-invariant MPS $\psi_n(s_1, \dots, s_n) = \operatorname{Tr}(A_{s_1} \cdots A_{s_n})$ defined by symmetric rational matrices $A_s = A_s^T = S_A^{-1} \hat{A}_s$ ($\hat{A}_s \in \mathbb{Z}^{64 \times 64}$, $S_A = 16384$) satisfying exact $z$-reflection covariance $A_{\bar{s}} = P A_s P$ with $P = \operatorname{diag}(+I_{34}, -I_{30})$.

1. **Certified norm upper bound ($\langle \psi_n, \psi_n \rangle \le \chi^2 \beta^n$):**
   We have $\langle \psi_n, \psi_n \rangle = \operatorname{Tr}(E_N^n)$ where $E_N = \sum_{s=0}^{255} A_s \otimes A_s$ has the same spectrum as the completely positive map $\mathcal{E}(X) = \sum_{s=0}^{255} A_s X A_s^T$ on $\mathbb{C}^{\chi \times \chi}$.
   `run.py` decodes a block-diagonal symmetric integer matrix $R = R_+ \oplus R_- \in \mathbb{Z}^{64 \times 64}$, computes $\mathcal{E}_{\mathrm{int}}(R) = \sum_{s=0}^{255} \hat{A}_s R \hat{A}_s^T$ explicitly over all 256 masks, asserts its exact block-diagonality, and certifies via exact fraction-free Bareiss–Sylvester elimination (`is_spd_bareiss`) that all leading principal minors of $R_+, R_-$ and of the two diagonal blocks of $\beta_{\mathrm{num}} S_A^2 R - \beta_{\mathrm{den}} \mathcal{E}_{\mathrm{int}}(R)$ are strictly positive, where $\beta = \beta_{\mathrm{num}}/\beta_{\mathrm{den}} = 9999543861 / 10^{10}$.

   *Proof that $R \succ 0$ and $\mathcal{E}(R) \prec \beta R$ imply $\rho(E_N) \le \beta$:* Define the similar map $\Phi(Y) := \beta^{-1} R^{-1/2} \mathcal{E}(R^{1/2} Y R^{1/2}) R^{-1/2} = \sum_s K_s Y K_s^T$ with $K_s = \beta^{-1/2} R^{-1/2} A_s R^{1/2}$. Then $\Phi(I) = \beta^{-1} R^{-1/2} \mathcal{E}(R) R^{-1/2} \preceq I$. For any matrix $Y \in \mathbb{C}^{\chi \times \chi}$ and unit vectors $u, v \in \mathbb{C}^\chi$, Cauchy–Schwarz gives
   $$|\langle u, \Phi(Y) v \rangle| \le \|Y\|_{\mathrm{op}} \sum_s \|K_s^T u\| \|K_s^T v\| \le \|Y\|_{\mathrm{op}} \sqrt{\langle u, \Phi(I) u \rangle \langle v, \Phi(I) v \rangle} \le \|Y\|_{\mathrm{op}}.$$
   Thus $\|\Phi(Y)\|_{\mathrm{op}} \le \|Y\|_{\mathrm{op}}$, so every eigenvalue $\eta$ of $\mathcal{E}$ satisfies $|\eta| \le \beta$, and consequently $\langle \psi_n, \psi_n \rangle = \sum_{i=1}^{\chi^2} \eta_i^n \le \chi^2 \beta^n$.

2. **Certified numerator lower bound ($\langle \psi_n, W_n \psi_n \rangle \ge \alpha^n$):**
   We have $\langle \psi_n, W_n \psi_n \rangle = \operatorname{Tr}(E_W^n)$, where
   $$(E_W)_{(t,i,j),(t',i',j')} = \sum_{s, s'} B_{t,t'}(s,s') (A_s)_{i,i'} (A_{s'})_{j,j'}.$$
   Since $A_s = A_s^T$ and $B_{t',t}(s,s') = B_{t,t'}(s,s')$, the operator $E_W$ is real symmetric. Hence for even $n$ and any nonzero real symmetric corner tensor $C = \{C_t \in \mathbb{Z}^{64 \times 64}\}_{t=0}^{255}$ (with $C_t = C_t^T$ and $C_{\bar{t}} = P C_t P$),
   $$\operatorname{Tr}(E_W^n) \ge \rho(E_W)^n \ge \left(\frac{\langle C, E_W C \rangle}{\langle C, C \rangle}\right)^n =: \alpha^n.$$
   Setting $Q_m := \sum_{t \cup s = m,\, t \cap s = \emptyset} C_t \hat{A}_s$ (which satisfies $Q_{\bar{m}} = P Q_m P$ identically since $C_{\bar{t}} \hat{A}_{\bar{s}} = P C_t \hat{A}_s P$), we have the exact algebraic identity
   $$\langle C, E_W C \rangle = \frac{1}{D_{\mathrm{cw}} S_A^2} \sum_{\substack{m_1, m_2 \\ m_1 \cap m_2 = \emptyset}} \bigl(D_{\mathrm{cw}}\,\mathrm{cw}(\{0,\dots,7\} \setminus (m_1 \cup m_2))\bigr) \operatorname{Tr}(Q_{m_1} Q_{m_2}),$$
   with $D_{\mathrm{cw}} = 13^2 \cdot 50^2 = 422{,}500$ clearing all denominators of $\mathrm{cw}$ to exact integers. `run.py` computes $Q_m$ and $\alpha$ in exact integer arithmetic, obtaining $\alpha / \beta \approx 40.0618112191$.

Combining (1) and (2) (noting that $\langle \psi_n, W_n \psi_n \rangle \ge \alpha^n > 0$ guarantees $\psi_n \ne 0$ and $\langle \psi_n, \psi_n \rangle > 0$) gives, for all even $n \ge 4$:
$$\frac{\log Z_{\lambda, w}(n, n; 8)}{n^2} \ge \log\!\left(\frac{\alpha}{\beta}\right) - \frac{2 \log \chi}{n}. \tag{2}$$

### 1.3 Exact 2-Lift Helical Upper Bound on $Z_{\lambda, w}(n, n; 2)$

**Lemma (Csikvári's 2-lift inequality for weighted bipartite monomer-dimer graphs).** *Let $G$ be a finite bipartite multigraph with non-negative edge weights and non-negative vertex monomer weights, and let $H$ be any 2-lift of $G$. Then $Z_{\mathrm{MD}}(H) \le Z_{\mathrm{MD}}(G)^2$.*

*Proof.* Project any monomer-dimer configuration $M$ of $H$ onto $G$ to obtain a subgraph $\pi(M)$ of maximum degree at most $2$ (counting edge multiplicity). Its connected components are isolated vertices (monomers on both lifts: 1 lift in both $H$ and $G \sqcup G$), doubled edges (both lifts chosen: 1 lift in both), simple paths of length $\ge 1$ (trees, hence lifting to two disjoint copies of the path: 2 lifts in both), and even cycles (bipartiteness forbids odd cycles). An even cycle has 2 lifts in $G \sqcup G$, while in $H$ it has 2 lifts if the product of its 2-lift signs is $+1$ and 0 lifts if the product is $-1$ (since an alternating matching of a single cycle of length $2|C|$ picks both lifts of every second edge of $C$, projecting to doubled edges instead of $C$). Comparing term-by-term over all degree-$\le 2$ subgraphs yields $Z_{\mathrm{MD}}(H) \le Z_{\mathrm{MD}}(G \sqcup G) = Z_{\mathrm{MD}}(G)^2$. $\square$

Apply this lemma to the infinite bipartite 2-layer slab $\Gamma = \mathbb{Z}^2 \times \{0, 1\}$ (bipartition color $(x+y+z) \bmod 2$) with horizontal bond weight $\lambda = 196/169$, vertical bond weight $1$, and monomer weight $w = 9/50$. For $k = 9$ and any $m \ge 1$, let $H_m$ be the abelian automorphism group generated by
$$\tau_1: (x, y, z) \mapsto (x + 8, y - 9, 1 - z), \qquad \sigma^{2^m}: (x, y, z) \mapsto (x + 2^m, y - 2^m, z).$$
Both generators preserve $(x + y + z) \bmod 2$ (since $8 - 9 + 1 = 0$ and $2^m - 2^m = 0$), and the quotient $Q_{9, 2^m} = \Gamma / H_m$ is a finite bipartite graph with $|\det\begin{pmatrix} 8 & -9 \\ 2^m & -2^m \end{pmatrix}| = 2^m$ columns ($2 \cdot 2^m$ vertices). Under the invariant coordinates $u = (9x + 8y) \bmod 2^m$ and $c = (z + y) \bmod 2$, the edges from $(u, c)$ are $+z \mapsto (u, 1-c)$, $+x \mapsto (u + 9, c)$, and $+y \mapsto (u + 8, 1-c)$. Hence $Z_{\mathrm{MD}}(Q_{9, 2^m}) = \operatorname{Tr}(T_{\mathrm{helix}, 9}^{2^m})$, where $T_{\mathrm{helix}, 9}$ is the non-negative $4^9 \times 4^9$ transfer matrix advancing one column along the helix.

For any $r \ge 2$ and $j \ge r$, the subgroup $2^j H_m \subset H_m$ has index $4^j$ (a chain of $2j$ index-2 subgroups; because $H_m$ preserves the bipartition color $(x+y+z) \bmod 2$, no element can reverse an edge, so every index-2 step is a genuine 2-lift of finite bipartite multigraphs), and every element of $2^j H_m$ is a pure 2D translation in $(2^r \mathbb{Z})^2 \times \{0\}$ (since $2^j$ is even, $z$ is not flipped). Thus the free-boundary 2-layer boxes $B_r = [0, 2^r - 1]^2 \times \{0, 1\}$ partition $\Gamma / (2^j H_m)$ into $4^j \cdot 2^m / 2^{2r}$ disjoint copies with no leftover sites, giving
$$\frac{\log Z_{\mathrm{free}}(2^r, 2^r; 2)}{2^{2r}} \le \frac{\log Z_{\mathrm{MD}}(\Gamma / 2^j H_m)}{4^j \cdot 2^m} \le \frac{\log Z_{\mathrm{MD}}(Q_{9, 2^m})}{2^m} = \frac{\log \operatorname{Tr}(T_{\mathrm{helix}, 9}^{2^m})}{2^m}.$$
Letting $m \to \infty$ gives $\frac{\log Z_{\mathrm{free}}(2^r, 2^r; 2)}{2^{2r}} \le \log \rho(T_{\mathrm{helix}, 9})$. Deleting the at most $4 \cdot 2^r$ horizontal dimers crossing the periodic seam of $\mathbb{T}_{2^r}^2 \times \{0, 1\}$ and replacing their endpoints with monomers (weight $w > 0$) shows $Z_{\lambda, w}(2^r, 2^r; 2) \le \bigl(2 \max(1, \lambda / w^2)\bigr)^{4 \cdot 2^r} Z_{\mathrm{free}}(2^r, 2^r; 2)$, so
$$\limsup_{r \to \infty} \frac{\log Z_{\lambda, w}(2^r, 2^r; 2)}{(2^r)^2} \le \log \rho(T_{\mathrm{helix}, 9}) \le \log c, \tag{3}$$
where $c = \max_m (T_{\mathrm{helix}, 9} q)_m / q_m$ is certified in exact integer arithmetic (with common denominator $D_{\mathrm{col}} = 169^2 \cdot 50^2 = 71{,}402{,}500$) for a strictly positive integer vector $q \in \mathbb{Z}_{>0}^{4^9}$ via the Collatz–Wielandt theorem. `run.py` certifies $c \le 2.6953556330$.

Substituting (2) and (3) into (1) along the subsequence $n = 2^r \to \infty$ proves
$$\ell_3 \ge \frac{1}{6} \log\!\left(\frac{\alpha}{\beta c}\right) \ge 0.4498155643 > 0.449815.$$

---

## 2. Proof of the Certified Upper Bound

Consider the $(1, 1, 1)$ diagonal layers $P_h = \{(x, y, z) \in \mathbb{Z}^3 : x + y + z = h\}$. Every nearest-neighbor edge of $\mathbb{Z}^3$ goes from $P_h$ to $P_{h+1}$, so there are no intra-layer edges. Identifying $P_0 = \mathbb{Z}\mathbf{a} + \mathbb{Z}\mathbf{b}$ with $\mathbf{a} = (1, -1, 0), \mathbf{b} = (0, 1, -1)$ and quotienting by the index-$19$ hexagonal sublattice $L = \langle 19\mathbf{a}, 8\mathbf{a} + \mathbf{b} \rangle \subset P_0$ yields a 19-site periodic layer $P_0 / L \cong \mathbb{Z}/19\mathbb{Z}$ in which each vertex $u \in P_h / L$ connects forward to $\{u, u - 1, u + 7\} \pmod{19}$ in $P_{h+1} / L$.

For every $k \ge 1$, the rank-3 sublattice $\Lambda_k = L + \mathbb{Z}(2^k \mathbf{e}_1) \subset \mathbb{Z}^3$ has index $|\det \Lambda_k| = 19 \cdot 2^k$, and every vector in $\Lambda_k$ has even coordinate sum ($x + y + z \equiv 0 \pmod 2$), so $G_k = \mathbb{Z}^3 / \Lambda_k$ is a finite bipartite 6-regular graph with $\operatorname{pm}(G_k) = \operatorname{Tr}(T_{19}^{2^k})$, where $T_{19}$ is the 1-layer transfer matrix between $P_h / L$ and $P_{h+1} / L$.

For any $r \ge 1$ and $m \ge r$, the sublattice $2^m \Lambda_k \subset \Lambda_k$ has index $8^m$ (a chain of $3m$ index-2 subgroups; since $\Lambda_k$ preserves $(x+y+z) \bmod 2$, no element reverses an edge, so each step is a genuine 2-lift of finite bipartite multigraphs) and satisfies $2^m \Lambda_k \subseteq (2^r \mathbb{Z})^3$. Hence the free-boundary cubes $Q_r = [0, 2^r - 1]^3$ partition $\mathbb{Z}^3 / (2^m \Lambda_k)$ into $8^m \cdot 19 \cdot 2^k / 2^{3r}$ disjoint copies. By Csikvári's 2-lift inequality applied $3m$ times:
$$\frac{\log \operatorname{pm}(Q_r)}{2^{3r}} \le \frac{\log \operatorname{pm}(\mathbb{Z}^3 / 2^m \Lambda_k)}{8^m \cdot 19 \cdot 2^k} \le \frac{\log \operatorname{pm}(G_k)}{19 \cdot 2^k} = \frac{\log \operatorname{Tr}(T_{19}^{2^k})}{19 \cdot 2^k} \le \frac{\log \dim(T_{19})}{19 \cdot 2^k} + \frac{\log \rho(T_{19})}{19}.$$
Letting $k \to \infty$ and then $r \to \infty$ (since the free-boundary limit equals $\ell_3$, Hammersley 1966 / Friedland–Peled 2005) gives $\ell_3 \le \frac{\log \rho(T_{19})}{19}$.

Because a subset $S_h \subseteq P_h / L$ of size $k$ matched forward leaves $19 - k$ unmatched vertices in $P_{h+1} / L$, $T_{19}^2$ is block-diagonal across the 10 sector pairs $\{k, 19 - k\}$ ($k = 0, 1, \dots, 9$). The symmetry group $G$ of order $57$ (translations $u \mapsto u + t$ and multipliers $m \in \{1, 7, 11\} \pmod{19}$) commutes with $T_{19}$, so restricting to $G$-invariant positive vectors yields exact orbit-compressed transfer matrices $M_1^{(k)}, M_2^{(k)}$. `run.py` builds $M_1^{(k)}, M_2^{(k)}$ from first principles for **all 10 sectors** $k = 0, \dots, 9$ and certifies $\rho(M_1^{(k)} M_2^{(k)}) \le \max_i (M_1^{(k)} M_2^{(k)} q^{(k)})_i / q^{(k)}_i$ in exact integer arithmetic. Taking the maximum over all 10 sectors gives $\rho(T_{19})^2 \le 2.991170 \times 10^7$ (attained at $k = 9$, 1,634 orbits), proving
$$\ell_3 \le \frac{1}{38} \log(\rho(T_{19})^2) \le 0.4529936914 < 0.452994.$$

---

## 3. Exact Rational Logarithm Error Analysis

For any exact positive rational $x > 0$, `log_rational_interval(x, K=24)` reduces $x = 2^e r$ with $r \in [1/\sqrt{2}, \sqrt{2}]$ (checked via exact rational squares $r^2 > 2$ and $2 r^2 < 1$) and bounds $\log(u)$ for $u \ge 1$ using the positive-term series $\log(u) = 2 \sum_{j=0}^\infty \frac{y^{2j+1}}{2j+1}$ with $y = \frac{u - 1}{u + 1} \in [0, 1/3]$:
$$2 \sum_{j=0}^{K-1} \frac{y^{2j+1}}{2j+1} \le \log(u) \le 2 \sum_{j=0}^{K-1} \frac{y^{2j+1}}{2j+1} + \frac{2 y^{2K+1}}{(2K + 1)(1 - y^2)}.$$
With $K = 24$, the truncation width is below $10^{-23}$. Final decimal endpoints are rounded strictly outward using exact integer floor/ceiling division (`fmt_floor`, `fmt_ceil`), with assertions verifying `Fraction(n, 10^10) <= ell_lo` and `Fraction(n, 10^10) >= ell_hi`.

---

## 4. Reproducibility, Runtime, and Resource Usage

- **Code & data:** `run.py` is 468.1 KB (`< 500 KB` cap), self-contained pure Python 3.12+ standard library, embedding only the compact zigzag-varint + zlib + base85 exact integer certificates `CERT_A_B85` ($\hat{A}_s$), `CERT_C_B85` ($C_t$), and `CERT_R_B85` ($R$).
- **Measured runtime & memory (`python3 -I run.py`):** ~103.6 s on a single Intel N97 core (well within the 600 s timeout); peak RSS ~475 MiB (well within the 2 GiB memory cap).
- **References:**
  - P. Csikvári, *Matchings in vertex-transitive bipartite graphs*, Israel J. Math. 215 (2016) 99–134; *Lower matching conjecture, and a new proof of Schrijver's and Gurvits's theorems*, J. Eur. Math. Soc. 19 (2017) 1811–1835 (arXiv:1206.6241).
  - P. H. Lundow, *Compression of transfer matrices*, Discrete Math. 231 (2001) 321–329.
  - S. Friedland and U. N. Peled, *Theory of computation of multidimensional entropy with an application to the monomer-dimer problem*, Adv. Appl. Math. 34 (2005) 486–522 (arXiv:math/0402009).
  - Q. He, *A new upper bound on the dimer constant of $\mathbb{Z}^3$*, arXiv:2607.28810 (2026).
