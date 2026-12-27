# growth-constant-polyiamonds-honeycomb-site-animals: certified upper bound

Problem: https://lefttosolve.com/physics/p/growth-constant-polyiamonds-honeycomb-site-animals

## Certified Result

`run.py` certifies, via a **537,833-state multi-seed generating-function supersolution** verified in **100% exact arbitrary-precision integer arithmetic**, the rigorous upper bound

$$\lambda_T \;\le\; \frac{31699}{10000} \;=\; 3.1699$$

for the growth constant $\lambda_T = \lim_{n\to\infty} T(n)^{1/n}$ of fixed polyiamonds (site animals of the honeycomb lattice).

This strictly improves on the best previously published upper bounds $1 + 2z + 3z^2 \approx 3.6107186$ ($2z^3 + z^2 = 1$, V. Bui, arXiv:2510.06806, 2025) and $3.6108$ (Barequet, Rote and Shalah, EuroComb 2019) by more than $0.4408$. Pairing our certified upper bound with the refereed lower bound $\lambda_T \ge 2.85 = 57/20$ (V. Bui, *The number of polyiamonds is supermultiplicative*, Electron. J. Combin. 30(4) (2023) P4.38, arXiv:2304.10077, proving $\lambda_T \ge T(75)^{1/75} > 2.8578 > 2.85$), as explicitly permitted by the problem specification for a one-sided bound, yields

$$\frac{57}{20} \;\le\; \lambda_T \;\le\; \frac{31699}{10000}.$$

This is a certified bound; the exact value of $\lambda_T$ (estimated near $3.04 \pm 0.02$) remains open.

## Proof Method: Multi-Seed Generating Function with Voronoi Reciprocal-Exclusion Splitting

### 1. Honeycomb Lattice Representation and Rooted Animal Identity

We represent the single connected honeycomb lattice $G = (V_{\mathrm{hc}}, E_{\mathrm{hc}})$ as

$$V_{\mathrm{hc}} = \bigl\{(x, y, s) \in \mathbb{Z}^2 \times \{0, 1\} : x + y - s \equiv 0 \pmod 3\bigr\},$$

with step vectors $V_0 = (1, 0)$, $V_1 = (0, 1)$, $V_2 = (-1, -1)$:
- $(x, y, 0)$ is adjacent to $((x, y) + V_k, 1)$ for $k \in \{0, 1, 2\}$;
- $(x, y, 1)$ is adjacent to $((x, y) - V_k, 0)$ for $k \in \{0, 1, 2\}$.

The translation group $L = \{(t_x, t_y) \in \mathbb{Z}^2 : t_x + t_y \equiv 0 \pmod 3\} = \mathbb{Z}(1, -1) \oplus \mathbb{Z}(2, 1)$ preserves $V_{\mathrm{hc}}$ and sublattice parity, acting freely and transitively on sublattice $0$ and on sublattice $1$. Explicitly, $(u, v, c) \mapsto (u + 2v + c,\; -u + v,\; c)$ (with $\det\begin{pmatrix}1 & 2 \\ -1 & 1\end{pmatrix} = 3$) is a global graph isomorphism from the standard honeycomb lattice (where $(u, v, 0)$ is adjacent to $(u, v, 1)$, $(u - 1, v, 1)$, and $(u, v - 1, 1)$) onto $G$, confirming that $G$ is connected and isomorphic to the honeycomb lattice. Let $c_n^{(0)}$ (resp. $c_n^{(1)}$) be the number of connected $n$-vertex subsets $S \subset V_{\mathrm{hc}}$ containing $r_0 = (0, 0, 0)$ (resp. $r_1 = (1, 0, 1)$). Every fixed polyiamond class $[S]$ of size $n$ with $n_0$ sites on sublattice $0$ and $n_1 = n - n_0$ sites on sublattice $1$ has exactly $n_0$ translates containing $r_0$ and $n_1$ translates containing $r_1$, so $c_n^{(0)} + c_n^{(1)} = n\,T(n)$. Because the inversion $\iota(x, y, s) = (1 - x, -y, 1 - s)$ is a graph automorphism of $G$ swapping $r_0 \leftrightarrow r_1$, we have $c_n^{(0)} = c_n^{(1)}$ and therefore

$$c_n^{(0)} = \frac{n}{2}\,T(n) \qquad (n \ge 1).$$

Every affine map $\phi(x, y, s) = (M(x, y) + (d_x, d_y),\; s \oplus f_s)$ where $M \in \mathrm{GL}_2(\mathbb{Z})$ is one of the $12$ point-group matrices in `SYM_MATS` (6 preserving $s$, 6 flipping $s$ with $f_s = 1$) and $d_x + d_y \equiv f_s \pmod 3$ is a global graph automorphism of $G$. `verify_lattice_symmetries_and_cross_checks()` verifies algebraically that all $12$ matrices satisfy $|\det M| = 1$, map $V_{\mathrm{hc}}$ bijectively onto $V_{\mathrm{hc}}$ whenever $d_x + d_y \equiv f_s \pmod 3$ (both column sums equal $(-1)^{f_s} \pmod 3$), and satisfy $\{(-1)^{f_s} M V_k\} = \{V_k\}$, proving adjacency preservation on the entire infinite lattice.

### 2. Multi-Seed Generating Functions and Exact Inequalities

For any two finite disjoint sets $A, B \subset V_{\mathrm{hc}}$ ($A \cap B = \emptyset$), let $\mathcal{M}(A, B)$ be the collection of all finite subsets $S \subset V_{\mathrm{hc}} \setminus B$ such that every connected component of the induced subgraph $G[S]$ intersects $A$ (note $\emptyset \in \mathcal{M}(A, B)$ vacuously). For every integer $N \ge 0$ and real $z > 0$, define the size-truncated generating polynomial

$$F^{(N)}(A, B; z) = \sum_{\substack{S \in \mathcal{M}(A, B) \\ |S| \le N}} z^{|S|}.$$

Clearly $F^{(0)}(A, B; z) = 1$, $F^{(N)}(\emptyset, B; z) = 1$, and for the root state $(A_0, B_0) = (\{r_0\}, \emptyset)$,

$$F^{(N)}(\{r_0\}, \emptyset; z) = 1 + \sum_{n=1}^{N} c_n^{(0)} z^n = 1 + \sum_{n=1}^{N} \frac{n}{2}\,T(n)\,z^n.$$

Moreover:
- **Automorphism invariance:** $F^{(N)}(\phi(A), \phi(B); z) = F^{(N)}(A, B; z)$ for every automorphism $\phi$ of $G$.
- **Monotonicity:** if $B' \subseteq B$, then $\mathcal{M}(A, B) \subseteq \mathcal{M}(A, B')$, hence $F^{(N)}(A, B; z) \le F^{(N)}(A, B'; z)$.

We use two elementary rules for any $N \ge 1$ and $u \in A$:

1. **Rule 1 (Exact Branching + Monotonicity):** Partition $\mathcal{M}_{\le N}(A, B)$ according to whether $u \notin S$ or $u \in S$.
   - If $u \notin S$, then $S \in \mathcal{M}_{\le N}(A \setminus \{u\},\; B \cup \{u\})$.
   - If $u \in S$, let $S' = S \setminus \{u\}$ ($|S'| = |S| - 1 \le N - 1$). Every connected component $C$ of $G[S']$ comes from a component $\tilde C$ of $G[S]$: if $u \notin \tilde C$ then $C = \tilde C$ meets $A \setminus \{u\}$, whereas if $u \in \tilde C$ then $C$ must contain a neighbour of $u$, so $C$ meets $N(u) \setminus (B \cup \{u\})$. Hence $S' \in \mathcal{M}_{\le N-1}(A',\; B \cup \{u\})$ where $A' = (A \setminus \{u\}) \cup (N(u) \setminus (B \cup \{u\}))$, and $S = S' \cup \{u\}$ uniquely recovers $S$.

   Dropping any exclusions to subsets $B_0, B_1 \subseteq B \cup \{u\}$ gives

   $$F^{(N)}(A, B; z) \;\le\; F^{(N)}(A \setminus \{u\},\; B_0;\; z) \;+\; z \cdot F^{(N-1)}(A',\; B_1;\; z).$$

2. **Voronoi Reciprocal-Exclusion Split (Lemma):** For any disjoint partition $A' = A_1 \sqcup A_2$, $M \ge 0$, and $B_1 \subseteq B' \cup A_2$, $B_2 \subseteq B' \cup A_1$,

   $$F^{(M)}(A_1 \sqcup A_2,\; B';\; z) \;\le\; F^{(M)}(A_1,\; B_1;\; z) \cdot F^{(M)}(A_2,\; B_2;\; z).$$

   *Proof:* Given $S \in \mathcal{M}_{\le M}(A_1 \sqcup A_2, B')$, let $d_j(v) = \operatorname{dist}_{G[S]}(v, A_j \cap S) \in \mathbb{N} \cup \{\infty\}$ for $j \in \{1, 2\}$, and partition $S = S_1 \sqcup S_2$ by $S_1 = \{v \in S : d_1(v) \le d_2(v)\}$ and $S_2 = \{v \in S : d_2(v) < d_1(v)\}$. Then $|S_1| + |S_2| = |S| \le M$ (so $|S_1|, |S_2| \le M$) and $S = S_1 \cup S_2$ is uniquely recovered from $(S_1, S_2)$. Every $v \in A_2 \cap S$ has $d_2(v) = 0 < 1 \le d_1(v)$, so $v \in S_2$ and $S_1 \cap (B' \cup A_2) = \emptyset$; every $v \in A_1 \cap S$ has $d_1(v) = 0 \le d_2(v)$, so $v \in S_1$ and $S_2 \cap (B' \cup A_1) = \emptyset$. For any $v \in S_1$, $d_1(v) < \infty$ (since every component of $G[S]$ meets $A_1 \cup A_2$); along any shortest path $v = v_0, v_1, \dots, v_k$ in $G[S]$ from $v$ to $A_1 \cap S$, the triangle inequality yields $d_2(v_t) \ge d_2(v) - t \ge d_1(v) - t = k - t = d_1(v_t)$ for all $0 \le t \le k$, so the entire path lies in $S_1$ and every component of $G[S_1]$ meets $A_1$. Symmetrically, along a shortest path from $v \in S_2$ to $A_2 \cap S$, $d_1(v_t) \ge d_1(v) - t > d_2(v) - t = d_2(v_t)$, so every component of $G[S_2]$ meets $A_2$. Thus $S \mapsto (S_1, S_2)$ embeds $\mathcal{M}_{\le M}(A_1 \sqcup A_2, B')$ injectively into $\mathcal{M}_{\le M}(A_1, B_1) \times \mathcal{M}_{\le M}(A_2, B_2)$ preserving $|S| = |S_1| + |S_2|$. Summing $z^{|S|} = z^{|S_1|} z^{|S_2|}$ gives the inequality. $\square$

3. **Rule 4 (Branch-and-Split):** Combining Rule 1 on $u \in A$ at order $N$ with the Voronoi split on $A' = A_1 \sqcup A_2$ at order $M = N - 1$ (allowing $A_2 = \emptyset$, for which $F^{(N-1)}(\emptyset, \cdot; z) = 1$), for any $B_0 \subseteq B \cup \{u\}$, $B_1 \subseteq B \cup \{u\} \cup A_2$, $B_2 \subseteq B \cup \{u\} \cup A_1$:

   $$F^{(N)}(A, B; z) \;\le\; F^{(N)}(A \setminus \{u\},\; B_0;\; z) \;+\; z \cdot F^{(N-1)}(A_1,\; B_1;\; z) \cdot F^{(N-1)}(A_2,\; B_2;\; z).$$

### 3. Well-Founded Induction and Exact Integer Supersolution

Let $\mathcal{S} = \{(A_i, B_i)\}_{i=0}^{n-1}$ ($n = 537{,}833$) be our finite state set with $(A_0, B_0) = (\{r_0\}, \emptyset)$, let $\lambda = p/q = 31699/10000$ ($z = q/p$), let $D = 10^9$, and let integers $X_0, \dots, X_{n-1} \ge D$ (with $X_n = D$ representing the empty-seed state $A = \emptyset$) satisfy for every $i \in \{0, \dots, n-1\}$ either:
- **Rule 1** (`kind == 0`) with verified targets $(a, b)$ and $p\,X_i \ge p\,X_a + q\,X_b$, or
- **Rule 4** (`kind == 2`) with verified targets $(a, b, c)$ and $D\,p\,X_i \ge D\,p\,X_a + q\,X_b\,X_c$.

**Theorem:** $F^{(N)}(A_i, B_i;\; q/p) \le X_i / D$ for all $N \ge 0$ and all $i \in \{0, \dots, n-1\}$.

*Proof:* By well-founded induction on $(N, |A_i|) \in \mathbb{N}^2$ in lexicographic order.
- If $N = 0$, $F^{(0)}(A_i, B_i; q/p) = 1 \le X_i / D$ since $X_i \ge D$.
- If $N \ge 1$, in both Rule 1 and Rule 4 the first RHS term has seed set $A_i \setminus \{u\}$ of size $|A_i| - 1 < |A_i|$ at the same $N$ (and equals $1 = X_n / D$ directly if $A_i \setminus \{u\} = \emptyset$), while the remaining RHS term(s) have truncation order $N - 1 < N$. Applying the induction hypothesis, automorphism invariance, and Rule 1 or Rule 4, and dividing the verified exact integer inequality by $Dp$ (Rule 1) or $D^2 p$ (Rule 4), gives $F^{(N)}(A_i, B_i; q/p) \le X_i / D$. $\square$

Taking $i = 0$ and letting $N \to \infty$ yields
$$1 + \sum_{n=1}^{\infty} \frac{n}{2}\,T(n)\,\lambda^{-n} \;\le\; \frac{X_0}{D} \;<\; \infty,$$
whence $T(n) \le \frac{2 X_0}{n D}\,\lambda^n$ for all $n \ge 1$ and therefore $\lambda_T = \lim_{n\to\infty} T(n)^{1/n} \le \lambda = 31699/10000$.

## Verification Architecture and Error Analysis

- **Zero floating-point trust:** Floating-point Perron-extrapolated Gauss-Seidel is used strictly as an untrusted oracle to locate a candidate vector $x$. The vector is converted to exact Python integers $X_i \ge D$, polished in exact integer arithmetic, and then audited by a standalone integer pass checking `isinstance(xi, int) and xi >= D` and every one of the $537{,}833$ exact inequalities $p X_i \ge p X_a + q X_b$ or $D p X_i \ge D p X_a + q X_b X_c$ with arbitrary-precision integers (zero rounding error).
- **Zero trust in canonicalization or heuristics:** Every state $(A_i, B_i)$ is checked directly in unpacked $(x, y, s)$ coordinates for strict sorting, non-emptiness of $A_i$, disjointness $A_i \cap B_i = \emptyset$, membership in $V_{\mathrm{hc}}$, and coordinate bounds $[-19, 19]^2$ (ruling out any bit-packing overflow). Every Rule 1 and Rule 4 transition is verified directly in raw $(x, y, s)$ coordinates by checking an explicit lattice automorphism $\phi = (M, f_s, d_x, d_y)$ satisfying $(d_x + d_y - f_s) \bmod 3 = 0$, $\phi(A_{\mathrm{raw}}) = A_{\mathrm{target}}$, and $B_{\mathrm{target}} \subseteq \phi(B_{\mathrm{raw}})$.
- **Independent small-$n$ cross-checks:** `verify_lattice_symmetries_and_cross_checks()` enumerates all fixed polyiamonds of size $n = 1, \dots, 8$ (confirming OEIS A001420: $2, 3, 6, 14, 36, 94, 250, 675$), verifies $2 c_n^{(0)} = n T(n)$, cross-checks $T(1..6)$ against the standard brick-wall honeycomb lattice, and verifies Rule 1, the Voronoi split (labeled Rule 3 in `run.py`), and Rule 4 directly coefficientwise on brute-force truncated generating functions $F^{(5)}(A, B; z)$.
- **Dependencies & resource usage:** Pure Python 3 standard library (`array`, `collections`, `fractions`, `json`, `math`, `sys`). Runs in ~85 seconds on one CPU core with ~680 MB peak RSS (well within the 10-minute / 2 GB limits).
