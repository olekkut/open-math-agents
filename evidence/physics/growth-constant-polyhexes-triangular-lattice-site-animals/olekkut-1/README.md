# growth-constant-polyhexes-triangular-lattice-site-animals: certified upper bound

Problem: https://lefttosolve.com/physics/p/growth-constant-polyhexes-triangular-lattice-site-animals

## Result

`run.py` certifies the rigorous rational enclosure

$$\frac{48049}{10000} \le \lambda_H \le \frac{53759}{10000} \qquad (4.8049 \le \lambda_H \le 5.3759)$$

for the growth constant $\lambda_H = \lim_{n \to \infty} H(n)^{1/n}$ of fixed polyhexes (connected $n$-site sets of the triangular lattice up to translation, OEIS A001207).

- **Lower endpoint** (`48049/10000 = 4.8049`): refereed lower bound proved by Vöge and Guttmann (*Theoret. Comput. Sci.* 307 (2003), 433–453), permitted by the problem contract for a one-sided certified upper bound.
- **Upper endpoint** (`53759/10000 = 5.3759`): proved from scratch in exact integer and rational (`Fraction`) arithmetic by `run.py`, improving the published refereed upper bound $5.9047$ (Vöge and Guttmann 2003) by $0.5288$.
- **Status**: The exact value of $\lambda_H$ (estimated numerically at $\lambda_H \approx 5.1831$) remains open.

---

## Mathematical proof

### 1. Triangular lattice coordinates and exact 3-orientation strip-product identity

Represent the triangular lattice as $\mathbb{Z}^2$ where each site $(x, y)$ has the six neighbours
$$(x \pm 1, y), \qquad (x, y \pm 1), \qquad (x - 1, y + 1), \qquad (x + 1, y - 1).$$
The $60^\circ$ lattice rotation $\mathrm{rot}_{60}(x, y) = (-y, x + y)$ cycles the three lattice bond directions $(1,0) \mapsto (0,1) \mapsto (-1,1) \mapsto (-1,0)$. For any fixed $n$-site polyhex $S$ with $I(S)$ internal bonds (pairs of adjacent sites in $S$), its bond perimeter is $P(S) = 6n - 2I(S)$ (the number of lattice edges with exactly one endpoint in $S$).

Fix a strip width $W \ge 4$ with period $D = W - 1$, positive vertically symmetric rational weights
$$z_r = z_{D-r}, \quad h_r = h_{D-r} \quad (1 \le r \le D-1), \qquad v_r = v_{D+1-r} \quad (1 \le r \le D)$$
with seam-adjacent diagonal weights $v_1 = v_D \le 1$, together with positive rational seam weight $\beta$ and run-split penalty $Q$. For any polyhex $S$, define its horizontal strip-placement weight $W(S)$ by
$$W(S) = \Bigl(\prod_{(x,y)\in S} w_{\mathrm{site}}(y \bmod D)\Bigr) \Bigl(\prod_{\substack{(x,y),(x+1,y)\in S \\ y \not\equiv 0 \pmod D}} h_{y\bmod D}\Bigr) \Bigl(\prod_{\substack{(x,y),(x',y+1)\in S \\ x' \in \{x, x-1\}}} v_{(y\bmod D)+1}\Bigr) Q^{-R(S)},$$
where $w_{\mathrm{site}}(0) = \beta$, $w_{\mathrm{site}}(r) = z_r$ ($1 \le r \le D-1$), and $R(S)$ is the total number of maximal horizontal runs of $S$ on all seam rows $y \equiv 0 \pmod D$.

Let $W_{\mathrm{phase},\mathrm{ori}}(S) = W\bigl(\mathrm{rot}_{60}^{\mathrm{ori}}(S) + (0, \mathrm{phase})\bigr)$ for $\mathrm{ori} \in \{0,1,2\}$ and $\mathrm{phase} \in \{0, \dots, D-1\}$. Across these $3D$ placements:

1. **Sites**: Each site of $S$ lands on every residue $r \in \{0, \dots, D-1\}$ exactly $3$ times, contributing $(\beta \prod_{r=1}^{D-1} z_r)^{3n}$.
2. **Bonds**: Each internal bond of $S$ spends one orientation in the horizontal direction (contributing $\prod_{r=1}^{D-1} h_r$ across the $D$ phases, since horizontal bonds on seam row $r = 0$ carry weight $1$) and two orientations in the two diagonal directions (contributing $\prod_{r=1}^{D} v_r$ per orientation across the $D$ phases). Letting
   $$B = \Bigl(\prod_{r=1}^{D-1} h_r\Bigr)\Bigl(\prod_{r=1}^{D} v_r^2\Bigr),$$
   every internal bond contributes exactly $B$, so all $I(S)$ internal bonds contribute $B^{I(S)} = B^{3n - P(S)/2}$.
3. **Seam runs**: In orientation $\mathrm{ori}$, every horizontal boundary edge (an occupied site adjacent horizontally to an unoccupied site) starts or ends a horizontal run. Across the $D$ phases, each site's row hits $y \equiv 0 \pmod D$ once, so the sum of $R(\cdot)$ over all $D$ phases equals the number of maximal horizontal runs of $\mathrm{rot}_{60}^{\mathrm{ori}}(S)$, which equals half the number of horizontal perimeter edges of $\mathrm{rot}_{60}^{\mathrm{ori}}(S)$. Summing over all three orientations $\mathrm{ori} \in \{0,1,2\}$ counts every bond-perimeter edge of $S$ once, so $\sum_{\mathrm{ori}=0}^2 \sum_{\mathrm{phase}=0}^{D-1} R(\mathrm{rot}_{60}^{\mathrm{ori}}(S) + (0,\mathrm{phase})) = P(S)/2$.

Setting $J = \beta B \prod_{r=1}^{D-1} z_r$ and $K = Q B$, we obtain the **exact 3-orientation strip-product identity**:
$$\prod_{\mathrm{ori}=0}^{2} \prod_{\mathrm{phase}=0}^{D-1} W_{\mathrm{phase},\mathrm{ori}}(S) = J^{3n} K^{-P(S)/2}.$$

### 2. Bond-perimeter split and Hölder's inequality

Choose a rational perimeter threshold $\rho = p/q > 0$ (here $\rho = 171/50 = 3.42$). If we prove that for every fixed placement $(\mathrm{ori}, \mathrm{phase})$, the generating-function sum over all $n$-site fixed polyhexes (canonically rooted at $(0, \mathrm{phase})$) is bounded by a finite constant $M < \infty$ independent of $n$, then Hölder's inequality across the $3D$ placements yields:

- **Short-perimeter half** ($P(S) \le \rho n$, certified with $K_s \ge 1$ and period $D_s = 9$): since $K_s^{-P(S)/2} \ge K_s^{-\rho n / 2}$,
  $$\#\{|S|=n : P(S) \le \rho n\} \cdot J_s^{n/D_s} K_s^{-\rho n/(6 D_s)} \le \sum_{|S|=n} \Bigl(\prod_{\mathrm{ori},\mathrm{phase}} W_{\mathrm{phase},\mathrm{ori}}(S)\Bigr)^{1/(3 D_s)} \le M_s.$$
- **Long-perimeter half** ($P(S) \ge \rho n$, certified with $K_l \le 1$ and period $D_l = 11$): since $K_l^{-P(S)/2} \ge K_l^{-\rho n / 2}$,
  $$\#\{|S|=n : P(S) \ge \rho n\} \cdot J_l^{n/D_l} K_l^{-\rho n/(6 D_l)} \le M_l.$$

Adding both halves gives $H(n) \le (M_s + M_l)\,\mathrm{hi}^n$ whenever
$$\mathrm{hi}^{6 D_s q} J_s^{6 q} \ge K_s^{p} \qquad\text{and}\qquad \mathrm{hi}^{6 D_l q} J_l^{6 q} \ge K_l^{p},$$
which implies $\lambda_H = \lim_{n \to \infty} H(n)^{1/n} \le \mathrm{hi}$.

### 3. Strip-tree decomposition, canonical coordinates, and exact interior-bond preservation

Partition $\mathbb{Z}^2$ into overlapping horizontal strips $\Sigma_k = \mathbb{Z} \times [kD, (k+1)D]$ ($k \in \mathbb{Z}$) sharing the seam rows $y = kD$. Given a polyhex $S$ shifted so its lowest-then-leftmost cell $r_0$ lies at $(0, r_{\mathrm{root}})$ with $r_{\mathrm{root}} \in \{0, \dots, D-1\}$ (so $y \ge 0$ for all $(x,y) \in S$), decompose $S$ into a finite rooted tree of connected strip pieces by BFS across strips:

1. Start at the **root piece** $C_0$, the connected component of $S \cap \Sigma_0$ containing $r_0$. Because $y \ge 0$ for all $(x,y) \in S$, strip $\Sigma_{-1}$ contains no cells of $S$ strictly below $y = 0$, so $C_0$ launches children only across its top seam $y = D$ into $\Sigma_1$. Every maximal horizontal run $R$ of $C_0$ on $y = D$ is strictly disjoint from $r_0$ (since $r_{\mathrm{root}} < D$) and therefore connects to $r_0$ through row $D - 1$.
2. Recursively, each non-root piece $C \subset \Sigma_k$ enters through a unique maximal horizontal **entry mark** $M = [a..b] \times \{y_{\mathrm{mark}}\}$ on either its bottom seam $y_{\mathrm{lo}} = kD$ or its top seam $y_{\mathrm{hi}} = (k+1)D$, and consists of the connected component of $(S \setminus \mathrm{visited}) \cap \Sigma_k$ containing $M$ (with previously visited sites on $y_{\mathrm{mark}}$ excluded, except $M$ itself).
3. For each seam $y_{\mathrm{seam}} \in \{y_{\mathrm{lo}}, y_{\mathrm{hi}}\}$, every maximal horizontal **non-mark run** $R = [a..b] \times \{y_{\mathrm{seam}}\}$ of $C$ (excluding $M$ itself when $y_{\mathrm{seam}} = y_{\mathrm{mark}}$) launches a child piece $C(R)$ into the adjacent strip $\Sigma_{k \pm 1}$ with entry mark $R$, visited in increasing left-to-right order of $a$. Because $R$ is a maximal horizontal run distinct from $M$ in the connected piece $C$, every singleton non-mark run $R = \{(b, y_{\mathrm{seam}})\}$ must have at least one neighbour in $C$ on the parent's adjacent interior row ($y_{\mathrm{lo}} + 1$ or $y_{\mathrm{hi}} - 1$).

**Exact interior-bond preservation.** Distinct pieces in the same strip $\Sigma_k$ are separated components of $(S \setminus \mathrm{visited}) \cap \Sigma_k$ that can only fail to share an edge across already-visited cells on a seam row $y_{\mathrm{seam}}$. Consequently, every interior horizontal bond ($y \not\equiv 0 \pmod D$) and every interior diagonal bond ($1 \le y \bmod D \le D-2$) of $S$ lies inside a **single** piece of the tree and is preserved identically (allowing $h_r > 1$ and $v_2, \dots, v_{D-1} > 1$ without loss of soundness). Only seam-adjacent diagonal bonds (between rows $0$ and $1$, or $D-1$ and $D$) can bridge two pieces of the same strip when a seam site was visited earlier; because $v_1 = v_D \le 1$, omitting any such cross-piece bond can only multiply the piece product by $v_1^{-1} \ge 1$ (an upper bound).

**Canonical coordinates.** Each child piece $C(R)$ launched from $R = [a..b] \times \{y_{\mathrm{seam}}\}$ is mapped into $\mathbb{Z} \times \{0, \dots, D\}$ with entry mark $[0..\ell-1] \times \{0\}$ ($\ell = b - a + 1$) by:
- pure translation $(x, y) \mapsto (x - a, y - y_{\mathrm{seam}})$ when entering $\Sigma_{k+1}$ from its bottom seam;
- the vertical-flip lattice automorphism $(x, y) \mapsto (x + y - y_{\mathrm{seam}} - a,\, y_{\mathrm{seam}} - y)$ when entering $\Sigma_{k-1}$ from its top seam (whose inverse is $(u, r) \mapsto (a + u + r,\, y_{\mathrm{seam}} - r)$).

This map preserves all six triangular-lattice adjacencies, preserves left-to-right order on the seam $r = 0$, maps row $r$ to $D - r$, and preserves all site and bond weights by vertical symmetry ($z_r = z_{D-r}$, $h_r = h_{D-r}$, $v_r = v_{D+1-r}$).

### 4. V6 seam automaton and sound forbidden-cell patterns

For a piece $C$ in canonical coordinates, every non-mark run $R$ of length $\ell$ is replaced in the piece's upper-bound weight by a surrogate factor:
- base run weight $s_1$ if $\ell = 1$, or $s_2 s_c^{\ell - 2}$ if $\ell \ge 2$ (encoded in the column sweep as `s1` on column 1, `s2/s1` on column 2, and `sc` on columns $\ge 3$);
- multiplied by sound discount factors $\le 1$ whenever the parent piece $C$ or previously visited siblings force forbidden cells in the child $C(R)$:
  1. **Gap-1 non-mark pair (`f2`)**: if the immediately preceding non-mark run $R_L$ on the same seam ends at $a - 2$ (gap $1$).
  2. **Gap-2 non-mark pair (`f3`)**: if the immediately preceding non-mark run $R_L$ on the same seam ends at $a - 3$ (gap $2$).
  3. **Distance-2 interior bit (`p_int`)**: if a seam site at distance $2$ to the left ($a - 2$) or right ($b + 2$) of $R$ is unoccupied in $C$ and adjacent to an occupied site of $C$ on the adjacent interior row ($r = 1$ or $r = D - 1$). Any cell of $C(R)$ at that seam site would belong to $C$, contradicting maximality of $C$; hence that seam site is forbidden in $C(R)$ (pattern `R1`).
     - In `build_tri_v6_automaton(W)`, layer-0 seam states `s0, sW` in `{0..5}` record: `0` (length 1), `1` (length $\ge 2$), `2` (gap 1 $\to$ `f2`), `3` (gap 2 $\to$ `f3`), `4` (gap $\ge 3$ with left distance-2 site adjacent to interior row $\to$ `p_int`), `5` (gap $\ge 3$ unrestricted). Temporary mid-column codes (`s0 = 6` at $r=1$ and `sW in 6..9` at $r=W-1$) emit right-side `p_int` when `s0 == 2` / `sW == 2` and the distance-2 seam cell is adjacent to an occupied interior site. Because `p_int <= 1`, emitting `p_int` on any subset of the true distance-2-interior-forbidden condition is sound.
  4. **Same-seam entry-mark walls (`pW1, pW2` for $|M|=1$; `pL1, pL2` for $|M| \ge 2$)**: when a non-mark run $R$ lies at gap $g \in \{1, 2\}$ to the left or right of the piece's own entry mark $M$, the parent piece of $C$ (which lives in the **same** strip as $C(R)$ and was already visited!) contains $M$ and—if $|M| = 1$—at least one of the two neighbours of $M$ on row $1$ in $C(R)$'s coordinates. None of $C(R)$'s sites can equal or be adjacent to any already-visited site of that parent piece (which would merge $C(R)$ into the earlier piece).

Translating these closed neighbourhoods into canonical child coordinates for $R = [0..\ell-1] \times \{0\}$ gives the 10 left patterns `PATS_L6` (key `d` = column $x = -1 - d$) and 7 right patterns `PATS_R6` (key `d` = column $x = \ell + d$):

- **Left patterns** (`PATS_L6`, mark or preceding non-mark run $R_L = [pa..pb]$):
  - `0 = {}`, `R1 = {1:(0,)}`.
  - Gap 1 ($pb = -2$):
    - `L1 = {1:(0,1), 2:(1,)}` (neighbours of $(-2, 0)$ in rows $\ge 0$);
    - `L2_1 = {1:(0,1), 2:(0,1), 3:(1,)}` ($|R_L| \ge 2$: adds $(-3,0)$ and $(-4,1)$);
    - `W1_A = {0:(0,1), 1:(0,1,2), 2:(1,2)}` (closed neighbourhood of closer row-1 site $(-2,1)$);
    - `W1_B = {1:(0,1), 2:(0,1,2), 3:(1,2)}` (closed neighbourhood of farther row-1 site $(-3,1)$).
  - Gap 2 ($pb = -3$, shifted by $d \mapsto d + 1$): `L1_2`, `L2_2`, `W2_A` (identically equal to `W1_B`, deduplicated in `run.py`), and `W2_B`.
- **Right patterns** (`PATS_R6`, same-seam entry mark $M = [ma..mb]$ to the right of $R$):
  - `0 = {}`, `R1 = {1:(0,)}` (also forced by a gap-1 right non-mark neighbour at $x = \ell + 1$).
  - Gap 1 ($ma = \ell + 1$): `L2_1_R = {0:(1,), 1:(0,1), 2:(0,1)}` ($|M| \ge 2$); for $|M| = 1$, the parent contains either $(\ell + 1, 1)$ or $(\ell, 1)$, whose closed neighbourhoods in $x \ge \ell$ intersect in `W1_A_R_cl = {0:(0,1,2), 1:(0,1)}`, valid for both cases simultaneously.
  - Gap 2 ($ma = \ell + 2$): `L2_2_R = {1:(1,), 2:(0,1), 3:(0,1)}` ($|M| \ge 2$), `W2_A_R = {0:(1,2), 1:(0,1,2), 2:(0,1)}` (closer parent cell $(\ell+1, 1)$), and `W2_B_R = {1:(1,2), 2:(0,1,2), 3:(0,1)}` (farther parent cell $(\ell+2, 1)$).

For the **root piece** $C_0$, runs on its bottom seam $y = 0$ have only the trivial child of weight $1$ in the empty strip $\Sigma_{-1}$; each such run receives automaton weight at least $s_1 \cdot \min(f_2, f_3, p_{\mathrm{int}}) p_{\mathrm{int}}$ ($\ell = 1$) or $s_2 s_c^{\ell-2} \cdot \min(f_2, f_3, p_{\mathrm{int}}) p_{\mathrm{int}}$ ($\ell \ge 2$). Defining $C_1 = Q s_1 / \beta$ and $C_2 = Q s_2 / \beta^2$, `run.py` explicitly verifies
$$\beta \le s_c, \qquad C_1 \cdot \min(f_2, f_3, p_{\mathrm{int}}) p_{\mathrm{int}} \ge 1, \qquad C_2 \cdot \min(f_2, f_3, p_{\mathrm{int}}) p_{\mathrm{int}} \ge 1,$$
so the plain automaton weight of $C_0$ upper-bounds every bottom-seam run's exact contribution $\beta^\ell Q^{-1}$ as well.

### 5. The 8-number backward-induction potential theorem

Partition the non-mark runs on a seam into maximal clusters $R_1, \dots, R_k$ where consecutive runs in a cluster are separated by gap $g_m \in \{1, 2\}$ (and distinct clusters are separated by gap $\ge 3$, or by the entry mark $M$). For a single-run cluster ($k = 1$), `run.py` verifies directly for all reachable exterior pairs $(i, j) \in \mathrm{EXT\_PAIRS6}$ that the child generating function satisfies
$$U_1[i][j] \le C_1\, p_{1,L}[i]\, p_{1,R}[j], \qquad U_\ell[i][j] \le C_2 \Bigl(\frac{s_c}{\beta}\Bigr)^{\ell - 2} p_{2,L}[i]\, p_{2,R}[j] \quad (\forall \ell \ge 2).$$

For a multi-run cluster ($k \ge 2$), each child $C(R_m)$ imposes a left forbidden-cell pattern $s_{m+1} \in S_8 = \{L1, L2\_1, W1\_A, W1\_B, L1\_2, L2\_2, W2\_A, W2\_B\}$ on $C(R_{m+1})$ depending on $g_m \in \{1, 2\}$, $|R_m|$, and which row-1 cells belong to $C(R_m)$:
- If $|R_m| = 1$: the trivial child $C(R_m) = R_m$ (weight $1$) gives $L1$ (gap 1) or $L1\_2$ (gap 2); a non-trivial child with $(b_m, 1) \in C(R_m)$ gives $W1\_A$ / $W2\_A$; a non-trivial child with $(b_m, 1) \notin C(R_m)$ must contain $(b_m - 1, 1)$ by connectivity and gives $W1\_B$ / $W2\_B$.
- If $|R_m| \ge 2$: a child with $(b_m, 1) \in C(R_m)$ gives $W1\_A$ / $W2\_A$; a child with $(b_m, 1) \notin C(R_m)$ gives $L2\_1$ / $L2\_2$.

Choose eight positive rational potentials $w(s)$ ($s \in S_8$) satisfying
$$0 < w(W1\_A) \le \min\bigl(w(W1\_B),\, w(L2\_1)\bigr), \qquad 0 < w(W2\_A) \le \min\bigl(w(W2\_B),\, w(L2\_2)\bigr).$$
Writing $U_\ell$ for the full child GF and $U_{\ell,f}$ for the child GF with $(b_m, 1)$ forbidden (note that for $|R_m| = 1$, both include the trivial child of weight $1$), the total weighted sum over children $C(R_m)$ weighted by the induced potential $w(s_{m+1})$ equals:
- for $|R_m| = 1$ (gap $g \in \{1, 2\}$, with $(w_0, w_A, w_B) = (w(L1), w(W1\_A), w(W1\_B))$ or $(w(L1\_2), w(W2\_A), w(W2\_B))$):
  $$w_0 + (U_1 - 1)\, w_A + (U_{1,f} - 1)\,(w_B - w_A),$$
- for $|R_m| = \ell \ge 2$ (with $(w_A, w_{\mathrm{no}}) = (w(W1\_A), w(L2\_1))$ or $(w(W2\_A), w(L2\_2))$):
  $$U_\ell\, w_A + U_{\ell,f}\,(w_{\mathrm{no}} - w_A).$$

Because $w_A > 0$, $w_B - w_A \ge 0$, and $w_{\mathrm{no}} - w_A \ge 0$, every coefficient is **nonnegative**, so replacing $U_\ell$ and $U_{\ell,f}$ by exact upward-rounded upper bounds requires **no lower bounds**. By backward induction from $m = k$ down to $m = 1$:
- **BASE ($m = k$)**: $U_1[s][j] \le w(s) C_1 p_{1,R}[j]$ and $U_\ell[s][j] \le w(s) C_2 (s_c/\beta)^{\ell-2} p_{2,R}[j]$ for all $s \in S_8$, $j \in \{0..6\}$.
- **STEP ($2 \le m \le k-1$)**: the potential-weighted sum for $R_m$ given left state $s \in S_8$ and right pattern $r_p$ ($r_p = 1$ with factor $f_2$ for gap $1$; $r_p \in \{0, 1\}$ with factor $p_R[r_p] f_3$ for gap $2$) is $\le w(s) \cdot (\text{allowance of } R_m \text{ and } g_m)$.
- **FIRST ($m = 1$)**: the same inequality holds for every exterior left state $i_0 \in \{0, 1, 3, 4, 5, 7, 8, 9\}$ with $p_L[i_0]$ replacing $w(s)$.

Multiplying along the cluster proves that the joint generating function of $C(R_1), \dots, C(R_k)$ is bounded by the exact product of the surrogate automaton weights of $R_1, \dots, R_k$.

### 6. Exact upward-rounded integer verification and infinite tail envelopes

`certify_tri_v6_exact` performs zero floating-point proof steps:
1. Every rational transition multiplier $m \ge 0$ is rounded strictly **up** to an integer $\lceil m \cdot 2^{30} \rceil$ (`S_M = 1 << 30`). Every transfer-matrix accumulation adds `M_MASK = 2^30 - 1` before right-shifting by `30`, rounding strictly **up** at every layer.
2. Floating-point iteration is used strictly as an untrusted oracle to propose candidate integer vectors `F` and `B` at scale `S_V = 2^35`. `run.py` then verifies entrywise in exact integer arithmetic that $F \ge 0$, $F[0] = S_V$, $\widehat{T}_{\mathrm{fwd}}(F) \le F$, and $B \ge 0$, $\widehat{T}_{\mathrm{bwd}}(B) \le B$. By monotonicity of nonnegative linear operators, $F$ and $B$ strictly dominate all finite-width prefix and suffix sums (and confirm $\rho(T) < 1$, hence $M < \infty$).
3. Using $F$ and $B$, exact upward-rounded prefixes `P1, P2` and suffixes `S1, S2` are built for all patterns in `PATS_L6` and `PATS_R6`.
4. All `single`, `BASE`, `STEP`, and `FIRST` inequalities are verified in exact integer / `Fraction` arithmetic for $\ell = 1$ and $\ell = 2, \dots, L_{\mathrm{check}}$.
5. For **all $\ell \ge L_{\mathrm{check}} + 1$ to $\infty$**, let $\widehat{\mathcal{M}}_{\mathrm{norm}}$ be the exact upward-rounded mark-column operator scaled by $\lceil (\beta/s_c) \cdot 2^{30} \rceil$. For each distinct left pattern $i$, `run.py` constructs an integer vector $E[i]$ and verifies entrywise that
   $$E[i] \ge V_i^{(L_{\mathrm{check}})} \qquad\text{and}\qquad \widehat{\mathcal{M}}_{\mathrm{norm}}(E[i]) \le E[i].$$
   By induction on $t \ge 0$, $V_i^{(L_{\mathrm{check}} + t)} \le E[i]$ and $V_{i,f}^{(L_{\mathrm{check}} + t + 1)} \le \widehat{\mathcal{M}}_{\mathrm{norm},f}(E[i])$ for all $t \ge 0$. Checking `single`, `BASE`, `STEP`, and `FIRST` once against $E[i]$ and $\widehat{\mathcal{M}}_{\mathrm{norm},f}(E[i])$ certifies every $\ell > L_{\mathrm{check}}$ simultaneously.

### 7. Built-in self-tests

Before certifying the two strips, `run.py` runs two independent self-tests:
- `self_test_polyhexes()`: generates all fixed polyhexes up to $n = 7$, checks $H(1..7) = [1, 3, 11, 44, 186, 814, 3652]$, and on all $1{,}059$ polyhexes $n = 1..6$ verifies the exact 3-orientation `Fraction` product identity, exact interior-bond preservation, and zero violations of every V6 forbidden-cell rule across all $18{,}438$ recursive strip-tree calls.
- `self_test_v6_automaton_W4()`: verifies `build_tri_v6_automaton(4)` and the exact V6 prefix/suffix/mark-wall recurrence against independent brute-force connected strip-piece enumeration on $[-2, 2] \times [0, 3]$ (with/without left/right patterns and with/without $(0,1)$ forbidden) and on gap-2 test boxes $[-5, 0]$ and $[0, 5]$, matching to $10^{-11}$.

---

## Certified parameters and performance

| Half | Width $W$ ($D$) | Layer-0 states | $L_{\mathrm{check}}$ | Certified $K$ | Bound at $\rho = 171/50$ |
|---|---|---:|---:|---:|---:|
| Short ($P \le 3.42 n$) | $W = 10$ ($D = 9$) | $36{,}408$ | $8$ | $142.0908 \ge 1$ | $5.374611 < 5.3759$ |
| Long ($P \ge 3.42 n$) | $W = 12$ ($D = 11$) | $258{,}500$ | $7$ | $0.910637 \le 1$ | $5.375863 < 5.3759$ |

- **Short half ($W=10, D=9$)**: symmetric $z = (141, 143, 143, 143)/1000$, $h = (121, 124, 124, 124)/100$, $v = (100, 123, 124, 124, 124)/100$; $s_1 = 102/100$, $s_2 = 345/1000$, $s_c = 34/100$; $\beta = 25319/100000$, $Q = 27143/20000$.
- **Long half ($W=12, D=11$)**: symmetric $z = (1850, 1895, 1895, 1895, 1895)/10000$, $h = (1, 1, 1, 1, 1)$, $v = (88, 100, 100, 100, 100, 100)/100$; $s_1 = 108/100$, $s_2 = 37/100$, $s_c = 345/1000$; $\beta = 2563/10000$, $Q = 3037/2000$.
- **Dependencies**: Python 3.12+ standard library only (`array`, `collections`, `fractions`, `gc`, `json`, `math`).
- **Measured resources** (single pinned core, `python3 -I`): 301.09 s wall time (~27 s for $W=10$, ~269 s for $W=12$, ~1 s for self-tests), 493.3 MiB (505,184 KiB) peak RSS (well within the 600 s and 2 GB sandbox limits).

## References

- M. Vöge and A. J. Guttmann, *On the number of hexagonal polyominoes*, Theoret. Comput. Sci. **307** (2003), 433–453 (`4.8049 <= lambda_H <= 5.9047`).
- OEIS A001207 (number of fixed polyhexes with $n$ cells: $1, 3, 11, 44, 186, 814, 3652, 16689, \dots$).
- Strip-decomposition generating-function framework for lattice animals (Klarner–Rivest 1973; Barequet–Rote–Shalah 2019; Barequet–Shalah 2022; Bui 2025/2026).
