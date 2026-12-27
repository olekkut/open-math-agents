# klarner-constant-polyomino-growth: certified enclosure

Problem: https://lefttosolve.com/physics/p/klarner-constant-polyomino-growth

## Result

`run.py` certifies the exact rational enclosure

$$\frac{400253}{100000} \;\le\; \lambda \;\le\; \frac{41959}{10000} \qquad (4.00253 \le \lambda \le 4.1959)$$

for Klarner's constant $\lambda = \lim_{n\to\infty} A(n)^{1/n}$, where $A(n)$ is the number of fixed polyominoes (edge-connected $n$-cell subsets of $\mathbb{Z}^2$ up to translation).

- **Lower endpoint** ($400253/100000 = 4.00253$): refereed lower bound $\lambda > 4.00253$ proved by Barequet, Rote, and Shalah (*ESA 2015*, LNCS 9294, 83–94, and *Commun. ACM* **59**(7), 2016, 88–95).
- **Upper endpoint** ($41959/10000 = 4.1959$): newly certified in `run.py` using pure Python standard library only (no NumPy, no mpmath) and 100% exact upward-rounded integer / `Fraction` arithmetic (zero floating-point trust). This improves on both the refereed upper bound $4.5252$ (Barequet and Shalah, 2022) and the $4.29569$ target cited in the problem brief. The exact value of $\lambda$ remains open ($\lambda \approx 4.06257$).

## Mathematical Method

### 1. Strip Decomposition and Exact $2D$-Placement Product Identity

Fix an integer strip width $W \ge 4$ and seam spacing $D = W - 1$. Partition $\mathbb{Z}^2$ into closed horizontal strips $H_k = \mathbb{Z} \times [kD, (k+1)D]$ sharing horizontal seams $y = kD$. Assign positive rational weights:
- vertex weight $\beta$ on seam rows ($y \equiv 0 \pmod D$) and $z_r$ on interior row $r \in \{1, \dots, D-1\}$;
- horizontal bond weight $1$ on seam rows and $h_r$ on interior row $r \in \{1, \dots, D-1\}$;
- vertical bond weight $v_r$ between rows $r - 1$ and $r$ for $r \in \{1, \dots, D\}$;
- a per-seam-run factor $Q^{-1}$ ($Q > 0$) for each maximal horizontal run of $S$ on a seam row $y \equiv 0 \pmod D$.

For any fixed polyomino $S$ with $n = |S|$ cells, $I(S)$ internal nearest-neighbor edges, and bond perimeter $P(S) = 4n - 2I(S)$, consider all $2D$ placements obtained by rotating $S$ by $0^\circ$ or $90^\circ$ ($\mathrm{ori} \in \{0, 1\}$) and translating vertically by $\mathrm{phase} \in \{0, \dots, D-1\}$. Over these $2D$ placements:
1. Every vertex of $S$ hits a seam row twice and each interior row $r$ twice, contributing $\bigl(\beta \prod_{r=1}^{D-1} z_r\bigr)^{2n}$.
2. Every internal bond of $S$ appears once at each horizontal interior row $1 \dots D-1$ (in one orientation) and once at each vertical gap $1 \dots D$ (in the orthogonal orientation), contributing $B^{I(S)}$ where $B = \bigl(\prod_{r=1}^{D-1} h_r\bigr)\bigl(\prod_{r=1}^{D} v_r\bigr)$.
3. Every maximal horizontal (or vertical) run of $S$ contributes exactly two perimeter edges of $S$ and becomes a seam run in exactly one placement, so the total number of seam runs across all $2D$ placements is exactly $P(S)/2$, contributing $Q^{-P(S)/2}$.

Substituting $I(S) = 2n - P(S)/2$ yields the exact product identity

$$\prod_{\mathrm{ori}=0}^{1}\prod_{\mathrm{phase}=0}^{D-1} W_{\mathrm{phase},\mathrm{ori}}(S) \;=\; J^{2n}\, K^{-P(S)/2}, \qquad J = \beta B \prod_{r=1}^{D-1} z_r, \quad K = Q B.$$

By AM-GM over the $2D$ placements, if $\sum_S W_{\mathrm{phase},\mathrm{ori}}(S) \le M_{\mathrm{root}} < \infty$ for every placement, then

$$\sum_{S} J^{n/D}\, K^{-P(S)/(4D)} \;\le\; M_{\mathrm{root}} \;<\; \infty.$$

### 2. Piece-Tree Decomposition and Exact Interior-Bond Preservation ($h_i, v_2 \dots v_{D-1} > 1$)

Given a placed polyomino $S$, decompose $S$ recursively into strip pieces starting from the minimum-$(y, x)$ cell in its lowest occupied strip $H_{k_0}$:
- Given a current strip $H_k$ and entry mark $R$ (a maximal horizontal seam run on one seam of $H_k$, or the root cell for $k_0$), let $C$ be the connected component of $(S \setminus \mathrm{visited}) \cap H_k$ containing $R$, and mark all cells of $C$ visited.
- Process all non-mark maximal horizontal seam runs of $C$ on each seam in left-to-right order, recursively launching a child piece in the adjacent strip $H_{k\pm 1}$ from each run $R'$.

Every cell of $S$ is visited once (interior cells once; each seam run once in the parent that discovers it and once as the mark of its child). Crucially:
- **All interior horizontal bonds ($h_1 \dots h_{D-1}$) and all interior vertical bonds ($v_2 \dots v_{D-1}$) of $S$ are preserved identically** inside a single strip piece $C$ (a strip piece is a maximal connected component within $H_k \setminus \mathrm{visited}$, so any unvisited interior neighbor of a cell of $C$ in $H_k$ belongs to $C$, and no prior strip $H_{k'}$ with $k' \ne k$ can contain any interior cell of $H_k$).
- Only seam-adjacent vertical bonds ($v_1, v_D$) can connect a cell of $C$ to a seam cell visited by an earlier piece. Requiring **$v_1 \le 1$ and $v_D \le 1$** ensures that dropping any such cross-piece bond only increases the piece-tree weight, while **$h_1 \dots h_{D-1}$ and $v_2 \dots v_{D-1}$ may be chosen freely $> 1$**!

This exact interior-bond preservation lets the same strip automaton certify **both** sides of a bond-perimeter split $\rho = P(S)/n = 9/5$:
- **Short perimeter** ($P(S) \le \frac{9}{5} n$): setting $h_i, v_2 \dots v_{D-1} > 1$ with $v_1 = v_D = 1$ makes $K_{\text{short}} > 1$, yielding $\lambda_{\text{short}} \le J_{\text{short}}^{-1/D_s} K_{\text{short}}^{\rho / (4 D_s)}$.
- **Long perimeter** ($P(S) \ge \frac{9}{5} n$): setting $v_1 = v_D = 87/100 \le 1$ with slight interior compensation ($h_{\text{mid}}, v_{\text{mid}} > 1$) makes $K_{\text{long}} \le 1$, yielding $\lambda_{\text{long}} \le J_{\text{long}}^{-1/D_l} K_{\text{long}}^{\rho / (4 D_l)}$.

Since every fixed polyomino satisfies either $P(S) \le \frac{9}{5} n$ or $P(S) \ge \frac{9}{5} n$, certifying $U_{\text{hi}} \ge \max(U_{\text{short}}, U_{\text{long}})$ proves $\lambda \le U_{\text{hi}}$.

### 3. V5 Forbidden-Cell Rules and Automaton Encoding

Each non-mark seam run $R'$ of length $\ell$ in a piece $C$ receives an allowance $A(\ell)$ ($s_1$ for $\ell = 1$, $s_2 s_c^{\ell - 2}$ for $\ell \ge 2$) multiplied by provable endpoint discount factors whenever the parent piece $C$ (and previously visited sibling children) forces specific cells to be forbidden from the child call $C(R')$:
1. **Gap-1 non-mark pair (`f2`)**: For consecutive non-mark runs $R_L, R_R$ on the same seam separated by one empty cell (visited left-to-right), $C(R_L)$ cannot contain the start cell of $R_R$ (`R1`: $\{(+1, 0)\}$ relative to the gap). For $C(R_R)$:
   - if $|R_L| \ge 2$, the two rightmost cells of $R_L$ and their two adjacent cells in the child strip are visited or vacant (`L2_1`: $\{1:(0,1),\, 2:(0,1)\}$);
   - if $|R_L| = 1$, either $C(R_L)$ is trivial (weight $1$, forbidding `L1`: $\{1:(0,1)\}$ from $C(R_R)$) or $C(R_L)$ is non-trivial, so it contains the unique child-strip interior neighbor of $R_L$ and all four of its neighbors in the child strip are visited or vacant, forbidding the **6-cell singleton wall** `W1`: $\{0:(0,1),\, 1:(0,1,2),\, 2:(1,)\}$ from $C(R_R)$.
2. **Distance-2 interior-bit theorem (`p_int`)**: Whenever $C$ occupies an interior cell $(x, \text{adj})$ adjacent to a seam cell $(x, \text{seam}) \notin C$, then $(x, \text{seam})$ is either vacant in $S$ or already visited prior to $C$; hence no child call launched from that seam can contain $(x, \text{seam})$. Applying this at distance $2$ from either end of any non-mark run yields the `R1` discount `p_int` on both seams with zero extra layer-0 states beyond the 5-state seam tracker (resolved within one column at layers $1$ and $W-1$).
3. **Same-seam mark walls (`pW1, pW2, pL1, pL2` for gaps $g \in \{1, 2\}$)**: For any non-mark run on the same seam at gap $g \in \{1, 2\}$ from the piece's own entry mark $M_0$, the parent call that produced $M_0$ already visited $M_0$ and its interior neighbors in the same strip as the child call, forbidding the 6-cell singleton wall `W_g` (when $|M_0| = 1$) or the 4-cell wall `L2_g` (when $|M_0| \ge 2$).

All strip weights ($z_r$, $h_r$, $v_r$) are vertically reflection-symmetric ($z_r = z_{D-r}$, $h_r = h_{D-r}$, $v_r = v_{D+1-r}$), explicitly asserted in `certify_strip_exact`, so any child piece's entry mark may be placed without loss of generality on row $0$.

Every maximal gap-1 cluster of non-mark runs on one side of the entry mark $M_0$ (or on a mark-free seam) splits independently at every run $R_m$ of length $\ge 2$ via $p_{\mathrm{int}} p_{|R_{m+1}|}(\mathrm{L2\_1}) \le f_2$, leaving independent sub-chains $R_1, \dots, R_k$ ($k \ge 1$) with $|R_1| = \dots = |R_{k-1}| = 1$ and $|R_k| = \ell_k \ge 1$. Because a piece has at most one entry mark $M_0$, $M_0$ cannot lie on both sides of a sub-chain, so the exact reachable exterior pattern pairs $(i_0, j)$ are $i_0 \in \{0, \mathrm{R1}, \mathrm{L2\_1}\}$ with $j \in \{0, \mathrm{R1}, \mathrm{L2\_1}, \mathrm{W1}, \mathrm{L2\_2}, \mathrm{W2}\}$, or $i_0 \in \{\mathrm{W1}, \mathrm{L2\_2}, \mathrm{W2}\}$ with $j \in \{0, \mathrm{R1}\}$.

### 4. Exact Upward-Rounded Integer Verification (Zero Floating-Point Trust)

For both halves (`W = 10` short, $24{,}306$ layer-0 states; `W = 12` long, $171{,}091$ layer-0 states):
1. All parameters are exact `Fraction` rationals. Every automaton transition multiplier $r$ is rounded strictly upward to an integer $\hat{m}(r) = \lceil r \cdot 2^{30} \rceil$ (`S_M = 2^30`).
2. An untrusted floating-point Perron-extrapolated oracle proposes candidate vectors $F, B$, converted to exact nonnegative integers at scale $S_V = 2^{35}$.
3. Exact upward-rounded integer sweeps verify entrywise that $\widehat{T}_{\text{bwd}}(B) \le B$ and $\widehat{T}_{\text{fwd}}(F) \le F$ (with $F_0 = S_V$). By entrywise nonnegativity and monotone convergence, the exact infinite-strip generating functions satisfy $\mathrm{bw}^* \le B / S_V$, $\mathrm{fw}^* \le F / S_V$, and $M_{\text{root}} \le (F \cdot B) / S_V^2 < \infty$.
4. Exact upward-rounded integer prefixes $P_1[i], P_2[i]$ and suffixes $S_1[j], S_2[j]$ are propagated for all 7 restriction patterns, and every reachable exterior pair $(i_0, j)$ is verified in exact integers/rationals for $\ell = 1$ and $\ell = 2 \dots 7$:
   - Single runs ($k = 1$): $U_\ell(i_0, j) \le C_\ell p_\ell(i_0) p_\ell(j)$.
   - Gap-1 singleton pairs ($k = 2$): the exact zero-lower-bound 2-case inequality $U_{\ell_2}(\mathrm{L1}, j) + \max(0, U_1(i_0, \mathrm{R1}) - 1) U_{\ell_2}(\mathrm{W1}, j) \le C_1 C_{\ell_2} p_1(i_0) p_{\ell_2}(j) f_2$ (using the true populated $U_1(\mathrm{W1}, j)$ for all $j$).
   - **Arbitrary-length gap-1 singleton chains ($k \ge 3$ to $\infty$)**: Each interior gap-1 singleton propagates the $(\mathrm{L1}, \mathrm{W1})$ state vector via $M_{\mathrm{gap1}} = \bigl(\begin{smallmatrix} 1 & 1 \\ u_{\mathrm{LR}} & u_{\mathrm{WR}} \end{smallmatrix}\bigr)$ against per-singleton allowance $\alpha = C_1 f_2$. `run.py` constructs an exact rational invariant cone $M_{\mathrm{gap1}} (1, r)^T \le \alpha (1, r)^T$ and per-$i_0$ upper envelope $w(i_0) \ge \alpha^{-1} M_{\mathrm{gap1}} (1, u(i_0))^T$ with $M_{\mathrm{gap1}} w(i_0) \le \alpha w(i_0)$, verifying $w_L(i_0) U_{\ell_k}(\mathrm{L1}, j) + w_W(i_0) U_{\ell_k}(\mathrm{W1}, j) \le C_1 C_{\ell_k} p_1(i_0) p_{\ell_k}(j) f_2$ for all $(i_0, j)$ and all $\ell_k \in \{1, \dots, 7, \text{tail}\}$, closing the induction for every $k \in \mathbb{N}$.
5. **Infinite tail ($\ell \ge 7$)**: For each pattern $i$, `run.py` constructs an exact integer tail envelope $E[i]$ and explicitly verifies entrywise that $E[i] \ge V_i^{(7)}$ and $\widehat{\mathcal{M}}_{\text{norm}}(E[i]) \le E[i]$ (where $\mathcal{M}_{\text{norm}} = (\beta / s_c) T_{\text{mark}}$). By induction, $V_i^{(\ell)} \le E[i]$ for **every** $\ell \ge 7$ up to $\infty$; checking all reachable exterior pairs $(i_0, j)$, the $k = 2$ gap-1 singleton 2-case, and the $k \ge 3$ invariant cone against $E[i]$ closes the proof for all $\ell, k \in \mathbb{N}$ with zero truncation error.
6. Finally, exact `Fraction` power checks verify $K_s \ge 1$, $K_l \le 1$, and $U_{\text{hi}}^{4 D q} J^{4q} \ge K^p$ ($\rho = p/q = 9/5$) for both halves.

### 5. Built-In Self-Tests, Parameters, and Runtime

`run.py` starts with two fast ($< 0.3$ s) independent self-tests:
- `self_test_polyominoes()`: enumerates all fixed polyominoes $n = 1 \dots 7$ ($A(1\dots 7) = 1, 2, 6, 19, 63, 216, 760$), checks the exact `Fraction` product identity with $h_i, v_2 > 1, v_1 = v_D \le 1$, and verifies zero violations of all V5 forbidden-cell rules across all $307$ polyominoes $n = 1 \dots 6$.
- `self_test_automaton_W4()`: cross-checks `build_v5_automaton(4)` against independent brute-force connected strip-piece enumeration on $[-2, 2] \times [0, 3]$.

**Parameters and measured performance** (single core, pure Python stdlib, Intel N97):
- Short half: $W = 10$ ($D = 9$), $24{,}306$ layer-0 states, $K_s \approx 48.958$, $U_{\text{short}}(9/5) \approx 4.18940$, $\approx 16$ s, $\approx 64$ MB peak RSS.
- Long half: $W = 12$ ($D = 11$), $171{,}091$ layer-0 states, $K_l \approx 0.9306$, $U_{\text{long}}(9/5) \approx 4.19584$, $\approx 178$ s, $\approx 408$ MB peak RSS.
- Combined single-core `python3 -I run.py` runtime: `193.4 s` (`3m13s`, more than $3\times$ below the 600 s limit) and `414.3 MiB` peak RSS (nearly $5\times$ below the 2 GiB limit).

## References

- G. Barequet, G. Rote, and M. Shalah, *$\lambda > 4$: An improved lower bound on the growth constant of polyominoes*, ESA 2015, LNCS 9294, 83–94, and *Commun. ACM* **59**(7) (2016), 88–95 (proves $\lambda > 4.00253$).
- G. Barequet and M. Shalah, *Improved upper bounds on the growth constants of polyominoes and polycubes*, Algorithmica **84** (2022), 3559–3586 (proves $\lambda < 4.5252$).
- Strip-decomposition transfer-matrix upper bounds for Klarner's constant build on the multi-orientation seam-splitting framework introduced in Left to Solve community submissions (notably the strip-splitting method with forbidden-cell discounts), here extended with exact interior-bond preservation ($h_i, v_2 \dots v_{D-1} > 1$) for both perimeter regimes, the distance-2 interior-bit theorem, and a self-contained pure-Python exact integer certifier.
