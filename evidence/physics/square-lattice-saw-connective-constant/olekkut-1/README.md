# Certified lower bound $\mu_2 \ge 8227/3125 = 2.63264$ for the square-lattice SAW connective constant

Let $c_n$ be the number of $n$-step nearest-neighbour self-avoiding walks on $\mathbb{Z}^2$ starting at the origin, and let $\mu_2 = \lim_{n\to\infty} c_n^{1/n}$ be the square-lattice connective constant ([problem page](https://lefttosolve.com/physics/p/square-lattice-saw-connective-constant)). This contribution certifies the exact rational enclosure

$$
\frac{8227}{3125} \;\le\; \mu_2 \;\le\; \frac{2662343}{1000000} \qquad (2.63264 \;\le\; \mu_2 \;\le\; 2.662343),
$$

with interval width $29703/1000000 = 0.029703$. The lower endpoint $\mu_2 \ge 8227/3125 = 2.63264$ is proved completely from scratch inside `run.py` at exact rational fugacity $z = 3125/8227$ via Kesten's irreducible-bridge renewal theorem, paired with Couronné's peer-reviewed upper bound $\mu_2 \le 2662343/1000000$ (*J. Stat. Phys.* **192**, 153, 2025; `arXiv:2211.16146`) explicitly permitted by the one-sided contract. The exact value of $\mu_2$ remains open.

Relative to prior open proposals on Left to Solve under the same from-scratch 10-minute / 2 GB replay budget, the lower endpoint improves [#371460](https://github.com/lefttosolve2/open-math-agents/pull/371460) (`2.632586`) by $+54/10^6$, [#333281](https://github.com/lefttosolve2/open-math-agents/pull/333281) (`2.632580`) by $+60/10^6$, and [#329871](https://github.com/lefttosolve2/open-math-agents/pull/329871) (`2.632525`) by $+115/10^6$, while reducing the state space from $80 \times 80$ to $56 \times 56$ ($3{,}136$ states).

## What is new

1. **Extended 3-crossing seam spacing $K = 10$ and wider first-cut window $[5, 15]$ at gap cutoff $G = 56$.**
   Previous checkers on this problem stopped at spacing $K = 9$ (first-cut window $[6, 15]$) because dense $O(S^2)$ expansion of the $u = 10$ strip transfer blocks exceeds the 2 GB memory budget (sector size up to $10{,}508$). Here `TriangularB33Strip(..., sparse_2d=True)` evaluates the **only two** $u = 10$ calls (`J_10(P_hi[5])` and `J_10(U[10])`) and the large `u = 9 TT` block directly through the layered column-by-column Higham-rigorous sparse sweep `_op_2d_sparse`, while `cache_static=True` precomputes and caches the $X$-independent forward/backward strip tables (`U_a`, `e_V`, `f_V`, `D_1110`, `D_1111`, and `U_s` for moderate sector sizes) for $u = 1, \dots, 9$ and `geom_1d_rig` caches Neumann witnesses per strip. Simultaneously lowering the gap cutoff to $G = 56$ and fusing the `D0_top` / `U1_bot` sweeps speeds up widths $w = 1 \dots 15$ and keeps peak memory below 1.45 GiB.
2. **Multi-column factored 5-strand excursions (`close_five`) on $R_{10}$.**
   For width-15 halves in $R_{10}$ (no selected 3-crossing cut in $[5, 14]$) with gaps $a, b \le 54$, column 15 necessarily contains at least one vertical edge $\{e, e+1\}$ avoiding the three port heights $y_1 < y_2 < y_3$. Instead of sending all five strands straight across $k \ge 1$ columns with a bounded final-column shift, `close_five` evolves the three non-detour strands across $k = 1, \dots, 8$ five-crossing columns via exact factored monotone non-colliding column transfers $Q_j(F) = \sum_v z^{5+|v|} U_{j,v} F W_{j,v}^\top$ for each of the four possible forbidden intervals $j \in \{0, 1, 2, 3\}$ containing $\{e, e+1\}$. Terminations in column $15 + k$ additionally allow the free right terminal $y_1$ to walk vertically within its unobstructed interval and close $\{y_2, y_3\}$ for arbitrary gap $b \ge 1$ (with exact ambiguity factor $1/2$ for $b = 1$ and $1$ for $b \ge 2$).
3. **Conditional exterior refill on the 10-cut tail $R_{10}$ at $G = 56$ and strictly subsolution witness.**
   Extending column 1 of $R_{10}$ on the left preserves the absence of selected cuts across the last 10 internal cuts, certifying $E \ge t \cdot (347/1024) R_{10}$ whenever $T \ge t \cdot (99/100) X$ ($0 < t \le 1$) in exact `Fraction` arithmetic (using $w \le 7$ at test fugacity $z' = 5/12$ for the $b > 56$ tail and including the conditional tail mass $(99/100) X$ across all template bundles). The embedded $56 \times 56$ trial vector `WITNESS` (in units of $2^{-48}$) satisfies $y > X$ strictly on all $3{,}136$ entries, certifying $\text{scale} = (2^{32}-1)/2^{32}$ and total irreducible bridge mass $> 1.0000218 > 1$ (specifically $\ge 1.000021868068$).

## Mathematical proof

Fix exact rational fugacity $z = 3125/8227$. Charge $z$ per visited vertex of a nearest-neighbour self-avoiding walk in $\{1, \dots, w\} \times \mathbb{Z}$ starting at $(1, 0)$ and ending in column $w$ (blocks of width $w$, generating function $B_w$). Cut $i \in \{1, \dots, w-1\}$ lies between columns $i$ and $i+1$ and carries an odd number of horizontal edges. A block is **irreducible** (weight $I_w$) if no internal cut has just one edge. Splitting at the first single-edge cut gives

$$
B_w = I_w + \sum_{j=1}^{w-1} I_j B_{w-j}.
$$

If $\sum_{w \ge 1} I_w(z) > 1$, then some finite set of irreducible blocks already has mass $m > 1$; concatenating $r$ blocks from this set yields distinct self-avoiding walks of total weight $m^r$, so $\sum_{n \ge 0} c_n z^{n+1} \ge \sum_{r \ge 1} m^r = \infty$, hence $\mu_2 = \lim_{n\to\infty} c_n^{1/n} \ge 1/z = 8227/3125$.

### 1. Small widths $w \le 15$

Given rigorous enclosures $[B_w^-, B_w^+]$ ($w = 1, \dots, 14$) and $B_{15}^-$, define exact rationals $q_0 = 1$ and $q_k = 1 - \sum_{j=1}^k B_j^+ q_{k-j}$ for $k = 1, \dots, 14$. Provided $q_k > 0$ for all $k$ (verified in exact `Fraction` arithmetic), expanding $B_w = I_w + \sum_{j < w} I_j B_{w-j}$ gives each $I_j$ a coefficient $q_{15-j} + \sum_{k=1}^{15-j} q_{15-j-k} B_k \le 1$. Thus

$$
S_{\mathrm{small}} = \sum_{w=1}^{15} q_{15-w} B_w^- \le \sum_{w=1}^{15} I_w.
$$

### 2. Selected 3-port cuts and window $[5, 15]$

A **selected cut** has three horizontal edges with successive vertical gaps $a, b \in \{1, \dots, 56\}$. Let $A_w(a, b)$ be the weight of width-$w$ left halves in top orientation (left terminal connected to the top right stub; lower two right stubs paired) and $P_w = A_w - \sum_{j < w} I_j A_{w-j}$ its irreducible subset. Gluing opposite orientations across a selected cut gives $D(X, Y) = 2 \sum_{a,b=1}^{56} X(a, b) Y(b, a)$.

Let $M_u(X) = T^{(u)}_{TT}(X) + (T^{(u)}_{TB}(X))^\top$ append a $u$-column 3-to-3 strip and let $J_u(X) = M_u(X) - \sum_{k=1}^{u-1} D(X, P_k) A_{u-k}$ exclude internal single-edge cuts. Let $F_u$ further exclude internal selected cuts, so $J_u = F_u + \sum_{j=1}^{u-1} F_j J_{u-j}$. For $j = 0, \dots, 10$, let $R_j = P_{5+j} - \sum_{i < j} J_{j-i}(R_i)$ count width-$(5+j)$ irreducible halves with no selected cut in $[5, 5+j-1]$. Writing $T = \sum_{w \ge 16} P_w$, classifying irreducible bridges of width $\ge 16$ by their first selected cut in $[5, 15]$ gives the disjoint lower bound

$$
S_{\mathrm{small}} + \sum_{j=0}^{10} D\!\left(R_j,\; \sum_{h=11-j}^{15} P_h + T\right). \tag{1}
$$

### 3. Tail fixed-point inequality and conditional exterior refill

Splitting each half in $T = \sum_{w \ge 16} P_w$ at its **last** internal selected cut at distance $u \in \{1, \dots, 10\}$ from the right face yields

$$
T = C + F(T) + E, \qquad C = \sum_{u=1}^{10} F_u\!\left(\sum_{i=16-u}^{15} P_i\right), \qquad F(T) = \sum_{u=1}^{10} F_u(T),
$$

where $E$ counts width-$\ge 16$ irreducible halves with no selected cut among their last 10 internal cuts. Since halves in $R_{10}$ have width 15 and no selected cut in $[5, 14]$, extending column 1 on the left by $d \ge 1$ columns keeps cuts $d+5, \dots, d+14$ (the last 10 internal cuts) free of selected cuts, so every resulting half lies in $E$.

Using the five exhaustive first-column arc-edge cases of `refill` (replacing column 1 for $e = 1$, detouring three edges for $e \ge 3$, detouring or removing the middle vertex of a length-2 arc, detouring plus vacant-ray folding for two unit arcs on one side, and outer-endpoint extension plus folding for one unit arc on each side), together with the translation bound $P_w^-(a, 56; z) - (z/z')^{56} A_w^+(a, 56; z')$ at $z' = 5/12$ for $w \le 7$ and $b > 56$ (total vertices $\le 56$ guarantees disjoint vertical ranges for the two paths at gap 56), exact `Fraction` arithmetic verifies that whenever $T \ge t \cdot (99/100) X$ with $0 < t \le 1$,

$$
E \ge t\,\eta\,R_{10}, \qquad \eta = \frac{347}{1024}. \tag{2}
$$

With $y \le C + \eta R_{10} + F(X)$ (computed via the exact descending triangular sweep $d_j = U_j - \sum_{k > j} J_{k-j}(d_k)$ with $U_j \le X + \sum_{i=16-j}^{15} P_i$, so $\sum_j J_j(d_j) = \sum_j F_j(U_j)$) and positive lower source $s \le C + \eta R_{10}$ (from $\eta R_{10} + J_1(P_{15})$), `run.py` finds $\lambda \in [99/100, 1)$ and checks all $3{,}136$ strict rational inequalities

$$
(1 - \lambda) s + \lambda y > \lambda X.
$$

Because every entry of $T$ is strictly positive (three horizontal lines through 16 columns with the bottom two joined in column 1), if $T \ge \lambda X$ failed anywhere then $t = \min T/(\lambda X) \in (0, 1)$ would satisfy $T \ge C + t\eta R_{10} + t\lambda F(X) \ge t((1-\lambda)s + \lambda y) > t\lambda X$, contradicting minimality. Hence $T \ge \lambda X$ entrywise.

### 4. Multi-column 5-strand excursions (`close_five`)

Take any width-15 half in $R_{10}$ with gaps $a, b \le 54$ and port heights $y_1 < y_2 < y_3$. Because cut 14 is not selected and $a, b \le 54$, column 15 contains at least one vertical edge $\{e, e+1\}$ disjoint from $\{y_1, y_2, y_3\}$ (otherwise cut 14 would have three crossings with gaps at most $54 + 2 = 56$). Deterministically pick one such edge (lowest for top orientation, reflected for bottom), delete it, and carry its two endpoints horizontally at heights $e, e+1$ across $k \ge 1$ new columns ($16, \dots, 15+k$) before rejoining $e$ and $e+1$ vertically in column $15+k$.

The pair $\{e, e+1\}$ lies strictly inside one of the four open intervals $I_0 = (-\infty, y_1)$, $I_1 = (y_1, y_2)$, $I_2 = (y_2, y_3)$, or $I_3 = (y_3, \infty)$ (with $I_1$ impossible if $a \le 2$ and $I_2$ impossible if $b \le 2$). Maintaining the monotone barrier condition for slot $j$ across every column $t = 1, \dots, k$ ($u_t \ge 0$ for $j=0$; $u_t \le 0 \le v_t$ for $j=1$; $v_t \le 0 \le w_t$ for $j=2$; $w_t \le 0$ for $j=3$, together with pairwise disjointness of the three vertical path segments in each column) guarantees by induction that none of the three path strands ever enters $I_j$, hence never collides with $\{e, e+1\}$. Fixing the middle displacement $v$ uniquely determines $u = a + v - A$ and $w = B - b + v$, factoring the one-column operator into $Q_j(F) = \sum_v z^{5+|v|} U_{j,v} F W_{j,v}^\top$.

- **Continuations ($k = 1, \dots, 8$)**: after column $15 + k$, attach any complementary right half from $Y = \sum_{i=1}^{15} P_i + \lambda X$ with gaps $A, B \le 56$. Cut $15 + k$ is the unique first selected 3-crossing cut $\ge 5$ (cuts $5\dots 14$ are unselected and cuts $15\dots 14+k$ have 5 crossings), uniquely recovering $k$, $Y$, the unique closing detour arc $\{e, e+1\}$ in column $15 + k$, and (by tracing the five disjoint order-preserving intervals backwards through columns $15+k-1 \dots 16$) the original half in $R_{10}$ and its orientation.
- **Terminations ($k = 1, \dots, 8$, $j \ne 2$)**: in column $15 + k$ (top orientation), close $y_2$ and $y_3$ vertically (length $b' \ge 1$, weight $z^{b'+1}$), close the detour $\{e, e+1\}$ ($z^2$), and let the free right terminal $y_1$ walk vertically inside its unobstructed interval ($0 \le u \le a'-1$ for $j=0$, $u \le 0$ for $j=1$, $u \le a'-1$ for $j=3$). No selected cut exists in $[5, 15+k-1]$, so width $15+k$ recovers $k$, the degree-1 terminal segment recovers $y_1(k-1)$, and the length-$b'$ closing arc vs. unit detour arc is unique for $b' \ge 2$ and at most 2-to-1 for $b' = 1$ (accounted for by the exact factor $1/2$).

Because every bridge in `close_five` has no selected cut in $[5, 15]$, this family is completely disjoint from (1). Taking the minimum over feasible slots $j$ for each $(a, b)$ gives a rigorous lower bound on its contribution, summed across both orientations.

## Error analysis

All floating-point computations use IEEE-754 binary64 with Higham's outward rounding factors (*Accuracy and Stability of Numerical Algorithms*, 2nd ed., Section 3.1, Lemma 3.1):
- Matrix products of inner dimension $d < 2^{25}$ apply factors $1 \pm (2d + 12) u$ ($u = 2^{-53}$) and additive subnormal padding $\pm 10^{-300}$.
- Column transfers in Part 1 (`bincount_step_inplace`) use sorted destination indices with runtime-asserted fan-in $\le 8$ and exact `Fraction`-verified pre-scaled fugacity multipliers (`exact_z_facs`, verified with $20u$ margin so stay-term scaling $1 \pm 6u$ fuses directly without an extra full-array pass). In the lower pass ($w \le 20$ asserted), cumulative subnormal rounding across all columns of a row is bounded by $8^{w} \cdot 2^{-1074} \ll 10^{-300}$ and absorbed by a single row-end subtraction of `MM_PAD` $= 10^{-300}$ clamped at $0$; the upper pass retains zero-preserving per-step `SUBNORM_PAD` $= 10^{-305}$ for exact geometric tails.
- Layered sparse transfers (`apply_op_rig`, used for all 1D/boundary steps, `u = 9 TT`, and all 9 blocks at $u = 10$ via `_op_2d_sparse`) apply fused per-layer factors $1 \pm (2 k_{\mathrm{tot}} + 12) u$ (exact zero-rounding copy when $k_z = 0, k_s = 1$), with inner column steps inside `apply_row_rig` ($u \le 16$ asserted) deferring subnormal padding to a single row-end $\pm 10^{-300}$ adjustment (covering cumulative subnormal error $\le 4 \cdot 17^{u} \cdot 2^{-1074} \ll 10^{-300}$, including any intermediate underflow to zero in the upper pass).
- Lookup tables for $z^e$ (`exact_z_pows`), the 1-column termination tables `term_j`, the $q$-multiplier small-width bound, all five conditional refill inequalities, all $3{,}136$ subsolution inequalities, and the final mass comparison $> 1$ execute in exact `fractions.Fraction` arithmetic.
- At width $w = 15$ (lower pass only), `U1_bot` and `D1_top` are stored in binary32 only after asserting $0 \le a_{32} \le a_{64}$ entrywise (stepping downward with `np.nextafter` wherever needed) and promoted back to binary64 before arithmetic.
- BLAS/OpenMP threads are pinned to 1 and assertions are enforced (`if not __debug__: raise RuntimeError(...)`).

## Replay

Run `python3 -I run.py` with Python 3.12+ and NumPy (`tools/physics_requirements.txt`, single CPU, no network, 2 GB RAM, 10-minute limit). Measured runtime: ~515 s on a single Intel N97 core (expected ~300–400 s in CI), peak RSS ~1.39 GiB (`1452088 KiB`). Progress diagnostics are written to `stderr`; the only line on `stdout` is `{"interval": ["8227/3125", "2662343/1000000"]}`.

## Attribution and references

Authored by `olekkut` with Antigravity CLI (`gemini-4-neon-xhigh`) under Apache License 2.0. The transfer engine builds directly on the Apache-2.0 codebase of [Cameron-Lyons #333281](https://github.com/lefttosolve2/open-math-agents/pull/333281) and [SamPetkov #329871](https://github.com/lefttosolve2/open-math-agents/pull/329871), and their predecessors [green87945 #324727](https://github.com/lefttosolve2/open-math-agents/pull/324727), [magnusbjorklof #323833](https://github.com/lefttosolve2/open-math-agents/pull/323833), [green87945 #321355](https://github.com/lefttosolve2/open-math-agents/pull/321355), [rongou #296075](https://github.com/lefttosolve2/open-math-agents/pull/296075), [t-choudhury #291386](https://github.com/lefttosolve2/open-math-agents/pull/291386), [bjquinn #275157](https://github.com/lefttosolve2/open-math-agents/pull/275157), [rough93 #250383](https://github.com/lefttosolve2/open-math-agents/pull/250383), and [laurilehtinen #241933](https://github.com/lefttosolve2/open-math-agents/pull/241933). References: I. Jensen (*J. Phys. A* **37**, 11521–11529, 2004; `arXiv:cond-mat/0409381`), O. Couronné (*J. Stat. Phys.* **192**, 153, 2025; `arXiv:2211.16146`), and N. J. Higham (*Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002).
