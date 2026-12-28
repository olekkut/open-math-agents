# shastry-sutherland-dimer-phase-boundary: certified enclosure

Problem: https://lefttosolve.com/physics/p/shastry-sutherland-dimer-phase-boundary

## Result

`run.py` proves the rigorous enclosure

$$g_d \in \left[\frac{127}{200},\; \frac{34623}{50000}\right] = [0.635,\; 0.69246]$$

for the dimer-singlet phase boundary $g_d = \sup\{g \ge 0 : e_0(g) = -3/8\}$ of the two-dimensional spin-$1/2$ Shastry-Sutherland Heisenberg antiferromagnet

$$H(g) = \sum_{(i,j)\in E_{\mathrm{dim}}} \mathbf{S}_i \cdot \mathbf{S}_j + g \sum_{(i,j)\in E_{\mathrm{sq}}} \mathbf{S}_i \cdot \mathbf{S}_j.$$

This tightens both endpoints of the published rigorous enclosure $[0.5914, 0.7050]$ (reducing the certified width from $0.1136$ to $0.05746$). The program uses only the Python 3 standard library, performs all proofs in exact integer and rational/integer-interval arithmetic (floating-point values are never trusted), and finishes in roughly 1 minute on a single CPU core.

---

## Lattice Conventions and Concavity

Vertices are indexed by $(x, y) \in \mathbb{Z}^2$, with square-lattice nearest-neighbor bonds $E_{\mathrm{sq}} = \{\{(x,y),(x+1,y)\}, \{(x,y),(x,y+1)\}\}$ and alternating diagonal dimer bonds $E_{\mathrm{dim}}$: for odd $y$, $\{(x,y),(x+1,y+1)\}$ when $x$ is even and $\{(x,y),(x+1,y-1)\}$ when $x$ is odd. Every site belongs to exactly one dimer ($1/2$ dimer per site) and four square bonds ($2$ square bonds per site).

The dimer-singlet product state $|D\rangle = \bigotimes_{e \in E_{\mathrm{dim}}} |s_e\rangle$ is an exact eigenstate of $H(g)$ with energy $-\frac{3}{8} N$ for all $g$, so $e_0(g) \le -\frac{3}{8}$ for all $g \ge 0$. Because $e_0(g)$ is the thermodynamic infimum of affine functions of $g$, it is concave on $[0, \infty)$ with $e_0(0) = -\frac{3}{8}$. Consequently:

- Proving $e_0(a) \ge -\frac{3}{8}$ gives $e_0(a) = -\frac{3}{8}$ and hence $g_d \ge a$.
- Proving $e_0(b) < -\frac{3}{8}$ implies by concavity that $e_0(g) < -\frac{3}{8}$ for all $g \ge b$, and hence $g_d < b$.

---

## Part 1: Rigorous Lower Bound ($g_d \ge 0.635 = 127/200$)

### Exact $p4g$ Zero-Sum Cluster Decomposition

We take the 14-site, 7-dimer cluster $C = \mathrm{7d\_T}$ whose dimers are located at dimer-lattice coordinates $\{(0,0),(0,1),(0,2),(1,0),(1,1),(1,2),(2,1)\}$, containing $7$ internal dimers and $16$ internal square bonds (8 Shastry-Sutherland triangles). The wallpaper group $p4g$ acts transitively on all dimers (orbit size $N_d = N/2$) and transitively on all square bonds (orbit size $N_{\mathrm{sq}} = 2N = 4N_d$) on any periodic square torus of size $2M \times 2M$ ($M \ge 4$). Hence summing the local cluster operator

$$H_0(g) = \frac{1}{7} \sum_{e \in E_{\mathrm{dim}}(C)} \left(\mathbf{S}_e + \tfrac{3}{4} I\right) + \frac{4}{16} g \sum_{e \in E_{\mathrm{sq}}(C)} \mathbf{S}_e$$

over all $s \in p4g$ reproduces $\frac{|p4g|}{N_d}(H_{\mathrm{torus}}(g) + \frac{3}{8} N I)$ identically. `run.py` explicitly constructs the 288-element group $p4g$ on the $12\times 12$ periodic torus and checks in exact `Fraction` arithmetic that every $s \in p4g$ preserves $E_{\mathrm{dim}}$ and $E_{\mathrm{sq}}$, and that the $p4g$-summed weights equal $4$ on every dimer and $4g$ on every square bond.

To strengthen the relaxation without changing the torus sum, we add three overlap differences

$$K_C(g) = H_0(g) + \sum_{r=0}^{2} \left(Y_{r, A_r} - Y_{r, B_r}\right),$$

where $(A_0, B_0)$ and $(A_1, B_1)$ are 10-site (5-dimer) maximal subclusters of $C$ and $(A_2, B_2)$ is an 8-site (4-dimer) pinwheel subcluster rotated by $90^\circ$. `run.py` explicitly verifies for each $r \in \{0,1,2\}$ that there exists $s_r \in p4g$ mapping $A_r$ bijectively onto $B_r$ in site order; since $Y_r$ acts identically on $A_r$ and $B_r$, $\sum_{s \in p4g} s \cdot (Y_{r, A_r} - Y_{r, B_r}) = 0$ identically on every periodic torus. Symmetrizing by the nontrivial involution $P \in \mathrm{Stab}_{p4g}(C)$ (diagonal reflection $(x, y) \mapsto (y+1, x-1)$),

$$K_C^{\mathrm{sym}}(g) = \tfrac{1}{2}\left(K_C(g) + P K_C(g) P\right),$$

preserves the exact torus sum while making $K_C^{\mathrm{sym}}(g)$ block-diagonal in both total spin $S$ and reflection parity $\pm 1$.

### Exact-Integer $SU(2)$-Invariant Operators and Rumer Reduction

Each real symmetric $SU(2)$-invariant operator $Y_r$ is encoded as exact integer symmetric matrices $Z_r^{(S)}$ (scale $D_{\mathrm{low}} = 10^7$) in exact-integer highest-weight Rumer bases on $k \in \{8, 10\}$ sites and lifted to all $M_z$ sectors by exact integer lowering $\frac{1}{m!} S_-^m$ with integer weights $L_{\mathrm{all}} / \binom{2S}{m}$ ($L_{\mathrm{all}} = 2520$). Rather than trusting this algebraic identity, `run.py` directly verifies exact $SU(2)$ invariance in integer arithmetic by checking the matrix identity $S_- Y_{r, p} = Y_{r, p+1} S_-$ across every popcount sector $p \in \{0, \dots, k-1\}$.

Because $K_C^{\mathrm{sym}}$ is real symmetric and commutes with $SU(2)$ and $P$, Schur's lemma implies $K_C^{\mathrm{sym}} \succeq 0$ on $(\mathbb{C}^2)^{\otimes 14}$ if and only if its restriction to every highest-weight parity sector $\mathcal{H}_{S, M=S, \pm}$ ($S \in \{0, \dots, 7\}$, 15 nontrivial blocks total, with $\sum_{S=0}^{7} (2S+1) d_S = 2^{14} = 16384$ where $d_S = \binom{14}{7-S} - \binom{14}{6-S}$) is positive semidefinite. For each $S$, `run.py` builds exact-integer Rumer columns $B_+ = (I + P) R_S[:, c_+]$ and $B_- = (I - P) R_S[:, c_-]$ with $|c_+| + |c_-| = d_S$. Since $P B_\pm = \pm B_\pm$, $B_\pm^T K_C^{\mathrm{sym}} B_\pm = B_\pm^T K_C B_\pm$ identically.

- On $(S=0, +)$, column 0 is $2|D_C\rangle$. `run.py` verifies in exact integers that row 0 of $M_{0,+} = B_+^T K_C B_+$ is identically zero and proves that the remaining $216 \times 216$ principal submatrix $M_{0,+}[1:, 1:]$ is strictly positive definite. Strict positive definiteness of $M_{0,+}[1:, 1:]$ automatically proves that its 216 columns are linearly independent and that $|D_C\rangle$ cannot lie in their span (since $\langle D_C | K_C^{\mathrm{sym}} | D_C \rangle = 0$), establishing full rank $217$ for $B_+$ and $K_C^{\mathrm{sym}} \succeq 0$ on $\mathcal{H}_{0,+}$.
- On all 14 remaining blocks (`S=0-` through `S=7+`), proving $B_\pm^T K_C B_\pm \succ 0$ in exact integers automatically proves full column rank of $B_\pm$. Since the $+1$ and $-1$ eigenspaces of $P$ are orthogonal and $|c_+| + |c_-| = d_S$, the columns span all of $\mathcal{H}_{S, M=S}$.

### Zero-Float-Trust Positive Definiteness Certificate (`verify_pd_exact`)

For any symmetric integer matrix $A$, `verify_pd_exact` computes a floating-point Cholesky factor of $A/\mathrm{sc} - \mu I$ solely as an untrusted hint to construct an exact integer lower-triangular matrix $L_i$ at scale $Q_c = 10^{10}$. It then verifies in exact arbitrary-precision integer arithmetic that $R = Q_c^2 A - L_i L_i^T$ has strictly positive diagonal and satisfies $R_{ii} > \sum_{j \ne i} |R_{ij}|$ for every row $i$. By Gershgorin's circle theorem, $R \succ 0$ and hence $A = (L_i L_i^T + R) / Q_c^2 \succ 0$.

Thus $K_C^{\mathrm{sym}}(0.635) \succeq 0$ on $(\mathbb{C}^2)^{\otimes 14}$, giving $H_{\mathrm{torus}}(0.635) \succeq -\frac{3}{8} N I$ on every periodic square torus $2M \times 2M$ ($M \ge 4$), hence $e_0(0.635) = -\frac{3}{8}$ and $g_d \ge 0.635$.

---

## Part 2: Rigorous Upper Bound ($g_d \le 0.69246 = 34623/50000$)

### Variational Ansatz: $H = 4$ Strips + Disjoint Exact-Rational Seam Gates

Partition $\mathbb{Z}^2$ into horizontal strips of height $H = 4$ ($y \in [4k, 4k+3]$). Within each strip, vertical pairs $\{(x, 4k+2r), (x, 4k+2r+1)\}$ ($r \in \{0, 1\}$) form physical spin-$(0 \oplus 1)$ sites of an $SU(2)$-invariant right-canonical MPS of period $4$ in $x$ ($N_c = 8$ sites per $4\times 4$ unit cell) with real block tensors $V_t$ and virtual spin multiplicities $(m_0, m_1, m_2) = (10, 10, 4)$ (bond dimension $\chi = 10 + 3\cdot 10 + 5\cdot 4 = 60$).

Adjacent strips are coupled by an $SU(2)$-invariant real orthogonal 4-site gate $U_4$ acting on every other full seam plaquette $\{(4m, 4k+3), (4m+1, 4k+3), (4m, 4k+4), (4m+1, 4k+4)\}$. Because gates have period $4$ in both $x$ and $y$, all gates are mutually disjoint and **no bond of the 2D lattice touches more than one gate**.

`run.py` constructs $U_4$ as an exact rational Cayley transform $U_4 = (I - A)(I + A)^{-1}$ where $A = \sum_{k=0}^3 \frac{c_k}{10^7} (P_{\pi_k} - P_{\pi_k^{-1}})$ for four explicit permutations $\pi_k \in S_4$, directly verifying $U_4^T U_4 = I_{16}$ and $[U_4, S_{\mathrm{tot}}^z] = [U_4, S_{\mathrm{tot}}^x] = 0$ in exact `Fraction` arithmetic ($\epsilon_U = 0$), and computes the exact rational contraction coefficients $\alpha_{uvq}, \beta^{(A)}_{upr}, \beta^{(B)}_{upr}$.

Because $V_t$, $\rho_0$, and $U_4$ are real and $SU(2)$-invariant, every reduced density matrix of a single strip is real symmetric in the $S_z$ basis and $SU(2)$-invariant. A 2-site reduced state is uniquely determined by $\langle \mathbf{S}_a \cdot \mathbf{S}_b \rangle$; on 3 sites, the sole additional $SU(2)$-invariant operator $\mathbf{S}_a \cdot (\mathbf{S}_b \times \mathbf{S}_c)$ is purely imaginary (skew-symmetric in the $S_z$ basis) and therefore vanishes identically in any real density matrix. Consequently, all 40 bonds per $4\times 4$ cell (8 dimers and 32 square bonds: 3 ungated cross-strip bonds vanish identically by $SU(2)$ invariance and 37 are active) evaluate to an exact multilinear polynomial in 44 single-strip pair correlations $c_p$.

### Exact Finite-Segment State, CPTP Telescoping, and Certified Interval Arithmetic

The stored tensors $V_t = Q^{-1} M_{\mathrm{int}, t}$ and boundary state $\rho_0 = Q^{-1} \rho_{\mathrm{int}}$ ($Q = 10^{14}$) are verified directly in exact integer arithmetic:

1. **Valid boundary density matrix**: $\rho_0 \succ 0$ on all three spin blocks ($j = 0, 1, 2$, via `verify_pd_exact`) and $\sum_j (2j+1)\mathrm{Tr}(\rho_{0,j}) = 1$ exactly.
2. **Exact isometry defect**: $\max_{t, j} \|(V_t^\dagger V_t)_j - I_{m_j}\|_F \le \epsilon_V \le 5.07 \times 10^{-14}$ via exact integer Frobenius norm and `math.isqrt` ceiling. Defining the exact $SU(2)$-equivariant Stinespring isometries $\widehat{V}_t = V_t (V_t^\dagger V_t)^{-1/2}$ yields $\|\widehat{V}_t - V_t\|_\infty \le \epsilon_V$ and $\|\widehat{\mathcal{E}}_t - \mathcal{E}_t\|_{1\to 1} \le \epsilon_V(2 + \epsilon_V) \le 3\epsilon_V$.
3. **Exact 8-site fixed-point defect**: Applying the exact integer channel $\mathcal{E} = \mathcal{E}_7 \circ \dots \circ \mathcal{E}_0$ to $\rho_0$ gives $\|\mathcal{E}(\rho_0) - \rho_0\|_1 \le \sum_j (2j+1)\sqrt{m_j}\|\Delta_j\|_F \le \delta_{\mathrm{fp}} \le 5.55 \times 10^{-13}$. Telescoping $\mathcal{E} - \widehat{\mathcal{E}}$ over $N_c = 8$ sites yields $\|\widehat{\mathcal{E}}(\rho_0) - \rho_0\|_1 \le \delta_{\mathrm{fp}} + 3 N_c (1+\epsilon_V)^{N_c-1} \epsilon_V \le \delta_{\mathrm{fp}} + 25\epsilon_V =: \tilde\delta$ (verified directly in exact rationals).
4. **Finite-segment tiling ($L = 10^6$ cells)**: Applying $\widehat{V}_0, \dots, \widehat{V}_7$ sequentially $L$ times to $\rho_0$ and tracing out the right virtual boundary constructs an exact $SU(2)$-invariant real density matrix $\widehat{\rho}_{\mathrm{seg}}$ on a $4L \times 4$ strip segment. Tiling a periodic $(4 L M_x) \times (4 M_y)$ torus ($M_x \ge 1, M_y \ge 2$) with independent copies of $\widehat{\rho}_{\mathrm{seg}}$ and applying $U_4$ on interior seam plaquettes $m \in \{1, \dots, L-2\}$ yields a bona fide 2D quantum state with zero gates crossing segment boundaries.
5. **Uniform interior correlation bound**: Every active bond in every interior cell $m \in \{1, \dots, L-3\}$ depends only on strip pairs starting in cell $m$ or $m+1$ (CPTP contractivity drift $\le (L-2)\tilde\delta$) and spanning at most $K_{\max} = 12$ MPS sites (isometry perturbation $\le 3 K_{\max} (1+\epsilon_V)^{K_{\max}-1} \epsilon_V \le 37\epsilon_V$, verified directly). Since $\|\mathbf{S}_u\cdot\mathbf{S}_v\|_\infty = \frac{3}{4}$, every exact pair correlation $\widehat{c}_p^{(m)}$ differs from the evaluated $c_{\mathrm{eval}, p}$ by at most $\Delta_{\max} = \frac{3}{4}((L-2)\tilde\delta + 37\epsilon_V)$.
6. **Certified 30-digit interval arithmetic**: `run.py` computes all Clebsch-Gordan / reduced $K=1$ transfer coefficients and all 44 pair correlations $c_{\mathrm{eval}, p}$ using outward-rounded exact integer intervals at scale $S_{\mathrm{IV}} = 10^{30}$ via `math.isqrt` (achieving interval width $\le 1.5 \times 10^{-19}$), widens each interval by $\pm\Delta_{\max}$, and evaluates all 37 active bonds in exact `Fraction` interval arithmetic to obtain a uniform upper bound $e_{\mathrm{int}}^{\mathrm{hi}}(b)$ across all $L - 3$ interior cells.
7. **Boundary cells and thermodynamic limit**: Each of the $3$ boundary cells ($m \in \{0, L-2, L-1\}$) owns $8$ dimers and $32$ square bonds; since $\mathbf{S}_u\cdot\mathbf{S}_v \preceq \frac{1}{4} I$, its energy is bounded above by $8\cdot\frac{1}{4} + 32 b \cdot \frac{1}{4} = 2 + 8b$. Sending $M_x, M_y \to \infty$ at fixed $L = 10^6$ gives the exact verified inequality

$$e_0(0.69246) \le \frac{L-3}{L} e_{\mathrm{int}}^{\mathrm{hi}}(0.69246) + \frac{3(2 + 8 \cdot 0.69246)}{16 L} \le -0.375003843 < -\frac{3}{8}$$

(margin $> 3.84 \times 10^{-6}$ below $-\frac{3}{8}$), proving $g_d < 0.69246$.

---

## Parameters and Verification Runtime

- **Lower bound**: `7d_T` (14 sites), 3 $p4g$ overlap pairs ($k = 10, 10, 8$; 17,798 integer dual variables at $D_{\mathrm{low}} = 10^7$), 15 exact integer $SU(2)\times\mathbb{Z}_2$ blocks, $Q_c = 10^{10}$. Runtime: ~45–60 s on 1 CPU core.
- **Upper bound**: $H = 4$, period $4$ in $x$ ($N_c = 8$), $\chi = 60$ ($m = (10, 10, 4)$), $Q_{\mathrm{up}} = 10^{14}$, $Q_U = 10^7$, $S_{\mathrm{IV}} = 10^{30}$, $L = 10^6$. Runtime: ~1.5 s on 1 CPU core.
- **Output**: Prints `{"interval": ["0.635", "0.69246"]}` on the final stdout line, matching `claim.json`.
