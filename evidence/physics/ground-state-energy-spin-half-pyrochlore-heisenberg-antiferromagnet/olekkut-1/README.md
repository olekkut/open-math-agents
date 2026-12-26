# ground-state-energy-spin-half-pyrochlore-heisenberg-antiferromagnet: certified enclosure

Problem: https://lefttosolve.com/physics/p/ground-state-energy-spin-half-pyrochlore-heisenberg-antiferromagnet

## Certified Result

`run.py` certifies, using **100% exact integer and rational (`fractions.Fraction`) arithmetic** with zero floating-point operations, the rigorous two-sided enclosure

$$-\frac{5}{8} \;\le\; e_0 \;\le\; -\frac{152083022899}{322745786444},$$

numerically

$$-0.625 \;\le\; e_0 \;\le\; -0.471216137550995\dots$$

for the thermodynamic-limit ground-state energy per site $e_0 = \lim_{\Lambda \uparrow \mathcal{P}} E_0(\Lambda)/|\Lambda|$ of the spin-$1/2$ nearest-neighbour Heisenberg antiferromagnet $H_\Lambda = \sum_{\langle ij \rangle \subset \Lambda} \vec{S}_i \cdot \vec{S}_j$ ($J=1$, $\vec{S}_i^2 = 3/4$) on the pyrochlore lattice $\mathcal{P}$.

In particular, the certified upper bound $e_0 \le -152083022899/322745786444 \approx -0.471216137551$ strictly improves on the previously quoted proved upper bound $-(2+\sqrt{13})/12 \approx -0.467129273$ (from bare 6-site hard-hexagon singlets) by more than $4.08 \times 10^{-3}$. The lower bound $-5/8 = -0.625$ improves on the elementary single-tetrahedron bound $-3/4$ (while remaining below the published cluster lower bounds around $-0.5498$ / $-0.5415$). This is a certified two-sided bound; the exact value of $e_0$ remains open.

## Lattice Convention

We embed the pyrochlore lattice $\mathcal{P}$ in $\mathbb{Z}^3$ as an FCC Bravais lattice $\Lambda_{\mathrm{FCC}} = \mathbb{Z}\vec{a}_1 + \mathbb{Z}\vec{a}_2 + \mathbb{Z}\vec{a}_3$ with $\vec{a}_1=(0,2,2)$, $\vec{a}_2=(2,0,2)$, $\vec{a}_3=(2,2,0)$ and a 4-site tetrahedral basis $\vec{b}_0=(0,0,0)$, $\vec{b}_1=(0,1,1)$, $\vec{b}_2=(1,0,1)$, $\vec{b}_3=(1,1,0)$. Sites are indexed uniquely by $(n_1, n_2, n_3, s) \in \mathbb{Z}^3 \times \{0,1,2,3\}$ via $p = n_1\vec{a}_1 + n_2\vec{a}_2 + n_3\vec{a}_3 + \vec{b}_s$, which are the exact midpoints of the bonds of the diamond lattice with sublattices $\Lambda_{\mathrm{FCC}} \pm (\tfrac12,\tfrac12,\tfrac12)$. Nearest-neighbour pairs are precisely pairs with Euclidean squared distance $\|p - q\|_2^2 = 2$. `verify_pyrochlore_lattice()` explicitly checks that every basis site has degree $6$, minimum distance squared $2$, and neighbourhood partitioning into two disjoint $3$-cliques (one up-tetrahedron and one down-tetrahedron).

## Proof of the Lower Bound ($e_0 \ge -5/8$)

Every site $v \in \mathcal{P}$ belongs to two tetrahedra (one up, one down), whose union is a 7-site double-tetrahedron ("bowtie") cluster $B_v$ containing $12$ bonds. `certify_lower_bound()` explicitly checks across all $4$ sublattices that every bowtie has the exact same $12$-edge graph structure and that every nearest-neighbour bond incident to the origin unit cell belongs to **exactly $4$** clusters $B_v$. For any finite region $\Lambda \subset \mathcal{P}$, let $\Lambda_{\mathrm{int}} = \{v \in \Lambda : B_v \subset \Lambda\}$. Every tetrahedron completely contained in $\Lambda_{\mathrm{int}}$ contains $4$ sites, so each bulk nearest-neighbour bond appears in exactly $4$ clusters $B_v$ ($v \in \Lambda_{\mathrm{int}}$). All remaining bonds in $\Lambda$ lie within graph distance $2$ of $\partial\Lambda$, and each bond operator satisfies $\vec{S}_i \cdot \vec{S}_j \ge -3/4$, giving

$$H_\Lambda = \frac{1}{4} \sum_{v \in \Lambda_{\mathrm{int}}} H_{B_v} + R_{\partial\Lambda}, \qquad R_{\partial\Lambda} \ge -c\,|\partial\Lambda|\,I$$

for an absolute constant $c > 0$. Because $4 \vec{S}_i \cdot \vec{S}_j = \sigma_i^z \sigma_j^z + 2(\sigma_i^+ \sigma_j^- + \sigma_i^- \sigma_j^+)$ has integer matrix elements in the $S^z$ basis and commutes with $S^z_{\mathrm{tot}}$, `certify_lower_bound()` forms $4 H_{B_v} + 10 I$ in each of the $8$ sectors $N_\uparrow \in \{0,1,\dots,7\}$ (total dimension $2^7 = 128$) and verifies positive semidefiniteness via exact rational $LDL^T$ factorization (every pivot $D_k \ge 0$, with zero row whenever $D_k = 0$). Hence $H_{B_v} \ge -\tfrac{5}{2} I$, and dividing by $|\Lambda|$ along any van Hove sequence ($|\partial\Lambda|/|\Lambda| \to 0$) yields

$$e_0 \ge \frac{-5/2}{4} = -\frac{5}{8}.$$

## Proof of the Upper Bound ($e_0 \le -152083022899/322745786444$)

### 1. Periodic Tiling by Congruent 12-Site Double-Hexagon Clusters

Consider the index-$12$ sublattice $L = \mathbb{Z}(2,0,0) + \mathbb{Z}(0,3,0) + \mathbb{Z}(0,1,2) \subset \Lambda_{\mathrm{FCC}}$ ($\det L = 2 \cdot 3 \cdot 2 = 12$). The quotient $\mathcal{P}/L$ has $12 \times 4 = 48$ site cosets, with canonical coset map $(n_1,n_2,n_3,s) \mapsto (n_1 \bmod 2,\; (n_2 - \lfloor n_3/2 \rfloor) \bmod 3,\; n_3 \bmod 2,\; s)$.

`CLUSTERS_FCC` specifies $4$ clusters $C_0, C_1, C_2, C_3 \subset \mathcal{P}$ of $12$ sites each (obtained by taking an 8-hexagon hard-hexagon covering of the $48$-site supercell and pairing adjacent hexagons into $4$ disjoint $12$-site clusters, each consisting of two $6$-site hexagons joined across a single shared tetrahedron, with $16$ intra-cluster bonds total). `certify_upper_bound()` explicitly verifies in exact integer arithmetic that:

1. `coset_mod_L` is invariant under the three generators $(2,0,0), (0,3,0), (0,1,2)$ of $L$ and takes exactly $48$ distinct values, and all $48$ sites in $C_0 \cup C_1 \cup C_2 \cup C_3$ map bijectively onto those $48$ cosets of $\mathcal{P}/L$. Hence the translates $\{C_k + \vec{v} : \vec{v} \in L,\; k \in \{0,1,2,3\}\}$ form an exact partition of $\mathcal{P}$ into pairwise disjoint $12$-site clusters (also directly checked in Cartesian coordinates over $3^3 = 27$ supercells).
2. Computing all pairs with $\|p - q\|_2^2 = 2$ from the Cartesian coordinates of each $C_k$, all four clusters have the **exact same** $16$-edge induced nearest-neighbour graph under the given vertex orderings.

### 2. Exact Integer Total-Singlet Trial State and Variational Bound

Let $\mathcal{B}_0 = \{z \in \{0,1\}^{12} : |z| = 6\}$ be the $924$-dimensional $S^z_{\mathrm{tot}} = 0$ computational basis on $12$ spins. `certify_upper_bound()` constructs all $C_6 = 132$ non-crossing perfect matchings (Rumer valence-bond basis) $\{m_r\}_{r=1}^{132}$ on $\{0,\dots,11\}$, where each matching represents the exact singlet product $\prod_{(a,b) \in m_r} (|\uparrow_a \downarrow_b\rangle - |\downarrow_a \uparrow_b\rangle)$, and forms the exact integer vector $|\psi\rangle = \sum_{r=1}^{132} a_r |m_r\rangle \in \mathbb{Z}^{924}$ using `RUMER_COEFFS`.

`run.py` verifies directly in exact integer arithmetic that:
- $\langle \psi | \psi \rangle > 0$;
- $S^+_{\mathrm{tot}} |\psi\rangle = 0$ identically; since $S^z_{\mathrm{tot}} |\psi\rangle = 0$ by construction, $\vec{S}_{\mathrm{tot}}^2 |\psi\rangle = (S^-_{\mathrm{tot}} S^+_{\mathrm{tot}} + (S^z_{\mathrm{tot}})^2 + S^z_{\mathrm{tot}})|\psi\rangle = 0$, so $|\psi\rangle$ is an exact $SU(2)$ singlet;
- Directly as an additional check, $\langle \psi | S^z_i | \psi \rangle = 0$ for all $i \in \{0,\dots,11\}$ (while $\langle \psi | S^x_i | \psi \rangle = \langle \psi | S^y_i | \psi \rangle = 0$ holds automatically in the $S^z_{\mathrm{tot}}=0$ sector).

Hence $\langle \psi | \vec{S}_i | \psi \rangle = \vec{0}$ for every site $i$ of the cluster.

For any finite region $\Lambda$ in a van Hove sequence $\Lambda \uparrow \mathcal{P}$, define the product state

$$|\Psi_\Lambda\rangle = \left(\bigotimes_{\alpha : C_\alpha \subset \Lambda} |\psi\rangle_{C_\alpha}\right) \otimes |\phi_{\mathrm{rem}}\rangle,$$

where $|\phi_{\mathrm{rem}}\rangle$ is an arbitrary normalized state on the remaining boundary sites $\Lambda \setminus \bigcup_{C_\alpha \subset \Lambda} C_\alpha$ (at most $O(|\partial\Lambda|)$ sites, since each cluster has finite diameter). For every inter-cluster bond $\langle i j \rangle$ between distinct clusters $C_\alpha, C_\beta \subset \Lambda$,

$$\langle \Psi_\Lambda | \vec{S}_i \cdot \vec{S}_j | \Psi_\Lambda \rangle = \langle \psi | \vec{S}_i | \psi \rangle \cdot \langle \psi | \vec{S}_j | \psi \rangle = \vec{0} \cdot \vec{0} = 0.$$

Bonds touching $\Lambda \setminus \bigcup_{C_\alpha \subset \Lambda} C_\alpha$ number at most $O(|\partial\Lambda|)$ and each has operator norm $\le 3/4$. Thus by the Rayleigh-Ritz variational principle,

$$\frac{E_0(\Lambda)}{|\Lambda|} \le \frac{\langle \Psi_\Lambda | H_\Lambda | \Psi_\Lambda \rangle}{|\Lambda|\,\langle \Psi_\Lambda | \Psi_\Lambda \rangle} = \frac{N_{\mathrm{cl}}(\Lambda)}{|\Lambda|} \frac{\langle \psi | H_C | \psi \rangle}{\langle \psi | \psi \rangle} + O\!\left(\frac{|\partial\Lambda|}{|\Lambda|}\right).$$

Since $12\,N_{\mathrm{cl}}(\Lambda) / |\Lambda| \to 1$ and $|\partial\Lambda|/|\Lambda| \to 0$ as $\Lambda \uparrow \mathcal{P}$,

$$e_0 \le \frac{\langle \psi | 4 H_C | \psi \rangle}{4 \cdot 12 \cdot \langle \psi | \psi \rangle} = -\frac{152083022899}{322745786444}.$$

## Error Analysis and Runtime

- **Rounding error:** None. All lattice checks, $LDL^T$ pivots, Rumer expansions, $S^+_{\mathrm{tot}} |\psi\rangle = 0$ checks, single-site magnetization checks, and the Rayleigh quotient are evaluated in exact Python integer and `fractions.Fraction` arithmetic.
- **Dependencies:** Pure Python standard library only (`json`, `fractions`).
- **Expected runtime:** Less than $1$ second on one CPU core, using $< 50$ MB of memory.
