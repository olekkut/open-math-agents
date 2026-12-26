"""Certified enclosure for ground-state-energy-spin-half-pyrochlore-heisenberg-antiferromagnet
(https://lefttosolve.com/physics/p/ground-state-energy-spin-half-pyrochlore-heisenberg-antiferromagnet).

Computes a strictly exact rational enclosure [lo, hi] for the thermodynamic-limit
ground-state energy per site e_0 of the spin-1/2 nearest-neighbour Heisenberg
antiferromagnet (J = 1, S_i^2 = 3/4) on the pyrochlore lattice using ONLY exact
integer and fractions.Fraction arithmetic (zero floating-point operations):

  1. Lower bound lo = -5/8: certified via exact rational LDL^T factorization of
     4*H_bowtie + 10*I >= 0 across all 8 S^z sectors of the 7-site double-tetrahedron
     ("bowtie") cluster (each bulk bond is covered exactly 4 times when summing over
     all sites).
  2. Upper bound hi = -152083022899/322745786444 (~ -0.471216137551): certified via
     an explicit periodic partition of the pyrochlore lattice into congruent 12-site
     double-hexagon clusters (4 clusters covering all 48 cosets of an index-12 FCC
     sublattice) and an explicit integer-coefficient total-singlet (S_tot = 0) trial
     state built in the 132-dimensional non-crossing valence-bond (Rumer) basis.
     Because S_tot |psi> = 0 (explicitly verified in exact integer arithmetic),
     <psi | S_i | psi> = 0 on every site, so all inter-cluster bond expectations
     vanish identically.
"""
import json
from fractions import Fraction


# Pyrochlore lattice P in integer Cartesian coordinates (nearest-neighbour d^2 = 2):
#   FCC Bravais vectors: a1 = (0, 2, 2), a2 = (2, 0, 2), a3 = (2, 2, 0)
#   4-site up-tetrahedron basis: b0=(0,0,0), b1=(0,1,1), b2=(1,0,1), b3=(1,1,0)
BASIS = ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0))

# Four 12-site clusters (each a pair of adjacent 6-site hexagons joined across one
# complete tetrahedron) in FCC coordinates (n1, n2, n3, sublattice).
# Their translates by L = Z*(2,0,0) + Z*(0,3,0) + Z*(0,1,2) (index 12 in FCC,
# hence 12 * 4 = 48 site cosets) partition the entire pyrochlore lattice P.
CLUSTERS_FCC = (
    (
        (0, 1, 1, 2), (0, 1, 1, 3), (0, 1, 2, 0), (0, 1, 2, 2),
        (0, 2, 1, 0), (0, 2, 1, 3), (0, 0, 3, 1), (0, 0, 3, 2),
        (0, 1, 2, 1), (0, 1, 2, 3), (1, 0, 2, 2), (1, 0, 2, 3),
    ),
    (
        (1, 3, 0, 1), (1, 3, 0, 3), (1, 2, 1, 2), (1, 2, 1, 1),
        (2, 2, 0, 2), (2, 2, 0, 3), (1, 1, 1, 3), (1, 1, 1, 2),
        (1, 2, 1, 3), (1, 2, 1, 0), (1, 1, 2, 2), (1, 1, 2, 0),
    ),
    (
        (1, 0, 2, 1), (1, 0, 2, 0), (1, 0, 1, 3), (1, 0, 1, 1),
        (2, 0, 1, 3), (2, 0, 1, 0), (0, 0, 1, 2), (0, 0, 1, 1),
        (1, 0, 1, 2), (1, 0, 1, 0), (0, 1, 1, 1), (0, 1, 1, 0),
    ),
    (
        (1, 1, 1, 1), (1, 1, 1, 0), (1, 1, 0, 3), (1, 1, 0, 1),
        (2, 1, 0, 3), (2, 1, 0, 0), (0, 1, 0, 2), (0, 1, 0, 1),
        (1, 1, 0, 2), (1, 1, 0, 0), (0, 2, 0, 1), (0, 2, 0, 0),
    ),
)

# Exact integer coefficients in the 132-dimensional non-crossing valence-bond
# (Rumer) basis on vertices 0..11, ordered recursively by noncrossing(range(12)).
RUMER_COEFFS = (
    100000, 57515, -5077, -42917, -65193, 11969, 7399, 6417, 10921, 6870,
    3250, 11374, 5451, -529, 34451, 36258, -13448, -10927, -16591, 4590,
    15309, -5881, 11184, -8427, 10696, -19123, 4125, 6571, 10867, 5144,
    32435, 12493, -8568, 2616, 1243, 25864, 4125, 12493, -8568, 3901,
    4125, 6571, -67808, -10137, -25170, 49526, 62186, 7945, -4090, 15309,
    4125, 2616, 1243, -8568, -1333, 6706, -44094, -10927, -10927, 35983,
    44352, 22936, 5664, 5664, -8369, -14102, 6612, 2616, -5881, 11184,
    3475, 1372, -3310, 8607, -1333, 6706, 10867, 8251, -21569, 1680,
    4125, 5722, 4350, -14219, -8568, 1905, 4350, 4125, 4125, -2445,
    10464, 4974, 10867, 6612, 2616, -403, -170, 21910, 2616, 8634,
    -10077, 2487, 2616, 4125, 5490, 2599, 5722, 3475, 1372, 1236,
    593, 2616, 1243, 17359, 2745, 15309, 2616, -1509, 6400, -7372,
    2599, 2745, 4350, 7945, -4090, 2487, -1414, 2616, 4125, -1509,
    -2445, 0,
)


def to_xyz(n1, n2, n3, sub):
    bx, by, bz = BASIS[sub]
    return (2 * n2 + 2 * n3 + bx, 2 * n1 + 2 * n3 + by, 2 * n1 + 2 * n2 + bz)


def dist2(p, q):
    return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2


def verify_pyrochlore_lattice():
    """Verify locally that P = FCC + BASIS is the pyrochlore lattice (corner-sharing
    regular tetrahedra, degree 6, minimum squared distance 2)."""
    pts = [
        to_xyz(n1, n2, n3, s)
        for n1 in range(-2, 3)
        for n2 in range(-2, 3)
        for n3 in range(-2, 3)
        for s in range(4)
    ]
    assert len(pts) == len(set(pts)), "duplicate sites"
    for s in range(4):
        p0 = to_xyz(0, 0, 0, s)
        nbs = []
        for q in pts:
            if q == p0:
                continue
            d = dist2(p0, q)
            assert d >= 2, f"distance squared {d} < 2"
            if d == 2:
                nbs.append(q)
        assert len(nbs) == 6, f"expected degree 6, got {len(nbs)}"
        # Split the 6 neighbours into two disjoint 3-cliques (up and down tetrahedra)
        a = [q for q in nbs if q == nbs[0] or dist2(nbs[0], q) == 2]
        b = [q for q in nbs if q not in a]
        assert len(a) == 3 and len(b) == 3, "neighbours do not split into two 3-cliques"
        for cl in (a, b):
            for i in range(3):
                for j in range(i + 1, 3):
                    assert dist2(cl[i], cl[j]) == 2
        for p in a:
            for q in b:
                assert dist2(p, q) > 2


def is_psd_exact(matrix):
    """Exact rational LDL^T positive-semidefiniteness check for symmetric matrices."""
    n = len(matrix)
    A = [[Fraction(x) for x in row] for row in matrix]
    for i in range(n):
        for j in range(i + 1, n):
            assert A[i][j] == A[j][i], "matrix is not symmetric"
    for k in range(n):
        piv = A[k][k]
        if piv < 0:
            return False
        if piv == 0:
            if any(A[k][j] != 0 for j in range(k + 1, n)):
                return False
            continue
        for i in range(k + 1, n):
            if A[i][k] == 0:
                continue
            factor = A[i][k] / piv
            for j in range(i, n):
                val = A[i][j] - factor * A[k][j]
                A[i][j] = val
                A[j][i] = val
    return True


def certify_lower_bound():
    """Certify e_0 >= -5/8 via exact rational LDL^T on the 7-site double-tetrahedron
    ("bowtie") cluster: H_Lambda = (1/4) sum_v H_bowtie(v) + O(|dLambda|), and
    4*H_bowtie + 10*I >= 0 in every S^z sector => E_0(bowtie) >= -5/2 => e_0 >= -5/8."""
    # Explicitly build bowties around all sites in [-2, 2]^3 x {0..3} and verify:
    # (a) every site's bowtie has 7 sites and 12 bonds (two corner-sharing tetrahedra),
    # (b) every bond incident to the origin unit cell (0,0,0,s) belongs to exactly 4 bowties.
    box_sites = [
        (n1, n2, n3, s)
        for n1 in range(-2, 3)
        for n2 in range(-2, 3)
        for n3 in range(-2, 3)
        for s in range(4)
    ]
    xyz_of = {site: to_xyz(*site) for site in box_sites}
    all_pts = list(xyz_of.values())

    inner_sites = [
        (n1, n2, n3, s)
        for n1 in range(-1, 2)
        for n2 in range(-1, 2)
        for n3 in range(-1, 2)
        for s in range(4)
    ]
    bowties = {}
    for site in inner_sites:
        c = xyz_of[site]
        pts = [c] + [q for q in all_pts if dist2(c, q) == 2]
        assert len(pts) == 7
        bowties[site] = set(pts)

    # Verify every bond touching the origin unit cell appears in exactly 4 bowties
    origin_pts = {xyz_of[(0, 0, 0, s)] for s in range(4)}
    origin_bonds = set()
    for p in origin_pts:
        for q in all_pts:
            if dist2(p, q) == 2:
                origin_bonds.add((p, q) if p < q else (q, p))
    assert len(origin_bonds) == 18  # 4 sites * 6 deg - 6 internal bonds of origin tet = 18
    for p, q in origin_bonds:
        cov = sum(1 for bset in bowties.values() if p in bset and q in bset)
        assert cov == 4, f"bond {(p, q)} covered by {cov} bowties instead of 4"

    # Verify all 4 sublattice bowties have the exact same 12-edge graph structure (up to
    # splitting neighbours into the two 3-cliques) and construct the canonical 7-site bowtie
    center = xyz_of[(0, 0, 0, 0)]
    bowtie_pts = [center] + [q for q in all_pts if dist2(center, q) == 2]
    assert len(bowtie_pts) == 7
    edges = [
        (i, j)
        for i in range(7)
        for j in range(i + 1, 7)
        if dist2(bowtie_pts[i], bowtie_pts[j]) == 2
    ]
    assert len(edges) == 12
    for s in range(4):
        c = xyz_of[(0, 0, 0, s)]
        nbs = [q for q in all_pts if dist2(c, q) == 2]
        assert len(nbs) == 6
        c1 = [q for q in nbs if q == nbs[0] or dist2(nbs[0], q) == 2]
        c2 = [q for q in nbs if q not in c1]
        assert len(c1) == 3 and len(c2) == 3
        ordered = [c] + c1 + c2
        s_edges = [
            (i, j)
            for i in range(7)
            for j in range(i + 1, 7)
            if dist2(ordered[i], ordered[j]) == 2
        ]
        assert len(s_edges) == 12
        if s == 0:
            bowtie_pts = ordered
            edges = s_edges
        else:
            assert s_edges == edges, f"sublattice {s} bowtie not isomorphic"

    # Verify 4*H_bowtie + 10*I >= 0 across ALL 8 S^z sectors (full 2^7 = 128 Hilbert space)
    total_dim = 0
    for nup in range(8):
        states = [s for s in range(1 << 7) if s.bit_count() == nup]
        total_dim += len(states)
        sidx = {s: i for i, s in enumerate(states)}
        dim = len(states)
        mat = [[0] * dim for _ in range(dim)]
        for i, s in enumerate(states):
            diag = 10  # shift +10 corresponds to -(-5/2)*4
            for a, b in edges:
                if ((s >> a) & 1) == ((s >> b) & 1):
                    diag += 1
                else:
                    diag -= 1
                    mat[i][sidx[s ^ (1 << a) ^ (1 << b)]] += 2
            mat[i][i] = diag
        assert is_psd_exact(mat), f"PSD check failed in nup={nup} sector"
    assert total_dim == 128
    return Fraction(-5, 8)


def coset_mod_L(n1, n2, n3, sub):
    """Canonical coset representative modulo L = Z*(2,0,0) + Z*(0,3,0) + Z*(0,1,2)
    (det L = 12, giving 12 * 4 = 48 site cosets in P / L)."""
    q3, r3 = divmod(n3, 2)
    n2 -= q3 * 1
    r2 = n2 % 3
    r1 = n1 % 2
    return (r1, r2, r3, sub)


def noncrossing_matchings(verts):
    """Generate all non-crossing perfect matchings (Rumer basis) on sorted vertices."""
    if not verts:
        return [()]
    v0 = verts[0]
    out = []
    for k in range(1, len(verts), 2):
        vk = verts[k]
        left = noncrossing_matchings(verts[1:k])
        right = noncrossing_matchings(verts[k + 1:])
        for l in left:
            for r in right:
                out.append(((v0, vk),) + l + r)
    return out


def certify_upper_bound():
    """Certify e_0 <= -152083022899/322745786444 via periodic tiling by congruent
    12-site double-hexagon clusters and an exact integer total-singlet trial state."""
    # 0. Explicitly verify coset_mod_L is invariant under the 3 generators of L and
    #    takes exactly 48 distinct values (2 * 3 * 2 * 4).
    gens_L = ((2, 0, 0), (0, 3, 0), (0, 1, 2))
    all_cosets = set()
    for n1 in range(-2, 3):
        for n2 in range(-3, 4):
            for n3 in range(-2, 3):
                for s in range(4):
                    c0 = coset_mod_L(n1, n2, n3, s)
                    all_cosets.add(c0)
                    for g1, g2, g3 in gens_L:
                        assert coset_mod_L(n1 + g1, n2 + g2, n3 + g3, s) == c0
    assert len(all_cosets) == 48

    # 1. Verify the 4 clusters (48 sites total) cover all 48 cosets of P / L exactly once
    assert len(CLUSTERS_FCC) == 4
    cosets = set()
    ref_edges = None
    for cl in CLUSTERS_FCC:
        assert len(cl) == 12
        for n1, n2, n3, s in cl:
            assert s in (0, 1, 2, 3)
            cosets.add(coset_mod_L(n1, n2, n3, s))
        pts = [to_xyz(n1, n2, n3, s) for n1, n2, n3, s in cl]
        assert len(set(pts)) == 12
        edges = [
            (i, j)
            for i in range(12)
            for j in range(i + 1, 12)
            if dist2(pts[i], pts[j]) == 2
        ]
        if ref_edges is None:
            ref_edges = edges
        else:
            assert edges == ref_edges, "clusters are not congruent under given ordering"
    assert cosets == all_cosets, f"expected all 48 distinct cosets, got {len(cosets)}"
    assert len(ref_edges) == 16

    # Belt-and-suspenders: verify Cartesian disjointness of translates by L over [-1, 1]^3
    seen_xyz = set()
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                dn1 = 2 * a
                dn2 = 3 * b + c
                dn3 = 2 * c
                for cl in CLUSTERS_FCC:
                    for n1, n2, n3, s in cl:
                        p = to_xyz(n1 + dn1, n2 + dn2, n3 + dn3, s)
                        assert p not in seen_xyz, "cluster translates overlap"
                        seen_xyz.add(p)
    assert len(seen_xyz) == 27 * 48

    # 2. Expand the 132-term Rumer singlet state into the 924-dim S^z=0 basis exactly
    rumer = noncrossing_matchings(list(range(12)))
    assert len(rumer) == 132 and len(RUMER_COEFFS) == 132
    states = [s for s in range(1 << 12) if s.bit_count() == 6]
    assert len(states) == 924
    sidx = {s: i for i, s in enumerate(states)}

    psi = [0] * 924
    for matching, coeff in zip(rumer, RUMER_COEFFS):
        if coeff == 0:
            continue
        for mask in range(64):
            s = 0
            sign = 1
            for k, (a, b) in enumerate(matching):
                if (mask >> k) & 1:
                    s |= 1 << b
                    sign = -sign
                else:
                    s |= 1 << a
            psi[sidx[s]] += coeff * sign

    norm2 = sum(c * c for c in psi)
    assert norm2 > 0, "trial state is zero"

    # 3. Explicitly verify S^+_tot |psi> = 0 (exact integer arithmetic).
    # Together with S^z_tot |psi> = 0, this implies S_tot^2 |psi> = 0 (exact SU(2) singlet),
    # hence <psi | S_i | psi> = (0, 0, 0) for every site i = 0..11.
    s_plus = {}
    for i, c in enumerate(psi):
        if c == 0:
            continue
        s = states[i]
        for bit in range(12):
            if not ((s >> bit) & 1):
                s2 = s | (1 << bit)
                s_plus[s2] = s_plus.get(s2, 0) + c
    assert all(v == 0 for v in s_plus.values()), "S^+_tot |psi> != 0"

    # Belt-and-suspenders: also directly verify <psi | 2*S^z_i | psi> = 0 for all i=0..11
    # (while <psi | S^x_i | psi> = <psi | S^y_i | psi> = 0 holds automatically in S^z=0).
    for bit in range(12):
        sz_exp = sum((1 if ((states[i] >> bit) & 1) else -1) * c * c for i, c in enumerate(psi))
        assert sz_exp == 0, f"<psi | S^z_{bit} | psi> != 0"

    # 4. Exact integer Rayleigh quotient <psi | 4*H_C | psi> / (4 * 12 * <psi | psi>)
    num = 0
    for i, c in enumerate(psi):
        if c == 0:
            continue
        s = states[i]
        diag = 0
        for a, b in ref_edges:
            if ((s >> a) & 1) == ((s >> b) & 1):
                diag += 1
            else:
                diag -= 1
                num += 2 * c * psi[sidx[s ^ (1 << a) ^ (1 << b)]]
        num += diag * c * c

    return Fraction(num, 48 * norm2)


def enclosure():
    """Return (lo, hi), exact rationals with lo <= e_0 <= hi."""
    verify_pyrochlore_lattice()
    lo = certify_lower_bound()
    hi = certify_upper_bound()
    assert lo <= hi
    return lo, hi


if __name__ == "__main__":
    lo, hi = enclosure()
    print(json.dumps({"interval": [str(lo), str(hi)]}))
