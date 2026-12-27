#!/usr/bin/env python3
"""Exact rational upper-bound certificate for the growth constant lambda_T of fixed
polyiamonds (site animals of the honeycomb lattice).

Proves lambda_T <= 31699/10000 (= 3.1699) via a 537,833-state multi-seed generating
function supersolution with Voronoi reciprocal-exclusion splitting:
  - Constructs a closed system of canonical states (A, B) of optional seeds A and
    excluded sites B on the single connected honeycomb lattice
        V_hc = {(x, y, s) in Z^2 x {0, 1} : (x + y - s) mod 3 == 0}.
  - Independently verifies every lattice axiom, all 12 global honeycomb point-group
    symmetries, small polyiamond counts T(1..8) (OEIS A001420), the identity
    c_n^(0) = (n/2) T(n), brute-force small-N checks of the branching and Voronoi
    splitting inequalities, and EVERY state and transition directly in raw (x, y, s)
    coordinates with explicit verified lattice automorphisms.
  - Uses floating-point Perron-extrapolated Gauss-Seidel strictly as an untrusted
    oracle to propose candidate weights, rounds and polishes them to exact Python
    integers X[i] >= D (D = 10^9), and independently verifies all 537,833 exact
    arbitrary-precision integer supersolution inequalities with zero floating-point
    trust.
  - Pairs the certified upper bound with the refereed lower bound lambda_T >= 57/20
    (= 2.85, Bui 2023, Electron. J. Combin. 30(4) P4.38, explicitly permitted for a
    one-sided bound), printing {"interval": ["57/20", "31699/10000"]}.
"""

from array import array
from collections import deque
from fractions import Fraction
import json
import math
import sys

# Certified upper bound lambda = P_NUM / Q_DEN = 31699 / 10000 (= 3.1699),
# and exact integer denominator D = 10^9 for the supersolution witness X[i] / D.
P_NUM = 31699
Q_DEN = 10000
WITNESS_DEN = 10**9

# Honeycomb lattice step vectors: sublattice 0 -> sublattice 1 along +V_k,
# sublattice 1 -> sublattice 0 along -V_k.
STEP_V = ((1, 0), (0, 1), (-1, -1))

# Compact coordinate packing for [-32, 31] x [-32, 31] x {0, 1}.
# Every state vertex is asserted to stay strictly inside [-19, 19]^2 x {0, 1}.
SHIFT = 32
SIZE = 64
NVERTS = SIZE * SIZE * 2
ORIGIN_PACK = (SHIFT << 7) | (SHIFT << 1)
COORD_BOUND = 19


def pack(x, y, s):
    return ((x + SHIFT) << 7) | ((y + SHIFT) << 1) | s


def unpack(v):
    return (v >> 7) - SHIFT, ((v >> 1) & 63) - SHIFT, v & 1


ANCHOR_0 = pack(0, 0, 0)
ANCHOR_1 = pack(1, 0, 1)


def nbrs_xyz(x, y, s):
    sgn = 1 if s == 0 else -1
    ns = 1 - s
    return (
        (x + sgn, y, ns),
        (x, y + sgn, ns),
        (x - sgn, y - sgn, ns),
    )


def build_tables():
    nbrs = [None] * NVERTS
    for x in range(-30, 30):
        for y in range(-30, 30):
            for s in (0, 1):
                sgn = 1 if s == 0 else -1
                ns = 1 - s
                nbrs[pack(x, y, s)] = (
                    pack(x + sgn, y, ns),
                    pack(x, y + sgn, ns),
                    pack(x - sgn, y - sgn, ns),
                )

    def rot(x, y, k):
        for _ in range(k):
            x, y = -y, x - y
        return x, y

    sym_mats = []
    for flip_s in (0, 1):
        for refl in (0, 1):
            for k in range(3):
                e1 = rot(0, 1, k) if refl else rot(1, 0, k)
                e2 = rot(1, 0, k) if refl else rot(0, 1, k)
                if flip_s:
                    e1 = (-e1[0], -e1[1])
                    e2 = (-e2[0], -e2[1])
                sym_mats.append((e1[0], e2[0], e1[1], e2[1], flip_s))

    sym_tables = []
    for m00, m01, m10, m11, fs in sym_mats:
        tbl = [0] * NVERTS
        for x in range(-20, 20):
            for y in range(-20, 20):
                nx = m00 * x + m01 * y
                ny = m10 * x + m11 * y
                if -30 <= nx < 30 and -30 <= ny < 30:
                    tbl[pack(x, y, 0)] = pack(nx, ny, fs)
                    tbl[pack(x, y, 1)] = pack(nx, ny, 1 ^ fs)
        sym_tables.append(tbl)

    dist0 = [99] * NVERTS
    dist0[ANCHOR_0] = 0
    q = deque([ANCHOR_0])
    while q:
        u = q.popleft()
        du = dist0[u]
        if du >= 22:
            continue
        for w in nbrs[u]:
            if dist0[w] == 99:
                dist0[w] = du + 1
                q.append(w)
    return nbrs, sym_mats, sym_tables, dist0


NBRS, SYM_MATS, SYM_TABLES, DIST0 = build_tables()


def gdist(u, v):
    if (u & 1) == 0:
        return DIST0[v - u + ORIGIN_PACK]
    return DIST0[u - v + ORIGIN_PACK]


def verify_lattice_symmetries_and_cross_checks():
    """Verify:
    1. V_hc = {(x,y,s) : (x+y-s)%3 == 0} is 3-regular, bipartite, connected, girth 6.
    2. All 12 point-group maps in SYM_MATS are global graph automorphisms of V_hc
       whenever (dx + dy - fs) % 3 == 0.
    3. Fixed polyiamond counts T(1..8) match OEIS A001420, match the standard
       brick-wall honeycomb lattice on T(1..6), and satisfy c_n^(0) = (n/2) T(n).
    4. Rules 1, 3, and 4 hold on exact brute-force truncated generating functions
       F^(N)(A, B; z) for representative (A, B) configurations.
    """
    # 1. Local graph axioms and girth == 6 around (0, 0, 0).
    origin = (0, 0, 0)
    dist = {origin: 0}
    parent = {origin: None}
    q = deque([origin])
    min_cycle = 99
    while q:
        u = q.popleft()
        du = dist[u]
        assert (u[0] + u[1] - u[2]) % 3 == 0
        ns = nbrs_xyz(*u)
        assert len(set(ns)) == 3
        for w in ns:
            assert w[2] == 1 - u[2]
            assert (w[0] + w[1] - w[2]) % 3 == 0
            assert u in nbrs_xyz(*w)
            if du < 6:
                if w not in dist:
                    dist[w] = du + 1
                    parent[w] = u
                    q.append(w)
                elif w != parent[u]:
                    min_cycle = min(min_cycle, du + dist[w] + 1)
    assert min_cycle == 6
    # Verify connectedness of V_hc on ball(6): exact count for honeycomb lattice is
    # 1 + sum_{r=1}^6 3r = 64 vertices.
    assert len(dist) == 64

    # 2. Global automorphism verification for all 12 SYM_MATS entries.
    assert len(SYM_MATS) == 12
    assert len(set(SYM_MATS)) == 12
    step_set = set(STEP_V)
    for m00, m01, m10, m11, fs in SYM_MATS:
        # Unimodular => bijective on Z^2 x {0, 1}.
        assert abs(m00 * m11 - m01 * m10) == 1
        # Congruence preservation: M(x, y) has x' + y' == (-1)^fs (x + y) (mod 3)
        # for ALL (x, y) in Z^2 iff both columns sum to (-1)^fs (mod 3).
        sign_mod3 = 1 if fs == 0 else 2
        assert (m00 + m10) % 3 == sign_mod3
        assert (m01 + m11) % 3 == sign_mod3
        # Adjacency preservation on all of V_hc iff {(-1)^fs M v : v in STEP_V} == STEP_V.
        sgn = 1 if fs == 0 else -1
        mapped_steps = {(sgn * (m00 * vx + m01 * vy), sgn * (m10 * vx + m11 * vy)) for vx, vy in STEP_V}
        assert mapped_steps == step_set

    # 3. Enumerate fixed polyiamonds T(1..8) on V_hc and rooted animals c_n^(0).
    # Canonical fixed representative: translate min(S) in V_hc by (-mx, -my) if ms==0
    # (anchor (0,0,0)), or by (1-mx, -my) if ms==1 (anchor (1,0,1)) — both shifts lie
    # in the translation group L = {(tx,ty) : (tx+ty)%3 == 0} of V_hc!
    by_n = {1: [frozenset([(0, 0, 0)]), frozenset([(1, 0, 1)])]}
    for n in range(2, 9):
        nxt = set()
        for poly in by_n[n - 1]:
            root = min(poly)
            for v in poly:
                for w in nbrs_xyz(*v):
                    if w not in poly and w > root:
                        nxt.add(poly | {w})
        by_n[n] = list(nxt)
    expected_T = [2, 3, 6, 14, 36, 94, 250, 675]
    assert [len(by_n[n]) for n in range(1, 9)] == expected_T

    # Check c_n^(0) = (n/2) T(n) directly by enumerating rooted animals containing (0,0,0).
    # Each fixed polyiamond S with n_0 vertices on sublattice 0 yields n_0 translates
    # containing (0,0,0); verify total matches independent rooted enumeration.
    rooted = {1: [frozenset([(0, 0, 0)])]}
    for n in range(2, 9):
        nxt = set()
        for poly in rooted[n - 1]:
            for v in poly:
                for w in nbrs_xyz(*v):
                    if w not in poly:
                        nxt.add(poly | {w})
        rooted[n] = list(nxt)
    for n in range(1, 9):
        assert 2 * len(rooted[n]) == n * expected_T[n - 1]

    # Cross-check against standard brick-wall honeycomb lattice on T(1..6).
    def bw_nbrs(i, j):
        if (i + j) % 2 == 0:
            return ((i, j + 1), (i, j - 1), (i + 1, j))
        return ((i, j + 1), (i, j - 1), (i - 1, j))

    bw = {1: [frozenset([(0, 0)]), frozenset([(0, 1)])]}
    for n in range(2, 7):
        nxt = set()
        for poly in bw[n - 1]:
            root = min(poly)
            for v in poly:
                for w in bw_nbrs(*v):
                    if w not in poly and w > root:
                        nxt.add(poly | {w})
        bw[n] = list(nxt)
    assert [len(bw[n]) for n in range(1, 7)] == expected_T[:6]

    # 4. Brute-force coefficientwise check of Rules 1, 3, and 4 on exact F^(5)(A, B; z).
    def exact_gf(A_set, B_set, max_n):
        """Exact coefficient list [f_0, ..., f_{max_n}] of F^(max_n)(A, B; z)."""
        assert A_set.isdisjoint(B_set)
        # Every connected component of S meets A, so S is built by adding vertices
        # adjacent to S or in A, starting from empty set.
        seen = {frozenset()}
        by_sz = [set() for _ in range(max_n + 1)]
        by_sz[0].add(frozenset())
        for k in range(max_n):
            for s in by_sz[k]:
                cand = set(A_set)
                for v in s:
                    for w in nbrs_xyz(*v):
                        cand.add(w)
                for w in cand:
                    if w not in s and w not in B_set:
                        ns = s | {w}
                        if ns not in seen:
                            seen.add(ns)
                            by_sz[k + 1].add(ns)
        return [len(by_sz[k]) for k in range(max_n + 1)]

    def poly_mul_trunc(p1, p2, max_n):
        out = [0] * (max_n + 1)
        for i in range(max_n + 1):
            for j in range(max_n + 1 - i):
                out[i + j] += p1[i] * p2[j]
        return out

    N_chk = 5
    A_test = {(1, 0, 1), (0, 1, 1), (-1, -1, 1)}
    B_test = {(0, 0, 0)}
    f_lhs = exact_gf(A_test, B_test, N_chk)
    # Rule 1 (exact identity!) on u = (1, 0, 1):
    u = (1, 0, 1)
    B_next = B_test | {u}
    A0 = A_test - {u}
    A1 = A0 | {w for w in nbrs_xyz(*u) if w not in B_next}
    f0 = exact_gf(A0, B_next, N_chk)
    f1 = exact_gf(A1, B_next, N_chk - 1)
    for k in range(N_chk + 1):
        rhs_k = f0[k] + (f1[k - 1] if k >= 1 else 0)
        assert f_lhs[k] == rhs_k
    # Rule 3 (Voronoi split) on A_test = {(1,0,1)} U {(0,1,1), (-1,-1,1)}:
    s1 = exact_gf({(1, 0, 1)}, B_test | {(0, 1, 1), (-1, -1, 1)}, N_chk)
    s2 = exact_gf({(0, 1, 1), (-1, -1, 1)}, B_test | {(1, 0, 1)}, N_chk)
    prod3 = poly_mul_trunc(s1, s2, N_chk)
    for k in range(N_chk + 1):
        assert f_lhs[k] <= prod3[k]
    # Rule 4 (Branch-and-Split) on u = (1, 0, 1), splitting A0 vs N(u)\(B_next U A0):
    na = {w for w in nbrs_xyz(*u) if w not in B_next and w not in A0}
    r4_a = exact_gf(A0, B_next | na, N_chk - 1)
    r4_b = exact_gf(na, B_next | A0, N_chk - 1)
    prod4 = poly_mul_trunc(r4_a, r4_b, N_chk - 1)
    for k in range(N_chk + 1):
        rhs4_k = f0[k] + (prod4[k - 1] if k >= 1 else 0)
        assert f_lhs[k] <= rhs4_k


def canonicalize_with_sym(A, B):
    """Return ((nA, nB), (sym_idx, dx, dy)) minimizing (nA, nB) over the 12 symmetries."""
    if not A:
        return ((), ()), None
    bestA = None
    best = None
    best_sym = None
    for si, tbl in enumerate(SYM_TABLES):
        tA = [tbl[v] for v in A]
        m = min(tA)
        ms = m & 1
        delta = (ANCHOR_1 if ms else ANCHOR_0) - m
        if len(tA) == 1:
            nA = (m + delta,)
        else:
            nA = tuple(sorted(v + delta for v in tA))
        if bestA is not None and nA > bestA:
            continue
        nB = tuple(sorted(tbl[v] + delta for v in B))
        cand = (nA, nB)
        if best is None or cand < best:
            bestA = nA
            best = cand
            mx, my, _ = unpack(m)
            best_sym = (si, ms - mx, -my)
    return best, best_sym


def verify_target_mapping(A_raw, B_raw, target_state, sym_info):
    """Independent raw-(x,y,s) check that sym_info defines a valid automorphism phi of
    V_hc with phi(A_raw) == target_A and target_B <= phi(B_raw)."""
    if not A_raw:
        assert target_state == ((), ())
        return
    si, dx, dy = sym_info
    m00, m01, m10, m11, fs = SYM_MATS[si]
    assert (dx + dy - fs) % 3 == 0
    tA, tB = target_state
    mapped_A = set()
    for v in A_raw:
        x, y, s = unpack(v)
        nx = m00 * x + m01 * y + dx
        ny = m10 * x + m11 * y + dy
        ns = s ^ fs
        assert -COORD_BOUND <= nx <= COORD_BOUND and -COORD_BOUND <= ny <= COORD_BOUND
        assert (nx + ny - ns) % 3 == 0
        mapped_A.add((nx, ny, ns))
    assert len(mapped_A) == len(tA)
    for tv in tA:
        assert unpack(tv) in mapped_A
    if tB:
        mapped_B = set()
        for v in B_raw:
            x, y, s = unpack(v)
            mapped_B.add((m00 * x + m01 * y + dx, m10 * x + m11 * y + dy, s ^ fs))
        for tv in tB:
            assert unpack(tv) in mapped_B


def find_min_cut_G(A_t):
    n = len(A_t)
    if n == 2:
        return gdist(A_t[0], A_t[1])
    edges = []
    for i in range(n):
        ai = A_t[i]
        for j in range(i + 1, n):
            edges.append((gdist(ai, A_t[j]), i, j))
    edges.sort()
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    comps = n
    for d, i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            if comps == 2:
                return d
            parent[ri] = rj
            comps -= 1
    return 99


def dist_avoid_pair(u, targets, B_set, max_d=14):
    dist = {u: 0}
    q = deque([u])
    found = {}
    need = len(targets)
    tset = set(targets)
    while q and len(found) < need:
        v = q.popleft()
        dv = dist[v]
        if dv >= max_d:
            continue
        for w in NBRS[v]:
            if w not in B_set and w not in dist:
                dist[w] = dv + 1
                if w in tset:
                    found[w] = dv + 1
                q.append(w)
    return found


def best_bipartition_avoid(A_t, B_set):
    n = len(A_t)
    if n == 2:
        return (A_t[0],), (A_t[1],)
    dg = [[0] * n for _ in range(n)]
    da = [[99] * n for _ in range(n)]
    for i in range(n):
        ai = A_t[i]
        ds = dist_avoid_pair(ai, A_t[i + 1:], B_set)
        for j in range(i + 1, n):
            d = gdist(ai, A_t[j])
            dg[i][j] = dg[j][i] = d
            d2 = ds.get(A_t[j], 99)
            da[i][j] = da[j][i] = d2
    best_sc = None
    best_mask = 1
    for mask in range(1, 1 << (n - 1)):
        c1 = mask.bit_count()
        c2 = n - c1
        min_g = 99
        sum_g = 0
        min_a = 99
        for i in range(n):
            if (mask >> i) & 1:
                for j in range(n):
                    if not ((mask >> j) & 1):
                        d = dg[i][j]
                        if d < min_g:
                            min_g = d
                        sum_g += d
                        d2 = da[i][j]
                        if d2 < min_a:
                            min_a = d2
        sm = c1 if c1 < c2 else c2
        sc = (min_a, min_g, -sm, sum_g)
        if best_sc is None or sc > best_sc:
            best_sc = sc
            best_mask = mask
    A1 = tuple(A_t[i] for i in range(n) if (best_mask >> i) & 1)
    A2 = tuple(A_t[i] for i in range(n) if not ((best_mask >> i) & 1))
    return A1, A2


def build_and_verify_system():
    """Construct the closed 537,833-state system (D3_g7 schedule) and independently
    verify every state and every Rule 1 / Rule 4 transition in exact (x, y, s) arithmetic."""
    max_A = 5
    dB_by_size = (0, 6, 6, 6, 5, 5)
    gap_by_size = (0, 0, 7, 5, 4, 4)
    diam_by_size = (0, 0, 7, 6, 5, 5)

    def prune_B(A_iter, B_iter):
        if not B_iter or not A_iter:
            return ()
        la = len(A_iter)
        d = dB_by_size[la if la < len(dB_by_size) else -1]
        return tuple(b for b in B_iter if any(gdist(a, b) <= d for a in A_iter))

    root, _ = canonicalize_with_sym((ANCHOR_0,), ())
    assert root == ((ANCHOR_0,), ())
    idx = {root: 0}
    states = [root]
    r_kind = array('b')
    r_a = array('i')
    r_b = array('i')
    r_c = array('i')
    qi = 0
    empty = ((), ())

    def get_id(st):
        if st == empty:
            return -1
        sid = idx.get(st)
        if sid is None:
            sid = len(states)
            idx[st] = sid
            states.append(st)
        return sid

    while qi < len(states):
        A_t, B_t = states[qi]
        qi += 1
        la = len(A_t)
        A_set = set(A_t)
        B_set = set(B_t)

        # Independently check state invariants: non-empty strictly sorted A, strictly
        # sorted B, disjoint, all in V_hc, all coordinates strictly inside [-19, 19].
        assert la >= 1 and A_set.isdisjoint(B_set)
        for j in range(la - 1):
            assert A_t[j] < A_t[j + 1]
        for j in range(len(B_t) - 1):
            assert B_t[j] < B_t[j + 1]
        for v in A_t:
            x, y, s = unpack(v)
            assert -COORD_BOUND <= x <= COORD_BOUND and -COORD_BOUND <= y <= COORD_BOUND
            assert (x + y - s) % 3 == 0
        for v in B_t:
            x, y, s = unpack(v)
            assert -COORD_BOUND <= x <= COORD_BOUND and -COORD_BOUND <= y <= COORD_BOUND
            assert (x + y - s) % 3 == 0

        u_zero = -1
        for u in A_t:
            w0, w1, w2 = NBRS[u]
            if (
                (w0 in A_set or w0 in B_set)
                and (w1 in A_set or w1 in B_set)
                and (w2 in A_set or w2 in B_set)
            ):
                u_zero = u
                break

        do_split = False
        if u_zero == -1 and la >= 2:
            if la > max_A:
                do_split = True
            else:
                g_lim = gap_by_size[la if la < len(gap_by_size) else -1]
                d_lim = diam_by_size[la if la < len(diam_by_size) else -1]
                cut_g = find_min_cut_G(A_t)
                if g_lim is not None and cut_g >= g_lim:
                    do_split = True
                elif d_lim is not None:
                    diam = 0
                    for i in range(la):
                        ai = A_t[i]
                        for j in range(i + 1, la):
                            d = gdist(ai, A_t[j])
                            if d > diam:
                                diam = d
                    if diam > d_lim:
                        do_split = True

        if do_split:
            A1, A2 = best_bipartition_avoid(A_t, B_set)
            if len(A1) == 1 or len(A2) == 1:
                if len(A1) == 1 and len(A2) == 1:
                    u1, u2 = A1[0], A2[0]
                    c1 = sum(1 for w in NBRS[u1] if w not in B_set and w != u2)
                    c2 = sum(1 for w in NBRS[u2] if w not in B_set and w != u1)
                    u, big = (u1, A2) if c1 < c2 else (u2, A1)
                elif len(A2) == 1:
                    u, big = A2[0], A1
                else:
                    u, big = A1[0], A2
                small_rest = ()
            else:
                small, big = (A2, A1) if len(A2) <= len(A1) else (A1, A2)
                u = min(
                    small,
                    key=lambda v: (
                        min(gdist(v, w) for w in big),
                        sum(1 for nb in NBRS[v] if nb not in A_set and nb not in B_set),
                        v,
                    ),
                )
                small_rest = tuple(v for v in small if v != u)

            B_next = B_set | {u}
            A0 = tuple(v for v in A_t if v != u)
            big_set = set(big)
            A2p = tuple(
                set(small_rest) | {w for w in NBRS[u] if w not in B_next and w not in big_set}
            )
            s0, sym0 = canonicalize_with_sym(A0, prune_B(A0, B_next))
            s1a, sym1a = canonicalize_with_sym(big, prune_B(big, B_next | set(A2p)))
            s1b, sym1b = (
                canonicalize_with_sym(A2p, prune_B(A2p, B_next | big_set))
                if A2p
                else (empty, None)
            )
            ia, ib, ic = get_id(s0), get_id(s1a), get_id(s1b)
            r_kind.append(2)
            r_a.append(ia)
            r_b.append(ib)
            r_c.append(ic)

            # Independent raw-(x,y,s) verification of Rule 4 (Branch-and-Split).
            assert u in A_set
            A_next_exact = (A_set - {u}) | {
                pack(*w) for w in nbrs_xyz(*unpack(u)) if pack(*w) not in B_next
            }
            A2p_set = set(A2p)
            assert big_set.isdisjoint(A2p_set) and (big_set | A2p_set) == A_next_exact
            verify_target_mapping(A0, B_next, empty if ia == -1 else states[ia], sym0)
            verify_target_mapping(big, B_next | A2p_set, empty if ib == -1 else states[ib], sym1a)
            verify_target_mapping(A2p, B_next | big_set, empty if ic == -1 else states[ic], sym1b)
        else:
            if u_zero != -1:
                u = u_zero
            else:
                best_sc = None
                u = A_t[0]
                for cand in A_t:
                    ns = NBRS[cand]
                    new_n = (
                        (0 if (ns[0] in A_set or ns[0] in B_set) else 1)
                        + (0 if (ns[1] in A_set or ns[1] in B_set) else 1)
                        + (0 if (ns[2] in A_set or ns[2] in B_set) else 1)
                    )
                    in_b = (
                        (1 if ns[0] in B_set else 0)
                        + (1 if ns[1] in B_set else 0)
                        + (1 if ns[2] in B_set else 0)
                    )
                    sum_d = sum(gdist(cand, v) for v in A_t) if la >= 2 else 0
                    sc = (new_n, -in_b, sum_d, cand)
                    if best_sc is None or sc < best_sc:
                        best_sc = sc
                        u = cand
            A0 = tuple(v for v in A_t if v != u)
            B_next = B_set | {u}
            A1_set = set(A0)
            for w in NBRS[u]:
                if w not in B_next:
                    A1_set.add(w)
            A1 = tuple(A1_set)
            s0, sym0 = canonicalize_with_sym(A0, prune_B(A0, B_next))
            s1, sym1 = canonicalize_with_sym(A1, prune_B(A1, B_next))
            ia, ib = get_id(s0), get_id(s1)
            r_kind.append(0)
            r_a.append(ia)
            r_b.append(ib)
            r_c.append(-1)

            # Independent raw-(x,y,s) verification of Rule 1 (Exact Branching).
            assert u in A_set
            A_next_exact = (A_set - {u}) | {
                pack(*w) for w in nbrs_xyz(*unpack(u)) if pack(*w) not in B_next
            }
            assert A1_set == A_next_exact
            verify_target_mapping(A0, B_next, empty if ia == -1 else states[ia], sym0)
            verify_target_mapping(A1, B_next, empty if ib == -1 else states[ib], sym1)

    n = len(states)
    assert states[0] == ((ANCHOR_0,), ())
    assert len(r_kind) == n
    # Replace -1 sentinel for the empty-seed state (A = empty) with explicit index n.
    for i in range(n):
        assert -1 <= r_a[i] < n
        assert -1 <= r_b[i] < n
        assert -1 <= r_c[i] < n
        if r_a[i] == -1:
            r_a[i] = n
        if r_b[i] == -1:
            r_b[i] = n
        if r_c[i] == -1:
            r_c[i] = n
    return n, r_kind, r_a, r_b, r_c


def solve_and_verify_exact_supersolution(n, r_kind, r_a, r_b, r_c, p, q, D):
    """Find a candidate witness with untrusted float Perron-extrapolated Gauss-Seidel,
    convert to exact integers X[i] >= D (with X[n] = D for A = empty), polish in exact
    integer arithmetic, and independently verify all n exact integer inequalities."""
    z = q / p
    x = [1.0] * (n + 1)
    prev_norm = 0.0
    found = False
    for sweep in range(1, 251):
        max_r = 0.0
        norm = 0.0
        do_track = sweep >= 20 and (sweep % 20 == 19 or sweep % 20 == 0)
        diff_vec = [0.0] * n if do_track else None
        for i in range(n - 1, -1, -1):
            if r_kind[i] == 0:
                val = x[r_a[i]] + z * x[r_b[i]]
            else:
                val = x[r_a[i]] + z * x[r_b[i]] * x[r_c[i]]
            old = x[i]
            if val > old:
                r = val / old
                if r > max_r:
                    max_r = r
            if do_track:
                d = val - old
                diff_vec[i] = d
                norm += abs(d)
            x[i] = val
        assert x[0] < 1e8 and math.isfinite(x[0]), "Float solver diverged"
        if max_r <= 1.0:
            found = True
            break
        if sweep >= 20 and sweep % 20 == 19:
            prev_norm = norm
        elif sweep >= 20 and sweep % 20 == 0 and prev_norm > 0.0 and norm > 0.0:
            rho = norm / prev_norm
            if 0.2 < rho < 0.999 and min(diff_vec) >= -1e-12:
                step = min(1.03 / (1.0 - rho), 80.0)
                cand = x[:]
                ok_jump = True
                for i in range(n):
                    nv = x[i] + step * diff_vec[i]
                    if nv <= 1.0 or nv > 1e7:
                        ok_jump = False
                        break
                    cand[i] = nv
                if ok_jump:
                    max_rc = 0.0
                    for i in range(n - 1, -1, -1):
                        if r_kind[i] == 0:
                            val = cand[r_a[i]] + z * cand[r_b[i]]
                        else:
                            val = cand[r_a[i]] + z * cand[r_b[i]] * cand[r_c[i]]
                        if val > cand[i]:
                            r = val / cand[i]
                            if r > max_rc:
                                max_rc = r
                    if max_rc <= 1.0:
                        x = cand
                        found = True
                        break
                    if max_rc < max_r:
                        x = cand
    assert found, f"Float oracle did not locate a supersolution at {p}/{q}"

    # Convert to exact Python integers X[i] >= D; X[n] = D represents F^(N)(empty, B) = 1.
    X = [max(D, int(math.ceil(x[i] * D))) for i in range(n)] + [D]
    del x

    # Exact integer relaxation (eliminates any float rounding slack).
    Dp = D * p
    for _ in range(40):
        changed = 0
        for i in range(n - 1, -1, -1):
            if r_kind[i] == 0:
                rhs_num = p * X[r_a[i]] + q * X[r_b[i]]
                need = (rhs_num + p - 1) // p
            else:
                rhs_num = Dp * X[r_a[i]] + q * X[r_b[i]] * X[r_c[i]]
                need = (rhs_num + Dp - 1) // Dp
            if need > X[i]:
                X[i] = need
                changed += 1
        if changed == 0:
            break

    # Final independent exact integer verification pass (zero floating-point operations).
    assert len(X) == n + 1 and X[n] == D
    assert isinstance(p, int) and isinstance(q, int) and isinstance(D, int)
    assert p > 0 and q > 0 and D > 0
    for i in range(n):
        xi = X[i]
        assert isinstance(xi, int) and xi >= D
        k = r_kind[i]
        if k == 0:
            assert p * xi >= p * X[r_a[i]] + q * X[r_b[i]]
        elif k == 2:
            assert Dp * xi >= Dp * X[r_a[i]] + q * X[r_b[i]] * X[r_c[i]]
        else:
            raise AssertionError(f"Unexpected rule kind {k}")
    return Fraction(p, q), X[0]


def main():
    verify_lattice_symmetries_and_cross_checks()
    n, r_kind, r_a, r_b, r_c = build_and_verify_system()
    assert n == 537833
    upper, x0_int = solve_and_verify_exact_supersolution(
        n, r_kind, r_a, r_b, r_c, P_NUM, Q_DEN, WITNESS_DEN
    )
    # Lower endpoint: refereed bound lambda_T >= 2.85 = 57/20 (Bui 2023,
    # Electron. J. Combin. 30(4) P4.38), explicitly permitted for a one-sided bound.
    lower = Fraction(57, 20)
    assert lower < upper
    print(
        f"certified {n} states: lambda_T <= {upper.numerator}/{upper.denominator} "
        f"(F_0 <= {x0_int}/{WITNESS_DEN})",
        file=sys.stderr,
    )
    print(
        json.dumps(
            {
                "interval": [
                    f"{lower.numerator}/{lower.denominator}",
                    f"{upper.numerator}/{upper.denominator}",
                ]
            }
        )
    )


if __name__ == "__main__":
    main()
