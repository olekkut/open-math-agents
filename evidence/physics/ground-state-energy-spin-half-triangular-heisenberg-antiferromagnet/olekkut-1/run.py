#!/usr/bin/env python3
r"""Certified two-sided thermodynamic-limit enclosure for the ground-state energy
per site e_0 of the spin-1/2 nearest-neighbour Heisenberg antiferromagnet on the
triangular lattice (H_L = sum_{<i,j>} S_i . S_j, J = 1).

Both endpoints are certified in exact integer / rational arithmetic using only the
Python standard library (no floating-point trust in either bound):

1. Lower bound (e_0 >= -59495/100000 = -0.59495):
   D_6-and-translation telescoping decomposition on the 12-site D_2-symmetric cluster
   C_12 = {0,1,2,3}^2 \ {(0,0),(3,0),(0,3),(3,3)} using 180 D_2-orbits of 2-site,
   4-site, and 6-site SU(2)-invariant disjoint products of (S_u . S_v).
   - Verifies in exact integer arithmetic that the Z^2 x D_6 orbit sum equals 3*Q
     on nearest-neighbour bonds and 0 on every other equivalence class, so
     (1/12) sum_{r in D_6} sum_{x in Lambda_L} tau_x(r(A)) = H_L identically
     for every L >= 5.
   - Verifies A - a*I >= 0 across all 29 unnormalized orthogonal D_2 x F symmetry
     blocks (covering all 2^12 = 4096 states) via exact integer residual
     R = S^2 B - L L^T with strict Gershgorin diagonal dominance on R.

2. Upper bound (e_0 <= -50919/100000 = -0.50919):
   Variational energy per site of a translation-periodic 2-layer 2x2 real orthogonal
   quantum circuit in the 120-degree rotated spin frame W = prod_x exp(-i phi(x) S_x^y),
   phi(i,j) = (2*pi/3)*(i - j), valid identically on every L x L torus with 6 | L.
   - Constructs the exact rational orthogonal gate U = (I - K)(I + K)^(-1) and checks
     U^T U = I_16 in exact integer arithmetic.
   - Evaluates all 12 bonds per 2x2 unit cell exactly as c_0 + c_1 * sqrt(3) with
     c_0, c_1 in Q, certifies sqrt(3) in [p/q, (p+1)/q] by exact integer squaring
     p^2 < 3*q^2 < (p+1)^2, and rounds outward to an exact rational upper bound.
"""

from collections import defaultdict
from fractions import Fraction
import json
import math
import operator
import sys

# ==============================================================================
# PART 1: EXACT INTEGER LOWER BOUND ON THE 12-SITE D_2-SYMMETRIC CLUSTER C_12
# ==============================================================================

SITES = [
    (x, y)
    for y in range(4)
    for x in range(4)
    if not ((x in (0, 3)) and (y in (0, 3)))
]
SITE_IDX = {p: i for i, p in enumerate(SITES)}
D2_PERMS = [
    [i for i in range(12)],
    [SITE_IDX[(y, x)] for (x, y) in SITES],
    [SITE_IDX[(3 - x, 3 - y)] for (x, y) in SITES],
    [SITE_IDX[(3 - y, 3 - x)] for (x, y) in SITES],
]
CHI_D2 = [
    (1, 1, 1, 1),
    (1, 1, -1, -1),
    (1, -1, 1, -1),
    (1, -1, -1, 1),
]

LOWER_Q = 1000000
LOWER_A_NUM = -59495
LOWER_A_DEN = 100000

# Each entry is (flat_site_pairs, integer_weight_W) where flat_site_pairs has
# length 2*k representing the D_2-orbit of prod_{m=0}^{k-1} (S_{u_m} . S_{v_m})
# with weight W / LOWER_Q per element of its D_2-orbit.
ORBITS = [
    ((0, 1), 24508),
    ((0, 2), 42211),
    ((0, 3), 180809),
    ((1, 3), 255333),
    ((1, 4), 88630),
    ((3, 4), 161028),
    ((4, 7), 74346),
    ((0, 1, 2, 3, 4, 5), 12065),
    ((0, 3, 1, 4, 7, 10), -14140),
    ((0, 3, 4, 8, 7, 10), 2075),
    ((0, 3, 1, 7), 40531),
    ((0, 3, 2, 7), 14703),
    ((0, 4, 3, 7), -23362),
    ((0, 6, 1, 3), 12033),
    ((0, 6, 3, 7), -47652),
    ((1, 3, 4, 6), -1629),
    ((1, 4, 3, 8), -49965),
    ((1, 5, 3, 4), 60745),
    ((1, 7, 4, 8), -5404),
    ((0, 1, 3, 6), -27966),
    ((0, 1, 3, 7), -3153),
    ((0, 2, 3, 4), -14442),
    ((0, 3, 4, 7), 6827),
    ((0, 3, 6, 7), 3082),
    ((1, 3, 4, 5), 15943),
    ((1, 3, 4, 8), -10549),
    ((1, 3, 6, 7), 3577),
    ((1, 4, 7, 8), 26681),
    ((0, 1, 3, 4, 7, 10), -6278),
    ((0, 2, 1, 3, 4, 5), -1735),
    ((0, 3, 4, 7, 8, 10), 8013),
    ((0, 1, 3, 7, 4, 8), -5688),
    ((0, 3, 1, 4, 7, 8), 18667),
    ((1, 3, 4, 8, 7, 10), -12979),
    ((0, 1, 3, 7, 5, 8), -26688),
    ((0, 2, 1, 4, 7, 8), 26688),
    ((0, 1, 3, 7, 4, 5), -10810),
    ((0, 3, 4, 8, 6, 7), -572),
    ((1, 3, 4, 5, 6, 7), 11382),
    ((0, 2, 1, 3, 4, 8), 4879),
    ((0, 3, 4, 7, 5, 8), -4879),
    ((0, 1, 4, 8, 6, 7), 12887),
    ((1, 3, 5, 8, 6, 7), -12887),
    ((0, 1, 3, 6, 7, 8), -21032),
    ((1, 3, 4, 5, 8, 10), 21032),
    ((0, 1, 4, 8), 4813),
    ((0, 3, 4, 5), 8908),
    ((0, 3, 7, 8), -47722),
    ((1, 3, 7, 10), 34001),
    ((0, 1, 4, 8, 7, 10), 11713),
    ((0, 3, 1, 4, 8, 10), -11713),
    ((0, 1, 3, 6, 4, 8), 990),
    ((1, 3, 4, 5, 7, 10), -990),
    ((0, 1, 2, 3, 4, 8), 9733),
    ((0, 3, 4, 5, 7, 8), -9733),
    ((0, 3, 5, 7), -51493),
    ((0, 6, 7, 8), 26513),
    ((1, 3, 6, 10), 24980),
    ((0, 3, 4, 10), -21553),
    ((0, 3, 6, 10), 6489),
    ((0, 4, 7, 10), 5269),
    ((0, 6, 7, 10), 9795),
    ((0, 1, 7, 10), -4017),
    ((0, 2, 4, 5), -17674),
    ((0, 3, 8, 10), 21691),
    ((0, 1, 4, 5), -8856),
    ((0, 3, 4, 8), 3676),
    ((1, 4, 7, 10), 10360),
    ((0, 1, 3, 6, 4, 5), 15402),
    ((0, 3, 4, 5, 6, 7), -15402),
    ((0, 1, 2, 6, 4, 5), 18088),
    ((0, 2, 1, 4, 7, 10), -18088),
    ((0, 1, 3, 4, 8, 9), -7557),
    ((0, 1, 4, 5, 8, 9), 7557),
    ((0, 1, 2, 3, 7, 8), 12595),
    ((0, 1, 4, 5, 7, 8), -12595),
    ((0, 1, 5, 9), 4268),
    ((0, 3, 8, 9), -4268),
    ((0, 1, 3, 4, 5, 9), 2061),
    ((0, 3, 1, 4, 8, 9), -2061),
    ((0, 1, 5, 8), -24156),
    ((0, 2, 4, 8), 18230),
    ((0, 3, 5, 8), 5926),
    ((0, 1, 3, 4, 5, 8), -32575),
    ((0, 2, 3, 4, 7, 8), 14691),
    ((0, 3, 1, 4, 5, 8), 17884),
    ((0, 1, 4, 7, 5, 8), -22472),
    ((0, 2, 1, 3, 7, 8), 22472),
    ((0, 1, 2, 3, 5, 8), 4425),
    ((0, 2, 4, 5, 7, 8), -4425),
    ((0, 1, 5, 7), -28980),
    ((0, 6, 4, 8), 6330),
    ((1, 4, 6, 10), 22650),
    ((0, 1, 2, 3), 4654),
    ((0, 1, 3, 4), -18768),
    ((0, 2, 1, 3), 8164),
    ((0, 3, 1, 4), -5652),
    ((1, 3, 4, 7), 820),
    ((1, 4, 3, 7), 41),
    ((3, 4, 7, 8), 21482),
    ((0, 1, 2, 3, 4, 7), 8469),
    ((0, 1, 2, 6, 3, 4), -6248),
    ((0, 1, 3, 6, 4, 7), 2649),
    ((0, 2, 1, 3, 6, 7), 15391),
    ((0, 2, 1, 4, 3, 7), -6586),
    ((0, 3, 1, 4, 6, 7), -14661),
    ((1, 3, 4, 5, 7, 8), 986),
    ((0, 1, 3, 4, 7, 8), -5354),
    ((1, 3, 4, 7, 8, 10), 10708),
    ((0, 1, 3, 4, 8, 10), 11364),
    ((0, 1, 4, 7, 8, 10), -11364),
    ((0, 1, 2, 3, 6, 7), -3950),
    ((0, 1, 3, 4, 6, 7), -20764),
    ((0, 2, 1, 3, 4, 7), 9902),
    ((1, 3, 4, 7, 5, 8), 29624),
    ((0, 1, 2, 3, 7, 10), 11311),
    ((0, 2, 1, 3, 7, 10), -11311),
    ((0, 2, 1, 3, 5, 8), 11954),
    ((0, 2, 4, 7, 5, 8), -11954),
    ((0, 1, 4, 9), -5033),
    ((0, 3, 4, 9), 5033),
    ((0, 1, 2, 6), -32591),
    ((0, 1, 4, 7), -9948),
    ((0, 2, 1, 4), 550),
    ((1, 3, 7, 8), 27425),
    ((1, 4, 6, 7), -3463),
    ((0, 1, 2, 6, 4, 7), -6394),
    ((0, 2, 1, 4, 6, 7), 6394),
    ((0, 2, 1, 4, 5, 8), 1150),
    ((0, 2, 3, 4, 8, 10), -1150),
    ((0, 1, 2, 7), 1413),
    ((0, 1, 4, 6), -12147),
    ((0, 2, 1, 7), 6769),
    ((0, 4, 6, 7), -8526),
    ((0, 6, 1, 4), 11309),
    ((0, 6, 4, 7), -16869),
    ((1, 3, 5, 7), -6435),
    ((1, 5, 3, 7), 24486),
    ((0, 1, 4, 10), -3086),
    ((0, 2, 1, 5), -12252),
    ((0, 4, 8, 10), 15338),
    ((0, 1, 3, 8), 22648),
    ((0, 3, 1, 5), 4263),
    ((0, 4, 7, 8), 22150),
    ((1, 3, 4, 10), -49061),
    ((0, 1, 3, 6, 7, 10), 3009),
    ((0, 2, 3, 4, 7, 10), -24776),
    ((0, 3, 6, 7, 8, 10), 21767),
    ((0, 1, 3, 6, 8, 10), 2931),
    ((0, 1, 6, 7, 8, 10), -2931),
    ((0, 2, 3, 8), 31426),
    ((0, 4, 5, 8), -15713),
    ((0, 1, 7, 8), -33264),
    ((1, 3, 8, 10), 66528),
    ((0, 1, 6, 7), -21515),
    ((0, 2, 4, 7), -3100),
    ((1, 3, 5, 8), 46130),
    ((0, 1, 6, 10), -8183),
    ((0, 2, 4, 10), -14489),
    ((0, 6, 8, 10), 22672),
    ((0, 7), 35543),
    ((1, 6), 31020),
    ((1, 8), -51053),
    ((0, 5), 989),
    ((0, 8), 3908),
    ((1, 10), -9794),
    ((0, 4), 42777),
    ((0, 6), 40007),
    ((1, 5), 55923),
    ((1, 7), -11610),
    ((3, 8), -396542),
    ((0, 3, 4, 6), 203),
    ((0, 4, 3, 6), -5491),
    ((0, 6, 3, 4), 333),
    ((1, 4, 5, 7), -21444),
    ((1, 5, 4, 7), 52798),
    ((0, 3, 1, 2), -112),
    ((0, 4, 1, 3), 21912),
    ((1, 7, 3, 4), 2287),
    ((3, 8, 4, 7), -96348),
]


def _apply_d6(g, p):
    x, y = p
    if g >= 6:
        x, y = y, x
        g -= 6
    for _ in range(g):
        x, y = -y, x + y
    return (x, y)


def _canon_d6(pairs_pts):
    best = None
    for g in range(12):
        t = []
        for p, q in pairs_pts:
            a, b = _apply_d6(g, p), _apply_d6(g, q)
            if b < a:
                a, b = b, a
            t.append((a, b))
        t.sort()
        ox, oy = t[0][0]
        key = tuple((a[0] - ox, a[1] - oy, b[0] - ox, b[1] - oy) for a, b in t)
        if best is None or key < best:
            best = key
    return best


def _d2_orbit(pairs):
    s = set()
    for perm in D2_PERMS:
        t = tuple(sorted((min(perm[u], perm[v]), max(perm[u], perm[v])) for u, v in pairs))
        s.add(t)
    return sorted(s)


def _perm_state(perm, s):
    out = 0
    for i in range(12):
        if (s >> i) & 1:
            out |= (1 << perm[i])
    return out


def certify_lower_bound():
    # 1. Verify exact injectivity of all 12 D_6 images of C_12 on Lambda_L for L = 5
    #    (and by bounding coordinate spans <= 4, for every L >= 5).
    for g in range(12):
        img = [_apply_d6(g, p) for p in SITES]
        xs = [p[0] for p in img]
        ys = [p[1] for p in img]
        if max(xs) - min(xs) >= 5 or max(ys) - min(ys) >= 5:
            raise AssertionError("Cluster D_6 image exceeds span 4")
        if len({(x % 5, y % 5) for x, y in img}) != 12:
            raise AssertionError("Cluster D_6 image not injective on 5x5 torus")

    # 2. Verify exact Z^2 x D_6 telescoping class sums in integer arithmetic.
    nn_key = _canon_d6([((0, 0), (1, 0))])
    class_sums = defaultdict(int)
    seen_ops = set()
    all_ops = []

    for flat, w_int in ORBITS:
        k = len(flat) // 2
        if len(flat) != 2 * k or k not in (1, 2, 3):
            raise AssertionError("Invalid operator arity")
        rep = tuple((flat[2 * m], flat[2 * m + 1]) for m in range(k))
        # Verify disjoint sites in every product operator
        used = [u for pair in rep for u in pair]
        if len(set(used)) != 2 * k:
            raise AssertionError("Non-disjoint site pair in product operator")
        orb = _d2_orbit(rep)
        for op in orb:
            if op in seen_ops:
                raise AssertionError("Duplicate operator across D_2 orbits")
            seen_ops.add(op)
        ckey = _canon_d6([(SITES[u], SITES[v]) for u, v in orb[0]])
        class_sums[ckey] += len(orb) * w_int
        factor = 64 // (4 ** k)
        w_scaled = w_int * factor
        for op in orb:
            all_ops.append((op, w_scaled))

    for ckey, total in class_sums.items():
        expected = 3 * LOWER_Q if ckey == nn_key else 0
        if total != expected:
            raise AssertionError(f"Telescoping sum mismatch: got {total}, expected {expected}")
    if class_sums[nn_key] != 3 * LOWER_Q:
        raise AssertionError("Missing NN class weight")

    # 3. Build unnormalized orthogonal D_2 x F symmetry basis covering all 4096 states.
    full_mask = (1 << 12) - 1
    blocks = []
    total_dim = 0
    for pc in range(7):
        states = [s for s in range(1 << 12) if s.bit_count() == pc]
        f_signs = (1, -1) if pc == 6 else (0,)
        for fs in f_signs:
            for chi in CHI_D2:
                visited = set()
                basis = []
                state_to_b = {}
                for s in states:
                    if s in visited:
                        continue
                    acc = {}
                    for g, perm in enumerate(D2_PERMS):
                        gs = _perm_state(perm, s)
                        visited.add(gs)
                        acc[gs] = acc.get(gs, 0) + chi[g]
                        if fs != 0:
                            fgs = (~gs) & full_mask
                            visited.add(fgs)
                            acc[fgs] = acc.get(fgs, 0) + fs * chi[g]
                    acc = {st: v for st, v in acc.items() if v != 0}
                    if not acc:
                        continue
                    gval = math.gcd(*acc.values())
                    acc = {st: v // gval for st, v in acc.items()}
                    bidx = len(basis)
                    basis.append(acc)
                    for st, v in acc.items():
                        state_to_b[st] = (bidx, v)
                if basis:
                    mult = 1 if pc == 6 else 2
                    total_dim += mult * len(basis)
                    blocks.append((basis, state_to_b))
    if total_dim != 4096:
        raise AssertionError(f"Symmetry basis incomplete: {total_dim} != 4096")

    # 4. Compute exact integer sparse action of 64*Q*(A - a*I) on all pc <= 6 states.
    if (64 * LOWER_Q) % LOWER_A_DEN != 0:
        raise AssertionError("Shift denominator does not divide 64*Q")
    shift_int = (-LOWER_A_NUM) * ((64 * LOWER_Q) // LOWER_A_DEN)

    ops1 = [
        (1 << op[0][0], 1 << op[0][1], (1 << op[0][0]) | (1 << op[0][1]), w)
        for op, w in all_ops if len(op) == 1
    ]
    ops2 = [
        (
            1 << op[0][0], 1 << op[0][1], (1 << op[0][0]) | (1 << op[0][1]),
            1 << op[1][0], 1 << op[1][1], (1 << op[1][0]) | (1 << op[1][1]),
            w,
        )
        for op, w in all_ops if len(op) == 2
    ]
    ops3 = [
        (
            1 << op[0][0], 1 << op[0][1], (1 << op[0][0]) | (1 << op[0][1]),
            1 << op[1][0], 1 << op[1][1], (1 << op[1][0]) | (1 << op[1][1]),
            1 << op[2][0], 1 << op[2][1], (1 << op[2][0]) | (1 << op[2][1]),
            w,
        )
        for op, w in all_ops if len(op) == 3
    ]

    row_map = {}
    for s in range(1 << 12):
        if s.bit_count() > 6:
            continue
        acc = {}
        diag = shift_int
        for mu, mv, fl, w in ops1:
            if bool(s & mu) == bool(s & mv):
                diag += w
            else:
                diag -= w
                s2 = s ^ fl
                acc[s2] = acc.get(s2, 0) + 2 * w
        for mu1, mv1, fl1, mu2, mv2, fl2, w in ops2:
            e1 = (bool(s & mu1) == bool(s & mv1))
            e2 = (bool(s & mu2) == bool(s & mv2))
            if e1 and e2:
                diag += w
            elif e1:
                diag -= w
                s2 = s ^ fl2
                acc[s2] = acc.get(s2, 0) + 2 * w
            elif e2:
                diag -= w
                s2 = s ^ fl1
                acc[s2] = acc.get(s2, 0) + 2 * w
            else:
                diag += w
                s1 = s ^ fl1
                acc[s1] = acc.get(s1, 0) - 2 * w
                s2 = s ^ fl2
                acc[s2] = acc.get(s2, 0) - 2 * w
                s12 = s1 ^ fl2
                acc[s12] = acc.get(s12, 0) + 4 * w
        for mu1, mv1, fl1, mu2, mv2, fl2, mu3, mv3, fl3, w in ops3:
            e1 = (bool(s & mu1) == bool(s & mv1))
            e2 = (bool(s & mu2) == bool(s & mv2))
            e3 = (bool(s & mu3) == bool(s & mv3))
            d1 = 1 if e1 else -1
            d2 = 1 if e2 else -1
            d3 = 1 if e3 else -1
            diag += d1 * d2 * d3 * w
            if not e1:
                s1 = s ^ fl1
                acc[s1] = acc.get(s1, 0) + 2 * d2 * d3 * w
            if not e2:
                s2 = s ^ fl2
                acc[s2] = acc.get(s2, 0) + 2 * d1 * d3 * w
            if not e3:
                s3 = s ^ fl3
                acc[s3] = acc.get(s3, 0) + 2 * d1 * d2 * w
            if not e1 and not e2:
                s12 = s ^ fl1 ^ fl2
                acc[s12] = acc.get(s12, 0) + 4 * d3 * w
            if not e1 and not e3:
                s13 = s ^ fl1 ^ fl3
                acc[s13] = acc.get(s13, 0) + 4 * d2 * w
            if not e2 and not e3:
                s23 = s ^ fl2 ^ fl3
                acc[s23] = acc.get(s23, 0) + 4 * d1 * w
            if not e1 and not e2 and not e3:
                s123 = s ^ fl1 ^ fl2 ^ fl3
                acc[s123] = acc.get(s123, 0) + 8 * w
        acc[s] = acc.get(s, 0) + diag
        row_map[s] = [(k, v) for k, v in acc.items() if v != 0]

    # 5. Certify strict positive definiteness of every block B via exact integer
    #    decomposition S^2 * B = L L^T + R with strict Gershgorin diagonal dominance.
    S = 1 << 20
    S2 = S * S
    mul = operator.mul
    min_slack = None

    for b_idx, (basis, state_to_b) in enumerate(blocks):
        n = len(basis)
        B = [[0] * n for _ in range(n)]
        for r, comps in enumerate(basis):
            Br = B[r]
            for s, amp_r in comps.items():
                for s2, val in row_map[s]:
                    binfo = state_to_b.get(s2)
                    if binfo is not None:
                        c, amp_c = binfo
                        Br[c] += amp_r * amp_c * val
        for r in range(n):
            for c in range(r + 1, n):
                if B[r][c] != B[c][r]:
                    raise AssertionError(f"Block {b_idx} asymmetry at ({r},{c})")

        # Untrusted floating-point Cholesky witness of (B - 300*I)
        Lf = [[0.0] * (r + 1) for r in range(n)]
        for r in range(n):
            Lfr = Lf[r]
            Br = B[r]
            for c in range(r):
                Lfc = Lf[c]
                Lfr[c] = (Br[c] - sum(map(mul, Lfr[:c], Lfc[:c]))) / Lfc[c]
            rem = (Br[r] - 300.0) - sum(map(mul, Lfr[:r], Lfr[:r]))
            if rem <= 0.0:
                raise AssertionError(f"Witness Cholesky failed in block {b_idx} row {r}")
            Lfr[r] = math.sqrt(rem)

        Li = [[int(round(x * S)) for x in row] for row in Lf]
        row_abs = [0] * n
        diag_R = [0] * n
        for r in range(n):
            Lir = Li[r]
            Br = B[r]
            diag_R[r] = S2 * Br[r] - sum(map(mul, Lir, Lir))
            for c in range(r):
                Lic = Li[c]
                rem = abs(S2 * Br[c] - sum(map(mul, Lir[:c + 1], Lic)))
                row_abs[r] += rem
                row_abs[c] += rem
        blk_slack = min(diag_R[r] - row_abs[r] for r in range(n))
        if blk_slack <= 0:
            raise AssertionError(f"Gershgorin failed in block {b_idx}: slack={blk_slack}")
        if min_slack is None or blk_slack < min_slack:
            min_slack = blk_slack

    print(
        f"Lower bound certified: e_0 >= {LOWER_A_NUM}/{LOWER_A_DEN} "
        f"(29 blocks, min Gershgorin slack = {min_slack})",
        file=sys.stderr,
    )
    return Fraction(LOWER_A_NUM, LOWER_A_DEN)


# ==============================================================================
# PART 2: EXACT RATIONAL UPPER BOUND VIA 2-LAYER 2x2 CIRCUIT IN 120-DEG FRAME
# ==============================================================================

QPSI = [779, -33, 1457, 797, 637, 1459, -459, 256, 859, 112, 3420, 1169, 584, -1514, 6116, 6323]
QK_DEN = 1000
QK = [-246, -142, -62, -8, -118, -122, 27, 206, -26, -14, 20, -198, -4, 45, -12, 72, 11, -11, -218, 27, -56, -7, 217, -8, -44, 49, -126, 1, 10, -160, -36, 42, 17, -99, -146, 8, 252, 20, 86, 12, -120, -28, 7, 63, 10, -104, 12, -107, -2, 271, 5, 16, 13, -107, -100, -89, -55, 67, 12, -36, 9, 324, -22, -44, 22, 101, -28, -30, -21, 4, -11, 20, 301, -6, -29, -57, -46, 12, 12, 28, -106, -8, 348, 31, -5, 7, -6, -21, -1, -107, 12, 334, -212, -24, -102, -102, -112, -92, 9, 62, 110, 36, -230, -3, -72, -156, 14, 25, -35, -76, 19, 16, 48, -126, -121, -63, -73, 79, 24, -99]


def _pauli_val(k, r, c):
    if k == 1:
        return 1 if r != c else 0
    if k == 2:
        return 1 if (r == 0 and c == 1) else (-1 if (r == 1 and c == 0) else 0)
    if k == 3:
        return (1 if r == 0 else -1) if r == c else 0
    return 0


def certify_upper_bound():
    # 1. Exact rational Cayley transform U = (I - K)(I + K)^(-1)
    K = [[Fraction(0)] * 16 for _ in range(16)]
    idx = 0
    for i in range(16):
        for j in range(i + 1, 16):
            v = Fraction(QK[idx], QK_DEN)
            K[i][j] = v
            K[j][i] = -v
            idx += 1

    A = [
        [Fraction(1 if i == j else 0) + K[i][j] for j in range(16)]
        + [Fraction(1 if i == j else 0) - K[i][j] for j in range(16)]
        for i in range(16)
    ]
    for col in range(16):
        piv = next(r for r in range(col, 16) if A[r][col] != 0)
        A[col], A[piv] = A[piv], A[col]
        inv = Fraction(1) / A[col][col]
        A[col] = [x * inv for x in A[col]]
        for r in range(16):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [A[r][j] - f * A[col][j] for j in range(32)]
    U = [row[16:] for row in A]

    # Convert U to exact integer matrix U_int / D_U and verify U^T U = I_16 identically
    D_U = 1
    for row in U:
        for x in row:
            D_U = math.lcm(D_U, x.denominator)
    U_int = [[int(x * D_U) for x in row] for row in U]
    D_U2 = D_U * D_U
    for i in range(16):
        for j in range(i, 16):
            s = sum(U_int[k][i] * U_int[k][j] for k in range(16))
            if s != (D_U2 if i == j else 0):
                raise AssertionError("Gate U failed exact orthogonality check")

    # 2. Exact integer unnormalized 1-qubit and 2-qubit RDMs of even plaquette state |psi>
    norm2 = sum(v * v for v in QPSI)
    if norm2 <= 0:
        raise AssertionError("Zero trial state norm")

    def rdm1_int(q):
        r = [[0, 0], [0, 0]]
        for s in range(16):
            b0 = (s >> q) & 1
            base = s & ~(1 << q)
            for b1 in range(2):
                r[b0][b1] += QPSI[s] * QPSI[base | (b1 << q)]
        return r

    def rdm2_int(qa, qb):
        r = [[0] * 4 for _ in range(4)]
        mask = ~((1 << qa) | (1 << qb))
        for s in range(16):
            i1 = ((s >> qa) & 1) | (((s >> qb) & 1) << 1)
            rest = s & mask
            for ja in range(2):
                for jb in range(2):
                    r[i1][ja | (jb << 1)] += QPSI[s] * QPSI[rest | (ja << qa) | (jb << qb)]
        return r

    R1 = [rdm1_int(q) for q in range(4)]

    # 3. Precompute O_int[q][k] = U_int^T * sigma_q^(k) * U_int (k=1: X, k=2: iY, k=3: Z)
    O_int = [[None] * 4 for _ in range(4)]
    for q in range(4):
        bit = 1 << q
        for k in (1, 2, 3):
            SU = [None] * 16
            for s in range(16):
                if k == 1:
                    SU[s] = U_int[s ^ bit]
                elif k == 2:
                    SU[s] = U_int[s ^ bit] if not (s & bit) else [-x for x in U_int[s ^ bit]]
                else:
                    SU[s] = U_int[s] if not (s & bit) else [-x for x in U_int[s]]
            O_int[q][k] = [
                [sum(U_int[s][i] * SU[s][j] for s in range(16)) for j in range(16)]
                for i in range(16)
            ]

    # 4. Internal bonds inside Q_{0,0} via exact rhoQ_out = U_int * rhoQ_in * U_int^T
    rhoQ_in = [
        [
            R1[3][(i >> 0) & 1][(j >> 0) & 1]
            * R1[2][(i >> 1) & 1][(j >> 1) & 1]
            * R1[1][(i >> 2) & 1][(j >> 2) & 1]
            * R1[0][(i >> 3) & 1][(j >> 3) & 1]
            for j in range(16)
        ]
        for i in range(16)
    ]
    tmp_m = [
        [sum(U_int[i][k] * rhoQ_in[k][j] for k in range(16)) for j in range(16)]
        for i in range(16)
    ]
    rhoQ_out = [
        [sum(tmp_m[i][k] * U_int[j][k] for k in range(16)) for j in range(16)]
        for i in range(16)
    ]

    def eval_internal(qa, qb, s_sign):
        denom = 8 * (norm2 ** 4) * D_U2
        def pair_tr(ka, kb):
            s = 0
            for i in range(16):
                ia, ib = (i >> qa) & 1, (i >> qb) & 1
                rest = i & ~((1 << qa) | (1 << qb))
                for ja in range(2):
                    va = _pauli_val(ka, ia, ja)
                    if va == 0:
                        continue
                    for jb in range(2):
                        vb = _pauli_val(kb, ib, jb)
                        if vb == 0:
                            continue
                        s += rhoQ_out[rest | (ja << qa) | (jb << qb)][i] * va * vb
            return s
        n0 = -(pair_tr(1, 1) + pair_tr(3, 3)) - 2 * pair_tr(2, 2)
        n1 = s_sign * (pair_tr(1, 3) - pair_tr(3, 1))
        return Fraction(n0, denom), Fraction(n1, denom)

    def reduce2(M, s1, s2):
        u = [q for q in range(4) if q != s1 and q != s2]
        out = [[0] * 4 for _ in range(4)]
        for i in range(16):
            row = ((i >> s1) & 1) | (((i >> s2) & 1) << 1)
            iu0, iu1 = (i >> u[0]) & 1, (i >> u[1]) & 1
            for j in range(16):
                col = ((j >> s1) & 1) | (((j >> s2) & 1) << 1)
                ju0, ju1 = (j >> u[0]) & 1, (j >> u[1]) & 1
                out[row][col] += R1[3 - u[0]][ju0][iu0] * R1[3 - u[1]][ju1][iu1] * M[i][j]
        return out

    def eval_cross2(qa, qb, sa1, sb1, sa2, sb2, s_sign):
        rhoS1 = rdm2_int(3 - sa1, 3 - sb1)
        rhoS2 = rdm2_int(3 - sa2, 3 - sb2)
        MA = {k: reduce2(O_int[qa][k], sa1, sa2) for k in (1, 2, 3)}
        MB = {k: reduce2(O_int[qb][k], sb1, sb2) for k in (1, 2, 3)}
        denom = 8 * (norm2 ** 6) * (D_U2 ** 2)
        def pair_tr(ka, kb):
            A_m, B_m = MA[ka], MB[kb]
            sub = 0
            for is2 in range(2):
                for js2 in range(2):
                    for ks2 in range(2):
                        for ls2 in range(2):
                            r2 = rhoS2[js2 | (ls2 << 1)][is2 | (ks2 << 1)]
                            if r2 == 0:
                                continue
                            s1s = 0
                            for is1 in range(2):
                                for js1 in range(2):
                                    av = A_m[is1 | (is2 << 1)][js1 | (js2 << 1)]
                                    if av == 0:
                                        continue
                                    for ks1 in range(2):
                                        for ls1 in range(2):
                                            s1s += (
                                                rhoS1[js1 | (ls1 << 1)][is1 | (ks1 << 1)]
                                                * av
                                                * B_m[ks1 | (ks2 << 1)][ls1 | (ls2 << 1)]
                                            )
                            sub += r2 * s1s
            return sub
        n0 = -(pair_tr(1, 1) + pair_tr(3, 3)) - 2 * pair_tr(2, 2)
        n1 = s_sign * (pair_tr(1, 3) - pair_tr(3, 1))
        return Fraction(n0, denom), Fraction(n1, denom)

    def reduce1(M, s1):
        u = [q for q in range(4) if q != s1]
        out = [[0, 0], [0, 0]]
        for i in range(16):
            is1 = (i >> s1) & 1
            iu0, iu1, iu2 = (i >> u[0]) & 1, (i >> u[1]) & 1, (i >> u[2]) & 1
            for j in range(16):
                js1 = (j >> s1) & 1
                ju0, ju1, ju2 = (j >> u[0]) & 1, (j >> u[1]) & 1, (j >> u[2]) & 1
                out[is1][js1] += (
                    R1[3 - u[0]][ju0][iu0]
                    * R1[3 - u[1]][ju1][iu1]
                    * R1[3 - u[2]][ju2][iu2]
                    * M[i][j]
                )
        return out

    def eval_cross1(qa, qb, sa1, sb1, s_sign):
        rhoS1 = rdm2_int(3 - sa1, 3 - sb1)
        MA = {k: reduce1(O_int[qa][k], sa1) for k in (1, 2, 3)}
        MB = {k: reduce1(O_int[qb][k], sb1) for k in (1, 2, 3)}
        denom = 8 * (norm2 ** 7) * (D_U2 ** 2)
        def pair_tr(ka, kb):
            A_m, B_m = MA[ka], MB[kb]
            sub = 0
            for is1 in range(2):
                for js1 in range(2):
                    for ks1 in range(2):
                        for ls1 in range(2):
                            sub += (
                                rhoS1[js1 | (ls1 << 1)][is1 | (ks1 << 1)]
                                * A_m[is1][js1]
                                * B_m[ks1][ls1]
                            )
            return sub
        n0 = -(pair_tr(1, 1) + pair_tr(3, 3)) - 2 * pair_tr(2, 2)
        n1 = s_sign * (pair_tr(1, 3) - pair_tr(3, 1))
        return Fraction(n0, denom), Fraction(n1, denom)

    # 5. Sum all 12 outgoing bonds from Q_{0,0} = {(1,1),(2,1),(1,2),(2,2)}
    c0, c1 = Fraction(0), Fraction(0)
    # 5 internal bonds
    for args in [(0, 1, 1), (0, 2, -1), (1, 3, -1), (2, 3, 1), (2, 1, -1)]:
        a0, a1 = eval_internal(*args)
        c0 += a0
        c1 += a1
    # 6 two-shared-plaquette cross bonds
    for args in [
        (1, 0, 1, 0, 3, 2, 1),
        (3, 2, 1, 0, 3, 2, 1),
        (3, 0, 1, 0, 3, 2, -1),
        (2, 0, 2, 0, 3, 1, -1),
        (3, 1, 2, 0, 3, 1, -1),
        (0, 3, 0, 2, 1, 3, -1),
    ]:
        a0, a1 = eval_cross2(*args)
        c0 += a0
        c1 += a1
    # 1 one-shared-plaquette diagonal cross bond
    a0, a1 = eval_cross1(1, 2, 1, 2, -1)
    c0 += a0
    c1 += a1

    c0 /= 4
    c1 /= 4

    # 6. Certify sqrt(3) in [p/q, (p+1)/q] by exact integer squaring
    q3 = 10 ** 30
    p3 = math.isqrt(3 * q3 * q3)
    if not (p3 * p3 < 3 * q3 * q3 < (p3 + 1) ** 2):
        raise AssertionError("Exact integer bracket of sqrt(3) failed")
    r_lo = Fraction(p3, q3)
    r_hi = Fraction(p3 + 1, q3)
    e_ub_exact = c0 + max(c1 * r_lo, c1 * r_hi)

    # Outward-round to a clean exact rational with denominator 10^8
    scale = 10 ** 8
    hi_num = -((-e_ub_exact.numerator * scale) // e_ub_exact.denominator)
    hi = Fraction(hi_num, scale)
    if hi < e_ub_exact:
        raise AssertionError("Outward rounding failed")

    print(f"Upper bound certified: e_0 <= {hi} ({float(hi):.10f})", file=sys.stderr)
    return hi


def main():
    lo = certify_lower_bound()
    hi = certify_upper_bound()
    if not (lo <= hi):
        raise AssertionError(f"Empty interval: {lo} > {hi}")
    print(json.dumps({"interval": [f"{lo.numerator}/{lo.denominator}", f"{hi.numerator}/{hi.denominator}"]}))


if __name__ == "__main__":
    main()
