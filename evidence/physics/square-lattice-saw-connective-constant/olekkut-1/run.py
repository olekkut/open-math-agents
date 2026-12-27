# SPDX-License-Identifier: Apache-2.0
# Modified by olekkut with Antigravity CLI (gemini-4-neon-xhigh), December 2026:
#   - Extended 3-crossing seam renewal spacing from K=9 (window [6..15]) to K=10 (window [5..15])
#     at gap cutoff G=56 (3,136 states), certifying mu_2 >= 8227/3125 = 2.63264 (+0.000054 over #371460,
#     +0.000060 over #333281).
#   - Added low-memory sparse column-by-column 2D mode in TriangularB33Strip for u=10 and u=9 TT,
#     plus X-independent static-table caching for u=1..9, Neumann-witness caching, fused stay/layer
#     scaling, and row-end deferred subnormal padding (peak RSS ~1.39 GiB, ~514 s on Intel N97).
#   - Generalized close_five to a multi-column factored 5-strand transfer operator Q_j (j=0..3)
#     with full vertical displacements across k=1..8 columns and exact Fraction-certified right-terminal
#     walks for terminations across all gaps b >= 1.
#   - Extended conditional exterior refill to the 10-cut tail R_10 at G=56 using T >= t*lambda*X across
#     all template cases (w_lim=7 at test_z=5/12), plus new strictly subsolution WITNESS at z=3125/8227.
# Based on Cameron-Lyons #333281 and SamPetkov #329871. Their Apache-2.0 notices follow.
# Modified by Cameron-Lyons with OpenAI Codex (gpt-6.3-astra), December 2026.
# Based on SamPetkov #329871. New five-crossing terminations and continuations,
# modified width-15 storage, tighter tails, conditional source and trial.
# The function refill is adapted from green87945 #324727. Its notices follow.
# Modified by green87945 with OpenAI Codex, December 2026.
# Adapted from #323833. Added free-interval folds, a conditional
# long-template comparison and a new trial. Raised fixed-point precision.
# Modified by magnusbjorklof with Codex, December 2026.
# Adapted from green87945 #321355. Added variable outward displacements,
# simultaneous two-arc replacements with a further unit detour, longer
# template sums, a stronger source, and a new trial at the new fugacity.
# Modified by green87945 with Codex, December 2026.
# Adapted from #296075. Added an end-column replacement inequality,
# a translated-template tail test and a new long-half witness.
# Copyright 2026 Guillaume Baud and the Left to Solve contributors.
# Modified by rongou with Codex (gpt-6.3-astra), December 2026.
# Adapted from PR 291386. New width-15 halves, spacing convolution,
# strict subsolution for the infinite tail and interval checks.
# Modified by t-choudhury with AI assistance, 2026-12: guarded fugacity and alternative cut windows.
"""Certified lower bound for the square-lattice self-avoiding walk connective constant:

    8227/3125 <= mu_2 <= 2662343/1000000   (2.63264 <= mu_2 <= 2.662343).

Run with assertions enabled (`python -I run.py`) in Python 3.12+ with NumPy.
The script prints only the JSON interval on stdout; diagnostics go to stderr.

Summary of verification:
  1. Widths w = 1..15 (full 56 x 56 3-port tables at every width, including w = 15):
     In-place Higham (2nd ed., Section 3.1, Lemma 3.1) outward-rounded column transfer with
     sorted destination arrays, runtime-checked fan-in <= 8, exact Fraction-verified fugacity
     factors, and static port-attachment maps.
  2. 3-port to 3-port strip operators B^(u)_{33} for u = 1..10:
     Exact Motzkin-word column-by-column transfer engine. For u = 1..8 and u = 9 TB, the 9
     active 2D sector blocks use verified single-monomial uint8 exponent matrices expanded via
     exact Fraction-certified lookup tables and Higham-rigorous BLAS matrix products. For
     u = 9 TT and u = 10 (called only twice: J_10(P_hi[5]) and J_10(U[10])), all 9 active 2D
     blocks execute directly through the layered column-by-column Higham-rigorous sparse sweep
     _op_2d_sparse, avoiding large dense O(S^2) matrix allocation and keeping peak memory well
     below the 2 GB limit. For u = 1..9, X-independent strip tables and Neumann witnesses are
     cached per up-mode.
  3. Renewal tail at W = 15, K = 10, C = 5, H = 15, G = 56:
     Classifies width >= 16 bridges by their first selected 3-port cut in [5..15] (window
     width 11) and encloses T = sum_{w >= 16} P_w via T >= C + E + sum_{u=1}^{10} F_u(T),
     with conditional left-column exterior refill E >= t * (347/1024) * R_10 certified in
     exact Fraction arithmetic. All 3,136 strict subsolution inequalities are checked in exact
     Fraction arithmetic.
  4. Multi-column 5-strand excursions (close_five) on R_10:
     Adds a disjoint family of bridges with no selected 3-port cut in [5..15] by routing an
     eligible column-15 vertical edge across k = 1..8 five-crossing columns via factored 3-strand
     non-colliding column transfers Q_j (j = 0..3), ending either by closing a complementary
     half at the first selected cut 15 + k or terminating in column 15 + k with vertical right-
     terminal walks. Every arithmetic operation uses Higham outward bounds and exact Fractions.

The upper endpoint 2662343/1000000 is the peer-reviewed bound of Couronne (J. Stat. Phys.
192, 153, 2025; arXiv:2211.16146), permitted by the Left to Solve one-sided contract.

License: Apache-2.0
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import gc
import json
import sys
import time
from fractions import Fraction

try:
    import resource
except ImportError:
    resource = None

import numpy as np

# Exact rational parameters.
P_NUM = 3125
Q_DEN = 8227
UPPER_STR = "2662343/1000000"

W_MAX = 15
G_MAX = 56
K_MAX = 10
C_CUT = 5
H_CUT = 15

# IEEE-754 binary64 unit roundoff u = 2^-53
EPS_U = 2.0**-53
MM_PAD = 1e-300
SUBNORM_PAD = 1e-305


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def peak_rss_str():
    if resource is not None:
        return f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1024 if sys.platform == 'darwin' else 1)} KiB"
    return "n/a (non-POSIX)"


# ==============================================================================
# CERTIFIED OUTWARD-ROUNDED ARITHMETIC PRIMITIVES (HIGHAM 2ND ED. SECTION 3.1 LEMMA 3.1)
# ==============================================================================


def mm_lo(A_lo, B_lo):
    """Rigorous entrywise lower bound on A @ B for nonnegative A >= A_lo >= 0, B >= B_lo >= 0."""
    d = A_lo.shape[1]
    assert d == B_lo.shape[0] and d < (1 << 25)
    factor = 1.0 - (2.0 * d + 12.0) * EPS_U
    raw = A_lo @ B_lo
    return np.maximum(0.0, raw * factor - MM_PAD)


def mm_hi(A_hi, B_hi):
    """Rigorous entrywise upper bound on A @ B for nonnegative 0 <= A <= A_hi, 0 <= B <= B_hi."""
    d = A_hi.shape[1]
    assert d == B_hi.shape[0] and d < (1 << 25)
    factor = 1.0 + (2.0 * d + 12.0) * EPS_U
    raw = A_hi @ B_hi
    return raw * factor + MM_PAD


def sum_lo(arr):
    """Rigorous lower bound on a sum of nonnegative binary64 products."""
    n = arr.size
    assert n < (1 << 25)
    if n == 0:
        return 0.0
    factor = 1.0 - (2.0 * n + 16.0) * EPS_U
    return max(0.0, float(np.sum(arr)) * factor - MM_PAD)


def sum_hi(arr):
    """Rigorous upper bound on a sum of nonnegative binary64 products."""
    n = arr.size
    assert n < (1 << 25)
    if n == 0:
        return 0.0
    factor = 1.0 + (2.0 * n + 16.0) * EPS_U
    return float(np.sum(arr)) * factor + MM_PAD


def dot_prod_lo(A_lo, B_lo):
    return float(mm_lo(A_lo.reshape(1, -1), B_lo.reshape(-1, 1))[0, 0])


def dot_prod_hi(A_hi, B_hi):
    return float(mm_hi(A_hi.reshape(1, -1), B_hi.reshape(-1, 1))[0, 0])


def add_lo(a, b):
    return np.maximum(0.0, (a + b) * (1.0 - 6.0 * EPS_U) - MM_PAD)


def add_hi(a, b):
    return (a + b) * (1.0 + 6.0 * EPS_U) + MM_PAD


def sub_lo(a_lo, b_hi):
    """Rigorous lower bound on a - b clamped at 0 for known-nonnegative quantities."""
    d = a_lo - b_hi
    return np.where(d > 0.0, np.nextafter(d, 0.0), 0.0)


def sub_hi(a_hi, b_lo):
    """Rigorous upper bound on a - b."""
    return np.nextafter(a_hi - b_lo, np.inf)


def scalar_mul_lo(c_lo, M_lo):
    return np.maximum(0.0, (c_lo * M_lo) * (1.0 - 6.0 * EPS_U) - MM_PAD)


def scalar_mul_hi(c_hi, M_hi):
    return (c_hi * M_hi) * (1.0 + 6.0 * EPS_U) + MM_PAD


def bins_upper(index, weights, minlength):
    """Positive binned sum upper bound using measured maximum fan-in."""
    fan = int(np.max(np.bincount(index), initial=0))
    assert fan < (1 << 25)
    a = np.bincount(index, weights=weights, minlength=minlength)
    return a * (1.0 + (2 * fan + 16) * EPS_U) + MM_PAD


def z_interval(p, q):
    """Exact Fraction-verified outward float64 enclosure [z_lo, z_hi] of p/q."""
    zf = Fraction(p, q)
    f = p / q
    z_lo = f
    while Fraction(z_lo) > zf:
        z_lo = float(np.nextafter(z_lo, 0.0))
    z_hi = f
    while Fraction(z_hi) < zf:
        z_hi = float(np.nextafter(z_hi, 1.0))
    assert Fraction(z_lo) <= zf <= Fraction(z_hi)
    return z_lo, z_hi


def exact_z_facs(p, q):
    """Exact Fraction-verified pre-scaled fugacity multipliers for <= 8-term bincount steps.
    Satisfies (1 + 20u) * z_fac_lo <= p/q and (1 - 20u) * z_fac_hi >= p/q exactly,
    leaving ample margin for bincount (<= 7u), scaling (u), and stay addition (u)."""
    zf = Fraction(p, q)
    u_frac = Fraction(1, 1 << 53)
    lo_target = zf / (1 + 24 * u_frac)
    hi_target = zf / (1 - 24 * u_frac)
    z_fac_lo = float(lo_target)
    while Fraction(z_fac_lo) * (1 + 20 * u_frac) > zf:
        z_fac_lo = float(np.nextafter(z_fac_lo, 0.0))
    z_fac_hi = float(hi_target)
    while Fraction(z_fac_hi) * (1 - 20 * u_frac) < zf:
        z_fac_hi = float(np.nextafter(z_fac_hi, np.inf))
    assert Fraction(z_fac_lo) * (1 + 20 * u_frac) <= zf
    assert Fraction(z_fac_hi) * (1 - 20 * u_frac) >= zf
    return z_fac_lo, z_fac_hi


def exact_z_pows(p, q, max_e):
    """Exact Fraction-verified outward lookup tables lut_lo, lut_hi of length max_e + 2:
    lut[0] = 0.0 and lut_lo[e + 1] <= (p/q)^e <= lut_hi[e + 1] for 0 <= e <= max_e."""
    zf = Fraction(p, q)
    lut_lo = np.zeros(max_e + 2, dtype=np.float64)
    lut_hi = np.zeros(max_e + 2, dtype=np.float64)
    cur = Fraction(1, 1)
    for e in range(max_e + 1):
        f = float(cur)
        lo = f
        while Fraction(lo) > cur:
            lo = float(np.nextafter(lo, -np.inf))
        hi = f
        while Fraction(hi) < cur:
            hi = float(np.nextafter(hi, np.inf))
        assert Fraction(lo) <= cur <= Fraction(hi)
        lut_lo[e + 1] = lo
        lut_hi[e + 1] = hi
        cur *= zf
    return lut_lo, lut_hi


def add_exact_geom_tail_hi_f(sum_vec, cur_vec, nxt_vec, label):
    """Higham outward-rounded geometric tail upper bound on sum_{k>=1} T^k cur_vec."""
    nz = nxt_vec > 0.0
    if not np.any(nz):
        return sum_vec
    if np.any(cur_vec[nz] == 0.0):
        raise ValueError(f"Zero cur in float geometric tail ({label})")
    ratios = np.nextafter(nxt_vec[nz] / cur_vec[nz], np.inf)
    gam = float(np.max(ratios))
    if not (0.0 <= gam < 1.0):
        raise ValueError(f"Geometric tail did not contract ({label}): gam={gam}")
    fac = float(np.nextafter(gam / np.nextafter(1.0 - gam, 0.0), np.inf))
    return add_hi(sum_vec, scalar_mul_hi(fac, cur_vec))


# ==============================================================================
# PART 1: MOTZKIN WORDS, CATALAN GLUING MATRICES, AND IN-PLACE STRIP SOLVER
# ==============================================================================


def gen_words(L, n_open):
    """Strictly sorted np.int64 array of all length-L 2-bit balanced words with n_open '*'s (3)
    and non-enclosing balanced '1'='(', '2'=')'."""
    res = []

    def rec(pos, depth, op, acc):
        rem = pos + 1
        if depth > rem or op > rem - depth:
            return
        if pos == -1:
            if depth == 0 and op == 0:
                res.append(acc)
            return
        sh = 2 * pos
        rec(pos - 1, depth, op, acc)
        if depth > 0:
            rec(pos - 1, depth - 1, op, acc | (1 << sh))
        if depth + 1 <= rem - 1:
            rec(pos - 1, depth + 1, op, acc | (2 << sh))
        if depth == 0 and op > 0:
            rec(pos - 1, 0, op - 1, acc | (3 << sh))

    rec(L - 1, 0, n_open, 0)
    return np.array(res, dtype=np.int64)


def find_partner_vec(words, pos, direction, L):
    n = len(words)
    partner = np.full(n, -1, dtype=np.int64)
    depth = np.ones(n, dtype=np.int32)
    active = np.ones(n, dtype=bool)
    p = pos + direction
    inc_val = 1 if direction == 1 else 2
    dec_val = 2 if direction == 1 else 1
    while 0 <= p < L:
        if not np.any(active):
            break
        d = (words[active] >> (2 * p)) & 3
        delta = np.where(d == inc_val, 1, np.where(d == dec_val, -1, 0))
        idx = np.flatnonzero(active)
        depth[idx] += delta
        hit = idx[depth[idx] == 0]
        if len(hit):
            partner[hit] = p
            active[hit] = False
        p += direction
    assert np.all(partner >= 0)
    return partner


def mirror_words(words, w):
    out = np.zeros_like(words)
    swap = np.array([0, 2, 1, 3], dtype=np.int64)
    for i in range(w):
        d = (words >> (2 * i)) & 3
        out |= swap[d] << (2 * (w - 1 - i))
    return out


def compress_occ(words, w):
    mask = np.zeros(len(words), dtype=np.int32)
    pat = np.zeros(len(words), dtype=np.int64)
    cnt = np.zeros(len(words), dtype=np.int64)
    for i in range(w):
        d = (words >> (2 * i)) & 3
        occ = d != 0
        mask |= occ.astype(np.int32) << i
        pat |= np.where(occ, d << (2 * cnt), np.int64(0))
        cnt += occ.astype(np.int64)
    return mask, pat, cnt


def pair_two_stars_to_v0(words2_arr, L):
    n = len(words2_arr)
    p_l = np.full(n, -1, dtype=np.int64)
    p_r = np.full(n, -1, dtype=np.int64)
    for i in range(L):
        is3 = ((words2_arr >> (2 * i)) & 3) == 3
        p_l[is3 & (p_l == -1)] = i
        p_r[is3] = i
    out = words2_arr & ~(np.int64(3) << (2 * p_l)) & ~(np.int64(3) << (2 * p_r))
    return out | (np.int64(1) << (2 * p_l)) | (np.int64(2) << (2 * p_r))


def pair_right_star_and_pos(words2_arr, new_pos, w):
    n = len(words2_arr)
    p_r2 = np.full(n, -1, dtype=np.int64)
    new_pos = np.asarray(new_pos, dtype=np.int64)
    for i in range(w):
        p_r2[((words2_arr >> (2 * i)) & 3) == 3] = i
    lo = np.minimum(p_r2, new_pos)
    hi = np.maximum(p_r2, new_pos)
    out = words2_arr & ~(np.int64(3) << (2 * p_r2)) & ~(np.int64(3) << (2 * new_pos))
    return out | (np.int64(1) << (2 * lo)) | (np.int64(2) << (2 * hi))


def build_all_gluing_matrices(max_k):
    """Build exact 0/1 Catalan gluing matrices G1, G0, G2."""
    G1, P1 = {}, {}
    for k in range(max_k + 1):
        m_len = 2 * k + 1
        pats = []

        def r1(pos, depth, op, acc, pats=pats):
            rem = pos + 1
            if depth > rem or op > rem - depth or (rem - depth - op) % 2 != 0:
                return
            if pos == -1:
                if depth == 0 and op == 0:
                    pats.append(acc)
                return
            sh = 2 * pos
            if depth > 0:
                r1(pos - 1, depth - 1, op, acc | (1 << sh))
            if depth + 1 <= rem - 1:
                r1(pos - 1, depth + 1, op, acc | (2 << sh))
            if depth == 0 and op > 0:
                r1(pos - 1, 0, op - 1, acc | (3 << sh))

        r1(m_len - 1, 0, 1, 0)
        pats = np.array(pats, dtype=np.int64)
        ms, ops = [], []
        for wd in pats:
            pr = [-1] * m_len
            st = []
            o = -1
            for i in range(m_len):
                d = (int(wd) >> (2 * i)) & 3
                if d == 1:
                    st.append(i)
                elif d == 2:
                    j = st.pop()
                    pr[i] = j
                    pr[j] = i
                elif d == 3:
                    o = i
            ms.append(pr)
            ops.append(o)
        n = len(pats)
        mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            m1, o1 = ms[i], ops[i]
            for j in range(n):
                m2, o2 = ms[j], ops[j]
                cur, cnt, turn = o1, 1, 0
                while True:
                    nxt = m2[cur] if turn == 0 else m1[cur]
                    if nxt == -1:
                        break
                    cur = nxt
                    cnt += 1
                    turn ^= 1
                if cnt == m_len and cur == o2:
                    mat[i, j] = 1.0
        G1[k], P1[k] = mat, pats

    G0, P0 = {}, {}
    for k in range(1, max_k + 1):
        m_len = 2 * k
        pats = []

        def r0(pos, depth, acc, pats=pats):
            rem = pos + 1
            if depth > rem or (rem - depth) % 2 != 0:
                return
            if pos == -1:
                if depth == 0:
                    pats.append(acc)
                return
            sh = 2 * pos
            if depth > 0:
                r0(pos - 1, depth - 1, acc | (1 << sh))
            if depth + 1 <= rem - 1:
                r0(pos - 1, depth + 1, acc | (2 << sh))

        r0(m_len - 1, 0, 0)
        pats = np.array(pats, dtype=np.int64)
        ms = []
        for wd in pats:
            pr = [-1] * m_len
            st = []
            for i in range(m_len):
                d = (int(wd) >> (2 * i)) & 3
                if d == 1:
                    st.append(i)
                elif d == 2:
                    j = st.pop()
                    pr[i] = j
                    pr[j] = i
            ms.append(pr)
        n = len(pats)
        mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            m1 = ms[i]
            for j in range(n):
                m2 = ms[j]
                cur, cnt, turn = 0, 0, 0
                while True:
                    cur = m1[cur] if turn == 0 else m2[cur]
                    cnt += 1
                    turn ^= 1
                    if cur == 0:
                        break
                if cnt == m_len:
                    mat[i, j] = 1.0
        G0[k], P0[k] = mat, pats

    G2, P2_v2, P2_v0 = {}, {}, {}
    for k in range(max_k):
        m_len = 2 * k + 2
        p0 = P0[k + 1]
        p2 = []

        def r2(pos, depth, op, acc, p2=p2):
            rem = pos + 1
            if depth > rem or op > rem - depth or (rem - depth - op) % 2 != 0:
                return
            if pos == -1:
                if depth == 0 and op == 0:
                    p2.append(acc)
                return
            sh = 2 * pos
            if depth > 0:
                r2(pos - 1, depth - 1, op, acc | (1 << sh))
            if depth + 1 <= rem - 1:
                r2(pos - 1, depth + 1, op, acc | (2 << sh))
            if depth == 0 and op > 0:
                r2(pos - 1, 0, op - 1, acc | (3 << sh))

        r2(m_len - 1, 0, 2, 0)
        p2 = np.array(p2, dtype=np.int64)

        def to_m(pats_arr, m_len=m_len):
            ms, ops = [], []
            for wd in pats_arr:
                pr = [-1] * m_len
                st = []
                o = []
                for i in range(m_len):
                    d = (int(wd) >> (2 * i)) & 3
                    if d == 1:
                        st.append(i)
                    elif d == 2:
                        j = st.pop()
                        pr[i] = j
                        pr[j] = i
                    elif d == 3:
                        o.append(i)
                ms.append(pr)
                ops.append(o)
            return ms, ops

        m0, _ = to_m(p0)
        m2, o2 = to_m(p2)
        mat = np.zeros((len(p2), len(p0)), dtype=np.float64)
        for i in range(len(p2)):
            a, b = o2[i]
            for j in range(len(p0)):
                cur, cnt, turn = a, 1, 0
                while True:
                    nxt = m0[j][cur] if turn == 0 else m2[i][cur]
                    if nxt == -1:
                        break
                    cur = nxt
                    cnt += 1
                    turn ^= 1
                if cnt == m_len and cur == b:
                    mat[i, j] = 1.0
        G2[k], P2_v2[k], P2_v0[k] = mat, p2, p0
    return G1, P1, G0, P0, G2, P2_v2, P2_v0


def build_col_ops_sorted(words, w, words0=None):
    """Precompute column transition arrays sorted by destination for cache-friendly bincount,
    asserting max in-degree <= 8 on every column."""
    L = w + 1
    N = len(words)
    all_idx = np.arange(N, dtype=np.int32)
    ops = []
    for c in range(w):
        h = (words >> (2 * c)) & 3
        a = (words >> (2 * (c + 1))) & 3
        clr = ~((np.int64(3) << (2 * c)) | (np.int64(3) << (2 * (c + 1))))
        base = words & clr
        m0 = (h == 0) & (a == 0)
        stay = all_idx[m0]
        srcs, dsts = [], []

        def add_t(mask_or_idx, t_words, srcs=srcs, dsts=dsts):
            if len(t_words) == 0:
                return
            s = all_idx[mask_or_idx] if mask_or_idx.dtype == bool else mask_or_idx
            d = np.searchsorted(words, t_words).astype(np.int32)
            assert np.array_equal(words[d], t_words)
            srcs.append(s)
            dsts.append(d)

        if c < w - 1 and np.any(m0):
            add_t(m0, base[m0] | (np.int64(1) << (2 * c)) | (np.int64(2) << (2 * (c + 1))))
        m1 = (h != 0) ^ (a != 0)
        if np.any(m1):
            tok = np.where(h[m1] != 0, h[m1], a[m1])
            b1 = base[m1]
            add_t(m1, b1 | (tok << (2 * c)))
            if c < w - 1:
                add_t(m1, b1 | (tok << (2 * (c + 1))))

        mrg_s = np.empty(0, np.int32)
        mrg_d0 = np.empty(0, np.int32)
        m2 = (h != 0) & (a != 0)
        if np.any(m2):
            idx2 = all_idx[m2]
            h2, a2, w2, b2 = h[m2], a[m2], words[m2], base[m2]
            s21 = (h2 == 2) & (a2 == 1)
            if np.any(s21):
                add_t(idx2[s21], b2[s21])
            s11 = (h2 == 1) & (a2 == 1)
            if np.any(s11):
                p = find_partner_vec(w2[s11], c + 1, +1, L)
                add_t(idx2[s11], (b2[s11] & ~(np.int64(3) << (2 * p))) | (np.int64(1) << (2 * p)))
            s22 = (h2 == 2) & (a2 == 2)
            if np.any(s22):
                p = find_partner_vec(w2[s22], c, -1, L)
                add_t(idx2[s22], (b2[s22] & ~(np.int64(3) << (2 * p))) | (np.int64(2) << (2 * p)))
            s31 = (h2 == 3) & (a2 == 1)
            if np.any(s31):
                p = find_partner_vec(w2[s31], c + 1, +1, L)
                add_t(idx2[s31], (b2[s31] & ~(np.int64(3) << (2 * p))) | (np.int64(3) << (2 * p)))
            s23 = (h2 == 2) & (a2 == 3)
            if np.any(s23):
                p = find_partner_vec(w2[s23], c, -1, L)
                add_t(idx2[s23], (b2[s23] & ~(np.int64(3) << (2 * p))) | (np.int64(3) << (2 * p)))
            if words0 is not None:
                s33 = (h2 == 3) & (a2 == 3)
                if np.any(s33):
                    mrg_s = idx2[s33]
                    mrg_d0 = np.searchsorted(words0, b2[s33]).astype(np.int32)
                    assert np.array_equal(words0[mrg_d0], b2[s33])

        z_src = np.concatenate(srcs) if srcs else np.empty(0, np.int32)
        z_dst = np.concatenate(dsts) if dsts else np.empty(0, np.int32)
        if len(z_dst):
            assert int(np.max(np.bincount(z_dst, minlength=N))) <= 8
            ord_ = np.argsort(z_dst, kind="mergesort")
            z_src, z_dst = z_src[ord_], z_dst[ord_]
        if words0 is not None:
            if len(mrg_d0):
                assert int(np.max(np.bincount(mrg_d0, minlength=len(words0)))) <= 8
                ord_ = np.argsort(mrg_d0, kind="mergesort")
                mrg_s, mrg_d0 = mrg_s[ord_], mrg_d0[ord_]
            ops.append((stay, z_src, z_dst, mrg_s, mrg_d0))
        else:
            ops.append((stay, z_src, z_dst))
    return ops


def precompute_attach_L(rb_words, W_target, w, forbid_star_merge=False, pair_stars_to_v0=False, W0_target=None):
    """Precompute static sorted (src, dst, fan, N_out) arrays for left-port attachment at column 0."""
    L = w + 1
    N_in = len(rb_words)
    all_i = np.arange(N_in, dtype=np.int32)
    ws = rb_words << 2
    a0 = (ws >> 2) & 3
    base0 = ws & ~(np.int64(3) << 2)
    t_srcs, t_dsts, m0_srcs, m0_dsts = [], [], [], []

    def emit(idx_sub, tw_raw):
        if len(tw_raw) == 0:
            return
        if pair_stars_to_v0:
            tw0 = pair_two_stars_to_v0(tw_raw, L)
            d = np.searchsorted(W0_target, tw0).astype(np.int32)
            assert np.array_equal(W0_target[d], tw0)
            m0_srcs.append(idx_sub)
            m0_dsts.append(d)
        else:
            d = np.searchsorted(W_target, tw_raw).astype(np.int32)
            assert np.array_equal(W_target[d], tw_raw)
            t_srcs.append(idx_sub)
            t_dsts.append(d)

    m0 = a0 == 0
    if np.any(m0):
        idx = all_i[m0]
        emit(idx, base0[m0] | np.int64(3))
        if w > 1:
            emit(idx, base0[m0] | (np.int64(3) << 2))
    m1 = a0 == 1
    if np.any(m1):
        idx = all_i[m1]
        pp = find_partner_vec(ws[m1], 1, +1, L)
        tw = (base0[m1] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp))
        emit(idx, tw)
    m3 = a0 == 3
    if np.any(m3) and not forbid_star_merge:
        idx = all_i[m3]
        d = np.searchsorted(W0_target, base0[m3]).astype(np.int32)
        assert np.array_equal(W0_target[d], base0[m3])
        m0_srcs.append(idx)
        m0_dsts.append(d)

    def pack(srcs, dsts, N_out):
        if not srcs:
            return np.empty(0, np.int32), np.empty(0, np.int32), 0, N_out
        s = np.concatenate(srcs)
        d = np.concatenate(dsts)
        ord_ = np.argsort(d, kind="mergesort")
        s, d = s[ord_], d[ord_]
        fan = int(np.max(np.bincount(d, minlength=N_out), initial=0))
        assert fan <= 16
        return s, d, fan, N_out

    res_t = pack(t_srcs, t_dsts, len(W_target)) if W_target is not None else None
    res_m0 = pack(m0_srcs, m0_dsts, len(W0_target)) if W0_target is not None else None
    return res_t, res_m0


def precompute_attach_R(W_in, w, mode, W_out):
    """Precompute static sorted (src, dst, fan, N_out) arrays for right-port attachment at column w-1."""
    L = w + 1
    N_in = len(W_in)
    all_i = np.arange(N_in, dtype=np.int32)
    hr = (W_in >> (2 * (w - 1))) & 3
    ar = (W_in >> (2 * w)) & 3
    clr = ~((np.int64(3) << (2 * (w - 1))) | (np.int64(3) << (2 * w)))
    base = W_in & clr

    def pack(srcs, dsts, N_out):
        if not srcs:
            return np.empty(0, np.int32), np.empty(0, np.int32), 0, N_out
        s = np.concatenate(srcs)
        d = np.concatenate(dsts)
        ord_ = np.argsort(d, kind="mergesort")
        s, d = s[ord_], d[ord_]
        fan = int(np.max(np.bincount(d, minlength=N_out), initial=0))
        assert fan <= 16
        return s, d, fan, N_out

    if mode == "v1_to_v2_and_mrg0":
        rb2_w, rb0_w = W_out
        s2, d2, s0, d0 = [], [], [], []
        m = (hr == 0) & (ar == 0)
        if np.any(m):
            tw = base[m] | (np.int64(3) << (2 * (w - 1)))
            d = np.searchsorted(rb2_w, tw).astype(np.int32)
            assert np.array_equal(rb2_w[d], tw)
            s2.append(all_i[m])
            d2.append(d)
        m = (hr == 2) & (ar == 0)
        if np.any(m):
            pp = find_partner_vec(W_in[m], w - 1, -1, L)
            tw = (base[m] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp))
            d = np.searchsorted(rb2_w, tw).astype(np.int32)
            assert np.array_equal(rb2_w[d], tw)
            s2.append(all_i[m])
            d2.append(d)
        m = (hr == 0) & (ar == 2)
        if np.any(m):
            pp = find_partner_vec(W_in[m], w, -1, L)
            tw = (base[m] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp))
            d = np.searchsorted(rb2_w, tw).astype(np.int32)
            assert np.array_equal(rb2_w[d], tw)
            s2.append(all_i[m])
            d2.append(d)
        m = ((hr == 3) & (ar == 0)) | ((hr == 0) & (ar == 3))
        if np.any(m):
            d = np.searchsorted(rb0_w, base[m]).astype(np.int32)
            assert np.array_equal(rb0_w[d], base[m])
            s0.append(all_i[m])
            d0.append(d)
        return pack(s2, d2, len(rb2_w)), pack(s0, d0, len(rb0_w))

    srcs, dsts = [], []

    def emit_pos(idx_sub, sub_b, new_p):
        if len(idx_sub) == 0:
            return
        if mode == "v0_to_v1":
            tw = (sub_b & ~(np.int64(3) << (2 * new_p))) | (np.int64(3) << (2 * new_p))
        elif mode == "v1_pair_to_v0":
            tw2 = (sub_b & ~(np.int64(3) << (2 * new_p))) | (np.int64(3) << (2 * new_p))
            tw = pair_two_stars_to_v0(tw2, w)
        elif mode == "v2_pair_r_to_v1":
            tw = pair_right_star_and_pos(sub_b, new_p, w)
        d = np.searchsorted(W_out, tw).astype(np.int32)
        assert np.array_equal(W_out[d], tw)
        srcs.append(idx_sub)
        dsts.append(d)

    m = (hr == 0) & (ar == 0)
    if np.any(m):
        emit_pos(all_i[m], base[m], np.full(int(np.sum(m)), w - 1, dtype=np.int32))
    m = (hr == 2) & (ar == 0)
    if np.any(m):
        emit_pos(all_i[m], base[m], find_partner_vec(W_in[m], w - 1, -1, L))
    m = (hr == 0) & (ar == 2)
    if np.any(m):
        emit_pos(all_i[m], base[m], find_partner_vec(W_in[m], w, -1, L))
    return pack(srcs, dsts, len(W_out))


def apply_packed(vec_f, packed, z_b, up):
    """Higham-rigorous zero-preserving port attachment via precomputed static map."""
    s, d, fan, N_out = packed
    if len(s) == 0:
        return np.zeros(N_out, dtype=np.float64)
    res = np.bincount(d, weights=vec_f[s], minlength=N_out)
    fac = (1.0 + (2.0 * fan + 12.0) * EPS_U) if up else (1.0 - (2.0 * fan + 12.0) * EPS_U)
    if up:
        nz = res > 0.0
        res *= z_b
        res *= fac
        res[nz] += SUBNORM_PAD
        return res
    res *= z_b
    res *= fac
    res -= SUBNORM_PAD
    np.maximum(0.0, res, out=res)
    return res


def bincount_step_inplace(vec, stay, zs, zd, N, z_fac, fac_add, up, pad=True):
    """Single-allocation in-place column step with exact Higham (2nd ed., Section 3.1, Lemma 3.1) bounds
    (max fan-in <= 8 verified at operator build time; z_fac verified via Fraction with 20u margin).
    When up=False and pad=False, the caller applies a row-end MM_PAD = 1e-300 subtraction
    covering cumulative subnormal rounding across all w <= 20 columns (<= 8^w * 2^-1074 << 1e-300)."""
    if len(zs):
        nxt = np.bincount(zd, weights=vec[zs], minlength=N)
        if up:
            nz = nxt > 0.0
            nxt *= z_fac
            if len(stay):
                nxt[stay] += vec[stay] * fac_add
            nxt[nz] += SUBNORM_PAD
        else:
            nxt *= z_fac
            if len(stay):
                nxt[stay] += vec[stay] * fac_add
            if pad:
                nxt -= SUBNORM_PAD
                np.maximum(0.0, nxt, out=nxt)
        return nxt
    nxt = np.zeros(N, dtype=np.float64)
    if len(stay):
        nxt[stay] = vec[stay]
    return nxt


def solve_bw_and_3port_certified(
    w, G, p, q, need_upper, G1, P1, G0, P0, G2, P2_v2, P2_v0, need_A_lo=True, need_A_hi=True
):
    """Compute certified [lo, hi] enclosures for B_w(z) and A_w(a, b) at exact z = p/q."""
    t0 = time.time()
    if w == 1:
        zf = Fraction(p, q)
        bw_ex = zf * (1 + zf) / (1 - zf)
        bl = float(bw_ex)
        while Fraction(bl) > bw_ex:
            bl = float(np.nextafter(bl, 0.0))
        bh = float(bw_ex)
        while Fraction(bh) < bw_ex:
            bh = float(np.nextafter(bh, np.inf))
        A_lo = np.zeros((G, G), dtype=np.float64)
        A_hi = np.zeros((G, G), dtype=np.float64)
        for a in range(1, G + 1):
            za2 = zf ** (a + 2)
            for b in range(1, G + 1):
                val = za2 * (1 + zf - (zf**b)) / (1 - zf)
                fl = float(val)
                while Fraction(fl) > val:
                    fl = float(np.nextafter(fl, 0.0))
                fh = float(val)
                while Fraction(fh) < val:
                    fh = float(np.nextafter(fh, np.inf))
                A_lo[a - 1, b - 1] = fl
                A_hi[a - 1, b - 1] = fh
        return (
            bl,
            (bh if need_upper else None),
            (A_lo if need_A_lo else None),
            (A_hi if (need_upper and need_A_hi) else None),
            time.time() - t0,
        )

    assert G >= 2 and w <= 20
    L = w + 1
    z_lo, z_hi = z_interval(p, q)
    z_fac_lo, z_fac_hi = exact_z_facs(p, q)
    fac_add_lo = 1.0 - 6.0 * EPS_U
    fac_add_hi = 1.0 + 6.0 * EPS_U
    M0 = min(45, 20 + 2 * w) + 10
    M1 = min(105, 35 + 6 * w) + 20

    W0 = gen_words(L, 0)
    N0 = len(W0)
    rb0_mask = ((W0 >> (2 * w)) & 3) == 0
    rb0_w = W0[rb0_mask]
    rb0_idx = np.flatnonzero(rb0_mask).astype(np.int32)
    sh0_idx = np.searchsorted(W0, rb0_w << 2).astype(np.int32)
    ops0 = build_col_ops_sorted(W0, w)

    W1 = gen_words(L, 1)
    N1 = len(W1)
    rb1_mask = ((W1 >> (2 * w)) & 3) == 0
    rb1_w = W1[rb1_mask]
    rb1_idx = np.flatnonzero(rb1_mask).astype(np.int32)
    sh1_idx = np.searchsorted(W1, rb1_w << 2).astype(np.int32)
    ops1 = build_col_ops_sorted(W1, w)
    mir1_idx = np.searchsorted(rb1_w, mirror_words(rb1_w, w)).astype(np.int32)

    W2 = gen_words(L, 2) if (need_A_lo or need_A_hi) else None
    N2 = len(W2) if W2 is not None else 0
    if W2 is not None:
        rb2_mask = ((W2 >> (2 * w)) & 3) == 0
        rb2_w = W2[rb2_mask]
        rb2_idx = np.flatnonzero(rb2_mask).astype(np.int32)
        sh2_idx = np.searchsorted(W2, rb2_w << 2).astype(np.int32)
        ops2 = build_col_ops_sorted(W2, w, words0=W0) if (w < 15 or need_upper) else None
    else:
        rb2_w = rb2_idx = sh2_idx = ops2 = None

    m0_arr, p0_arr, cnt0 = compress_occ(rb0_w, w)
    m1_arr, p1_arr, cnt1 = compress_occ(rb1_w, w)

    attL_0_to_1, _ = precompute_attach_L(rb0_w, W1, w)
    if need_A_lo or need_A_hi:
        _, attL_1_pair_0 = precompute_attach_L(
            rb1_w, None, w, forbid_star_merge=True, pair_stars_to_v0=True, W0_target=W0
        )
        attL_1_to_2, attL_1_mrg_0 = precompute_attach_L(
            rb1_w, W2, w, forbid_star_merge=False, pair_stars_to_v0=False, W0_target=W0
        )
        attR_1_pair_0 = precompute_attach_R(W1, w, "v1_pair_to_v0", rb0_w)
        attR_1_to_2, attR_1_mrg_0 = precompute_attach_R(W1, w, "v1_to_v2_and_mrg0", (rb2_w, rb0_w))
        attR_0_to_1 = precompute_attach_R(W0, w, "v0_to_v1", rb1_w)
        attR_2_to_1 = precompute_attach_R(W2, w, "v2_pair_r_to_v1", rb1_w)

    # Free rb2_w right away (no longer needed once static maps exist)
    rb2_w = None

    def apply_col_range(vec, ops, N, c0, c1, z_fac, fac_add, up):
        for c in range(c0, c1):
            stay, zs, zd = ops[c]
            vec = bincount_step_inplace(vec, stay, zs, zd, N, z_fac, fac_add, up, pad=up)
        if not up and c1 > c0:
            vec -= MM_PAD
            np.maximum(0.0, vec, out=vec)
        return vec

    def apply_row(cur_rb, sh_idx, rb_idx, ops, N, z_fac, fac_add, up):
        vec = np.zeros(N, dtype=np.float64)
        vec[sh_idx] = cur_rb
        vec = apply_col_range(vec, ops, N, 0, len(ops), z_fac, fac_add, up)
        return vec[rb_idx]

    def glue_chunked(A_mat, U_arr, D_arr, m_arr, p_arr, cnt_arr, G_dict, P_dict, k_range, m_len_fn, mm, a_fn):
        CHUNK = 256
        for k in k_range:
            m_len = m_len_fn(k)
            idx_k = np.flatnonzero(cnt_arr == m_len)
            if len(idx_k) == 0:
                continue
            u_masks = np.unique(m_arr[idx_k])
            col_all = np.searchsorted(u_masks, m_arr[idx_k])
            row_all = np.searchsorted(P_dict[k], p_arr[idx_k])
            n_p = len(P_dict[k])
            n_m_tot = len(u_masks)
            Gk = G_dict[k]
            for c0 in range(0, n_m_tot, CHUNK):
                c1 = min(c0 + CHUNK, n_m_tot)
                n_m = c1 - c0
                sel = (col_all >= c0) & (col_all < c1)
                if not np.any(sel):
                    continue
                ix = idx_k[sel]
                rr = row_all[sel]
                cc = col_all[sel] - c0
                U_blk = np.zeros((G, n_p * n_m), dtype=np.float64)
                D_blk = np.zeros((n_p, G * n_m), dtype=np.float64)
                U_blk[:, rr * n_m + cc] = U_arr[:, ix]
                for g in range(G):
                    D_blk[rr, g * n_m + cc] = D_arr[g, ix]
                GD = mm(Gk, D_blk)
                GD_mat = GD.reshape(n_p, G, n_m).transpose(1, 0, 2).reshape(G, n_p * n_m)
                A_mat = a_fn(A_mat, mm(U_blk, GD_mat.T))
        return A_mat

    def run_pass(up, need_A):
        nonlocal ops1, ops2, W2
        z_b = z_hi if up else z_lo
        z_fac = z_fac_hi if up else z_fac_lo
        fac_add = fac_add_hi if up else fac_add_lo
        mm = mm_hi if up else mm_lo
        s_fn = sum_hi if up else sum_lo
        a_fn = add_hi if up else add_lo
        smul = scalar_mul_hi if up else scalar_mul_lo

        # 1. u0 = (I - T_0)^{-1} e_empty
        u0_f = np.zeros(len(rb0_w), dtype=np.float64)
        cur0 = np.zeros(len(rb0_w), dtype=np.float64)
        cur0[0] = 1.0
        for _ in range(M0):
            u0_f = a_fn(u0_f, cur0)
            nxt0 = apply_row(cur0, sh0_idx, rb0_idx, ops0, N0, z_fac, fac_add, up)
            nxt0[0] = 0.0
            cur0 = nxt0
        u0_f = a_fn(u0_f, cur0)
        if up:
            nxt0 = apply_row(cur0, sh0_idx, rb0_idx, ops0, N0, z_fac, fac_add, True)
            nxt0[0] = 0.0
            u0_f = add_exact_geom_tail_hi_f(u0_f, cur0, nxt0, f"V0 w={w}")

        # 2. f1, b1, F1
        v1_L = apply_packed(u0_f, attL_0_to_1, z_b, up)
        v1_L_mid = apply_col_range(v1_L, ops1, N1, 1, w - 1, z_fac, fac_add, up)
        f1_f = apply_col_range(v1_L_mid, ops1, N1, w - 1, w, z_fac, fac_add, up)[rb1_idx]
        b1_f = f1_f[mir1_idx]

        F1_f = np.zeros(len(rb1_w), dtype=np.float64)
        cur1 = f1_f.copy()
        for _ in range(M1):
            F1_f = a_fn(F1_f, cur1)
            cur1 = apply_row(cur1, sh1_idx, rb1_idx, ops1, N1, z_fac, fac_add, up)
        F1_f = a_fn(F1_f, cur1)
        if up:
            nxt1 = apply_row(cur1, sh1_idx, rb1_idx, ops1, N1, z_fac, fac_add, True)
            F1_f = add_exact_geom_tail_hi_f(F1_f, cur1, nxt1, f"V1 w={w}")

        # 3. B_w = B_same + 2 * B_lt
        nz_r = np.flatnonzero(v1_L_mid != 0.0)
        ws_r = W1[nz_r]
        vs_r_f = smul(z_b, v1_L_mid[nz_r])
        hr = (ws_r >> (2 * (w - 1))) & 3
        ar = (ws_r >> (2 * w)) & 3
        clr_r = ~((np.int64(3) << (2 * (w - 1))) | (np.int64(3) << (2 * w)))
        base_r = ws_r & clr_r
        m_mrg = (((hr == 3) & (ar == 0)) | ((hr == 0) & (ar == 3))) & (base_r == 0)
        B_same = s_fn(vs_r_f[m_mrg])

        v2_w_l, v2_v_l = [], []
        m_00 = (hr == 0) & (ar == 0)
        if np.any(m_00):
            v2_w_l.append(base_r[m_00] | (np.int64(3) << (2 * (w - 1))))
            v2_v_l.append(vs_r_f[m_00])
        m_20 = (hr == 2) & (ar == 0)
        if np.any(m_20):
            pp = find_partner_vec(ws_r[m_20], w - 1, -1, L)
            v2_w_l.append((base_r[m_20] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp)))
            v2_v_l.append(vs_r_f[m_20])
        m_02 = (hr == 0) & (ar == 2)
        if np.any(m_02):
            pp = find_partner_vec(ws_r[m_02], w, -1, L)
            v2_w_l.append((base_r[m_02] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp)))
            v2_v_l.append(vs_r_f[m_02])

        if v2_w_l:
            g2_w = np.concatenate(v2_w_l)
            g2_vf = np.concatenate(v2_v_l)
            m2_a, p2_a, cnt2 = compress_occ(g2_w, w)
            for k in range(w // 2):
                m_len = 2 * k + 2
                i2 = np.flatnonzero(cnt2 == m_len)
                i0 = np.flatnonzero(cnt0 == m_len)
                if len(i2) == 0 or len(i0) == 0:
                    continue
                u_masks = np.unique(m0_arr[i0])
                Y = np.zeros((len(P2_v0[k]), len(u_masks)), dtype=np.float64)
                Y[np.searchsorted(P2_v0[k], p0_arr[i0]), np.searchsorted(u_masks, m0_arr[i0])] = u0_f[i0]
                n_p2 = len(P2_v2[k])
                n_m = len(u_masks)
                flat = np.searchsorted(P2_v2[k], p2_a[i2]) * n_m + np.searchsorted(u_masks, m2_a[i2])
                if up:
                    X_g = bins_upper(flat, weights=g2_vf[i2], minlength=n_p2 * n_m).reshape(n_p2, n_m)
                else:
                    fan = int(np.max(np.bincount(flat), initial=0))
                    a_b = np.bincount(flat, weights=g2_vf[i2], minlength=n_p2 * n_m)
                    X_g = np.maximum(0.0, a_b * (1.0 - (2 * fan + 16) * EPS_U) - MM_PAD).reshape(n_p2, n_m)
                B_same = float(a_fn(B_same, s_fn(mm(G2[k], Y) * X_g)))

        B_lt = 0.0
        for k in range((w + 1) // 2):
            m_len = 2 * k + 1
            i1 = np.flatnonzero(cnt1 == m_len)
            if len(i1) == 0:
                continue
            u_masks = np.unique(m1_arr[i1])
            col = np.searchsorted(u_masks, m1_arr[i1])
            row = np.searchsorted(P1[k], p1_arr[i1])
            X_g = np.zeros((len(P1[k]), len(u_masks)), dtype=np.float64)
            Y_g = np.zeros((len(P1[k]), len(u_masks)), dtype=np.float64)
            X_g[row, col] = F1_f[i1]
            Y_g[row, col] = b1_f[i1]
            B_lt = float(a_fn(B_lt, s_fn(mm(G1[k], Y_g) * X_g)))
        Bw = float(a_fn(B_same, 2.0 * B_lt))
        del u0_f, nz_r, ws_r, vs_r_f, base_r, v2_w_l, v2_v_l
        if not need_A:
            return Bw, None

        # 4. A_w Case 1 (y_L <= a - 1)
        v1_tmp = np.zeros(N1, dtype=np.float64)
        v1_tmp[sh1_idx] = F1_f
        v1_tmp = apply_col_range(v1_tmp, ops1, N1, 0, w - 1, z_fac, fac_add, up)
        cur_u0 = a_fn(
            apply_packed(v1_tmp, attR_1_pair_0, z_b, up),
            apply_packed(v1_L_mid, attR_1_pair_0, z_b, up),
        )
        cur_u1 = b1_f.copy()
        U0_bot = np.zeros((G, len(rb0_w)), dtype=np.float64)
        # Use binary32 only for storage of two lower arrays at width 15.
        # All later uses convert back to binary64 before any arithmetic.
        narrow = w == 15 and not up
        dtype1 = np.float32 if narrow else np.float64

        def store_down(vec):
            if not narrow:
                return vec
            a32 = vec.astype(np.float32)
            high = a32 > vec
            a32[high] = np.nextafter(a32[high], np.float32(0))
            assert np.all((0 <= a32) & (a32 <= vec))
            return a32

        U1_bot = np.zeros((G, len(rb1_w)), dtype=dtype1)
        D0_top = np.zeros((G, len(rb0_w)), dtype=np.float64)
        for a in range(1, G + 1):
            U0_bot[a - 1] = cur_u0
            U1_bot[a - 1] = store_down(cur_u1)
            # Reuse the first w-1 column steps of cur_u1 for both D0_top[a-1] and next cur_u1
            v1_t = np.zeros(N1, dtype=np.float64)
            v1_t[sh1_idx] = cur_u1
            v1_t = apply_col_range(v1_t, ops1, N1, 0, w - 1, z_fac, fac_add, up)
            D0_top[a - 1] = apply_packed(v1_t, attR_1_pair_0, z_b, up)
            if a < G:
                nxt_u0 = apply_row(cur_u0, sh0_idx, rb0_idx, ops0, N0, z_fac, fac_add, up)
                inj_v0 = apply_packed(cur_u1, attL_1_pair_0, z_b, up)
                inj_v0 = apply_col_range(inj_v0, ops0, N0, 1, w, z_fac, fac_add, up)[rb0_idx]
                cur_u0 = a_fn(nxt_u0, inj_v0)
                cur_u1 = apply_col_range(v1_t, ops1, N1, w - 1, w, z_fac, fac_add, up)[rb1_idx]

        A_mat = np.zeros((G, G), dtype=np.float64)
        A_mat = glue_chunked(
            A_mat, U0_bot, D0_top, m0_arr, p0_arr, cnt0, G0, P0, range(1, w // 2 + 1), lambda k: 2 * k, mm, a_fn
        )
        del U0_bot, D0_top, v1_t, cur_u0, cur_u1

        if ops2 is None:
            assert not need_upper
            ops1 = None
            gc.collect()
            ops2 = build_col_ops_sorted(W2, w, words0=W0)
            W2 = None
            gc.collect()

        # 5. A_w Case 2 (y_L >= a)
        cur2 = a_fn(
            apply_packed(v1_tmp, attR_1_to_2, z_b, up),
            apply_packed(v1_L_mid, attR_1_to_2, z_b, up),
        )
        cur0_c2 = a_fn(
            apply_packed(v1_tmp, attR_1_mrg_0, z_b, up),
            apply_packed(v1_L_mid, attR_1_mrg_0, z_b, up),
        )
        del v1_tmp, v1_L_mid, v1_L, F1_f, b1_f, f1_f

        D1_top = np.zeros((G, len(rb1_w)), dtype=dtype1)
        for b in range(1, G + 1):
            v2_r = np.zeros(N2, dtype=np.float64)
            v2_r[sh2_idx] = cur2
            v0_r = np.zeros(N0, dtype=np.float64)
            v0_r[sh0_idx] = cur0_c2

            s0, zs0, zd0 = ops0[0]
            n0 = bincount_step_inplace(v0_r, s0, zs0, zd0, N0, z_fac, fac_add, up, pad=up)
            s2, zs2, zd2, ms, md0 = ops2[0]
            n2 = bincount_step_inplace(v2_r, s2, zs2, zd2, N2, z_fac, fac_add, up, pad=up)
            if len(ms):
                m_add = np.bincount(md0, weights=v2_r[ms], minlength=N0)
                if up:
                    nz_m = m_add > 0.0
                    m_add *= z_fac
                    n0 += m_add
                    n0 *= fac_add
                    n0[nz_m] += SUBNORM_PAD
                else:
                    m_add *= z_fac
                    n0 += m_add
                    n0 *= fac_add

            v2_inj = apply_packed(U1_bot[b - 1].astype(np.float64, copy=False), attL_1_to_2, z_b, up)
            v0_inj = apply_packed(U1_bot[b - 1].astype(np.float64, copy=False), attL_1_mrg_0, z_b, up)
            v0_tot = a_fn(n0, v0_inj)
            v2_tot = a_fn(n2, v2_inj)
            for c in range(1, w - 1):
                s0, zs0, zd0 = ops0[c]
                n0 = bincount_step_inplace(v0_tot, s0, zs0, zd0, N0, z_fac, fac_add, up, pad=up)
                s2, zs2, zd2, ms, md0 = ops2[c]
                n2 = bincount_step_inplace(v2_tot, s2, zs2, zd2, N2, z_fac, fac_add, up, pad=up)
                if len(ms):
                    m_add = np.bincount(md0, weights=v2_tot[ms], minlength=N0)
                    if up:
                        nz_m = m_add > 0.0
                        m_add *= z_fac
                        n0 += m_add
                        n0 *= fac_add
                        n0[nz_m] += SUBNORM_PAD
                    else:
                        m_add *= z_fac
                        n0 += m_add
                        n0 *= fac_add
                v0_tot, v2_tot = n0, n2
            if not up:
                v0_tot -= MM_PAD
                np.maximum(0.0, v0_tot, out=v0_tot)
                v2_tot -= MM_PAD
                np.maximum(0.0, v2_tot, out=v2_tot)
            D1_top[b - 1] = store_down(a_fn(
                apply_packed(v0_tot, attR_0_to_1, z_b, up),
                apply_packed(v2_tot, attR_2_to_1, z_b, up),
            ))
            if b < G:
                s0, zs0, zd0 = ops0[w - 1]
                n0 = bincount_step_inplace(v0_tot, s0, zs0, zd0, N0, z_fac, fac_add, up)
                s2, zs2, zd2, ms, md0 = ops2[w - 1]
                n2 = bincount_step_inplace(v2_tot, s2, zs2, zd2, N2, z_fac, fac_add, up)
                if len(ms):
                    m_add = np.bincount(md0, weights=v2_tot[ms], minlength=N0)
                    if up:
                        nz_m = m_add > 0.0
                        m_add *= z_fac
                        n0 += m_add
                        n0 *= fac_add
                        n0[nz_m] += SUBNORM_PAD
                    else:
                        m_add *= z_fac
                        n0 += m_add
                        n0 *= fac_add
                        n0 -= SUBNORM_PAD
                        np.maximum(0.0, n0, out=n0)
                cur2 = n2[rb2_idx]
                cur0_c2 = n0[rb0_idx]

        if w >= 15 and not need_upper:
            ops2 = None
        del v2_r, v0_r, v2_tot, v0_tot, v2_inj, v0_inj, n0, n2, cur2, cur0_c2
        A_mat = glue_chunked(
            A_mat, U1_bot, D1_top, m1_arr, p1_arr, cnt1, G1, P1, range((w + 1) // 2), lambda k: 2 * k + 1, mm, a_fn
        )
        return Bw, A_mat

    B_lo, A_lo = run_pass(False, need_A_lo)
    B_hi, A_hi = run_pass(True, need_A_hi) if need_upper else (None, None)
    return B_lo, B_hi, A_lo, A_hi, time.time() - t0


# ==============================================================================
# PART 2: MOTZKIN-WORD COLUMN-BY-COLUMN B^(u)_{33} ENGINE (u = 1..9)
# ==============================================================================


def color_layers(src, dst):
    """Partition edges (src, dst) into minimal disjoint-destination layers."""
    if len(dst) == 0:
        return [], 0
    order = np.argsort(dst, kind="mergesort")
    d_s = dst[order]
    s_s = src[order]
    n = len(d_s)
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = d_s[1:] != d_s[:-1]
    starts = np.flatnonzero(is_new)
    counts = np.diff(np.append(starts, n))
    max_fan = int(counts.max())
    group_start = np.repeat(starts, counts)
    rank = np.arange(n, dtype=np.int32) - group_start
    layers = []
    for r in range(max_fan):
        m = rank == r
        layers.append((s_s[m].astype(np.int32), d_s[m].astype(np.int32)))
    return layers, max_fan


class SparseOp:
    """Disjoint-destination layered sparse transition operator (weight-1 stay + weight-z step)."""

    def __init__(self, N_in, N_out, stay_src=None, stay_dst=None, z_src=None, z_dst=None):
        self.N_in = N_in
        self.N_out = N_out
        if stay_src is None:
            stay_src = np.empty(0, dtype=np.int32)
            stay_dst = np.empty(0, dtype=np.int32)
        if z_src is None:
            z_src = np.empty(0, dtype=np.int32)
            z_dst = np.empty(0, dtype=np.int32)
        self.stay_fwd, self.stay_fwd_fan = color_layers(stay_src, stay_dst)
        self.stay_bwd, self.stay_bwd_fan = color_layers(stay_dst, stay_src)
        self.z_fwd, self.z_fwd_fan = color_layers(z_src, z_dst)
        self.z_bwd, self.z_bwd_fan = color_layers(z_dst, z_src)


def apply_op_rig(op, x, z_b, up, trans=False, pad=True):
    """Exact per-column Higham outward-rounded application of SparseOp on axis 0 of x >= 0.
    When pad=False, the caller applies row-end MM_PAD = 1e-300 outward padding across u <= 16 columns."""
    z_layers = op.z_bwd if trans else op.z_fwd
    s_layers = op.stay_bwd if trans else op.stay_fwd
    n_out = op.N_in if trans else op.N_out
    shape = (n_out,) + x.shape[1:]
    out = np.zeros(shape, dtype=np.float64)
    k_z = len(z_layers)
    k_s = len(s_layers)
    if k_z == 0:
        if k_s == 0:
            return out
        s0, d0 = s_layers[0]
        out[d0] = x[s0]
        if k_s == 1:
            return out
        for s, d in s_layers[1:]:
            out[d] += x[s]
        fac = (1.0 + (2 * k_s + 12) * EPS_U) if up else (1.0 - (2 * k_s + 12) * EPS_U)
        out *= fac
        return out
    k_tot = k_z + k_s
    fac = (1.0 + (2 * k_tot + 12) * EPS_U) if up else (1.0 - (2 * k_tot + 12) * EPS_U)
    s0, d0 = z_layers[0]
    out[d0] = x[s0]
    for s, d in z_layers[1:]:
        out[d] += x[s]
    if up:
        if pad:
            nz = out > 0.0
        zb_s = float(np.nextafter(z_b * fac, np.inf))
    else:
        zb_s = float(np.nextafter(z_b * fac, 0.0))
    out *= zb_s
    for s, d in s_layers:
        out[d] += x[s] * fac
    if pad:
        if up:
            out[nz] += SUBNORM_PAD
        else:
            out -= SUBNORM_PAD
            np.maximum(0.0, out, out=out)
    return out


class FastB33Engine:
    """Vectorized Motzkin-word column-by-column B^(u)_{33} engine.
    Row-boundary states have length u + 2 (slot 0 = left_wire, 1..u = interior, u+1 = right_wire);
    interior sweep states have length u + 3 (slot 0 = left_wire, 1..u+1 = interior+h, u+2 = right_wire).
    Exterior ray occupations (lo, ro) are invariant across columns 0..u-1."""

    def __init__(self, u):
        self.u = u
        L_rb = u + 2
        L_in = u + 3

        self.rb_words = {}
        self.in_words = {}
        for n_open in (0, 1, 2):
            w_rb = gen_words(L_rb, n_open)
            l_rb = ((w_rb & 3) != 0).astype(np.int32)
            r_rb = (((w_rb >> (2 * (L_rb - 1))) & 3) != 0).astype(np.int32)
            for lo in (0, 1):
                for ro in (0, 1):
                    self.rb_words[n_open, lo, ro] = w_rb[(l_rb == lo) & (r_rb == ro)]

            w_in = gen_words(L_in, n_open)
            l_in = ((w_in & 3) != 0).astype(np.int32)
            r_in = (((w_in >> (2 * (L_in - 1))) & 3) != 0).astype(np.int32)
            for lo in (0, 1):
                for ro in (0, 1):
                    self.in_words[n_open, lo, ro] = w_in[(l_in == lo) & (r_in == ro)]

        self.col_ops = {}
        self.col_mrg_ops = {}
        for lo in (0, 1):
            for ro in (0, 1):
                w0 = self.in_words[0, lo, ro]
                for n_open in (0, 1, 2):
                    words = self.in_words[n_open, lo, ro]
                    N = len(words)
                    all_idx = np.arange(N, dtype=np.int32)
                    for c in range(u):
                        hp, ap = c + 1, c + 2
                        h = (words >> (2 * hp)) & 3
                        a = (words >> (2 * ap)) & 3
                        clr = ~((np.int64(3) << (2 * hp)) | (np.int64(3) << (2 * ap)))
                        base = words & clr

                        rt_modes = (None,) if c < u - 1 else (0, 1)
                        for rt_mode in rt_modes:
                            allow_rt0 = (rt_mode is None) or (rt_mode == 0)
                            allow_rt1 = (rt_mode is None) or (rt_mode == 1)
                            stay_s = np.empty(0, dtype=np.int32)
                            stay_d = np.empty(0, dtype=np.int32)
                            srcs, dsts = [], []
                            mrg_s = np.empty(0, dtype=np.int32)
                            mrg_d = np.empty(0, dtype=np.int32)

                            def add_t(mask_or_idx, tw, srcs=srcs, dsts=dsts, words=words, all_idx=all_idx):
                                if len(tw) == 0:
                                    return
                                s = all_idx[mask_or_idx] if mask_or_idx.dtype == bool else mask_or_idx
                                d = np.searchsorted(words, tw).astype(np.int32)
                                assert np.array_equal(words[d], tw)
                                srcs.append(s)
                                dsts.append(d)

                            m0 = (h == 0) & (a == 0)
                            if allow_rt0 and np.any(m0):
                                stay_s = all_idx[m0]
                                stay_d = stay_s
                            if allow_rt1 and np.any(m0):
                                add_t(m0, base[m0] | (np.int64(1) << (2 * hp)) | (np.int64(2) << (2 * ap)))

                            m1 = (h != 0) ^ (a != 0)
                            if np.any(m1):
                                tok = np.where(h[m1] != 0, h[m1], a[m1])
                                b1 = base[m1]
                                if allow_rt0:
                                    add_t(m1, b1 | (tok << (2 * hp)))
                                if allow_rt1:
                                    add_t(m1, b1 | (tok << (2 * ap)))

                            m2 = (h != 0) & (a != 0)
                            if allow_rt0 and np.any(m2):
                                idx2 = all_idx[m2]
                                h2, a2, w2, b2 = h[m2], a[m2], words[m2], base[m2]
                                s21 = (h2 == 2) & (a2 == 1)
                                if np.any(s21):
                                    add_t(idx2[s21], b2[s21])
                                s11 = (h2 == 1) & (a2 == 1)
                                if np.any(s11):
                                    p = find_partner_vec(w2[s11], ap, +1, L_in)
                                    add_t(idx2[s11], (b2[s11] & ~(np.int64(3) << (2 * p))) | (np.int64(1) << (2 * p)))
                                s22 = (h2 == 2) & (a2 == 2)
                                if np.any(s22):
                                    p = find_partner_vec(w2[s22], hp, -1, L_in)
                                    add_t(idx2[s22], (b2[s22] & ~(np.int64(3) << (2 * p))) | (np.int64(2) << (2 * p)))
                                s31 = (h2 == 3) & (a2 == 1)
                                if np.any(s31):
                                    p = find_partner_vec(w2[s31], ap, +1, L_in)
                                    add_t(idx2[s31], (b2[s31] & ~(np.int64(3) << (2 * p))) | (np.int64(3) << (2 * p)))
                                s23 = (h2 == 2) & (a2 == 3)
                                if np.any(s23):
                                    p = find_partner_vec(w2[s23], hp, -1, L_in)
                                    add_t(idx2[s23], (b2[s23] & ~(np.int64(3) << (2 * p))) | (np.int64(3) << (2 * p)))
                                if n_open == 2:
                                    s33 = (h2 == 3) & (a2 == 3)
                                    if np.any(s33):
                                        mrg_s = idx2[s33]
                                        mrg_d = np.searchsorted(w0, b2[s33]).astype(np.int32)
                                        assert np.array_equal(w0[mrg_d], b2[s33])

                            z_src = np.concatenate(srcs) if srcs else np.empty(0, dtype=np.int32)
                            z_dst = np.concatenate(dsts) if dsts else np.empty(0, dtype=np.int32)
                            self.col_ops[n_open, lo, ro, c, rt_mode] = SparseOp(N, N, stay_s, stay_d, z_src, z_dst)
                            if n_open == 2:
                                self.col_mrg_ops[lo, ro, c, rt_mode] = SparseOp(N, len(w0), None, None, mrg_s, mrg_d)

        self.left_ops = {}
        for lo in (0, 1):
            for ro in (0, 1):
                for n_open in (0, 1, 2):
                    w_rb = self.rb_words[n_open, lo, ro]
                    N_rb = len(w_rb)
                    idx_rb = np.arange(N_rb, dtype=np.int32)
                    s0 = w_rb & 3
                    upper = (w_rb & ~np.int64(3)) << 2
                    base_in = upper | s0

                    w_dst = self.in_words[n_open, lo, ro]
                    d = np.searchsorted(w_dst, base_in).astype(np.int32)
                    assert np.array_equal(w_dst[d], base_in)
                    self.left_ops[n_open, lo, ro, "none"] = SparseOp(N_rb, len(w_dst), idx_rb, d)

                    if lo == 0:
                        tw = upper | np.int64(1) | (np.int64(2) << 2)
                        w_dst = self.in_words[n_open, 1, ro]
                        d = np.searchsorted(w_dst, tw).astype(np.int32)
                        assert np.array_equal(w_dst[d], tw)
                        self.left_ops[n_open, 0, ro, "on"] = SparseOp(N_rb, len(w_dst), idx_rb, d)

                    if lo == 1:
                        tw = upper | (s0 << 2)
                        w_dst = self.in_words[n_open, 0, ro]
                        d = np.searchsorted(w_dst, tw).astype(np.int32)
                        assert np.array_equal(w_dst[d], tw)
                        self.left_ops[n_open, 1, ro, "off"] = SparseOp(N_rb, len(w_dst), idx_rb, d)

                    if lo == 0 and n_open in (0, 1):
                        tw = upper | (np.int64(3) << 2)
                        w_dst = self.in_words[n_open + 1, 0, ro]
                        d = np.searchsorted(w_dst, tw).astype(np.int32)
                        assert np.array_equal(w_dst[d], tw)
                        self.left_ops[n_open, 0, ro, "openL"] = SparseOp(N_rb, len(w_dst), idx_rb, d)

        self.right_ops = {}
        self.right_mrg_ops = {}
        hp_r = u + 1
        rp_r = u + 2
        low_mask = (np.int64(1) << (2 * hp_r)) - 1
        for lo in (0, 1):
            for ro in (0, 1):
                for n_open in (0, 1, 2):
                    w_in = self.in_words[n_open, lo, ro]
                    N_in = len(w_in)
                    idx_in = np.arange(N_in, dtype=np.int32)
                    h_out = (w_in >> (2 * hp_r)) & 3
                    r_ray = (w_in >> (2 * rp_r)) & 3
                    low_bits = w_in & low_mask

                    m = h_out == 0
                    tw = low_bits[m] | (r_ray[m] << (2 * hp_r))
                    w_dst = self.rb_words[n_open, lo, ro]
                    d = np.searchsorted(w_dst, tw).astype(np.int32)
                    assert np.array_equal(w_dst[d], tw)
                    self.right_ops[n_open, lo, ro, "none"] = SparseOp(N_in, len(w_dst), idx_in[m], d)

                    if ro == 0:
                        m = h_out != 0
                        tw = low_bits[m] | (h_out[m] << (2 * hp_r))
                        w_dst = self.rb_words[n_open, lo, 1]
                        d = np.searchsorted(w_dst, tw).astype(np.int32)
                        assert np.array_equal(w_dst[d], tw)
                        self.right_ops[n_open, lo, 0, "on"] = SparseOp(N_in, len(w_dst), idx_in[m], d)

                    if ro == 1:
                        w_dst = self.rb_words[n_open, lo, 0]
                        srcs, dsts = [], []
                        m22 = (h_out == 2) & (r_ray == 2)
                        if np.any(m22):
                            p = find_partner_vec(w_in[m22], hp_r, -1, L_in)
                            tw = (low_bits[m22] & ~(np.int64(3) << (2 * p))) | (np.int64(2) << (2 * p))
                            d = np.searchsorted(w_dst, tw).astype(np.int32)
                            assert np.array_equal(w_dst[d], tw)
                            srcs.append(idx_in[m22])
                            dsts.append(d)
                        m23 = (h_out == 2) & (r_ray == 3)
                        if np.any(m23):
                            p = find_partner_vec(w_in[m23], hp_r, -1, L_in)
                            tw = (low_bits[m23] & ~(np.int64(3) << (2 * p))) | (np.int64(3) << (2 * p))
                            d = np.searchsorted(w_dst, tw).astype(np.int32)
                            assert np.array_equal(w_dst[d], tw)
                            srcs.append(idx_in[m23])
                            dsts.append(d)
                        assert not np.any((h_out == 3) & (r_ray == 2))
                        s_all = np.concatenate(srcs) if srcs else np.empty(0, dtype=np.int32)
                        d_all = np.concatenate(dsts) if dsts else np.empty(0, dtype=np.int32)
                        self.right_ops[n_open, lo, 1, "off"] = SparseOp(N_in, len(w_dst), s_all, d_all)
                        if n_open == 2:
                            m33 = (h_out == 3) & (r_ray == 3)
                            w_dst0 = self.rb_words[0, lo, 0]
                            if np.any(m33):
                                tw = low_bits[m33]
                                d0 = np.searchsorted(w_dst0, tw).astype(np.int32)
                                assert np.array_equal(w_dst0[d0], tw)
                                self.right_mrg_ops[2, lo, 1, "off"] = SparseOp(N_in, len(w_dst0), idx_in[m33], d0)
                            else:
                                self.right_mrg_ops[2, lo, 1, "off"] = SparseOp(N_in, len(w_dst0))

                    if ro == 0 and n_open in (0, 1):
                        w_dst = self.rb_words[n_open + 1, lo, 0]
                        m2 = h_out == 2
                        if np.any(m2):
                            p = find_partner_vec(w_in[m2], hp_r, -1, L_in)
                            tw = (low_bits[m2] & ~(np.int64(3) << (2 * p))) | (np.int64(3) << (2 * p))
                            d = np.searchsorted(w_dst, tw).astype(np.int32)
                            assert np.array_equal(w_dst[d], tw)
                            self.right_ops[n_open, lo, 0, "openR"] = SparseOp(N_in, len(w_dst), idx_in[m2], d)
                        else:
                            self.right_ops[n_open, lo, 0, "openR"] = SparseOp(N_in, len(w_dst))
                        if n_open == 1:
                            w_dst0 = self.rb_words[0, lo, 0]
                            m3 = h_out == 3
                            if np.any(m3):
                                tw = low_bits[m3]
                                d0 = np.searchsorted(w_dst0, tw).astype(np.int32)
                                assert np.array_equal(w_dst0[d0], tw)
                                self.right_mrg_ops[1, lo, 0, "openR"] = SparseOp(N_in, len(w_dst0), idx_in[m3], d0)
                            else:
                                self.right_mrg_ops[1, lo, 0, "openR"] = SparseOp(N_in, len(w_dst0))

    def sector_size(self, label):
        lo, ro, hL, hR = label
        if hL and hR:
            return len(self.rb_words[0, lo, ro]) + len(self.rb_words[2, lo, ro])
        if hL or hR:
            return len(self.rb_words[1, lo, ro])
        return len(self.rb_words[0, lo, ro])


def apply_row_rig(eng, x, lab_in, lab_out, l_op, r_op, z_b, up, transpose=False, suppress_empty=False):
    """Per-column rigorous outward-rounded row transfer on axis 0 of x >= 0.
    Inner column steps defer subnormal padding to a single row-end MM_PAD = 1e-300 adjustment
    (cumulative subnormal error across u <= 16 columns is bounded by 4 * 17^16 * 2^-1074 << 1e-300)."""
    lo_in, ro_in, hL_in, hR_in = lab_in
    lo_out, ro_out, hL_out, hR_out = lab_out
    u = eng.u
    assert u <= 16
    rt_mode = 0 if r_op == "none" else 1
    add = add_hi if up else add_lo
    sub = sub_hi if up else sub_lo

    def finish_pad(arr):
        if up:
            arr += MM_PAD
        else:
            arr -= MM_PAD
            np.maximum(0.0, arr, out=arr)
        return arr

    if not transpose:
        lo_mid = lo_out
        if not hL_in and not hR_in:
            if l_op == "openL":
                v1 = apply_op_rig(eng.left_ops[0, lo_in, ro_in, "openL"], x, z_b, up, False, pad=False)
                v0, v2 = None, None
            else:
                v0 = apply_op_rig(eng.left_ops[0, lo_in, ro_in, l_op], x, z_b, up, False, pad=False)
                v1, v2 = None, None
        elif hL_in and not hR_in:
            v1 = apply_op_rig(eng.left_ops[1, lo_in, ro_in, l_op], x, z_b, up, False, pad=False)
            v0, v2 = None, None
        elif not hL_in and hR_in:
            if l_op == "openL":
                v2 = apply_op_rig(eng.left_ops[1, lo_in, ro_in, "openL"], x, z_b, up, False, pad=False)
                v0 = np.zeros((len(eng.in_words[0, lo_mid, ro_in]),) + x.shape[1:], dtype=np.float64)
                v1 = None
            else:
                v1 = apply_op_rig(eng.left_ops[1, lo_in, ro_in, l_op], x, z_b, up, False, pad=False)
                v0, v2 = None, None
        else:
            n0_in = len(eng.rb_words[0, lo_in, ro_in])
            x0, x2 = x[:n0_in], x[n0_in:]
            v0 = apply_op_rig(eng.left_ops[0, lo_in, ro_in, l_op], x0, z_b, up, False, pad=False)
            v2 = apply_op_rig(eng.left_ops[2, lo_in, ro_in, l_op], x2, z_b, up, False, pad=False)
            v1 = None

        for c in range(u):
            rm = None if c < u - 1 else rt_mode
            if v0 is not None:
                v0 = apply_op_rig(eng.col_ops[0, lo_mid, ro_in, c, rm], v0, z_b, up, False, pad=False)
            if v1 is not None:
                v1 = apply_op_rig(eng.col_ops[1, lo_mid, ro_in, c, rm], v1, z_b, up, False, pad=False)
            if v2 is not None:
                vm = apply_op_rig(eng.col_mrg_ops[lo_mid, ro_in, c, rm], v2, z_b, up, False, pad=False)
                v0 = add(v0, vm)
                v2 = apply_op_rig(eng.col_ops[2, lo_mid, ro_in, c, rm], v2, z_b, up, False, pad=False)

        if not hL_out and not hR_out:
            out = apply_op_rig(eng.right_ops[0, lo_mid, ro_in, r_op], v0, z_b, up, False, pad=False)
            if suppress_empty and lo_in == 0 and ro_in == 0 and lo_out == 0 and ro_out == 0 and l_op == "none" and r_op == "none":
                out[0] = sub(out[0], x[0])
            return finish_pad(out)
        if hL_out and not hR_out:
            return finish_pad(apply_op_rig(eng.right_ops[1, lo_mid, ro_in, r_op], v1, z_b, up, False, pad=False))
        if not hL_out and hR_out:
            if r_op == "openR":
                return finish_pad(apply_op_rig(eng.right_ops[0, lo_mid, ro_in, "openR"], v0, z_b, up, False, pad=False))
            return finish_pad(apply_op_rig(eng.right_ops[1, lo_mid, ro_in, r_op], v1, z_b, up, False, pad=False))
        if r_op == "openR":
            o0 = apply_op_rig(eng.right_mrg_ops[1, lo_mid, ro_in, "openR"], v1, z_b, up, False, pad=False)
            o2 = apply_op_rig(eng.right_ops[1, lo_mid, ro_in, "openR"], v1, z_b, up, False, pad=False)
        else:
            o0 = apply_op_rig(eng.right_ops[0, lo_mid, ro_in, r_op], v0, z_b, up, False, pad=False)
            if r_op == "off":
                o0 = add(o0, apply_op_rig(eng.right_mrg_ops[2, lo_mid, ro_in, "off"], v2, z_b, up, False, pad=False))
            o2 = apply_op_rig(eng.right_ops[2, lo_mid, ro_in, r_op], v2, z_b, up, False, pad=False)
            if suppress_empty and lo_in == 0 and ro_in == 0 and lo_out == 0 and ro_out == 0 and l_op == "none" and r_op == "none":
                o0[0] = sub(o0[0], x[0])
        return finish_pad(np.concatenate([o0, o2], axis=0))

    y = x
    lo_mid = lo_out
    v0, v1, v2 = None, None, None
    if not hL_out and not hR_out:
        v0 = apply_op_rig(eng.right_ops[0, lo_mid, ro_in, r_op], y, z_b, up, True, pad=False)
    elif hL_out and not hR_out:
        v1 = apply_op_rig(eng.right_ops[1, lo_mid, ro_in, r_op], y, z_b, up, True, pad=False)
    elif not hL_out and hR_out:
        if r_op == "openR":
            v0 = apply_op_rig(eng.right_ops[0, lo_mid, ro_in, "openR"], y, z_b, up, True, pad=False)
        else:
            v1 = apply_op_rig(eng.right_ops[1, lo_mid, ro_in, r_op], y, z_b, up, True, pad=False)
    else:
        n0_out = len(eng.rb_words[0, lo_out, ro_out])
        y0, y2 = y[:n0_out], y[n0_out:]
        if r_op == "openR":
            v1 = add(
                apply_op_rig(eng.right_mrg_ops[1, lo_mid, ro_in, "openR"], y0, z_b, up, True, pad=False),
                apply_op_rig(eng.right_ops[1, lo_mid, ro_in, "openR"], y2, z_b, up, True, pad=False),
            )
        else:
            v0 = apply_op_rig(eng.right_ops[0, lo_mid, ro_in, r_op], y0, z_b, up, True, pad=False)
            v2 = apply_op_rig(eng.right_ops[2, lo_mid, ro_in, r_op], y2, z_b, up, True, pad=False)
            if r_op == "off":
                v2 = add(v2, apply_op_rig(eng.right_mrg_ops[2, lo_mid, ro_in, "off"], y0, z_b, up, True, pad=False))

    for c in range(u - 1, -1, -1):
        rm = None if c < u - 1 else rt_mode
        if v2 is not None:
            v2_new = apply_op_rig(eng.col_ops[2, lo_mid, ro_in, c, rm], v2, z_b, up, True, pad=False)
            v2 = add(v2_new, apply_op_rig(eng.col_mrg_ops[lo_mid, ro_in, c, rm], v0, z_b, up, True, pad=False))
        if v0 is not None:
            v0 = apply_op_rig(eng.col_ops[0, lo_mid, ro_in, c, rm], v0, z_b, up, True, pad=False)
        if v1 is not None:
            v1 = apply_op_rig(eng.col_ops[1, lo_mid, ro_in, c, rm], v1, z_b, up, True, pad=False)

    if not hL_in and not hR_in:
        if l_op == "openL":
            out = apply_op_rig(eng.left_ops[0, lo_in, ro_in, "openL"], v1, z_b, up, True, pad=False)
        else:
            out = apply_op_rig(eng.left_ops[0, lo_in, ro_in, l_op], v0, z_b, up, True, pad=False)
        if suppress_empty and lo_in == 0 and ro_in == 0 and lo_out == 0 and ro_out == 0 and l_op == "none" and r_op == "none":
            out[0] = sub(out[0], y[0])
        return finish_pad(out)
    if hL_in and not hR_in:
        return finish_pad(apply_op_rig(eng.left_ops[1, lo_in, ro_in, l_op], v1, z_b, up, True, pad=False))
    if not hL_in and hR_in:
        if l_op == "openL":
            return finish_pad(apply_op_rig(eng.left_ops[1, lo_in, ro_in, "openL"], v2, z_b, up, True, pad=False))
        return finish_pad(apply_op_rig(eng.left_ops[1, lo_in, ro_in, l_op], v1, z_b, up, True, pad=False))
    o0 = apply_op_rig(eng.left_ops[0, lo_in, ro_in, l_op], v0, z_b, up, True, pad=False)
    o2 = apply_op_rig(eng.left_ops[2, lo_in, ro_in, l_op], v2, z_b, up, True, pad=False)
    if suppress_empty and lo_in == 0 and ro_in == 0 and lo_out == 0 and ro_out == 0 and l_op == "none" and r_op == "none":
        o0[0] = sub(o0[0], y[0])
    return finish_pad(np.concatenate([o0, o2], axis=0))


def geom_1d_rig(eng, lab, v0, n_iters, z_b, up, trans=False, suppress_empty=False):
    """Rigorous lower/upper bound on (I - T)^{-1} v0 for 1D sparse T.
    For up=True, constructs strictly positive Neumann witness y >= 1 and certifies
    m = sub_lo(y, T_hi(y)) > 0, giving (I - T)^{-1} cur <= max(cur / m) * y."""
    add = add_hi if up else add_lo
    s = np.zeros_like(v0)
    cur = v0.copy()
    for _ in range(n_iters):
        s = add(s, cur)
        cur = apply_row_rig(eng, cur, lab, lab, "none", "none", z_b, up, transpose=trans, suppress_empty=suppress_empty)
    s = add(s, cur)
    if up:
        cache = getattr(eng, "_neumann_cache", None)
        if cache is None:
            cache = {}
            eng._neumann_cache = cache
        key = (lab, trans, suppress_empty, z_b)
        if key in cache:
            y, margin = cache[key]
        else:
            y = np.ones_like(v0)
            yk = np.ones_like(v0)
            for _ in range(60):
                yk = apply_row_rig(eng, yk, lab, lab, "none", "none", z_b, False, transpose=trans, suppress_empty=suppress_empty)
                y = y + yk
            Ty_hi = apply_row_rig(eng, y, lab, lab, "none", "none", z_b, True, transpose=trans, suppress_empty=suppress_empty)
            margin = sub_lo(y, Ty_hi)
            assert np.all(margin > 0.0), f"Neumann witness failed: min_margin={float(margin.min())}"
            cache[key] = (y, margin)
        alpha = float(np.max(np.nextafter(cur / margin, np.inf)))
        s = add_hi(s, scalar_mul_hi(alpha, y))
    return s


def sparse_op_to_out2(op):
    """Convert SparseOp (out-degree <= 2 per state) to (d0, dw0, d1, dw1)."""
    N = op.N_in
    d0 = np.full(N, -1, dtype=np.int32)
    dw0 = np.zeros(N, dtype=np.uint8)
    d1 = np.full(N, -1, dtype=np.int32)
    dw1 = np.zeros(N, dtype=np.uint8)

    def add_bwd(bwd_layers, dw_val):
        for d, s in bwd_layers:
            free0 = d0[s] == -1
            if np.any(free0):
                s0 = s[free0]
                d0[s0] = d[free0]
                dw0[s0] = dw_val
            used0 = ~free0
            if np.any(used0):
                s1 = s[used0]
                assert np.all(d1[s1] == -1)
                d1[s1] = d[used0]
                dw1[s1] = dw_val

    add_bwd(op.stay_bwd, 0)
    add_bwd(op.z_bwd, 1)
    return d0, dw0, d1, dw1


def build_block_u8(eng, n_open, lo_in, ro_in, lo_out, ro_out, l_op, r_op):
    """Build exact uint8 exponent matrix M_u8 (0 = empty, e+1 = z^e) for a pure n_open block.
    Asserts count_nonzero(M_u8) == len(src) to prove every entry is a single monomial z^e."""
    u = eng.u
    N_in = len(eng.rb_words[n_open, lo_in, ro_in])
    N_out = len(eng.rb_words[n_open, lo_out, ro_out])
    lo_mid = lo_out
    rt_mode = 0 if r_op == "none" else 1

    ld0, _, ld1, _ = sparse_op_to_out2(eng.left_ops[n_open, lo_in, ro_in, l_op])
    assert np.all(ld1 == -1)
    m = ld0 >= 0
    src = np.flatnonzero(m).astype(np.int32)
    cur = ld0[m]
    wt = np.zeros(len(src), dtype=np.uint8)

    for c in range(u):
        rm = None if c < u - 1 else rt_mode
        d0, dw0, d1, dw1 = sparse_op_to_out2(eng.col_ops[n_open, lo_mid, ro_in, c, rm])
        cd0 = d0[cur]
        m0 = cd0 >= 0
        cd1 = d1[cur]
        m1 = cd1 >= 0
        if np.any(m1):
            src = np.concatenate([src[m0], src[m1]])
            wt = np.concatenate([wt[m0] + dw0[cur[m0]], wt[m1] + dw1[cur[m1]]])
            cur = np.concatenate([cd0[m0], cd1[m1]])
        else:
            src = src[m0]
            wt = wt[m0] + dw0[cur[m0]]
            cur = cd0[m0]

    rd0, _, rd1, _ = sparse_op_to_out2(eng.right_ops[n_open, lo_mid, ro_in, r_op])
    assert np.all(rd1 == -1)
    rd = rd0[cur]
    mr = rd >= 0
    src = src[mr]
    dst = rd[mr]
    wt = wt[mr]

    M_u8 = np.zeros((N_out, N_in), dtype=np.uint8)
    M_u8[dst, src] = wt + 1
    assert int(np.count_nonzero(M_u8)) == len(src), "Duplicate row-transition path detected!"
    return M_u8


class TriangularB33Strip:
    """Triangularly-decoupled B^(u)_{33} strip operator.
    - All 1D ops use per-column Higham-rigorous apply_row_rig + Neumann-witness geom_1d_rig.
    - 2D blocks up to max_dense_elems entries use verified single-monomial uint8 tables expanded
      via exact outward-rounded lut_lo / lut_hi and Higham-certified mm_lo / mm_hi (with one
      large dense block active per stage at u = 10 to keep peak memory well below 1.4 GB).
    - Larger 2D blocks (e.g. the 10508 x 10508 (1,2,0,0) block at u = 10 TT, or all blocks when
      sparse_2d=True) execute via per-column layered Higham-rigorous _op_2d_sparse sweeps.
    - When cache_static=True (u = 1..9), the X-independent forward/backward tables (U_a, e_V,
      f_V, D_1110, D_1111, and U_s_2d for moderate sector sizes) are computed once per up mode."""

    def __init__(
        self, eng, kind, G, lut_lo, lut_hi, z_lo, z_hi,
        cache_f64=True, sparse_2d=False, cache_static=False, max_dense_elems=65_000_000, lazy_u8=False
    ):
        self.eng = eng
        self.kind = kind
        self.G = G
        self.lut_lo = lut_lo
        self.lut_hi = lut_hi
        self.z_lo = z_lo
        self.z_hi = z_hi
        self.cache_f64 = cache_f64
        self.sparse_2d = sparse_2d
        self.cache_static = cache_static
        self.max_dense_elems = max_dense_elems
        self.lazy_u8 = lazy_u8
        self.n_open = 1 if kind == "TT" else 0
        self.left = ["on", "off", "openL"]
        self.right = ["openR", "on", "off"] if kind == "TT" else ["on", "off", "openR"]

        def label(i, j):
            return (int(i == 1), int(j == (2 if kind == "TT" else 1)), i == 3, j >= (1 if kind == "TT" else 3))

        self.label = label
        self.sizes = {(i, j): eng.sector_size(label(i, j)) for i in range(4) for j in range(4)}
        self.u8_blocks = {}
        self.f64_cache = {False: {}, True: {}}
        if not sparse_2d and not lazy_u8:
            keys_2d = [
                (1, 1, 0, 0), (2, 1, 0, 0), (1, 1, 1, 0),
                (1, 2, 0, 0), (2, 2, 0, 0), (1, 2, 1, 0),
                (1, 1, 0, 1), (2, 1, 0, 1), (1, 1, 1, 1),
            ]
            built = {}
            for i, j, a, b in keys_2d:
                if self.sizes[i, j] * self.sizes[i + a, j + b] > max_dense_elems:
                    continue
                li = label(i, j)
                lo = label(i + a, j + b)
                key = (self.n_open, li[0], li[1], lo[0], lo[1], self.left[i] if a else "none", self.right[j] if b else "none")
                if key not in built:
                    built[key] = build_block_u8(eng, *key)
                self.u8_blocks[i, j, a, b] = built[key]
        self._boundary = {}
        self._static = {}

    def _get_f64(self, key, up, allow_cache=True):
        if self.sparse_2d:
            return None
        i, j, a, b = key
        if self.sizes[i, j] * self.sizes[i + a, j + b] > self.max_dense_elems:
            return None
        cache = self.f64_cache[up]
        if key in cache:
            return cache[key]
        if key in self.u8_blocks:
            u8 = self.u8_blocks[key]
        else:
            li = self.label(i, j)
            lo = self.label(i + a, j + b)
            u8 = build_block_u8(
                self.eng, self.n_open, li[0], li[1], lo[0], lo[1],
                self.left[i] if a else "none", self.right[j] if b else "none"
            )
        M = (self.lut_hi if up else self.lut_lo)[u8]
        if allow_cache and self.cache_f64 and M.size <= 16_000_000:
            cache[key] = M
        return M

    def _apply_2d(self, key, X_rows, z_b, up, trans=False, M_f64=None):
        if M_f64 is not None:
            mm = mm_hi if up else mm_lo
            return mm(X_rows, M_f64 if trans else M_f64.T)
        i, j, a, b = key
        return self._op_2d_sparse(i, j, a, b, X_rows, z_b, up, trans=trans)

    def _apply_2d_batched(self, key, arr_3d, z_b, up, trans=False, M_f64=None, blk=8):
        """Apply 2D block over axis 2 of a (n_outer, n_inner, n_state) array in outer chunks."""
        n_out, n_in, n_st = arr_3d.shape
        i, j, a, b = key
        out_st = self.sizes[i, j] if trans else self.sizes[i + a, j + b]
        res = np.empty((n_out, n_in, out_st), dtype=np.float64)
        step = 1 if M_f64 is None else blk
        k = 0
        while k < n_out:
            cnt = min(step, n_out - k)
            flat = arr_3d[k : k + cnt].reshape(cnt * n_in, n_st)
            res[k : k + cnt] = self._apply_2d(key, flat, z_b, up, trans=trans, M_f64=M_f64).reshape(cnt, n_in, out_st)
            k += cnt
        return res

    def _op_1d(self, i, j, a, b, x, z_b, up, trans=False):
        return apply_row_rig(
            self.eng,
            x,
            self.label(i, j),
            self.label(i + a, j + b),
            self.left[i] if a else "none",
            self.right[j] if b else "none",
            z_b,
            up,
            transpose=trans,
        )

    def _op_2d_sparse(self, i, j, a, b, X_rows, z_b, up, trans=False):
        res = apply_row_rig(
            self.eng,
            np.ascontiguousarray(X_rows.T),
            self.label(i, j),
            self.label(i + a, j + b),
            self.left[i] if a else "none",
            self.right[j] if b else "none",
            z_b,
            up,
            transpose=trans,
        )
        return np.ascontiguousarray(res.T)

    def _get_boundary(self, up):
        if up in self._boundary:
            return self._boundary[up]
        G = self.G
        z_b = self.z_hi if up else self.z_lo
        e0 = np.zeros(self.sizes[0, 0], dtype=np.float64)
        e0[0] = 1.0
        e3 = np.zeros(self.sizes[3, 3], dtype=np.float64)
        e3[0] = 1.0
        start = geom_1d_rig(self.eng, self.label(0, 0), e0, 80, z_b, up, trans=False, suppress_empty=True)
        finish = geom_1d_rig(self.eng, self.label(3, 3), e3, 80, z_b, up, trans=True, suppress_empty=True)
        from_left = np.zeros((G, self.sizes[1, 0]), dtype=np.float64)
        from_right = np.zeros((G, self.sizes[2, 3]), dtype=np.float64)
        from_left[0] = self._op_1d(0, 0, 1, 0, start, z_b, up, trans=False)
        from_right[0] = self._op_1d(2, 3, 1, 0, finish, z_b, up, trans=True)
        for k in range(1, G):
            from_left[k] = self._op_1d(1, 0, 0, 0, from_left[k - 1], z_b, up, trans=False)
            from_right[k] = self._op_1d(2, 3, 0, 0, from_right[k - 1], z_b, up, trans=True)
        low = self._op_2d_sparse(1, 0, 1, 0, from_left, z_b, up, trans=False)
        high = self._op_2d_sparse(1, 3, 1, 0, from_right, z_b, up, trans=True)
        fl_1011 = self._op_2d_sparse(1, 0, 1, 1, from_left, z_b, up, trans=False)
        self._boundary[up] = (start, finish, from_left, from_right, low, high, fl_1011)
        return self._boundary[up]

    def _compute_fwd_static(self, start, from_left, z_b, up):
        G = self.G
        a_v0 = self._op_1d(0, 0, 0, 1, start, z_b, up, trans=False)
        d_v0 = np.empty((G, self.sizes[1, 1]), dtype=np.float64)
        d_v0[0] = self._op_1d(0, 0, 1, 1, start, z_b, up, trans=False)
        d_v0[1:] = self._op_2d_sparse(1, 0, 0, 1, from_left[:-1], z_b, up, trans=False)

        M1100 = self._get_f64((1, 1, 0, 0), up, allow_cache=False)
        a_fwd = np.empty((G, self.sizes[0, 1]), dtype=np.float64)
        d_fwd = np.empty((G, G, self.sizes[1, 1]), dtype=np.float64)
        U_a = np.empty((G, self.sizes[0, 2]), dtype=np.float64)
        a_cur, d_cur = a_v0, d_v0
        for k1 in range(G):
            a_fwd[k1] = a_cur
            d_fwd[k1] = d_cur
            U_a[k1] = self._op_1d(0, 1, 0, 1, a_cur, z_b, up, trans=False)
            if k1 + 1 < G:
                a_nxt = self._op_1d(0, 1, 0, 0, a_cur, z_b, up, trans=False)
                d_nxt = np.empty((G, self.sizes[1, 1]), dtype=np.float64)
                d_nxt[0] = self._op_1d(0, 1, 1, 0, a_cur, z_b, up, trans=False)
                d_nxt[1:] = self._apply_2d((1, 1, 0, 0), d_cur[:-1], z_b, up, False, M1100)
                a_cur, d_cur = a_nxt, d_nxt
        del M1100
        return a_fwd, d_fwd, U_a

    def _compute_bwd_static(self, finish, from_right, z_b, up):
        G = self.G
        e_w0 = np.empty((G, self.sizes[2, 2]), dtype=np.float64)
        e_w0[0] = self._op_1d(2, 2, 1, 1, finish, z_b, up, trans=True)
        e_w0[1:] = self._op_2d_sparse(2, 2, 0, 1, from_right[:-1], z_b, up, trans=True)
        f_w0 = self._op_1d(3, 2, 0, 1, finish, z_b, up, trans=True)

        M2200 = self._get_f64((2, 2, 0, 0), up, allow_cache=False)
        e_V = np.empty((G, G, self.sizes[2, 2]), dtype=np.float64)
        f_V = np.empty((G, self.sizes[3, 2]), dtype=np.float64)
        e_cur, f_cur = e_w0, f_w0
        for k2 in range(G):
            e_V[k2] = e_cur
            f_V[k2] = f_cur
            if k2 + 1 < G:
                e_nxt = np.empty((G, self.sizes[2, 2]), dtype=np.float64)
                e_nxt[0] = self._op_1d(2, 2, 1, 0, f_cur, z_b, up, trans=True)
                e_nxt[1:] = self._apply_2d((2, 2, 0, 0), e_cur[:-1], z_b, up, True, M2200)
                f_nxt = self._op_1d(3, 2, 0, 0, f_cur, z_b, up, trans=True)
                e_cur, f_cur = e_nxt, f_nxt
        del M2200
        return e_V, f_V

    def _get_static(self, up):
        if up in self._static:
            return self._static[up]
        G = self.G
        z_b = self.z_hi if up else self.z_lo
        start, finish, from_left, from_right, _, _, _ = self._get_boundary(up)
        a_fwd, d_fwd, U_a = self._compute_fwd_static(start, from_left, z_b, up)

        M1110 = self._get_f64((1, 1, 1, 0), up, allow_cache=False)
        D_1110 = self._apply_2d_batched((1, 1, 1, 0), d_fwd, z_b, up, False, M1110)
        del M1110

        M1111 = self._get_f64((1, 1, 1, 1), up, allow_cache=False)
        D_1111 = self._apply_2d_batched((1, 1, 1, 1), d_fwd, z_b, up, False, M1111)
        del M1111

        e_V, f_V = self._compute_bwd_static(finish, from_right, z_b, up)

        if self.sizes[1, 2] <= 2000:
            M1101 = self._get_f64((1, 1, 0, 1), up, allow_cache=False)
            U_s = np.empty((G, G, self.sizes[1, 2]), dtype=np.float64)
            for k1 in range(G):
                U_s[k1, 0] = self._op_1d(0, 1, 1, 1, a_fwd[k1], z_b, up, trans=False)
            U_s[:, 1:, :] = self._apply_2d_batched((1, 1, 0, 1), d_fwd[:, :-1, :], z_b, up, False, M1101)
            del M1101, a_fwd, d_fwd
            pack = (U_a, D_1110, D_1111, e_V, f_V, U_s.reshape(G, -1), None, None)
        else:
            pack = (U_a, D_1110, D_1111, e_V, f_V, None, a_fwd, d_fwd)
        self._static[up] = pack
        return pack

    def apply(self, X, up=False):
        G = self.G
        mm = mm_hi if up else mm_lo
        add = add_hi if up else add_lo
        z_b = self.z_hi if up else self.z_lo
        start, finish, from_left, from_right, low, high, fl_1011 = self._get_boundary(up)

        L = mm(X.T, low)
        H = mm(X, high)
        for k in range(G - 2, -1, -1):
            L[k] = add(L[k], self._op_1d(2, 0, 0, 0, L[k + 1], z_b, up, trans=False))
            H[k] = add(H[k], self._op_1d(1, 3, 0, 0, H[k + 1], z_b, up, trans=True))

        post = geom_1d_rig(
            self.eng, self.label(3, 0), self._op_1d(2, 0, 1, 0, L[0], z_b, up, trans=False), 100, z_b, up, trans=False
        )
        pre = geom_1d_rig(
            self.eng, self.label(0, 3), self._op_1d(0, 3, 1, 0, H[0], z_b, up, trans=True), 100, z_b, up, trans=True
        )

        # X-dependent initial boundary steps
        e_v0 = mm(X.T, fl_1011)
        e_v0[:-1] = add(e_v0[:-1], self._op_2d_sparse(2, 0, 0, 1, L[1:], z_b, up, trans=False))
        f_v0 = add(
            self._op_1d(3, 0, 0, 1, post, z_b, up, trans=False),
            self._op_1d(2, 0, 1, 1, L[0], z_b, up, trans=False),
        )
        a_w0 = add(
            self._op_1d(0, 2, 0, 1, pre, z_b, up, trans=True),
            self._op_1d(0, 2, 1, 1, H[0], z_b, up, trans=True),
        )
        d_w0 = self._op_2d_sparse(1, 2, 1, 1, mm(X, from_right), z_b, up, trans=True)
        d_w0[:-1] = add(d_w0[:-1], self._op_2d_sparse(1, 2, 0, 1, H[1:], z_b, up, trans=True))
        del L, H, post, pre

        if self.cache_static:
            U_a, D_1110, D_1111, e_V, f_V, U_s_2d, a_fwd, d_fwd = self._get_static(up)
            # Stage 1d: only X-dependent e_cur, f_cur, U_t, U_u
            M2100 = self._get_f64((2, 1, 0, 0), up)
            M2101 = self._get_f64((2, 1, 0, 1), up)
            U_t = np.empty((G, G, self.sizes[2, 2]), dtype=np.float64)
            U_u = np.empty((G, self.sizes[3, 2]), dtype=np.float64)
            e_cur, f_cur = e_v0, f_v0
            for k1 in range(G):
                t = mm(X.T, D_1111[k1])
                t[:-1] = add(t[:-1], self._apply_2d((2, 1, 0, 1), e_cur[1:], z_b, up, False, M2101))
                U_t[k1] = t
                U_u[k1] = add(
                    self._op_1d(3, 1, 0, 1, f_cur, z_b, up, trans=False),
                    self._op_1d(2, 1, 1, 1, e_cur[0], z_b, up, trans=False),
                )
                if k1 + 1 < G:
                    e_nxt = mm(X.T, D_1110[k1])
                    e_nxt[:-1] = add(e_nxt[:-1], self._apply_2d((2, 1, 0, 0), e_cur[1:], z_b, up, False, M2100))
                    f_nxt = add(
                        self._op_1d(3, 1, 0, 0, f_cur, z_b, up, trans=False),
                        self._op_1d(2, 1, 1, 0, e_cur[0], z_b, up, trans=False),
                    )
                    e_cur, f_cur = e_nxt, f_nxt
            del M2100, M2101, e_cur, f_cur
        else:
            # Low-memory sequential single-block mode (u = 10): at most one large dense block live per stage
            a_fwd, d_fwd, U_a = self._compute_fwd_static(start, from_left, z_b, up)
            U_s_2d = None

            M1110 = self._get_f64((1, 1, 1, 0), up, allow_cache=False)
            e_add = np.empty((G - 1, G, self.sizes[2, 1]), dtype=np.float64)
            blk = 1 if M1110 is None else 8
            k = 0
            while k < G - 1:
                cnt = min(blk, G - 1 - k)
                flat = d_fwd[k : k + cnt].reshape(cnt * G, self.sizes[1, 1])
                d10 = self._apply_2d((1, 1, 1, 0), flat, z_b, up, False, M1110).reshape(cnt, G, self.sizes[2, 1])
                for bi in range(cnt):
                    e_add[k + bi] = mm(X.T, d10[bi])
                k += cnt
            del M1110

            M1111 = self._get_f64((1, 1, 1, 1), up, allow_cache=False)
            U_t = np.empty((G, G, self.sizes[2, 2]), dtype=np.float64)
            blk = 1 if M1111 is None else 8
            k = 0
            while k < G:
                cnt = min(blk, G - k)
                flat = d_fwd[k : k + cnt].reshape(cnt * G, self.sizes[1, 1])
                d11 = self._apply_2d((1, 1, 1, 1), flat, z_b, up, False, M1111).reshape(cnt, G, self.sizes[2, 2])
                for bi in range(cnt):
                    U_t[k + bi] = mm(X.T, d11[bi])
                k += cnt
            del M1111

            M2100 = self._get_f64((2, 1, 0, 0), up, allow_cache=False)
            M2101 = self._get_f64((2, 1, 0, 1), up, allow_cache=False)
            U_u = np.empty((G, self.sizes[3, 2]), dtype=np.float64)
            e_cur, f_cur = e_v0, f_v0
            for k1 in range(G):
                U_t[k1, :-1] = add(U_t[k1, :-1], self._apply_2d((2, 1, 0, 1), e_cur[1:], z_b, up, False, M2101))
                U_u[k1] = add(
                    self._op_1d(3, 1, 0, 1, f_cur, z_b, up, trans=False),
                    self._op_1d(2, 1, 1, 1, e_cur[0], z_b, up, trans=False),
                )
                if k1 + 1 < G:
                    e_nxt = e_add[k1]
                    e_nxt[:-1] = add(e_nxt[:-1], self._apply_2d((2, 1, 0, 0), e_cur[1:], z_b, up, False, M2100))
                    f_nxt = add(
                        self._op_1d(3, 1, 0, 0, f_cur, z_b, up, trans=False),
                        self._op_1d(2, 1, 1, 0, e_cur[0], z_b, up, trans=False),
                    )
                    e_cur, f_cur = e_nxt, f_nxt
            del M2100, M2101, e_add, e_cur, f_cur

            e_V, f_V = self._compute_bwd_static(finish, from_right, z_b, up)

        # Stage 2 accumulation: U_t @ e_V.T + U_u @ f_V.T
        out = add(mm(U_t.reshape(G, -1), e_V.reshape(G, -1).T), mm(U_u, f_V.T))
        del U_t, U_u
        if not self.cache_static:
            del f_V

        # Stage 3a: Batched backward d_V[1:] = (X @ e_V[:-1]) @ M1210
        M1210 = self._get_f64((1, 2, 1, 0), up)
        d_V = np.empty((G, G, self.sizes[1, 2]), dtype=np.float64)
        blk = 1 if M1210 is None else 8
        k2 = 0
        while k2 < G - 1:
            cnt = min(blk, G - 1 - k2)
            xe = np.empty((cnt, G, self.sizes[2, 2]), dtype=np.float64)
            for bi in range(cnt):
                xe[bi] = mm(X, e_V[k2 + bi])
            d_V[k2 + 1 : k2 + 1 + cnt] = self._apply_2d(
                (1, 2, 1, 0), xe.reshape(cnt * G, self.sizes[2, 2]), z_b, up, True, M1210
            ).reshape(cnt, G, self.sizes[1, 2])
            k2 += cnt
        del M1210
        if not self.cache_static:
            del e_V

        # Stage 3b: Backward d_V, a_V recurrence
        M1200 = self._get_f64((1, 2, 0, 0), up)
        a_V = np.empty((G, self.sizes[0, 2]), dtype=np.float64)
        d_V[0] = d_w0
        a_cur = a_w0
        for k2 in range(G):
            a_V[k2] = a_cur
            if k2 + 1 < G:
                a_cur = add(
                    self._op_1d(0, 2, 0, 0, a_cur, z_b, up, trans=True),
                    self._op_1d(0, 2, 1, 0, d_V[k2, 0], z_b, up, trans=True),
                )
                d_V[k2 + 1, :-1] = add(
                    d_V[k2 + 1, :-1],
                    self._apply_2d((1, 2, 0, 0), d_V[k2, 1:], z_b, up, True, M1200),
                )
        del M1200, a_cur

        out = add(out, mm(U_a, a_V.T))
        del a_V
        if not self.cache_static:
            del U_a

        # Stage 4: U_s @ d_V.T
        d_V_2d = d_V.reshape(G, -1)
        if U_s_2d is not None:
            out = add(out, mm(U_s_2d, d_V_2d.T))
            del d_V, d_V_2d
        else:
            M1101 = self._get_f64((1, 1, 0, 1), up, allow_cache=False)
            blk_rows = 1 if M1101 is None else 8
            U_s_blk = np.empty((blk_rows, G, self.sizes[1, 2]), dtype=np.float64)
            k1 = 0
            while k1 < G:
                b_cnt = min(blk_rows, G - k1)
                for bi in range(b_cnt):
                    U_s_blk[bi, 0] = self._op_1d(0, 1, 1, 1, a_fwd[k1 + bi], z_b, up, trans=False)
                flat = d_fwd[k1 : k1 + b_cnt, :-1, :].reshape(b_cnt * (G - 1), self.sizes[1, 1])
                U_s_blk[:b_cnt, 1:, :] = self._apply_2d(
                    (1, 1, 0, 1), flat, z_b, up, False, M1101
                ).reshape(b_cnt, G - 1, self.sizes[1, 2])
                out[k1 : k1 + b_cnt] = add(out[k1 : k1 + b_cnt], mm(U_s_blk[:b_cnt].reshape(b_cnt, -1), d_V_2d.T))
                k1 += b_cnt
            del M1101, d_V, d_V_2d, U_s_blk
            if not self.cache_static:
                del a_fwd, d_fwd
        return out


def refill(P_lo, A_hi, glue, X):
    """Exact Fraction verification of the conditional left-column exterior refill bound
    E >= t * (347/1024) * R_10 whenever T >= t * (99/100) * X (0 < t <= 1) at G_MAX = 56."""
    z = Fraction(P_NUM, Q_DEN)
    test_z = Fraction(5, 12)
    lam_floor = Fraction(99, 100)
    assert z < test_z and G_MAX == 56
    m = {}
    for w in range(1, W_MAX + 1):
        if 2 <= w <= 7:
            _, _, _, high, _ = solve_bw_and_3port_certified(
                w, G_MAX, test_z.numerator, test_z.denominator, True, *glue,
                need_A_lo=False, need_A_hi=True)
        for a in (1, 2):
            if w == 1:
                far = z ** (a + 2) * (1 + z - z**G_MAX) / (1 - z)
            elif w <= 7:
                far = Fraction(P_lo[w][a - 1, -1]) - (z / test_z) ** G_MAX * Fraction(high[a - 1, -1])
            else:
                far = Fraction(0)
            m[a, w] = [Fraction(p) for p in P_lo[w][a - 1]] + [max(Fraction(0), far)]

    def bundle(a, start=1):
        res = [sum(m[a, w][b] for w in range(start, W_MAX + 1)) for b in range(G_MAX + 1)]
        for b in range(G_MAX):
            res[b] += lam_floor * Fraction(X[a - 1, b])
        return res

    # Under T >= t * lam_floor * X (0 < t <= 1), every finite+tail template satisfies
    # P_lo + T >= P_lo + t * lam_floor * X >= t * (P_lo + lam_floor * X).
    old = [Fraction(p) for p in A_hi[1][0]] + [z**3 * (1 + z) / (1 - z)]
    mass = bundle(1, 2)
    replace = min(v / h for v, h in zip(mass, old))
    unit, double = bundle(1), bundle(2)
    u = min(unit)

    def folded(first):
        return sum(
            z ** (b + 1) * (
                sum(Fraction(P_lo[w][a - 1, b - 1]) for w in range(1, W_MAX + 1))
                + lam_floor * Fraction(X[a - 1, b - 1])
            )
            for a in range(first, 17)
            for b in range(1, 7)
        )

    exposed = [v + z * f for v, f in zip(unit, double)]
    gains = (
        replace,
        3 * u,
        2 * u + min(double) / z,
        u + min(exposed[2:]) + folded(1) / (1 + z),
        2 * min(exposed[0] + folded(3), min(exposed[1:])),
    )
    log("  conditional gains by type " + " ".join(f"{float(t):.9g}" for t in gains))
    assert min(gains) > Fraction(347, 1024)
    return 347 / 1024  # exact binary64 dyadic


def close_five(rlast, P_lo, trial, scale):
    """Multi-column 5-strand excursions on R_10 (no selected cut in [5..15]).
    Deletes one eligible vertical edge {e, e+1} in column 15 (guaranteed for gaps a, b <= G_MAX - 2),
    carries the two detour strands straight across k = 1..8 five-crossing columns while evolving
    the three path strands via factored monotone non-colliding column transfers Q_j (for each of
    the four possible forbidden intervals j in {0, 1, 2, 3}), and either attaches a complementary
    half at the first selected cut 15 + k or terminates in column 15 + k with vertical right-
    terminal walks."""
    assert G_MAX == 56 and rlast.shape == (G_MAX, G_MAX)
    z = Fraction(P_NUM, Q_DEN)
    G = G_MAX
    l_f = float(scale)
    while Fraction(l_f) > scale:
        l_f = float(np.nextafter(l_f, 0.0))
    assert Fraction(l_f) <= scale

    # Right top table transposed for bottom orientation: Y_bot(A, B) = sum_{i=1}^{15} P_i(B, A) + T(B, A).
    right = scalar_mul_lo(l_f, trial)
    for i in range(1, W_MAX + 1):
        right = add_lo(right, P_lo[i])
    right = np.ascontiguousarray(right.T)

    # Exact Fraction-verified lower lookup table lut[1 + e] <= z^e
    lut = exact_z_pows(P_NUM, Q_DEN, 2 * G + 6)[0]

    # Precompute factored 1-column matrices (zv, U_v, W_v^T) for each forbidden slot j in {0,1,2,3}
    # Q_j(F) = sum_v z^(5+|v|) * U_v @ (F @ W_v^T)
    def build_Q_factors(j):
        factors = []
        v_lo = 0 if j == 1 else -(G - 1)
        v_hi = 0 if j == 2 else (G - 1)
        for v in range(v_lo, v_hi + 1):
            W = np.zeros((G, G), dtype=np.float64)
            any_w = False
            mv = 0 if v < 0 else v
            for b in range(1, G + 1):
                if mv >= b:
                    continue
                for B in range(1, G + 1):
                    w_val = B - b + v
                    if (j == 2 and w_val < 0) or (j == 3 and w_val > 0):
                        continue
                    if mv >= b + (w_val if w_val < 0 else 0):
                        continue
                    W[b - 1, B - 1] = lut[1 + abs(w_val)]
                    any_w = True
            if not any_w:
                continue
            U = np.zeros((G, G), dtype=np.float64)
            any_u = False
            mnv = v if v < 0 else 0
            for a in range(1, G + 1):
                if a + mnv <= 0:
                    continue
                for A in range(1, G + 1):
                    u_val = a + v - A
                    if (j == 0 and u_val < 0) or (j == 1 and u_val > 0):
                        continue
                    if (u_val if u_val > 0 else 0) >= a + mnv:
                        continue
                    U[a - 1, A - 1] = lut[1 + abs(u_val)]
                    any_u = True
            if not any_u:
                continue
            factors.append((float(lut[1 + 5 + abs(v)]), U, np.ascontiguousarray(W.T)))
        return factors

    def apply_Q_lo(factors, F):
        out = np.zeros((G, G), dtype=np.float64)
        for zv, U_v, Wt_v in factors:
            prod = mm_lo(U_v, mm_lo(F, Wt_v))
            out = add_lo(out, scalar_mul_lo(zv, prod))
        return out

    # Exact Fraction-certified 1-column termination table term_j (for one orientation; factor 2 at end)
    def build_term_lo(j):
        T_mat = np.zeros((G, G), dtype=np.float64)
        if j == 2:
            return T_mat
        for a in range(1, G + 1):
            if j == 0:
                y1_sum = z * (1 - z**a) / (1 - z)
            elif j == 1:
                y1_sum = z / (1 - z)
            else:
                y1_sum = z * (1 + z - z**a) / (1 - z)
            for b in range(1, G + 1):
                amb = Fraction(1, 2) if b == 1 else Fraction(1, 1)
                val = amb * (z ** (b + 3)) * y1_sum
                fl = float(val)
                while Fraction(fl) > val:
                    fl = float(np.nextafter(fl, 0.0))
                assert Fraction(fl) <= val
                T_mat[a - 1, b - 1] = fl
        return T_mat

    V_slots = []
    K5 = 8
    for j in range(4):
        factors = build_Q_factors(j)
        term_j = build_term_lo(j)
        cur = add_lo(apply_Q_lo(factors, right), term_j)
        tot = cur.copy()
        for _ in range(1, K5):
            cur = apply_Q_lo(factors, cur)
            tot = add_lo(tot, cur)
        V_slots.append(tot)

    # Minimum over feasible forbidden slots j for gaps a, b <= G - 2
    lim = G - 2
    a_col = np.arange(1, lim + 1)[:, None]
    b_row = np.arange(1, lim + 1)[None, :]
    v0 = V_slots[0][:lim, :lim]
    v1 = np.where(a_col <= 2, np.inf, V_slots[1][:lim, :lim])
    v2 = np.where(b_row <= 2, np.inf, V_slots[2][:lim, :lim])
    v3 = V_slots[3][:lim, :lim]
    bound = np.minimum(np.minimum(v0, v3), np.minimum(v1, v2))
    assert np.all(np.isfinite(bound)) and float(np.min(bound)) > 0.0
    addon = 2 * Fraction(dot_prod_lo(rlast[:lim, :lim], bound))
    log(f"  five-strand multi-column addon (K5={K5}) = {float(addon):.12g}")
    return addon


def certify_tail(A_lo, A_hi, P_lo, P_hi, S_small_lo, X, gain):
    """Return certified exact Fraction lower bound on total irreducible bridge mass."""
    assert G_MAX == 56 and W_MAX == 15 and K_MAX == 10 and C_CUT == 5 and H_CUT == 15
    assert X.shape == (G_MAX, G_MAX) and np.isfinite(X).all() and np.min(X) > 0 and X.max() < 1
    t0 = time.monotonic()
    z_lo, z_hi = z_interval(P_NUM, Q_DEN)
    zero = np.zeros_like(X)

    def apply_J_pair(tt, tb, u, x, up):
        assert np.min(x) >= 0 and np.isfinite(x).all()
        if not x.any():
            return zero
        value = (add_hi if up else add_lo)(tt.apply(x, up=up), tb.apply(x, up=up).T)
        if up:
            ps, aa, dot, times, plus, minus = P_lo, A_lo, dot_prod_lo, scalar_mul_lo, add_lo, sub_hi
        else:
            ps, aa, dot, times, plus, minus = P_hi, A_hi, dot_prod_hi, scalar_mul_hi, add_hi, sub_lo
        bad = zero
        for k in range(1, u):
            bad = plus(bad, times(2.0 * dot(ps[k].T, x), aa[u - k]))
        result = minus(value, bad)
        assert np.isfinite(result).all() and np.min(result) >= 0
        return result

    # Precompute nonnegative U[1..K] for H = 15 tail T = sum_{w >= 16} P_w
    U = {}
    v = X
    for u in range(1, K_MAX + 1):
        v = add_lo(v, P_lo[H_CUT + 1 - u])
        U[u] = v

    # Compute the ONLY two u = K_MAX = 10 calls first in low-memory sparse_2d mode, then free immediately!
    lutK_lo, lutK_hi = exact_z_pows(P_NUM, Q_DEN, K_MAX + 2)
    engK = FastB33Engine(K_MAX)
    ttK = TriangularB33Strip(
        engK, "TT", G_MAX, lutK_lo, lutK_hi, z_lo, z_hi,
        cache_f64=False, sparse_2d=True, cache_static=False
    )
    tbK = TriangularB33Strip(
        engK, "TB", G_MAX, lutK_lo, lutK_hi, z_lo, z_hi,
        cache_f64=False, sparse_2d=True, cache_static=False
    )
    jK_rh0_hi = apply_J_pair(ttK, tbK, K_MAX, P_hi[C_CUT], True)
    jK_UK_lo = apply_J_pair(ttK, tbK, K_MAX, U[K_MAX], False)
    del ttK, tbK, engK
    gc.collect()
    log(f"  completed u={K_MAX} (2 sparse_2d calls) in {time.monotonic() - t0:.2f}s, peak RSS {peak_rss_str()}")

    # Build u = 1..K_MAX-1 (= 1..9) engines with X-independent static-table caching
    # (u=9 TT uses sparse_2d for faster single-core throughput and lower memory)
    t_b = time.monotonic()
    strips = {}
    for u in range(1, K_MAX):
        lut_lo, lut_hi = exact_z_pows(P_NUM, Q_DEN, u + 2)
        eng = FastB33Engine(u)
        strips[u] = (
            TriangularB33Strip(eng, "TT", G_MAX, lut_lo, lut_hi, z_lo, z_hi, cache_f64=(u < 9), sparse_2d=(u == 9), cache_static=True),
            TriangularB33Strip(eng, "TB", G_MAX, lut_lo, lut_hi, z_lo, z_hi, cache_f64=(u < 9), sparse_2d=False, cache_static=True),
        )
    log(f"  built B33 engines u=1..{K_MAX - 1} in {time.monotonic() - t_b:.2f}s")

    def J(u, x, up):
        tt, tb = strips[u]
        return apply_J_pair(tt, tb, u, x, up)

    def signed_J(u, x, up):
        pos = J(u, np.maximum(0.0, x), up)
        if np.min(x) >= 0.0:
            return pos
        neg = J(u, np.maximum(0.0, -x), not up)
        return np.nextafter(pos - neg, np.inf if up else -np.inf)

    # First selected 3-port cut in [C_CUT .. W_MAX] = [5 .. 15]
    rl = []
    rh = []
    for j in range(K_MAX + 1):
        lo = P_lo[C_CUT + j]
        hi = P_hi[C_CUT + j] if j < K_MAX else None
        for i in range(j):
            u_step = j - i
            if u_step == K_MAX:
                assert j == K_MAX and i == 0
                lo = sub_lo(lo, jK_rh0_hi)
            else:
                lo = sub_lo(lo, J(u_step, rh[i], True))
                if j < K_MAX:
                    hi = sub_hi(hi, J(u_step, rl[i], False))
        rl.append(lo)
        if j < K_MAX:
            assert np.all(lo <= hi)
            rh.append(hi)
    log(f"  first-cut lower mass at width {W_MAX} = {rl[K_MAX].sum():.10f}, elapsed {time.monotonic() - t0:.2f}s")

    # Descending triangular sweep for y <= C + gain * R_10 + F(X) = sum_{u=1}^{10} F_u(U[u]) + gain * R_10
    dl = {}
    dh = {}
    extra = scalar_mul_lo(gain, rl[K_MAX])
    y = add_lo(jK_UK_lo, extra)
    dl[K_MAX] = dh[K_MAX] = U[K_MAX]
    for j in range(K_MAX - 1, 0, -1):
        lo = hi = U[j]
        for k in range(j + 1, K_MAX + 1):
            lo = np.nextafter(lo - signed_J(k - j, dh[k], True), -np.inf)
            hi = np.nextafter(hi - signed_J(k - j, dl[k], False), np.inf)
        assert np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo <= hi)
        dl[j] = lo
        dh[j] = hi
        y = np.nextafter(y + signed_J(j, lo, False), -np.inf)
    assert np.isfinite(y).all()

    # Lower bound on C + gain * R_10 in the finite comparison
    source = add_lo(extra, J(1, P_lo[H_CUT], False))
    assert np.isfinite(source).all() and np.min(source) > 0.0
    scale = Fraction(1)
    for idx in np.flatnonzero(y <= X):
        a, c, b = map(Fraction, (X.flat[idx], y.flat[idx], source.flat[idx]))
        if b <= 0:
            raise ArithmeticError("missing strict comparison source")
        scale = min(scale, b / (b + a - c))
    scale *= Fraction((1 << 32) - 1, 1 << 32)
    assert Fraction(99, 100) <= scale < 1
    for a, c, b in zip(X.flat, y.flat, source.flat):
        assert (1 - scale) * Fraction(b) + scale * Fraction(c) > scale * Fraction(a)
    log(f"  checked all {G_MAX**2} strict rational subsolution inequalities")
    log(f"  minimum relative excess {float(np.min(y / X) - 1):.12g}, certified scale {float(scale):.12g}")

    # Free strip engines before close_five
    del strips, dl, dh, U
    gc.collect()

    # Disjoint join at first selected cut in [5..15] for complete bridges of width >= 16
    def pair(a, b):
        return 2 * Fraction(dot_prod_lo(a, b.T))

    base = S_small_lo
    tail = Fraction(0)
    for j, r in enumerate(rl):
        for i in range(W_MAX + 1 - C_CUT - j, H_CUT + 1):
            base += pair(r, P_lo[i])
        tail += pair(r, X)
    addon = close_five(rl[K_MAX], P_lo, X, scale)
    result = base + scale * tail + addon
    log(f"  short part {float(base):.12g}, long part {float(scale * tail):.12g}, total Part 2 {time.monotonic() - t0:.2f}s")
    log(f"  mass floor in units of 1e-12 = {result * 10**12 // 1}")
    return result


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain all verification assertions")
    assert np.finfo(np.float64).eps == 2 * EPS_U and np.nextafter(0.0, 1.0) > 0
    t_start = time.time()
    log(
        f"=== Square-Lattice SAW Certified Lower Bound: z = {P_NUM}/{Q_DEN} "
        f"(mu_lo = {Q_DEN / P_NUM:.6f}), W={W_MAX}, K={K_MAX}, C={C_CUT}, H={H_CUT}, G={G_MAX} ==="
    )

    G1, P1, G0, P0, G2, P2_v2, P2_v0 = build_all_gluing_matrices(W_MAX // 2)
    log(f"[Init] Built exact Catalan gluing matrices ({time.time() - t_start:.2f}s)")

    B_lo, B_hi = {}, {}
    A_lo, A_hi = {}, {}
    I_lo_f, I_hi_f = {}, {}
    P_lo, P_hi = {}, {}

    for w in range(1, W_MAX + 1):
        need_hi = w < W_MAX
        bl, bh, al, ah, dt = solve_bw_and_3port_certified(
            w, G_MAX, P_NUM, Q_DEN, need_hi, G1, P1, G0, P0, G2, P2_v2, P2_v0, need_A_lo=True, need_A_hi=need_hi
        )
        B_lo[w] = Fraction(bl)
        if need_hi:
            B_hi[w] = Fraction(bh)
            assert B_lo[w] <= B_hi[w], f"Inverted B enclosure at w={w}"
        A_lo[w] = al
        if need_hi:
            A_hi[w] = ah
            assert np.all(al <= ah), f"Inverted A enclosure at w={w}"

        if need_hi:
            il = B_lo[w] - sum(I_hi_f[k] * B_hi[w - k] for k in range(1, w))
            if il < 0:
                il = Fraction(0, 1)
            ih = B_hi[w] - sum(I_lo_f[k] * B_lo[w - k] for k in range(1, w))
            assert il <= ih
            I_lo_f[w] = il
            I_hi_f[w] = ih

        sub_hi_mat = np.zeros((G_MAX, G_MAX), dtype=np.float64)
        for k in range(1, w):
            ih_f = float(I_hi_f[k])
            while Fraction(ih_f) < I_hi_f[k]:
                ih_f = float(np.nextafter(ih_f, np.inf))
            sub_hi_mat = add_hi(sub_hi_mat, scalar_mul_hi(ih_f, A_hi[w - k]))
        P_lo[w] = sub_lo(A_lo[w], sub_hi_mat)

        if need_hi:
            sub_lo_mat = np.zeros((G_MAX, G_MAX), dtype=np.float64)
            for k in range(1, w):
                il_f = float(I_lo_f[k])
                while Fraction(il_f) > I_lo_f[k]:
                    il_f = float(np.nextafter(il_f, 0.0))
                sub_lo_mat = add_lo(sub_lo_mat, scalar_mul_lo(il_f, A_lo[w - k]))
            P_hi[w] = sub_hi(A_hi[w], sub_lo_mat)
            assert np.all(P_lo[w] <= P_hi[w])

        gap_b = float(B_hi[w] - B_lo[w]) if need_hi else 0.0
        log(f"  [w={w:2d}] ({dt:6.2f}s) B_lo={float(B_lo[w]):.9f} (gap={gap_b:.2e}), sum(P_lo)={np.sum(P_lo[w]):.6f}")
        gc.collect()

    del G1, P1, G0, P0, G2, P2_v2, P2_v0
    gc.collect()

    # Exact closed-form cross-check on I_1 and I_2, plus exact Fraction q-multiplier sum S_small
    z = Fraction(P_NUM, Q_DEN)
    width_one = z * (1 + z) / (1 - z)
    assert I_lo_f[1] <= width_one <= I_hi_f[1]
    edge = z * (1 + z) / (1 - z) ** 2 - z**2 / ((1 - z**2) * (1 - z))
    width_two = 2 * z**4 * edge**2 / (1 - (z**2 / (1 - z)) ** 2)
    assert I_lo_f[2] <= width_two <= I_hi_f[2]

    q_mult = [Fraction(1, 1)]
    for k in range(1, W_MAX):
        qk = Fraction(1, 1) - sum(B_hi[j] * q_mult[k - j] for j in range(1, k + 1))
        if qk <= 0:
            raise ValueError(f"Non-positive multiplier q_{k} = {float(qk)}")
        q_mult.append(qk)
    S_small_lo = sum(q_mult[W_MAX - s] * B_lo[s] for s in range(1, W_MAX + 1))
    log(f"  small mass through width {W_MAX} = {float(S_small_lo):.10f} (peak RSS {peak_rss_str()})")

    assert len(WITNESS) == G_MAX**2 and min(WITNESS) > 0 and max(WITNESS) < (1 << 52)
    trial = np.array(WITNESS, dtype=np.float64).reshape(G_MAX, G_MAX) / float(1 << 48)
    gain = refill(P_lo, A_hi, build_all_gluing_matrices(4), trial)
    total = certify_tail(A_lo, A_hi, P_lo, P_hi, S_small_lo, trial, gain)
    if total <= 1:
        raise ArithmeticError(f"irreducible mass test failed: total = {float(total):.12f}")
    log(f"Finished in {time.time() - t_start:.2f}s, peak RSS {peak_rss_str()}")
    print(json.dumps({"interval": [str(Fraction(Q_DEN, P_NUM)), UPPER_STR]}))


# Trial weights (56 x 56, row-major, in units of 2**-48). No precomputed counts.
WITNESS = (
    564300349017, 748257167639, 852276021275, 920367217140, 969124419284, 1006116745185, 1035356980984, 1059208767383,
    1079169191340, 1096237844373, 1111109802767, 1124284147801, 1136128343435, 1146918120829, 1156863161303, 1166124246415,
    1174825116512, 1183060947672, 1190904601786, 1198411364149, 1205622620082, 1212568762223, 1219271521282, 1225745851206,
    1232001460522, 1238044056439, 1243876351875, 1249498874536, 1254910609522, 1260109501367, 1265092837175, 1269857529059,
    1274400311179, 1278717864070, 1282806876581, 1286664053457, 1290286074400, 1293669508171, 1296810683016, 1299705512080,
    1302349269546, 1304736309283, 1306859712043, 1308710837724, 1310278742565, 1311549391446, 1312504542752, 1313120090522,
    1313363482637, 1313189520215, 1312533192771, 1311296712709, 1309324255898, 1306348760072, 1301872751610, 1294893591084,
    373562941679, 532891894950, 636633659307, 710912988272, 767445813346, 812369514206, 849251575627, 880320869541,
    907047106712, 930441758349, 951225603580, 969927038852, 986942290581, 1002573713077, 1017055012773, 1030568421969,
    1043256769555, 1055232226123, 1066582820880, 1077377422202, 1087669626501, 1097500846812, 1106902796264, 1115899500389,
    1124508933046, 1132744345226, 1140615339234, 1148128729320, 1155289221903, 1162099942620, 1168562832896, 1174678934959,
    1180448580963, 1185871498833, 1190946844621, 1195673168238, 1200048316564, 1204069274776, 1207731943383, 1211030844487,
    1213958745834, 1216506184187, 1218660858302, 1220406842426, 1221723536678, 1222584209324, 1222953878762, 1222786097030,
    1222017865117, 1220561273942, 1218289104765, 1215008421851, 1210408276013, 1203948155408, 1194608186230, 1180306949239,
    286953815600, 428023092229, 527448388133, 602708276815, 662440024093, 711515380933, 752921037086, 788598848597,
    819870390639, 847669321777, 872675974289, 895398867454, 916225990401, 935458191242, 953331623142, 970033302081,
    985712211991, 1000487457154, 1014454405188, 1027689425009, 1040253613638, 1052195773188, 1063554814906, 1074361712911,
    1084641095185, 1094412536391, 1103691601786, 1112490681097, 1120819643803, 1128686341710, 1136096980358, 1143056376998,
    1149568119547, 1155634637703, 1161257194205, 1166435800930, 1171169061041, 1175453934587, 1179285420643, 1182656143856,
    1185555826301, 1187970614994, 1189882217711, 1191266768512, 1192093288591, 1192321510710, 1191898669160, 1190754574495,
    1188793792138, 1185882773771, 1181827677744, 1176333607310, 1168923841378, 1158769126625, 1144308501937, 1123648762754,
    238193004492, 365222971673, 459579832350, 533927978842, 594843218809, 646195499039, 690442613788, 729230949151,
    763710198147, 794711081417, 822851116571, 848600229717, 872322926902, 894306281988, 914779076383, 933925268892,
    951893741553, 968805540164, 984759387402, 999835973250, 1014101355253, 1027609691290, 1040405456868, 1052525253206,
    1063999282589, 1074852547856, 1085105819777, 1094776407056, 1103878757198, 1112424911514, 1120424833519, 1127886626352,
    1134816651562, 1141219558235, 1147098228050, 1152453638221, 1157284640344, 1161587648772, 1165356227033, 1168580554373,
    1171246745365, 1173335980992, 1174823384311, 1175676528741, 1175853387670, 1175299398781, 1173943091956, 1171689356711,
    1168408771803, 1163920146584, 1157960645182, 1150131418164, 1139791858642, 1125840974137, 1106723572293, 1080423081525,
    206852864310, 323120105177, 412821845984, 485688291066, 546882076993, 599516686377, 645617772545, 686573323273,
    723373068003, 756746037994, 787243880280, 815293415037, 841230952254, 865325400547, 887794283434, 908815150768,
    928533929357, 947071191695, 964526974261, 980984558740, 996513490511, 1011172019290, 1025009088899, 1038065965414,
    1050377568406, 1061973553689, 1072879185153, 1083116025658, 1092702471489, 1101654150513, 1109984200538, 1117703441016,
    1124820447939, 1131341538399, 1137270667711, 1142609238112, 1147355813743, 1151505731756, 1155050593587, 1157977612721,
    1160268783850, 1161899819119, 1162838763282, 1163044139445, 1162462373628, 1161024075334, 1158638477020, 1155184892749,
    1150499295032, 1144352646340, 1136414530512, 1126188934644, 1112894016610, 1095403911173, 1072067750057, 1040782159064,
    185232277189, 293272216683, 379034172292, 450354330762, 511411945317, 564759576577, 612084628686, 654563007325,
    693047451708, 728176478526, 760440969644, 790226599982, 817841822472, 843536901592, 867517233265, 889952924453,
    910985867105, 930735094938, 949300934825, 966768289442, 983209275484, 998685369115, 1013249163079, 1026945809212,
    1039814200007, 1051887929665, 1063196066171, 1073763759717, 1083612708157, 1092761496452, 1101225823772, 1109018628742,
    1116150120111, 1122627716717, 1128455896904, 1133635953454, 1138165645581, 1142038734213, 1145244380382, 1147766377524,
    1149582174459, 1150661621495, 1150965329056, 1150442453176, 1149027597059, 1146636319122, 1143158432661, 1138447811455,
    1132306643246, 1124460683283, 1114519422809, 1101909691492, 1085826762478, 1065091816804, 1037985871692, 1002351498820,
    169707247358, 271434176815, 353954488616, 423832333189, 484553202333, 538255658646, 586367175686, 629894734741,
    669578443313, 705980278627, 739538437609, 770602100977, 799454476363, 826328558739, 851418227149, 874886277449,
    896870394566, 917487706771, 936838339787, 955008245920, 972071491635, 988092127598, 1003125726625, 1017220649913,
    1030419085613, 1042757893102, 1054269279061, 1064981326409, 1074918393241, 1084101395681, 1092547985578, 1100272630959,
    1107286604005, 1113597877864, 1119210929840, 1124126444287, 1128340903769, 1131846051537, 1134628201224, 1136667359395,
    1137936109669, 1138398177611, 1138006543787, 1136700884709, 1134403981223, 1131016522738, 1126409432574, 1120412413264,
    1112796803383, 1103249975511, 1091337168552, 1076468996144, 1057814797827, 1034161080549, 1003745928926, 964387365874,
    158249638314, 255081518558, 334940896900, 403511676273, 463783411480, 517588759123, 566157101030, 610363056366,
    650856289355, 688135982549, 722596286931, 754555357012, 784274604231, 811971887936, 837830829277, 862007579094,
    884635873216, 905830907854, 925692380922, 944306926548, 961750093855, 978087971900, 993378530770, 1007672728259,
    1021015418223, 1033446087946, 1044999446029, 1055705878062, 1065591784101, 1074679809087, 1082988974600, 1090534717461,
    1097328837591, 1103379354076, 1108690264583, 1113261198987, 1117086953248, 1120156883771, 1122454134810, 1123954659825,
    1124625978063, 1124425573482, 1123298784529, 1121175938338, 1117968339511, 1113562524822, 1107811945292, 1100524966997,
    1091447894227, 1080241794064, 1066461494279, 1049506129384, 1028531432505, 1002305698765, 969046856960, 926574418346,
    149595043711, 242567014732, 320211586879, 387588884572, 447329666645, 501039883187, 549798606018, 594377826056,
    635355720865, 673180993084, 708211853228, 740740798618, 771010992742, 799227470314, 825565049042, 850174086682,
    873184792465, 894710544005, 914850501171, 933691707570, 951310805769, 967775450863, 983145480268, 997473880462,
    1010807580357, 1023188093778, 1034652028690, 1045231477276, 1054954298165, 1063844299507, 1071921329020, 1079201274355,
    1085695974068, 1091413036046, 1096355556458, 1100521728027, 1103904321609, 1106490019101, 1108258567547, 1109181711526,
    1109221839146, 1108330239782, 1106444810442, 1103486954042, 1099357283971, 1093929597217, 1087042449967, 1078487689953,
    1067995698115, 1055221426758, 1039715713590, 1020874957843, 997851987894, 969411559753, 933771585103, 888775509111,
    142902952091, 232759551888, 308512584325, 374771434167, 433904586041, 487349483341, 536071492801, 580763663569,
    621948341747, 660034259127, 695350810445, 728169682806, 758719073913, 787193381324, 813760028898, 838564430886,
    861733712271, 883379576241, 903600569821, 922483910788, 940106983112, 956538572418, 971839890061, 986065419860,
    999263612150, 1011477443817, 1022744858821, 1033099100732, 1042568946254, 1051178846361, 1058948979196, 1065895216176,
    1072028999781, 1077357128089, 1081881437459, 1085598370602, 1088498412532, 1090565371008, 1091775469621, 1092096208365,
    1091484923980, 1089886945197, 1087233180310, 1083436894505, 1078389342341, 1071953855371, 1063958043440, 1054184122612,
    1042359379131, 1028138713683, 1011075453319, 990570506540, 965783066916, 935487132425, 897918018752, 850961972854,
    137591047023, 224857243439, 298938935799, 364114282977, 422558342584, 475583013850, 524067888180, 568645702880,
    609795623210, 647895104290, 683250738401, 716117561749, 746711660470, 775218716352, 801800005433, 826596750500,
    849733380274, 871320042082, 891454589203, 910224185686, 927706621905, 943971402618, 959080649247, 973089845394,
    986048446524, 998000369497, 1008984374033, 1019034345541, 1028179486390, 1036444420499, 1043849213743, 1050409310029,
    1056135380024, 1061033076240, 1065102684656, 1068338659151, 1070729020558, 1072254596460, 1072888069793, 1072592791370,
    1071321290441, 1069013384578, 1065593744252, 1060968715123, 1055022168096, 1047610196290, 1038554711629, 1027636888969,
    1014586064274, 999062023159, 980625709939, 958688587249, 932424082280, 900626316716, 861562742786, 813177835216,
    133244072922, 218279035359, 290826796275, 354918205706, 412584483184, 465043795477, 513111191489, 557373598495,
    598277051191, 636174753193, 671355419232, 704060875189, 734497471285, 762843775445, 789255949760, 813871639091,
    836812876781, 858188322164, 878095029350, 896619875341, 913840730633, 929827427065, 944642559688, 958342148066,
    970976175186, 982589017471, 993219776130, 1002902517611, 1011666428758, 1019535890100, 1026530468439, 1032664827367,
    1037948551542, 1042385877541, 1045975320823, 1048709184826, 1050572934258, 1051544409699, 1051592853643, 1050677707275,
    1048747120759, 1045736096652, 1041564160384, 1036132438429, 1029320059057, 1020979921757, 1010934245653, 998967351978,
    984814448380, 968143960391, 948528556815, 925395213768, 897938112447, 864980539027, 824834235977, 775514119273,
    129559899089, 212597765943, 283684466818, 346663000401, 403456636977, 455213359401, 502699725957, 546468020368,
    586939004376, 624447188654, 659267340665, 691630835222, 721736193006, 749756146801, 775842557743, 800129958130,
    822738190980, 843774437814, 863334818567, 881505681186, 898364656995, 913981531703, 928418965442, 941733084739,
    953973962695, 965185999296, 975408210709, 984674434114, 993013452471, 1000449041583, 1006999939610, 1012679736758,
    1017496680326, 1021453387495, 1024546455455, 1026765955501, 1028094794701, 1028507925099, 1027971375704, 1026441075825,
    1023861429534, 1020163592416, 1015263401290, 1009058931905, 1001427725006, 992223834337, 981273141728, 968366104563,
    953246616176, 935594628958, 914997775065, 890902508124, 862529015465, 828737052601, 787892396375, 738089696589,
    126315979788, 207497070222, 277146668473, 338962087273, 394784587671, 445709314767, 492466362137, 535581855211,
    575457320488, 612412880837, 646712414175, 678578992043, 708204782605, 735757661850, 761385795164, 785220927121,
    807380824314, 827971146053, 847086915797, 864813703649, 881228591164, 896400965168, 910393171719, 923261051527,
    935054371851, 945817165706, 955587986319, 964400082451, 972281498159, 979255098575, 985338521192, 990544049892,
    994878406689, 998342453792, 1000930796380, 1002631274472, 1003424330560, 1003282238235, 1002168175866, 1000035128844,
    996824605337, 992465157825, 986870721825, 979938812519, 971548622842, 961558039238, 949798964498, 936070136160,
    920126212631, 901660852170, 880279126907, 855450026254, 826423827916, 792102462975, 750913286457, 701037379388,
    123347621572, 202742612000, 270943203024, 331530675689, 386282870632, 436254734622, 482148781661, 524471316554,
    563609175205, 599871347628, 633513135710, 664750926391, 693771636680, 720738999334, 745797905437, 769077512661,
    790693545491, 810750050297, 829340770470, 846550247101, 862454713368, 877122827332, 890616272984, 902990249897,
    914293865762, 924570441996, 933857739728, 942188111199, 949588579604, 956080848495, 961681239913, 966400558457,
    970243876553, 973210234447, 975292247065, 976475609124, 976738490103, 976050812232, 974373408177, 971657061677,
    967841445579, 962853988067, 956608709804, 949005036592, 939925955435, 929235059928, 916771929255, 902345106123,
    885721509981, 866610084396, 844635146600, 819290467612, 789859446028, 755290453382, 714077998340, 664494032474,
    120533336706, 198162176133, 264876738948, 324162721576, 377747630468, 426655254104, 471566957250, 512973848813,
    551251406422, 586699876588, 619567677887, 650065686026, 678376350286, 704659749275, 729057765871, 751697067882,
    772691306911, 792142789739, 810143782277, 826777548396, 842119189989, 856236331870, 869189680713, 881033477945,
    891815860503, 901579139327, 910360002561, 918189648174, 925093848789, 931092949682, 936201799209, 940429609259,
    943779741928, 946249417623, 947829339494, 948503230043, 948247278351, 947029501459, 944809031862, 941535355311,
    937147537358, 931573481436, 924729214419, 916517792877, 906827498549, 895528925308, 882470463842, 867471502776,
    850312237996, 830717965004, 808333464619, 782678818702, 753072644828, 718512745364, 677564630244, 628593634075,
    117784582689, 193631389305, 258806529475, 316713715604, 369039054898, 416781454844, 460605644619, 500990803775,
    538303410107, 572836653361, 604833253758, 634499383204, 662013545074, 687532468691, 711195168450, 733125836447,
    753435970580, 772225986285, 789586468415, 805599163688, 820337779063, 833868629235, 846251162258, 857538383126,
    867777189184, 877008627155, 885268078654, 892585378875, 898984871241, 904485399168, 909100234688, 912836942430,
    915697176724, 917676409512, 918763587873, 918940722730, 918182415591, 916455338490, 913717693813, 909918692671,
    904998091810, 898885786357, 891501197870, 882752222923, 872533458452, 860723354575, 847179844291, 831733812168,
    814179345410, 794258721338, 771637897289, 745864174333, 716292677435, 681972523868, 641542582448, 593462469800,
    115038303913, 189063124576, 252636101334, 309087454387, 360067687749, 406554986235, 449200467293, 488473579714,
    524733387024, 558267147525, 589312660633, 618071907936, 644719759082, 669409752431, 692278074595, 713446393040,
    733023935395, 751109059056, 767790465199, 783148156533, 797254203761, 810173363937, 821963579854, 832676380487,
    842357196516, 851045600838, 858775481098, 865575149081, 871467390063, 876469453816, 880592987882, 883843913054,
    886222241047, 887721835330, 888330118703, 888027735854, 886788186505, 884577454525, 881353667963, 877066824907,
    871658585298, 865061962417, 857200752378, 847988504008, 837326782353, 825102410470, 811183273061, 795412082209,
    777597098356, 757497842789, 734801733805, 709083672059, 679735888344, 645859755756, 606168596587, 559215882620,
    112251326319, 184399400053, 246303693225, 301225628160, 350783537176, 395937424779, 437326672324, 475412366312,
    510547137001, 543012995744, 573043278440, 600836059235, 626562722809, 650373662114, 672402202279, 692767392010,
    711576049176, 728924300560, 744898768209, 759577501110, 773030717147, 785321398754, 796505771763, 806633687810,
    815748924657, 823889414640, 831087408610, 837369580601, 842757076921, 847265512219, 850904914452, 853679620626,
    855588126063, 856622892089, 856770120941, 856009512645, 854314026410, 851649676209, 847975389317, 843242929458,
    837396778111, 830373864506, 822103010363, 812503919597, 801485492312, 788943174195, 774754953938, 758775443873,
    740827085715, 720686602172, 698062800564, 672558121366, 643601922969, 610347985606, 571584127233, 525956179993,
    109396024238, 179605030170, 239774670642, 293099475541, 341167274309, 384921214990, 424989945103, 461826921946,
    495778859016, 527122866090, 556088026899, 582868614939, 607632555298, 630527057649, 651682498958, 671215185335,
    689229373534, 705818788973, 721067791449, 735052286904, 747840450371, 759493303906, 770065179453, 779604087488,
    788152006228, 795745102095, 802413889284, 808183334307, 813072910057, 817096603141, 820262878074, 822574602566,
    824028939785, 824617216579, 824324781202, 823130869903, 821008506664, 817924458761, 813839249889, 808707161620,
    802476149222, 795087582629, 786475699372, 776566619411, 765276721274, 752510112620, 738154833752, 722077261991,
    704113806728, 684058102052, 661639982371, 636489009255, 608071218388, 575592299789, 537913747878, 493771419243,
    106456895694, 174662556963, 233035415711, 284703012011, 331223051539, 373522247446, 412218863951, 447758985940,
    480483577852, 510664938958, 538527928677, 564262996609, 588034544158, 609986501334, 630246175425, 648926989479,
    666130485132, 681947823840, 696460936473, 709743419416, 721861242512, 732873313085, 742831926513, 751783124734,
    759766978011, 766817801222, 772964313208, 778229745855, 782631908577, 786183213383, 788890666105, 790755830521,
    791774774410, 791938009942, 791230444864, 789631364015, 787114458465, 783647903300, 779194437686, 773711396389,
    767150633396, 759458263903, 750574126333, 740430829258, 728952198992, 716050880206, 701624751712, 685551656387,
    667681582248, 647824588602, 625730945005, 601056629927, 573303528421, 541728220942, 505264367837, 462734869354,
    103427812275, 169568151606, 226088357330, 276047496603, 320972614643, 361773761331, 399058695011, 433266037983,
    464730919350, 493720734567, 520456014827, 545123270809, 567883254899, 588876483228, 608227052090, 626045355096,
    642430069620, 657469643703, 671243432178, 683822579861, 695270717341, 705644514031, 714994119476, 723363514865,
    730790790713, 737308362650, 742943134640, 747716617366, 751645008658, 754739242834, 757005016520, 758442800091,
    759047846182, 758810209399, 757714792903, 755741434858, 752865034787, 749055687593, 744278789108, 738495072860,
    731660530356, 723726152344, 714637403765, 704333309177, 692744978398, 679793341966, 665385780516, 649411176734,
    631732573286, 612175817889, 590510846638, 566419130490, 539437281976, 508871342479, 473725085410, 432904996482,
    100309788249, 164328276234, 218947909730, 267156899438, 310450473532, 349721341435, 385566303261, 418416186070,
    448600020316, 476380076958, 501972365536, 525559282288, 547297767072, 567324766959, 585761018296, 602713741585,
    618278611527, 632541230265, 645578251274, 657458251300, 668242415996, 677985084271, 686734182870, 694531573718,
    701413330654, 707409958272, 712546563114, 716842986055, 720313904126, 722968910268, 724812580367, 725844538386,
    726059531943, 725447531109, 723993860197, 721679361795, 718480569683, 714369863855, 709315579120, 703282035826,
    696229453557, 688113693514, 678885750840, 668490883570, 656867220260, 643943631739, 629636571644, 613845442932,
    596445719215, 577278288881, 556131855873, 532712295913, 506589605982, 477117545930, 443367535859, 404325852505,
    97109161791, 158956957845, 211637151913, 258064194591, 299699953915, 337418832365, 371806003987, 403284009078,
    432175400919, 458737023773, 483180116645, 505682750507, 526397869518, 545458689021, 562982438461, 579073030981,
    593823015395, 607315035194, 619622940413, 630812649188, 640942824607, 650065412176, 658226069857, 665464513817,
    671814797207, 677305535508, 681960089670, 685796716989, 688828699297, 691064458250, 692507668205, 693157377795,
    693008150948, 692050234861, 690269753772, 687648911006, 684166178674, 679796453763, 674511158913, 668278263111,
    661062189384, 652823561398, 643518717077, 633098884436, 621508872846, 608685079842, 594552537625, 579020583811,
    561976429723, 543275179917, 522723317421, 500049920483, 474856868786, 446543668551, 414246616718, 377027767932,
    93836111207, 153473564970, 204185121390, 248808342639, 288769989633, 324925027606, 357846211409, 387947210386,
    415543655926, 440886618279, 464182288570, 485604186321, 505301071755, 523402268865, 540021362680, 555258839212,
    569204016639, 581936488624, 593527223694, 604039416746, 613529158070, 622045965404, 629633211381, 636328470085,
    642163800702, 647165982666, 651356714404, 654752786694, 657366241145, 659204524290, 660270647721, 660563363630,
    660077361895, 658803487500, 656728964899, 653837612972, 650110033973, 645523760549, 640053344445, 633670366954,
    626343342815, 618037474157, 608714188357, 598330362547, 586837098250, 574177860028, 560285720766, 545079324425,
    528456882833, 510286844343, 490392426042, 468524633102, 444315620120, 417208508450, 386401491496, 351028266831,
    90503448059, 147901002892, 196624622481, 239431853825, 277712540948, 312301015159, 343756763991, 372483960639,
    398790841964, 422922340196, 445079313809, 465430504798, 484120307402, 501274005720, 517001417856, 531399501074,
    544554258838, 556542166460, 567431257133, 577281963350, 586147778777, 594075786160, 601107083955, 607277135900,
    612616062185, 617148887332, 620895757689, 623872140226, 626089013529, 627553061171, 628266876109, 628229181515,
    627435067132, 625876230903, 623541212764, 620415607213, 616482242256, 611721313108, 606110458162, 599624760785,
    592236651976, 583915674291, 574628045794, 564335933666, 552996310487, 540559220082, 526965213077, 512141588214,
    495996797951, 478411738245, 459225287006, 438209061511, 415023821272, 389154071317, 359856788254, 326333134473,
    87125641633, 142264259984, 188990467833, 229978841391, 266580542288, 299608079232, 329606823116, 356970824413,
    382000454242, 404934147863, 425967154941, 445263225712, 462962221010, 479185253491, 494038270820, 507614620546,
    519996929343, 531258508769, 541464426832, 550672339112, 558933143996, 566291507539, 572786290866, 578450904782,
    583313610743, 587397783868, 590722151362, 593301018165, 595144490237, 596258703970, 596646066909, 596305509529,
    595232740333, 593420493853, 590858760591, 587534988871, 583434249712, 578539356312, 572830928425, 566287387666,
    558884861288, 550596957960, 541394358692, 531244138872, 520108703429, 507944174261, 494698006765, 480305495601,
    464684568748, 447727669399, 429288257707, 409157236857, 387022274980, 362406977700, 334623922842, 302937579495,
    83718037667, 136589249480, 181318085039, 220493488482, 255426296936, 286906071280, 315463255526, 341481179119,
    365251899624, 387007017645, 406935918410, 425197166610, 441925942984, 457239078371, 471238568151, 484014091362,
    495644858442, 506200994809, 515744596769, 524330552042, 532007188757, 538816798223, 544796064518, 549976425794,
    554384386825, 558041798663, 560966118773, 563170662816, 564664856922, 565454495911, 565542008070, 564926721009,
    563605120455, 561571093123, 558816145399, 555329590669, 551098699117, 546108803835, 540343355457, 533783913106,
    526410051143, 518199147950, 509126003863, 499162210179, 488275159697, 476426549570, 463570169080, 449648655478,
    434588655921, 418293272006, 400629480458, 381406155074, 360336178967, 336979963221, 310702488501, 280827442294,
    80296240461, 130901899757, 173642430381, 211018862834, 244300247367, 274252175211, 301389421503, 326084046164,
    348619384679, 369219898282, 388068881154, 405319545164, 421102269179, 435529515749, 448699269401, 460697504758,
    471599999232, 481473692206, 490377724128, 498364246095, 505479062926, 511762154648, 517248109359, 521966492435,
    525942171588, 529195613467, 531743164428, 533597325164, 534767025417, 535257900481, 535072566058, 534210885475,
    532670222257, 530445671329, 527530262959, 523915134536, 519589665927, 514541573815, 508756958537, 502220292465,
    494914331034, 486819915022, 477915614909, 468177144829, 457576444579, 446080291436, 433648249323, 420229660399,
    405759154404, 390149626302, 373280530849, 354977425494, 334976740261, 312873416216, 288081664233, 259980410208,
    76875632134, 125227453010, 165997159867, 201596022498, 233250059465, 261700001358, 287444300861, 310843264593,
    332171147717, 351645008348, 369441857758, 385709418213, 400573172461, 414141153757, 426507301218, 437753872109,
    447953216233, 457169108649, 465457770871, 472868669174, 479445151942, 485224970421, 490240715532, 494520195438,
    498086772999, 500959677985, 503154305260, 504682506360, 505552877558, 505771042977, 505339928766, 504260023161,
    502529617096, 500145020603, 497100751009, 493389689658, 489003204229, 483931233082, 478162326014, 471683631454,
    464480812549, 456537862932, 447836776475, 438357003831, 428074601785, 416960947493, 404980839302, 392089709972,
    378229463326, 363321955719, 347258119283, 329878949771, 310942799351, 290076908225, 266741603929, 240367208089,
    73471006574, 119589937865, 158414014594, 192263363470, 222319967101, 249298952535, 273681897787, 295816946706,
    315968973186, 334347414500, 351122845397, 366437394554, 380411583258, 393148980557, 404739469634, 415261599987,
    424784320573, 433368284251, 441066850083, 447926869997, 453989320436, 459289822570, 463859083098, 467723279709,
    470904409416, 473420613266, 475286486602, 476513379703, 477109689398, 477081139686, 476431047934, 475160572772,
    473268939968, 470753643074, 467610616279, 463834377316, 459418138358, 454353882005, 448632397361, 442243266988,
    435174788412, 427413802996, 418945389786, 409752362103, 399814480049, 389107260735, 377600221214, 365254299634,
    352017999578, 337821346610, 322565795267, 306106585634, 288222423901, 268570682406, 246654776777, 221952740015,
    70096298766, 114011786233, 150922383362, 183056166871, 211550330821, 237093813172, 260150873570, 281057163297,
    300067935216, 317384836726, 333171892441, 347565567238, 360681384879, 372618441263, 383462576650, 393288664011,
    402162298418, 410141071599, 417275554431, 423610071491, 429183326765, 434028922980, 438175805620, 441648654640,
    444468240662, 446651757320, 448213136744, 449163350956, 449510699333, 449261080499, 448418246225, 446984034722,
    444958580903, 442340501628, 439127054297, 435314267432, 430897041692, 425869218883, 420223614395, 413952004514,
    407045053387, 399492154386, 391281146576, 382397848776, 372825331098, 362542814890, 351524048598, 339734923618,
    327129907338, 313646446723, 299195614757, 283645760088, 266794441092, 248327073488, 227787236923, 204697164198,
    66764392883, 108513568861, 143549010659, 174006309177, 200977370885, 225124519381, 246894363406, 266609813586,
    284516324580, 300807634426, 315641144337, 329147618904, 341437577176, 352605658252, 362733695046, 371892935723,
    380145687189, 387546558368, 394143421976, 399978176326, 405087364421, 409502691384, 413251469938, 416357015428,
    418839005453, 420713813825, 421994824173, 422692725604, 422815790728, 422370135130, 421359956849, 419787754302,
    417654521239, 414959917553, 411702414984, 407879416807, 403487350320, 398521729955, 392977186823, 386847456691,
    380125312240, 372802416157, 364869058698, 356313726678, 347122430042, 337277685517, 326757016585, 315530751358,
    303558726056, 290785108403, 277129740194, 262473005448, 246629885795, 229311840135, 210099806800, 188556888612,
    63486994872, 103113827659, 136317822660, 165142104252, 190633040555, 213426073861, 233949939785, 252514641389,
    269355720047, 284658933919, 298575027186, 311229060553, 322726569063, 333157775515, 342600562359, 351122623695,
    358783061103, 365633594364, 371719501563, 377080367175, 381750693327, 385760413458, 389135336415, 391897540705,
    394065732199, 395655573597, 396679990705, 397149457927, 397072263725, 396454755858, 395301565789, 393615811515,
    391399278092, 388652575254, 385375271567, 381566004522, 377222565578, 372341958212, 366920425052, 360953436648,
    354435628717, 347360666126, 339721000055, 331507469448, 322708678800, 313310059798, 303292487019, 292630245726,
    281287988268, 269215951029, 256341950928, 242557399164, 227693348667, 211485396860, 193549163955, 173485479431,
    60274557305, 97828986078, 129249847891, 156488250495, 180545010583, 202028574903, 221349690543, 238805364816,
    254621170899, 268974863875, 282010535420, 293847570194, 304586566416, 314313393804, 323102060994, 331016796150,
    338113593639, 344441391000, 350042986190, 354955770583, 359212330446, 362840954063, 365866070629, 368308638898,
    370186497638, 371514686093, 372305739266, 372569960638, 372315673557, 371549451711, 370276328731, 368499986713,
    366222923457, 363446598129, 360171555101, 356397525518, 352123505778, 347347811112, 342068100624, 336281366851,
    329983877606, 323171050037, 315837225920, 307975303237, 299576161577, 290627796342, 281114042229, 271012699445,
    260292726301, 248909824469, 236799048585, 223861894662, 209944214022, 194803937710, 178088825685, 159434478207,
    57136246096, 92673321550, 122363212662, 148065860418, 170736740197, 190957333359, 209120384462, 225509891738,
    240341462455, 253784870332, 265977595144, 277033402966, 287048027135, 296103068541, 304268756743, 311605957692,
    318167669944, 324000166611, 329143888264, 333634158862, 337501774733, 340773501535, 343472503513, 345618721839,
    347229214165, 348318463128, 348898658542, 348979956134, 348570714448, 347677710822, 346306336909, 344460773935,
    342144147786, 339358663879, 336105721728, 332386008873, 328199573461, 323545873801, 318423801506, 312831671743,
    306767169297, 300227231876, 293207842175, 285703687384, 277707628807, 269209903542, 260196948227, 250649672788,
    240540873307, 229831161401, 218462147569, 206344535687, 193337782057, 179220448174, 163670029444, 146354126776,
    54079940210, 87658986467, 115673194429, 139892553425, 161227613655, 180233055455, 197283701479, 212650597540,
    226539440794, 239112087285, 250499479146, 260809848826, 270134159582, 278549846975, 286123472517, 292912657354,
    298967526804, 304331815794, 309043735474, 313136669402, 316639746544, 319578323917, 321974401929, 323846989600,
    325212430963, 326084699995, 326475668796, 326395352067, 325852129810, 324852949483, 323403508372, 321508416652,
    319171341389, 316395131633, 313181924568, 309533232527, 305450010186, 300932700426, 295981255672, 290595128740,
    284773222704, 278513782703, 271814203499, 264670714859, 257077892238, 249027921125, 240509513998, 231506321302,
    221994549471, 211939211355, 201287845525, 189959550809, 177826273745, 164685605040, 150242509795, 134194001227,
    51112256862, 82796066201, 109192318790, 131982595504, 152033124647, 169872072711, 185856508061, 200244645248,
    213232376494, 224973742579, 235593253266, 245193717602, 253861444447, 261669824933, 268681878015, 274952109179,
    280527901997, 285450585192, 289756270368, 293476525056, 296638925698, 299267521950, 301383236188, 303004214057,
    304146136596, 304822500969, 305044874500, 304823125193, 304165630862, 303079468317, 301570583568, 299643943668,
    297303670590, 294553157377, 291395166618, 287831911103, 283865116051, 279496061513, 274725601992, 269554157741,
    263981668081, 258007491010, 251630225068, 244847418719, 237655119117, 230047194652, 222014338456, 213542606909,
    204611228505, 195189153338, 185229272244, 174658328046, 163359719649, 151148566441, 137755174794, 122903558044,
    48238595854, 78092664454, 102930488039, 124347072030, 143165093508, 159886603056, 174851161210, 188304331107,
    200432350219, 211381581832, 221270236907, 230195834340, 238240163219, 245472706750, 251953079473, 257732810106,
    262856678500, 267363741878, 271288140312, 274659742592, 277504675199, 279845767376, 281702934008, 283093510887,
    284032552244, 284533097298, 284606410492, 284262198654, 283508807341, 282353397943, 280802106628, 278860185851,
    276532128927, 273821777950, 270732415190, 267266837855, 263427415688, 259216130110, 254634592160, 249684034136,
    244365266028, 238678582297, 232623596977, 226198975295, 219402017785, 212228036830, 204669440494, 196714389408,
    188344782959, 179533086978, 170237018259, 160390272020, 149886736008, 138557656142, 126156686213, 112432596703,
    45463197659, 73555007701, 96895130992, 116994081929, 134631904412, 150285029498, 164275826931, 176837441045,
    188146645387, 198342295527, 207536462885, 215821530378, 223274919091, 229962354765, 235940196600, 241257143120,
    245955512298, 250072223627, 253639567126, 256685817730, 259235740701, 261311017529, 262930612127, 264111090836,
    264866905546, 265210646465, 265153269131, 264704298933, 263872015476, 262663618438, 261085376064, 259142757125,
    256840546868, 254182947312, 251173662067, 247815965594, 244112756455, 240066593357, 235679711466, 230954014285,
    225891032912, 220491839429, 214756894253, 208685798393, 202276910347, 195526772729, 188429270600, 180974398133,
    173146409377, 164920904389, 156259946371, 147103547741, 137355192859, 126860947230, 115395948831, 102731643668,
    42789210677, 69187561685, 91091365272, 109928943056, 126438751382, 141072184459, 154134800673, 165847605165,
    176378134813, 185857936140, 194393123633, 202071117505, 208965138277, 215137317229, 220640916562, 225521956487,
    229820435200, 233571262186, 236804985659, 239548377790, 241824917631, 243655198430, 245057277539, 246046981528,
    246638175363, 246843001962, 246672096642, 246134779740, 245239229746, 243992638653, 242401350738, 240470985609,
    238206546138, 235612511650, 232692916579, 229451414581, 225891327680, 222015679368, 217827209340, 213328365535,
    208521265970, 203407618236, 197988578217, 192264521484, 186234690621, 179896668293, 173245604596, 166273085467,
    158965436008, 151301046384, 143245890521, 134745716085, 125712779681, 116006750892, 105422514372, 93752262899,
    40218763725, 64993153840, 85522164314, 103154399782, 118587883136, 132249628981, 144428818370, 155334638444,
    165125649277, 173926313224, 181836991934, 188940334016, 195305541520, 200991325663, 206048017346, 210519112204,
    214442425242, 217850968618, 220773642646, 223235794217, 225259678568, 226864848832, 228068490248, 228885710929,
    229329797666, 229412442887, 229143947204, 228533400798, 227588846006, 226317422822, 224725498571, 222818782634,
    220602426860, 218081112101, 215259121088, 212140397693, 208728592204, 205027091627, 201039032910, 196767295085,
    192214463479, 187382754867, 182273886755, 176888866555, 171227667140, 165288742955, 159068321295, 152559364914,
    145750016616, 138621147308, 131142246870, 123264266227, 114907474088, 105944015800, 96186905399, 85447297663,
    37753040267, 60973096175, 80188522027, 96670824430, 111078837289, 123815916397, 135155346898, 145294855901,
    154384316003, 162541354542, 169860804884, 176420752485, 182286577254, 187513754937, 192149854963, 196235997386,
    199807932264, 202896871550, 205530147629, 207731747164, 209522753038, 210921716966, 211944978660, 212606942825,
    212920322173, 212896352368, 212544983275, 211875049715, 210894424095, 209610152632, 208028576457, 206155438515,
    203995976913, 201555005187, 198836979746, 195846054562, 192586122786, 189060844415, 185273658062, 181227773185,
    176926136492, 172371362374, 167565612014, 162510399100, 157206291574, 151652467635, 145846066186, 139781236578,
    133447713887, 126828572527, 119896461533, 112607049766, 104887918366, 96622642853, 87640863613, 77771047662,
    35392351172, 57127303366, 75089608158, 90476404069, 103908654040, 115766829366, 126308841844, 135721349457,
    144145854054, 151693420696, 158453599768, 164500140045, 169894809787, 174690041386, 178930809247, 182655982852,
    185899347970, 188690398674, 191054966781, 193015733022, 194592650272, 195803300005, 196663196998, 197186053111,
    197384008021, 197267832688, 196847109830, 196130394573, 195125357633, 193838912766, 192277329777, 190446334025,
    188351193116, 185996791261, 183387691606, 180528186603, 177422336193, 174073992977, 170486812631, 166664246204,
    162609508592, 158325513904, 153814763748, 149079168324, 144119772505, 138936348787, 133526802488, 127886302017,
    122005974922, 115870851458, 109456418126, 102722619818, 95603707168, 87993718453, 79737525574, 70679384182,
    33136202780, 53454400600, 70222906791, 84567303073, 97072057819, 108095577021, 117880957930, 126604210993,
    134398811213, 141369559094, 147600990393, 153162763488, 158113258221, 162502055067, 166371666365, 169758815403,
    172695408041, 175209289617, 177324847864, 179063502868, 180444112496, 181483313308, 182195811322, 182594633025,
    182691344288, 182496242787, 182018528165, 181266453023, 180247457110, 178968286429, 177435098568, 175653555217,
    173628902558, 171366040060, 168869577976, 166143883661, 163193116522, 160021250857, 156632085003, 153029233732,
    149216098679, 145195808349, 140971114991, 136544230019, 131916572696, 127088397309, 122058248991, 116822168374,
    111372499101, 105696006720, 99770725870, 93560475905, 87005587177, 80009667117, 72431526597, 64129804093,
    30983356626, 49951814633, 65584328515, 78937789020, 90561591605, 100792934352, 109860692343, 117930681141,
    125128722951, 131553681206, 137285373357, 142389634601, 146921684550, 150928393545, 154449919907, 157520926603,
    160171509746, 162427923776, 164313159694, 165847414875, 167048481345, 167932071632, 168512095974, 168800900944,
    168809476886, 168547639689, 168024190998, 167247059950, 166223428757, 164959843861, 163462313966, 161736395917,
    159787269146, 157619799195, 155238590671, 152648029755, 149852316119, 146855483608, 143661408222, 140273800645,
    136696178551, 132931811001, 128983623365, 124854046126, 120544784552, 116056477588, 111388200461, 106536737979,
    101495494837, 96252776128, 90788905116, 85071211568, 79045565754, 72624320580, 65679030351, 58081420791,
    28931876131, 46615839178, 61168282882, 73580303891, 84367681378, 93847297517, 102234432305, 109685195332,
    116318168805, 122226646438, 127486057757, 132158698926, 136296779727, 139944571618, 143139965299, 145915633480,
    148299920578, 150317538441, 151990121134, 153336675285, 154373951655, 155116756245, 155578214224, 155769996425,
    155702515606, 155385097866, 154826133241, 154033208521, 153013224571, 151772499884, 150316861667, 148651725413,
    146782163710, 144712964800, 142448681252, 139993668904, 137352115958, 134528061659, 131525403245, 128347888655,
    124999090657, 121482355422, 117800715015, 113956748705, 109952372148, 105788525667, 101464720071, 96978373282,
    92323815361, 87490717878, 82461460777, 77206555348, 71676919467, 65792894830, 59437676489, 52494885815,
    26979153331, 43441660937, 56967690006, 68485451691, 78478594545, 87244613276, 94985862884, 101849286563,
    107946696704, 113366240027, 118179331221, 122444883239, 126212209276, 129523067183, 132413148341, 134913191884,
    137049838316, 138846297179, 140322879093, 141497427032, 142385671401, 143001526570, 143357341685, 143464115221,
    143331680284, 142968865912, 142383638333, 141583225156, 140574224754, 139362702528, 137954275355, 136354185180,
    134567362476, 132598480127, 130451998072, 128132198918, 125643214413, 122989042304, 120173552374, 117200479398,
    114073399062, 110795680526, 107370406059, 103800244041, 100087256307, 96232613644, 92236181549, 88095915250,
    83806952030, 79360177700, 74739822707, 69919284561, 64854082561, 59471856161, 53666429129, 47332226706,
    25121904218, 40423323043, 52973894801, 63641852278, 72880229806, 80968111949, 88095664895, 94401288311,
    99990585195, 104947077132, 109338314391, 113219939459, 116638450334, 119633155237, 122237599227, 124480633056,
    126387232252, 127979137425, 129275363874, 130292613885, 131045615359, 131547403797, 131809560061, 131842413089,
    131655214387, 131256289419, 130653169759, 129852708920, 128861184072, 127684385321, 126327693811, 124796149625,
    123094510185, 121227299716, 119198850128, 117013333511, 114674786212, 112187124028, 109554147476, 106779535066,
    103866821003, 100819351569, 97640211516, 94332108021, 90897194933, 87336813498, 83651115045, 79838509933,
    75894840452, 71812073796, 67576109463, 63162969040, 58532373664, 53618636383, 48325289425, 42556569918,
    23356112089, 37553582820, 49176415233, 59035766784, 67555622053, 74997717576, 81540888407, 87315761045,
    92422514900, 96940161610, 100932494695, 104451958964, 107542292778, 110240400508, 112577720442, 114581249892,
    116274330385, 117677260766, 118807784291, 119681481810, 120312093803, 120711787719, 120891382660, 120860540292,
    120627928622, 120201363634, 119587932534, 118794101449, 117825809736, 116688552537, 115387452826, 113927323877,
    112312722886, 110547996268, 108637317014, 106584714310, 104394095397, 102069259294, 99613901427, 97031607308,
    94325832002, 91499860195, 88556738973, 85499172045, 82329359740, 79048763153, 75657761070, 72155148917,
    68537386385, 64797407728, 60922624778, 56891455589, 52667473366, 48191112808, 43374793498, 38131682253,
    21676878342, 34823576948, 45562384511, 54650302027, 62483931134, 69308899417, 75293809987, 80562801438,
    85210632626, 89311900224, 92926697000, 96104310373, 98885751886, 101305551147, 103393066573, 105173467200,
    106668483861, 107896994753, 108875489619, 109618443417, 110138621460, 110447331901, 110554637200, 110469533209,
    110200102287, 109753645289, 109136796067, 108355621243, 107415707344, 106322236877, 105080054574, 103693724695,
    102167580114, 100505763708, 98712262415, 96790934193, 94745527869, 92579695554, 90296996774, 87900892617,
    85394726970, 82781690116, 80064757559, 77246593870, 74329407385, 71314736205, 68203137074, 64993731106,
    61683521470, 58266313684, 54730901437, 51057910062, 47214472285, 43146677401, 38775131508, 34021196210,
    20078094296, 32222104588, 42115380478, 50463778294, 57638436811, 63870509130, 69320661785, 74106242198,
    78316659775, 82022120808, 85279030225, 88133528026, 90623909449, 92782341525, 94636116633, 96208590414,
    97519898165, 98587512031, 99426681522, 100050787054, 100471627698, 100699658456, 100744188315, 100613547394,
    100315229389, 99856013992, 99242072778, 98479061221, 97572198859, 96526339124, 95346030010, 94035566458,
    92599035147, 91040352199, 89363294173, 87571522562, 85668601820, 83658010628, 81543145633, 79327316138,
    77013727058, 74605445888, 72105347229, 69516025660, 66839664243, 64077841087, 61231248495, 58299283226,
    55279431167, 52166292753, 48949942628, 45613069882, 42126145555, 38440558682, 34484576367, 30187282447,
    18551737459, 29734092291, 38812942032, 46446343017, 52982534850, 58642669641, 63578379385, 67900255373,
    71692324082, 75020364647, 77937063393, 80485390454, 82700910619, 84613421425, 86248148016, 87626635543,
    88767429233, 89686601869, 90398169504, 90914423961, 91246202510, 91403109447, 91393700408, 91225637399,
    90905820512, 90440500786, 89835377572, 89095682936, 88226255032, 87231601875, 86115956656, 84883325426,
    83537527815, 82082231268, 80520979173, 78857213092, 77094289121, 75235488140, 73284019236, 71243014939,
    69115515820, 66904440622, 64612536119, 62242298496, 59795854945, 57274789985, 54679893977, 52010797037,
    49265419726, 46439102016, 43523133105, 40502179543, 37349926878, 34022881667, 30456765056, 26588501264,
    17086328079, 27337214682, 35621170482, 42552809990, 48466920625, 53571527466, 58009228790, 61883719807,
    65273515939, 68239864912, 70831653309, 73088620581, 75043557227, 76723861040, 78152670096, 79349706870,
    80331919588, 81113978010, 81708662758, 82127175544, 82379389843, 82474056118, 82418971934, 82221124609,
    81886812044, 81421745999, 80831140977, 80119791109, 79292136869, 78352322968, 77304248499, 76151610109,
    74897938841, 73546631093, 72100974056, 70564165821, 68939330196, 67229526001, 65437750190, 63566933544,
    61619926746, 59599473384, 57508164773, 55348369394, 53122127201, 50830995456, 48475826783, 46056447525,
    43571176069, 41016058046, 38383570443, 35660345435, 32823307188, 29834210793, 26636713908, 23177174790,
    15663447261, 24994295109, 32482820259, 38721524596, 44023446137, 48583521510, 52534986230, 55974346271,
    58974372477, 61591599261, 63870973865, 65848899477, 67555313601, 69015156403, 70249436802, 71276024131,
    72110247393, 72765356663, 73252883915, 73582929381, 73764392027, 73805157559, 73712253756, 73491980345,
    73150018730, 72691525572, 72121213168, 71443418883, 70662165292, 69781212331, 68804102408, 67734199235,
    66574720941, 65328767905, 63999345616, 62589382761, 61101744522, 59539240889, 57904629363, 56200610900,
    54429817140, 52594785916, 50697920627, 48741427457, 46727222348, 44656796840, 42531026917, 40349898262,
    38112096566, 35814357056, 33450360201, 31008793908, 28470099724, 25802059934, 22958363905, 19900069895,
    14249792035, 22636136561, 29328677101, 34876150363, 39570221439, 43592101267, 47065099149, 50078099628,
    52697801095, 54975776249, 56952845342, 58661934140, 60130021444, 61379510878, 62429223238, 63295130293,
    63990907743, 64528358960, 64917744838, 65168044421, 65287163820, 65282106038, 65159110847, 64923771443,
    64581132808, 64135775439, 63591887190, 62953325243, 62223669762, 61406270378, 60504286394, 59520721383,
    58458452688, 57320256213, 56108826771, 54826794127, 53476734723, 52061178828, 50582612554, 49043473680,
    47446139601, 45792904865, 44085944758, 42327260189, 40518597660, 38661336096, 36756328382, 34803676883,
    32802402360, 30749923473, 28641186492, 26467185414, 24212649258, 21853556995, 19359344632, 16719196699
)

if __name__ == "__main__":
    main()
