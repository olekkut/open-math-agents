"""Certified upper bound for the growth constant of fixed polyhexes (site animals of the
triangular lattice): lambda_H = lim_{n -> inf} H(n)^(1/n) <= 53759/10000 = 5.3759.

Combined with the refereed lower bound 48049/10000 = 4.8049 (Voge & Guttmann, Theoret.
Comput. Sci. 307 (2003), 433-453), this proves:

    48049/10000 <= lambda_H <= 53759/10000.

Method: V6 triangular-lattice strip-decomposition tree-generating-function bound with:
  - exact 3-orientation (0, 60, 120 deg) x D-phase strip-product identity;
  - exact interior-bond preservation (all interior bonds h_r, v_2..v_{D-1} preserved);
  - bond-perimeter splitting at rho = 171/50 = 3.42 between a W=10 (D=9) short-perimeter
    strip (K_s > 1) and a W=12 (D=11) long-perimeter strip (K_l < 1);
  - V6 seam automaton tracking gap-1 (f2) and gap-2 (f3) non-mark pairs, distance-2
    interior-row forbidden bits (p_int), and same-seam entry-mark walls (pW1/pW2/pL1/pL2);
  - 8-number backward-induction potential theorem covering arbitrary mixed gap-1/gap-2
    clusters with zero lower bounds;
  - 100% exact upward-rounded integer verification (scale 2^30 for transition multipliers,
    2^35 for state vectors) with per-pattern monotone tail envelopes E[i] for all l -> inf.

Floats are used solely as an untrusted oracle to propose candidate integer supersolutions
F and B; every certificate inequality is verified strictly in exact integer/Fraction math.
Python 3.12+ standard library only; prints one JSON line: {"interval": ["lo", "hi"]}.
"""
from array import array
from collections import deque
from fractions import Fraction
import gc
import json
import math

S_M = 1 << 30
M_MASK = S_M - 1
S_V = 1 << 35

DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1), (-1, 1), (1, -1))

# Left forbidden-cell patterns in canonical child coordinates (mark [0..l-1] on row 0;
# key d >= 0 refers to column x = -1 - d, value is tuple of forbidden rows r >= 0).
PATS_L6 = [
    ("0",    {}),                                    # 0: unrestricted left
    ("R1",   {1: (0,)}),                             # 1: (-2, 0) forbidden (p_int)
    ("L1",   {1: (0, 1), 2: (1,)}),                  # 2: gap-1 trivial left run
    ("L2_1", {1: (0, 1), 2: (0, 1), 3: (1,)}),       # 3: gap-1 len>=2 left run / mark
    ("W1_A", {0: (0, 1), 1: (0, 1, 2), 2: (1, 2)}),  # 4: gap-1 closer wall (pb, 1)
    ("W1_B", {1: (0, 1), 2: (0, 1, 2), 3: (1, 2)}),  # 5: gap-1 farther wall (pb-1, 1)
    ("L1_2", {2: (0, 1), 3: (1,)}),                  # 6: gap-2 trivial left run
    ("L2_2", {2: (0, 1), 3: (0, 1), 4: (1,)}),       # 7: gap-2 len>=2 left run / mark
    ("W2_A", {1: (0, 1), 2: (0, 1, 2), 3: (1, 2)}),  # 8: gap-2 closer wall (identical to W1_B)
    ("W2_B", {2: (0, 1), 3: (0, 1, 2), 4: (1, 2)}),  # 9: gap-2 farther wall
]

# Right forbidden-cell patterns (key d >= 0 refers to column x = l + d).
# W1_A_R_cl = {0: (0,1,2), 1: (0,1)} is a subset of BOTH right gap-1 singleton wall cases.
PATS_R6 = [
    ("0",         {}),                                    # 0: unrestricted right
    ("R1",        {1: (0,)}),                             # 1: (l+1, 0) forbidden (p_int / gap-1)
    ("L2_1_R",    {0: (1,), 1: (0, 1), 2: (0, 1)}),       # 2: right gap-1 len>=2 mark
    ("W1_A_R_cl", {0: (0, 1, 2), 1: (0, 1)}),             # 3: right gap-1 len=1 mark (both cases)
    ("L2_2_R",    {1: (1,), 2: (0, 1), 3: (0, 1)}),       # 4: right gap-2 len>=2 mark
    ("W2_A_R",    {0: (1, 2), 1: (0, 1, 2), 2: (0, 1)}),  # 5: right gap-2 len=1 mark (closer)
    ("W2_B_R",    {1: (1, 2), 2: (0, 1, 2), 3: (0, 1)}),  # 6: right gap-2 len=1 mark (farther)
]

# All reachable (left, right) pattern pairs for a single run (a piece has at most one mark,
# so a mark cannot simultaneously sit on both the left and right of a non-mark run).
EXT_PAIRS6 = [
    (i, j)
    for i in (0, 1, 3, 4, 5, 7, 8, 9)
    for j in ((0, 1, 2, 3, 4, 5, 6) if i <= 1 else (0, 1))
]


def ceil_mul(frac):
    """Exact upward-rounded integer representation of frac * 2^30."""
    assert frac >= 0
    return (frac.numerator * S_M + frac.denominator - 1) // frac.denominator


def check_frac_le(num_int, den_int, target_frac):
    """Exact integer test for num_int / den_int <= target_frac."""
    return num_int * target_frac.denominator <= target_frac.numerator * den_int


def sym_f(W, vals, is_v=False):
    """Build vertically symmetric Fraction weight table of length W."""
    arr = [Fraction(0)] * W
    for i, val in enumerate(vals):
        r = i + 1
        arr[r] = val
        arr[(W - r) if is_v else (W - 1 - r)] = val
    return arr


def build_tri_v6_automaton(W):
    """Construct the exact width-W triangular-lattice V6 strip transfer automaton.

    Sweeps column c from row r = 0 to W - 1. The three past neighbors of (c, r) are
    (c - 1, r) = part[r], (c, r - 1) = part[r - 1], and (c - 1, r + 1) = part[r + 1],
    so no extra frontier cell is required.

    Layer-0 seam states s0, sW in {0..5}:
      0: (c-1) OCC, current run length 1
      1: (c-1) OCC, current run length >= 2
      2: (c-1) VAC, (c-2) OCC                                (gap 1 -> f2)
      3: (c-1) VAC, (c-2) VAC, (c-3) OCC                     (gap 2 -> f3)
      4: (c-1..c-3) VAC, (c-2) forbidden by interior row     (left p_int)
      5: (c-1..c-3) VAC, (c-2) not recorded as forbidden     (unrestricted)
    Temporary codes s0 = 6 (at r = 1) and sW in {6..9} (at r = W - 1) relay the
    adjacent interior-row occupancy within the current column without expanding layer 0.
    """
    shifts = [8 + 4 * i for i in range(W)]

    def canon_pack(arr_p, s0, sW):
        mp = [0] * 16
        nxt = 1
        key = s0 | (sW << 4)
        for i in range(W):
            c = arr_p[i]
            if c:
                v = mp[c]
                if not v:
                    v = nxt
                    nxt += 1
                    mp[c] = v
                key |= v << shifts[i]
        return key

    layers = [{} for _ in range(W)]
    states = [[] for _ in range(W)]

    def get_id(r, key):
        d = layers[r]
        sid = d.get(key)
        if sid is None:
            sid = len(states[r])
            d[key] = sid
            states[r].append(key)
        return sid

    get_id(0, 5 | (5 << 4))
    tv_raw = [[] for _ in range(W)]
    to_raw = [[] for _ in range(W)]
    mv_raw = [[] for _ in range(W)]
    mo_raw = [[] for _ in range(W)]
    zero_sids = [[] for _ in range(W)]
    proc = [0] * W
    part = [0] * W

    changed = True
    while changed:
        changed = False
        for r in range(W):
            nr = (r + 1) % W
            st_r = states[r]
            tv_r, to_r, mv_r, mo_r, z_r = tv_raw[r], to_raw[r], mv_raw[r], mo_raw[r], zero_sids[r]
            while proc[r] < len(st_r):
                changed = True
                sid = proc[r]
                proc[r] += 1
                key = st_r[sid]
                s0 = key & 0xF
                sW = (key >> 4) & 0xF
                pbits = key >> 8
                if pbits == 0:
                    z_r.append(sid)
                for i in range(W):
                    part[i] = (pbits >> (4 * i)) & 0xF
                lc = part[r]
                uc = part[r - 1] if r > 0 else 0
                dc = part[r + 1] if r < W - 1 else 0

                if r == 0:
                    pi0 = 1 if part[1] else 0
                    if s0 <= 1:
                        ns0_v = 2
                        m_vac = 0
                    elif s0 == 2:
                        if pi0:
                            ns0_v = 3
                            m_vac = 1
                        else:
                            ns0_v = 6
                            m_vac = 0
                    else:
                        ns0_v = 4 if pi0 else 5
                        m_vac = 0
                    ns0_o = 1 if s0 <= 1 else 0
                    nsW_v = sW
                    nsW_o = sW
                    m_occ = s0 | ((1 if dc else 0) << 3)
                elif r == 1:
                    ap = 1 if s0 == 6 else 0
                    rs0 = 3 if ap else s0
                    ns0_v = rs0
                    ns0_o = rs0
                    nsW_v = sW
                    nsW_o = sW
                    m_vac = 0
                    m_occ = (1 if lc else 0) | ((1 if uc else 0) << 1) | ((1 if dc else 0) << 2) | (ap << 3)
                elif r == W - 2:
                    piW = 1 if part[W - 2] else 0
                    ns0_v = s0
                    ns0_o = s0
                    if sW >= 2:
                        nsW_v = (sW + 4) if piW else sW
                        nsW_o = sW + 4
                    else:
                        nsW_v = sW
                        nsW_o = sW
                    m_vac = 0
                    m_occ = (1 if lc else 0) | ((1 if uc else 0) << 1) | ((1 if dc else 0) << 2)
                elif r == W - 1:
                    if sW >= 6:
                        old_sW = sW - 4
                        piW = 1
                    else:
                        old_sW = sW
                        piW = 0
                    ns0_v = s0
                    ns0_o = s0
                    ap = 1 if (old_sW == 2 and uc != 0) else 0
                    if old_sW <= 1:
                        nsW_v = 2
                    elif old_sW == 2:
                        nsW_v = 3
                    else:
                        nsW_v = 4 if piW else 5
                    nsW_o = 1 if old_sW <= 1 else 0
                    m_vac = ap
                    m_occ = old_sW | ((1 if uc else 0) << 3)
                else:
                    ns0_v = s0
                    ns0_o = s0
                    nsW_v = sW
                    nsW_o = sW
                    m_vac = 0
                    m_occ = (1 if lc else 0) | ((1 if uc else 0) << 1) | ((1 if dc else 0) << 2)

                if lc == 0:
                    tv = get_id(nr, (pbits << 8) | ns0_v | (nsW_v << 4))
                else:
                    appears = any(part[ii] == lc for ii in range(W) if ii != r)
                    other_nz = any(part[ii] != 0 and part[ii] != lc for ii in range(W) if ii != r)
                    if appears:
                        old = part[r]
                        part[r] = 0
                        tv = get_id(nr, canon_pack(part, ns0_v, nsW_v))
                        part[r] = old
                    elif not other_nz:
                        tv = -1
                    else:
                        tv = -2

                lst = part[:]
                nb = [x for x in (lc, uc, dc) if x]
                if not nb:
                    lst[r] = 15
                else:
                    m = min(nb)
                    lst[r] = m
                    if len(nb) > 1:
                        for ii in range(W):
                            if lst[ii] in nb:
                                lst[ii] = m
                to = get_id(nr, canon_pack(lst, ns0_o, nsW_o))
                tv_r.append(tv)
                to_r.append(to)
                mv_r.append(m_vac)
                mo_r.append(m_occ)

    lens = [len(states[r]) for r in range(W)]
    s0_layer0 = array("B", (key & 0xF for key in states[0]))
    tv_arr, to_arr, mv_arr, mo_arr = [], [], [], []
    for r in range(W):
        n_nr = lens[(r + 1) % W]
        dead_id = n_nr
        acc_id = n_nr + 1
        tv_arr.append(array("i", (acc_id if t == -1 else (dead_id if t == -2 else t) for t in tv_raw[r])))
        to_arr.append(array("i", to_raw[r]))
        mv_arr.append(array("B", mv_raw[r]))
        mo_arr.append(array("B", mo_raw[r]))
    return {
        "W": W,
        "lens": lens,
        "tv": tv_arr,
        "to": to_arr,
        "mv": mv_arr,
        "mo": mo_arr,
        "zero": zero_sids,
        "s0_0": s0_layer0,
    }


def self_test_polyhexes():
    """Verify exact polyhex counts H(1..7), the 3-orientation x D-phase Fraction product
    identity, exact interior-bond preservation, and every V6 forbidden-cell rule on all
    1,059 fixed polyhexes of sizes n = 1..6.
    """
    by_n = {1: [frozenset([(0, 0)])]}
    for n in range(2, 8):
        nxt = set()
        for p in by_n[n - 1]:
            root = min(p)
            for x, y in p:
                for dx, dy in DIRS:
                    w = (x + dx, y + dy)
                    if w not in p and w > root:
                        nxt.add(p | {w})
        by_n[n] = list(nxt)
    assert [len(by_n[n]) for n in range(1, 8)] == [1, 3, 11, 44, 186, 814, 3652]

    D = 3
    z_t = [Fraction(0), Fraction(1, 4), Fraction(2, 9), Fraction(0)]
    h_t = [Fraction(0), Fraction(11, 10), Fraction(13, 10), Fraction(0)]
    v_t = [Fraction(0), Fraction(7, 8), Fraction(6, 5), Fraction(7, 8)]
    beta_t = Fraction(3, 11)
    Q_t = Fraction(17, 16)
    B_t = h_t[1] * h_t[2] * (v_t[1] ** 2) * (v_t[2] ** 2) * (v_t[3] ** 2)
    J_t = beta_t * B_t * z_t[1] * z_t[2]
    K_t = Q_t * B_t

    def rot60(S):
        return frozenset((-y, x + y) for x, y in S)

    for n in range(1, 7):
        for S in by_n[n]:
            I_S = sum(1 for x, y in S for dx, dy in ((1, 0), (0, 1), (-1, 1)) if (x + dx, y + dy) in S)
            P_S = 6 * n - 2 * I_S
            assert P_S % 2 == 0 and P_S <= 4 * n + 2
            prod_W = Fraction(1)
            S_ori = S
            for _ori in range(3):
                for phase in range(D):
                    Sp = frozenset((x, y + phase) for x, y in S_ori)
                    w_pl = Fraction(1)
                    for x, y in Sp:
                        r = y % D
                        w_pl *= beta_t if r == 0 else z_t[r]
                        if (x + 1, y) in Sp and r != 0:
                            w_pl *= h_t[r]
                        if (x, y + 1) in Sp:
                            w_pl *= v_t[r + 1]
                        if (x - 1, y + 1) in Sp:
                            w_pl *= v_t[r + 1]
                    seam_runs = 0
                    for sy in sorted({y for _, y in Sp if y % D == 0}):
                        xs = sorted(x for x, y in Sp if y == sy)
                        for idx_x, xv in enumerate(xs):
                            if idx_x == 0 or xv != xs[idx_x - 1] + 1:
                                seam_runs += 1
                    w_pl /= Q_t ** seam_runs
                    prod_W *= w_pl

                    k0 = min(y for _, y in Sp) // D
                    rc = min((y, x) for x, y in Sp if k0 * D <= y <= (k0 + 1) * D)
                    visited = set()
                    pieces = []

                    def visit(k, mark, mark_y, mark_parent_case, forb_set, is_root=False):
                        y_lo, y_hi = k * D, (k + 1) * D
                        comp = set(mark)
                        q = deque(mark)
                        while q:
                            cx, cy = q.popleft()
                            for dx, dy in DIRS:
                                nx, ny = cx + dx, cy + dy
                                if y_lo <= ny <= y_hi and (nx, ny) in Sp and (nx, ny) not in comp and (nx, ny) not in visited:
                                    comp.add((nx, ny))
                                    q.append((nx, ny))
                        assert comp.isdisjoint(forb_set)
                        visited.update(comp)
                        pieces.append((k, comp))

                        if is_root:
                            assert all(y >= y_lo for _, y in Sp)
                        for is_bot in ((False,) if is_root else (True, False)):
                            seam_y = y_lo if is_bot else y_hi
                            nk = k - 1 if is_bot else k + 1

                            def to_global(u, r):
                                return (u + r, seam_y - r) if is_bot else (u, seam_y + r)

                            xs = sorted(x for x, y in comp if y == seam_y)
                            runs = []
                            ii = 0
                            while ii < len(xs):
                                jj = ii
                                while jj + 1 < len(xs) and xs[jj + 1] == xs[jj] + 1:
                                    jj += 1
                                runs.append((xs[ii], xs[jj]))
                                ii = jj + 1
                            m_ab = None
                            if seam_y == mark_y:
                                mxs = sorted(x for x, _ in mark)
                                m_ab = (mxs[0], mxs[-1])

                            int_f = set()
                            if is_bot:
                                for x, y in comp:
                                    if y == y_lo + 1:
                                        if (x, y_lo) not in comp:
                                            int_f.add(x)
                                        if (x + 1, y_lo) not in comp:
                                            int_f.add(x + 1)
                            else:
                                for x, y in comp:
                                    if y == y_hi - 1:
                                        if (x, y_hi) not in comp:
                                            int_f.add(x)
                                        if (x - 1, y_hi) not in comp:
                                            int_f.add(x - 1)

                            nm_runs = [(a, b) for a, b in runs if (a, b) != m_ab]
                            prev_ab = None
                            prev_case = None
                            for ir, (a, b) in enumerate(nm_runs):
                                f = set()
                                if prev_ab is not None and a - prev_ab[1] - 1 in (1, 2):
                                    pa, pb = prev_ab
                                    f |= {to_global(pb, 0), to_global(pb, 1), to_global(pb - 1, 1)}
                                    if pb > pa:
                                        f |= {to_global(pb - 1, 0), to_global(pb - 2, 1)}
                                        if prev_case == "yes":
                                            f |= {to_global(pb + 1, 0), to_global(pb + 1, 1),
                                                  to_global(pb, 2), to_global(pb - 1, 2)}
                                    elif prev_case == "A":
                                        f |= {to_global(pb + 1, 0), to_global(pb + 1, 1),
                                              to_global(pb, 2), to_global(pb - 1, 2)}
                                    elif prev_case == "B":
                                        f |= {to_global(pb - 1, 0), to_global(pb - 2, 1),
                                              to_global(pb - 1, 2), to_global(pb - 2, 2)}
                                if ir + 1 < len(nm_runs) and nm_runs[ir + 1][0] == b + 2:
                                    f.add(to_global(b + 2, 0))
                                if (a - 2) in int_f:
                                    f.add(to_global(a - 2, 0))
                                if (b + 2) in int_f:
                                    f.add(to_global(b + 2, 0))
                                if m_ab is not None:
                                    ma, mb = m_ab
                                    ml = mb - ma + 1
                                    if mb < a and a - mb - 1 in (1, 2):
                                        f |= {to_global(mb, 0), to_global(mb, 1), to_global(mb - 1, 1)}
                                        if ml >= 2:
                                            f |= {to_global(mb - 1, 0), to_global(mb - 2, 1)}
                                        elif mark_parent_case == "A":
                                            f |= {to_global(mb + 1, 0), to_global(mb + 1, 1),
                                                  to_global(mb, 2), to_global(mb - 1, 2)}
                                        elif mark_parent_case == "B":
                                            f |= {to_global(mb - 1, 0), to_global(mb - 2, 1),
                                                  to_global(mb - 1, 2), to_global(mb - 2, 2)}
                                    if b < ma and ma - b - 1 in (1, 2):
                                        f |= {to_global(ma, 0), to_global(ma, 1), to_global(ma - 1, 1)}
                                        if ml >= 2:
                                            f |= {to_global(ma + 1, 0), to_global(ma + 1, 1)}
                                        elif mark_parent_case == "A":
                                            f |= {to_global(ma + 1, 0), to_global(ma + 1, 1),
                                                  to_global(ma, 2), to_global(ma - 1, 2)}
                                        elif mark_parent_case == "B":
                                            f |= {to_global(ma - 1, 0), to_global(ma - 2, 1),
                                                  to_global(ma - 1, 2), to_global(ma - 2, 2)}

                                child_pcase = None
                                if a == b:
                                    c_to_g = (lambda u, r: (u, seam_y + r)) if is_bot else (lambda u, r: (u + r, seam_y - r))
                                    if c_to_g(b, 1) in comp:
                                        child_pcase = "A"
                                    else:
                                        assert c_to_g(b - 1, 1) in comp
                                        child_pcase = "B"
                                child_comp = visit(nk, {(x, seam_y) for x in range(a, b + 1)}, seam_y, child_pcase, f)
                                if a == b:
                                    if len(child_comp) == 1:
                                        prev_case = "triv"
                                    elif to_global(b, 1) in child_comp:
                                        prev_case = "A"
                                    else:
                                        assert to_global(b - 1, 1) in child_comp
                                        prev_case = "B"
                                else:
                                    prev_case = "yes" if to_global(b, 1) in child_comp else "no"
                                prev_ab = (a, b)
                        return comp

                    visit(k0, {(rc[1], rc[0])}, None, None, set(), is_root=True)
                    assert visited == Sp
                    for x, y in Sp:
                        r = y % D
                        if r != 0 and (x + 1, y) in Sp:
                            assert any((x, y) in c and (x + 1, y) in c for _, c in pieces)
                        if 1 <= r <= D - 2:
                            if (x, y + 1) in Sp:
                                assert any((x, y) in c and (x, y + 1) in c for _, c in pieces)
                            if (x - 1, y + 1) in Sp:
                                assert any((x, y) in c and (x - 1, y + 1) in c for _, c in pieces)
                S_ori = rot60(S_ori)
            assert prod_W == (J_t ** (3 * n)) / (K_t ** (P_S // 2))


def self_test_v6_automaton_W4():
    """Verify the W = 4 V6 automaton and prefix/suffix/mark-wall recurrence against exact
    brute-force connected-piece enumeration on [-2, 2] x [0, 3] (all pattern/mark-r1 cases)
    and on gap-2 test boxes [-5, 0] and [0, 5].
    """
    W = 4
    auto = build_tri_v6_automaton(W)
    z_arr = [0.0, 0.21, 0.19, 0.0]
    h_arr = [0.0, 0.91, 1.07, 0.0]
    v_arr = [0.0, 0.83, 1.13, 0.83]
    s1, s2, sc = 1.15, 0.43, 0.39
    f2, f3, p_int = 0.58, 0.74, 0.89
    pW1 = [0.57, 0.69]
    pW2 = [0.64, 0.74]

    lens = auto["lens"]
    n0, n1 = lens[0], lens[1]
    tv_all, to_all, mv_all, mo_all = auto["tv"], auto["to"], auto["mv"], auto["mo"]
    zero_all, s0_0 = auto["zero"], auto["s0_0"]
    tv0, to0, mv0, mo0, z0 = tv_all[0], to_all[0], mv_all[0], mo_all[0], zero_all[0]

    w_seam = (s2 / s1, sc, s1 * f2, s1 * f3, s1 * p_int, s1)
    w_occ = [None] * W
    w_r1_np = None
    w_v0 = [p_int if m else 1.0 for m in mv0]
    w_vW = [p_int if m else 1.0 for m in mv_all[W - 1]]
    w_mark0 = [v_arr[1] if (m & 8) else 1.0 for m in mo0]

    for r in range(W):
        mo_r = mo_all[r]
        if r == 0 or r == W - 1:
            vf = v_arr[1] if r == 0 else v_arr[W - 1]
            wt = w_seam + (0.0, 0.0) + tuple(w * vf for w in w_seam)
            w_occ[r] = [wt[m] for m in mo_r]
        else:
            zr, hr, vr, vr1 = z_arr[r], h_arr[r], v_arr[r], v_arr[r + 1]
            base = tuple(
                zr * (hr if (m & 1) else 1.0) * (vr if (m & 2) else 1.0) * (vr1 if (m & 4) else 1.0)
                for m in range(8)
            )
            rw = base + tuple(w * p_int for w in base) if r == 1 else base
            w_occ[r] = [rw[m] for m in mo_r]
            if r == 1:
                w_r1_np = [rw[m & 7] for m in mo_r]

    def bwd_rows(vec0, forb_rows=(), sup_p=False):
        cur = vec0
        for r in range(W - 1, 0, -1):
            ce = cur + [0.0, 1.0]
            tv_r, to_r = tv_all[r], to_all[r]
            forb = r in forb_rows
            wo_r = w_r1_np if (r == 1 and sup_p) else w_occ[r]
            if r == W - 1:
                nxt = (
                    [wv * ce[a] for a, wv in zip(tv_r, w_vW)]
                    if forb
                    else [wv * ce[a] + wo * ce[b] for a, b, wv, wo in zip(tv_r, to_r, w_vW, wo_r)]
                )
            else:
                nxt = (
                    [ce[a] for a in tv_r]
                    if forb
                    else [ce[a] + wo * ce[b] for a, b, wo in zip(tv_r, to_r, wo_r)]
                )
            for z in zero_all[r]:
                nxt[z] = 0.0
            cur = nxt
        return cur

    def fwd_rows(vec1, forb_rows=(), reset_start=True, sup_p=False):
        cur = vec1
        for r in range(1, W):
            nr = (r + 1) % W
            n_nr = lens[nr]
            nxt = [0.0] * (n_nr + 2)
            tv_r, to_r = tv_all[r], to_all[r]
            forb = r in forb_rows
            wo_r = w_r1_np if (r == 1 and sup_p) else w_occ[r]
            if r == W - 1:
                if forb:
                    for val, a, wv in zip(cur, tv_r, w_vW):
                        if val:
                            nxt[a] += val * wv
                else:
                    for val, a, b, wv, wo in zip(cur, tv_r, to_r, w_vW, wo_r):
                        if val:
                            nxt[a] += val * wv
                            nxt[b] += val * wo
            else:
                if forb:
                    for val, a in zip(cur, tv_r):
                        if val:
                            nxt[a] += val
                else:
                    for val, a, b, wo in zip(cur, tv_r, to_r, wo_r):
                        if val:
                            nxt[a] += val
                            nxt[b] += val * wo
            cur = nxt[:n_nr]
        if reset_start:
            cur[0] = 1.0
        return cur

    def step_col_fwd(vec0, forb_rows=(), reset_start=True, sup_p0=False):
        nxt1 = [0.0] * (n1 + 2)
        if 0 in forb_rows:
            if sup_p0:
                for val, a in zip(vec0, tv0):
                    if val:
                        nxt1[a] += val
            else:
                for val, a, wv in zip(vec0, tv0, w_v0):
                    if val:
                        nxt1[a] += val * wv
        else:
            if sup_p0:
                for val, a, b, wo in zip(vec0, tv0, to0, w_occ[0]):
                    if val:
                        nxt1[a] += val
                        nxt1[b] += val * wo
            else:
                for val, a, b, wv, wo in zip(vec0, tv0, to0, w_v0, w_occ[0]):
                    if val:
                        nxt1[a] += val * wv
                        nxt1[b] += val * wo
        return fwd_rows(nxt1[:n1], forb_rows, reset_start, sup_p0)

    c1e_emp = bwd_rows([0.0] * n0, (1, 2, 3), sup_p=False) + [0.0, 1.0]
    bwd_emp = [wv * c1e_emp[a] for a, wv in zip(tv0, w_v0)]
    for z in z0:
        bwd_emp[z] = 0.0

    def check_box(xmin, xmax, extra_forb, fd_L, fd_R, forb_mark_r1=False):
        forb = {(-1, 0), (1, 0)} | set(extra_forb)
        if forb_mark_r1:
            forb.add((0, 1))
        for d, rows in fd_L.items():
            for r in rows:
                forb.add((-1 - d, r))
        for d, rows in fd_R.items():
            for r in rows:
                forb.add((1 + d, r))
        free = [(x, y) for x in range(xmin, xmax + 1) for y in range(W) if (x, y) not in forb and (x, y) != (0, 0)]
        nf = len(free)
        tot = 0.0
        for mask in range(1 << nf):
            cells = {(0, 0)}
            for i in range(nf):
                if (mask >> i) & 1:
                    cells.add(free[i])
            seen = {(0, 0)}
            q = [(0, 0)]
            while q:
                cx, cy = q.pop()
                for dx, dy in DIRS:
                    p = (cx + dx, cy + dy)
                    if p in cells and p not in seen:
                        seen.add(p)
                        q.append(p)
            if len(seen) != len(cells):
                continue
            w = 1.0
            for x, y in cells:
                if 1 <= y <= W - 2:
                    w *= z_arr[y]
                    if (x - 1, y) in cells:
                        w *= h_arr[y]
                if y >= 1:
                    if (x, y - 1) in cells:
                        w *= v_arr[y]
                    if (x + 1, y - 1) in cells:
                        w *= v_arr[y]
            for is_bot in (True, False):
                seam_y = 0 if is_bot else W - 1
                xs = sorted(x for x, y in cells if y == seam_y)
                runs = []
                ii = 0
                while ii < len(xs):
                    jj = ii
                    while jj + 1 < len(xs) and xs[jj + 1] == xs[jj] + 1:
                        jj += 1
                    runs.append((xs[ii], xs[jj]))
                    ii = jj + 1
                nm = [(a, b) for a, b in runs if not (is_bot and a == 0 and b == 0)]
                for ir, (a, b) in enumerate(nm):
                    rl = b - a + 1
                    w *= s1 if rl == 1 else s2 * (sc ** (rl - 2))
                    has_g1 = ir > 0 and nm[ir - 1][1] == a - 2
                    has_g2 = ir > 0 and nm[ir - 1][1] == a - 3
                    first_after = is_bot and a > 0 and (ir == 0 or nm[ir - 1][1] < 0)
                    last_before = is_bot and b < 0 and (ir == len(nm) - 1 or nm[ir + 1][0] >= 1)
                    if first_after and 1 <= a - 1 <= 2:
                        g = a - 1
                        w *= pW1[g - 1] if rl == 1 else pW2[g - 1]
                    elif has_g1:
                        w *= f2
                    elif has_g2:
                        w *= f3
                    elif is_bot:
                        if (a - 2, 0) not in cells and (a - 2, 1) in cells:
                            w *= p_int
                    else:
                        if (a - 2, W - 1) not in cells and ((a - 2, W - 2) in cells or (a - 1, W - 2) in cells):
                            w *= p_int
                    if last_before and 1 <= -b - 1 <= 2:
                        g = -b - 1
                        w *= pW1[g - 1] if rl == 1 else pW2[g - 1]
                    elif is_bot:
                        if (b + 2, 0) not in cells and ((b + 1, 1) in cells or (b + 2, 1) in cells):
                            w *= p_int
                    else:
                        if (b + 2, W - 1) not in cells and (b + 2, W - 2) in cells:
                            w *= p_int
            tot += w

        fL = {}
        for x in range(min(xmin, -3), 0):
            d = -1 - x
            fr = set(fd_L.get(d, ()))
            if x < xmin:
                fr = {0, 1, 2, 3}
            for ex, ey in extra_forb:
                if ex == x:
                    fr.add(ey)
            if d == 0:
                fr.add(0)
            fL[d] = tuple(sorted(fr))
        max_dL = max(2, -1 - xmin)
        dirty = [0.0] * n0
        dirty[0] = 1.0
        clean = [0.0] * n0
        for d in range(max_dL, -1, -1):
            fr = fL.get(d, ())
            sup_p = d == 0
            if d < 2:
                nx1 = [0.0] * (n1 + 2)
                if sup_p:
                    for val, a in zip(clean, tv0):
                        if val:
                            nx1[a] += val
                else:
                    for val, a, wv in zip(clean, tv0, w_v0):
                        if val:
                            nx1[a] += val * wv
                clean = fwd_rows(nx1[:n1], fr, reset_start=False, sup_p=sup_p)
            elif d == 2:
                nx1 = [0.0] * (n1 + 2)
                for val, a, wv in zip(dirty, tv0, w_v0):
                    if val:
                        nx1[a] += val * wv
                clean = fwd_rows(nx1[:n1], fr, reset_start=True, sup_p=sup_p)
            dirty = step_col_fwd(dirty, fr, reset_start=True, sup_p0=sup_p)
            if 1 <= d <= 2:
                for sid, (val, s0) in enumerate(zip(dirty, s0_0)):
                    if val:
                        if s0 == 0:
                            clean[sid] += val * pW1[d - 1]
                        elif s0 == 1:
                            clean[sid] += val * pW2[d - 1]
        nx1 = [0.0] * (n1 + 2)
        for val, b, wm in zip(clean, to0, w_mark0):
            if val:
                nx1[b] += val * wm
        cur = fwd_rows(nx1[:n1], (1,) if forb_mark_r1 else (), reset_start=False, sup_p=True)

        fR = {}
        max_dR = max(2, xmax)
        for d in range(max_dR + 1):
            x = 1 + d
            fr = set(fd_R.get(d, ()))
            if x > xmax:
                fr = {0, 1, 2, 3}
            for ex, ey in extra_forb:
                if ex == x:
                    fr.add(ey)
            if d == 0:
                fr.add(0)
            fR[d] = tuple(sorted(fr))
        db = [None] * (max_dR + 2)
        db[max_dR + 1] = bwd_emp
        for d in range(max_dR, -1, -1):
            fr = fR[d]
            sup_p = d == 1
            c1 = bwd_rows(db[d + 1], fr, sup_p=sup_p)
            c1e = c1 + [0.0, 1.0]
            if 0 in fr:
                nx0 = [c1e[a] for a in tv0] if sup_p else [wv * c1e[a] for a, wv in zip(tv0, w_v0)]
            else:
                nx0 = (
                    [c1e[a] + wo * c1e[b] for a, b, wo in zip(tv0, to0, w_occ[0])]
                    if sup_p
                    else [wv * c1e[a] + wo * c1e[b] for a, b, wv, wo in zip(tv0, to0, w_v0, w_occ[0])]
                )
            for z in z0:
                nx0[z] = 0.0
            db[d] = nx0
        cn = db[3]
        for d in (2, 1):
            fr = fR[d]
            fr_n = fR.get(d + 1, (0, 1, 2, 3))
            sup_p = d == 1
            c1v = bwd_rows(cn, fr, sup_p=sup_p)
            cve = c1v + [0.0, 1.0]
            if d + 1 <= max_dR:
                d1n = bwd_rows(db[d + 2], fr_n, sup_p=False)
                d1e = d1n + [0.0, 1.0]
                de1 = [wv * d1e[a] for a, wv in zip(tv0, w_v0)]
                de2 = [0.0] * n0 if (0 in fr_n) else [d1e[b] * wm for b, wm in zip(to0, w_mark0)]
                for z in z0:
                    de1[z] = 0.0
                    de2[z] = 0.0
            else:
                de1 = bwd_emp
                de2 = [0.0] * n0
            c1e1 = bwd_rows(de1, fr, sup_p=sup_p)
            c1e2 = bwd_rows(de2, fr, sup_p=sup_p)
            if 0 in fr:
                nx0 = [cve[a] for a in tv0] if sup_p else [wv * cve[a] for a, wv in zip(tv0, w_v0)]
            else:
                w1, w2 = s1 * pW1[d - 1], s2 * pW2[d - 1]
                nx0 = (
                    [cve[a] + (w1 * c1e1[b] + w2 * c1e2[b]) * wm for a, b, wm in zip(tv0, to0, w_mark0)]
                    if sup_p
                    else [wv * cve[a] + (w1 * c1e1[b] + w2 * c1e2[b]) * wm for a, b, wv, wm in zip(tv0, to0, w_v0, w_mark0)]
                )
            for z in z0:
                nx0[z] = 0.0
            cn = nx0
        c10 = bwd_rows(cn, fR[0], sup_p=True)
        c0e = c10 + [0.0, 1.0]
        sf = [c0e[a] for a in tv0]
        for z in z0:
            sf[z] = 0.0
        au = sum(a * b for a, b in zip(cur, sf))
        assert abs(tot - au) <= 1e-11 * max(1.0, tot)

    for fd in [{}, {1: (0,)}, {1: (0, 1), 2: (1,)}, {0: (0, 1), 1: (0, 1, 2), 2: (1, 2)}]:
        check_box(-2, 2, (), fd, {}, False)
        check_box(-2, 2, (), {}, fd, False)
        check_box(-2, 2, (), fd, {}, True)
    check_box(-5, 0, {(-5, 2), (-5, 3), (-4, 2), (-4, 3), (-3, 3), (-2, 3)}, {}, {}, False)
    check_box(0, 5, {(5, 2), (5, 3), (4, 2), (4, 3), (3, 3), (2, 3)}, {}, {}, False)


def certify_tri_v6_exact(
    W, z_frac, h_frac, v_frac, s1, s2, sc, f2, f3, p_int, pW1, pW2, pL1, pL2,
    w_pot8, beta, Q, L_check
):
    """Exact upward-rounded integer verification for a width-W triangular V6 strip.

    Returns exact rationals (J, K) where:
        B = (prod_{r=1}^{D-1} h_r) * (prod_{r=1}^{D} v_r^2),
        J = beta * B * prod_{r=1}^{D-1} z_r,
        K = Q * B.
    """
    assert W >= 4
    assert v_frac[1] <= 1 and v_frac[W - 1] <= 1
    assert all(z_frac[r] > 0 and h_frac[r] > 0 for r in range(1, W - 1))
    assert all(v_frac[r] > 0 for r in range(1, W))
    assert all(z_frac[r] == z_frac[W - 1 - r] for r in range(1, W - 1))
    assert all(h_frac[r] == h_frac[W - 1 - r] for r in range(1, W - 1))
    assert all(v_frac[r] == v_frac[W - r] for r in range(1, W))
    assert s1 > 0 and s2 > 0 and sc > 0 and beta > 0 and Q > 0
    assert 0 < p_int <= 1 and 0 < f2 <= 1 and 0 < f3 <= 1
    G = 2
    assert len(pW1) == 2 and len(pW2) == 2 and len(pL1) == 2 and len(pL2) == 2
    assert all(0 < x <= 1 for x in pW1 + pW2 + pL1 + pL2)
    wL1, wL2, wWA, wWB, wL1_2, wL2_2, wWA_2, wWB_2 = w_pot8
    assert wWA > 0 and wWA <= wWB and wWA <= wL2 and wL1 > 0
    assert wWA_2 > 0 and wWA_2 <= wWB_2 and wWA_2 <= wL2_2 and wL1_2 > 0

    auto = build_tri_v6_automaton(W)
    lens = auto["lens"]
    n0, n1 = lens[0], lens[1]
    tv_all, to_all, mv_all, mo_all = auto["tv"], auto["to"], auto["mv"], auto["mo"]
    zero_all, s0_0 = auto["zero"], auto["s0_0"]
    tv0, to0, mv0, mo0, z0 = tv_all[0], to_all[0], mv_all[0], mo_all[0], zero_all[0]
    assert z0 == [0]

    # 1. Exact upward-rounded integer multipliers at scale S_M = 2^30
    w_seam_f = (s2 / s1, sc, s1 * f2, s1 * f3, s1 * p_int, s1)
    p_int_i = ceil_mul(p_int)
    v1_i = ceil_mul(v_frac[1])
    w_v0_i = [p_int_i if m else S_M for m in mv0]
    w_vW_i = [p_int_i if m else S_M for m in mv_all[W - 1]]
    w_mark0_i = [v1_i if (m & 8) else S_M for m in mo0]

    w_occ_i = [None] * W
    w_r1_np_i = None
    for r in range(W):
        mo_r = mo_all[r]
        if r == 0 or r == W - 1:
            vf = v_frac[1] if r == 0 else v_frac[W - 1]
            wt_f = w_seam_f + (Fraction(0), Fraction(0)) + tuple(x * vf for x in w_seam_f)
            wt_i = tuple(ceil_mul(x) for x in wt_f)
            w_occ_i[r] = [wt_i[m] for m in mo_r]
        else:
            zr, hr, vr, vr1 = z_frac[r], h_frac[r], v_frac[r], v_frac[r + 1]
            base_f = tuple(
                zr * (hr if (m & 1) else 1) * (vr if (m & 2) else 1) * (vr1 if (m & 4) else 1)
                for m in range(8)
            )
            rw_f = base_f + tuple(x * p_int for x in base_f) if r == 1 else base_f
            rw_i = tuple(ceil_mul(x) for x in rw_f)
            w_occ_i[r] = [rw_i[m] for m in mo_r]
            if r == 1:
                w_r1_np_i = [rw_i[m & 7] for m in mo_r]

    # 2. Untrusted floating-point oracle proposing candidate integer vectors F, B
    w_occ_fl = [[x / S_M for x in arr] for arr in w_occ_i]
    w_v0_fl = [x / S_M for x in w_v0_i]
    w_vW_fl = [x / S_M for x in w_vW_i]

    def bwd_fl(vec):
        cur = vec
        for r in range(W - 1, -1, -1):
            ce = cur + [0.0, 1.0]
            tv_r, to_r, wo_r = tv_all[r], to_all[r], w_occ_fl[r]
            if r == W - 1:
                nxt = [wv * ce[a] + wo * ce[b] for a, b, wv, wo in zip(tv_r, to_r, w_vW_fl, wo_r)]
            elif r == 0:
                nxt = [wv * ce[a] + wo * ce[b] for a, b, wv, wo in zip(tv_r, to_r, w_v0_fl, wo_r)]
            else:
                nxt = [ce[a] + wo * ce[b] for a, b, wo in zip(tv_r, to_r, wo_r)]
            for z in zero_all[r]:
                nxt[z] = 0.0
            cur = nxt
        return cur

    def fwd_fl(vec):
        cur = vec
        for r in range(W):
            nr = (r + 1) % W
            n_nr = lens[nr]
            nxt = [0.0] * (n_nr + 2)
            tv_r, to_r, wo_r = tv_all[r], to_all[r], w_occ_fl[r]
            if r == W - 1:
                for val, a, b, wv, wo in zip(cur, tv_r, to_r, w_vW_fl, wo_r):
                    if val:
                        nxt[a] += val * wv
                        nxt[b] += val * wo
            elif r == 0:
                for val, a, b, wv, wo in zip(cur, tv_r, to_r, w_v0_fl, wo_r):
                    if val:
                        nxt[a] += val * wv
                        nxt[b] += val * wo
            else:
                for val, a, b, wo in zip(cur, tv_r, to_r, wo_r):
                    if val:
                        nxt[a] += val
                        nxt[b] += val * wo
            cur = nxt[:n_nr]
        for z in z0:
            cur[z] = 0.0
        cur[0] = 1.0
        return cur

    def accel_fl(init, fn):
        x = init[:]
        pn = 0.0
        ppn = 0.0
        for it in range(1, 250):
            nx = fn(x)
            mx = max(nx)
            if mx > 1e9 or not math.isfinite(mx):
                raise RuntimeError("Oracle diverged")
            norm = sum(abs(a - b) for a, b in zip(nx, x))
            if norm < 1e-9 * max(1.0, sum(nx)):
                return nx
            if it >= 10 and it % 6 == 0 and pn > 0 and ppn > 0:
                rh1 = norm / pn
                rh2 = pn / ppn
                if 0.1 < rh1 < 0.997 and abs(rh1 - rh2) < 0.02:
                    st = min(0.9 * rh1 / (1.0 - rh1), 30.0)
                    cand = [max(0.0, a + st * (a - b)) for a, b in zip(nx, x)]
                    if init[0] == 1.0:
                        cand[0] = 1.0
                    if max(cand) < 1e9:
                        x = cand
                        pn = 0.0
                        ppn = 0.0
                        continue
            ppn = pn
            pn = norm
            x = nx
        raise RuntimeError("Oracle did not converge")

    bw_fl = accel_fl([0.0] * n0, bwd_fl)
    fw0 = [0.0] * n0
    fw0[0] = 1.0
    fw_fl = accel_fl(fw0, fwd_fl)
    del w_occ_fl, w_v0_fl, w_vW_fl

    z0_set = set(z0)
    B = [0 if i in z0_set else math.ceil(bw_fl[i] * S_V * 1.00005) + 64 for i in range(n0)]
    F = [S_V if i == 0 else (0 if i in z0_set else math.ceil(fw_fl[i] * S_V * 1.00005) + 64) for i in range(n0)]
    del bw_fl, fw_fl

    # 3. Exact upward-rounded integer transfer sweeps
    def bwd_int_rows(vec0, forb_rows=(), suppress_r1_pint=False):
        cur = vec0
        for r in range(W - 1, 0, -1):
            ce = cur + [0, S_V]
            tv_r, to_r = tv_all[r], to_all[r]
            forb = r in forb_rows
            wo_r = w_r1_np_i if (r == 1 and suppress_r1_pint) else w_occ_i[r]
            if r == W - 1:
                if forb:
                    nxt = [(wv * ce[a] + M_MASK) >> 30 for a, wv in zip(tv_r, w_vW_i)]
                else:
                    nxt = [(wv * ce[a] + wo * ce[b] + M_MASK) >> 30 for a, b, wv, wo in zip(tv_r, to_r, w_vW_i, wo_r)]
            else:
                if forb:
                    nxt = [ce[a] for a in tv_r]
                else:
                    nxt = [ce[a] + ((wo * ce[b] + M_MASK) >> 30) for a, b, wo in zip(tv_r, to_r, wo_r)]
            for z in zero_all[r]:
                nxt[z] = 0
            cur = nxt
        return cur

    def bwd_int_sweep(vec0):
        c1 = bwd_int_rows(vec0)
        ce = c1 + [0, S_V]
        nxt = [(wv * ce[a] + wo * ce[b] + M_MASK) >> 30 for a, b, wv, wo in zip(tv0, to0, w_v0_i, w_occ_i[0])]
        for z in z0:
            nxt[z] = 0
        return nxt

    def fwd_int_rows(vec1, forb_rows=(), reset_start=True, suppress_r1_pint=False):
        cur = vec1
        for r in range(1, W):
            nr = (r + 1) % W
            n_nr = lens[nr]
            nxt = [0] * (n_nr + 2)
            tv_r, to_r = tv_all[r], to_all[r]
            forb = r in forb_rows
            wo_r = w_r1_np_i if (r == 1 and suppress_r1_pint) else w_occ_i[r]
            if r == W - 1:
                if forb:
                    for val, a, wv in zip(cur, tv_r, w_vW_i):
                        if val:
                            nxt[a] += val * wv
                else:
                    for val, a, b, wv, wo in zip(cur, tv_r, to_r, w_vW_i, wo_r):
                        if val:
                            nxt[a] += val * wv
                            nxt[b] += val * wo
            else:
                if forb:
                    for val, a in zip(cur, tv_r):
                        if val:
                            nxt[a] += val << 30
                else:
                    for val, a, b, wo in zip(cur, tv_r, to_r, wo_r):
                        if val:
                            nxt[a] += val << 30
                            nxt[b] += val * wo
            cur = [(v + M_MASK) >> 30 for v in nxt[:n_nr]]
        if reset_start:
            cur[0] = S_V
        return cur

    def fwd_int_col(vec0, forb_rows=(), reset_start=True, sup_p0=False):
        nxt1 = [0] * (n1 + 2)
        if 0 in forb_rows:
            if sup_p0:
                for val, a in zip(vec0, tv0):
                    if val:
                        nxt1[a] += val << 30
            else:
                for val, a, wv in zip(vec0, tv0, w_v0_i):
                    if val:
                        nxt1[a] += val * wv
        else:
            if sup_p0:
                for val, a, b, wo in zip(vec0, tv0, to0, w_occ_i[0]):
                    if val:
                        nxt1[a] += val << 30
                        nxt1[b] += val * wo
            else:
                for val, a, b, wv, wo in zip(vec0, tv0, to0, w_v0_i, w_occ_i[0]):
                    if val:
                        nxt1[a] += val * wv
                        nxt1[b] += val * wo
        return fwd_int_rows([(v + M_MASK) >> 30 for v in nxt1[:n1]], forb_rows, reset_start, sup_p0)

    def mark_col_int(vec, forb_r1=False):
        nxt1 = [0] * (n1 + 2)
        for val, b, wm in zip(vec, to0, w_mark0_i):
            if val:
                nxt1[b] += val * wm
        return fwd_int_rows(
            [(v + M_MASK) >> 30 for v in nxt1[:n1]],
            (1,) if forb_r1 else (),
            reset_start=False,
            suppress_r1_pint=True,
        )

    beta_over_sc_i = ceil_mul(beta / sc)

    def mark_col_norm_int(vec, forb_r1=False):
        v = mark_col_int(vec, forb_r1=forb_r1)
        return [(val * beta_over_sc_i + M_MASK) >> 30 for val in v]

    # Exact integer supersolution verification: T_hat(B) <= B and T_hat(F) <= F
    for _ in range(40):
        TB = bwd_int_sweep(B)
        viol = 0
        for i in range(n0):
            if TB[i] > B[i]:
                B[i] = TB[i] + ((TB[i] - B[i]) << 2) + (B[i] >> 15) + 16
                viol += 1
        if viol == 0:
            break
    TB = bwd_int_sweep(B)
    assert all(B[i] >= 0 and TB[i] <= B[i] for i in range(n0))

    for _ in range(40):
        TF = fwd_int_col(F)
        viol = 0
        for i in range(n0):
            if TF[i] > F[i]:
                F[i] = TF[i] + ((TF[i] - F[i]) << 2) + (F[i] >> 15) + 16
                viol += 1
        if viol == 0:
            break
    TF = fwd_int_col(F)
    assert F[0] == S_V and all(F[i] >= 0 and TF[i] <= F[i] for i in range(n0))
    del TB, TF

    # 4. Exact upward-rounded integer prefixes and suffixes for all V6 patterns
    pW1_i = [ceil_mul(x) for x in pW1]
    pW2_i = [ceil_mul(x) for x in pW2]
    pL1_i = [ceil_mul(x) for x in pL1]
    pL2_i = [ceil_mul(x) for x in pL2]
    s1_pW1_i = [ceil_mul(s1 * x) for x in pW1]
    s1_pW1_v_i = [ceil_mul(s1 * x * v_frac[1]) for x in pW1]
    s2_pW2_i = [ceil_mul(s2 * x) for x in pW2]
    s2_pW2_v_i = [ceil_mul(s2 * x * v_frac[1]) for x in pW2]
    s1_pL1_i = [ceil_mul(s1 * x) for x in pL1]
    s1_pL1_v_i = [ceil_mul(s1 * x * v_frac[1]) for x in pL1]
    s2_pL2_i = [ceil_mul(s2 * x) for x in pL2]
    s2_pL2_v_i = [ceil_mul(s2 * x * v_frac[1]) for x in pL2]
    mo0_v1 = [bool(m & 8) for m in mo0]

    dirty0 = [None] * 4
    dirty0[3] = B
    for d in (2, 1):
        sup_p = d == 1
        c1 = bwd_int_rows(dirty0[d + 1], (), suppress_r1_pint=sup_p)
        c1e = c1 + [0, S_V]
        nx = (
            [c1e[a] + ((wo * c1e[b] + M_MASK) >> 30) for a, b, wo in zip(tv0, to0, w_occ_i[0])]
            if sup_p
            else [(wv * c1e[a] + wo * c1e[b] + M_MASK) >> 30 for a, b, wv, wo in zip(tv0, to0, w_v0_i, w_occ_i[0])]
        )
        for z in z0:
            nx[z] = 0
        dirty0[d] = nx
    d1_n0 = bwd_int_rows(B, ())
    d1e0 = d1_n0 + [0, S_V]
    de1_0 = [(wv * d1e0[a] + M_MASK) >> 30 for a, wv in zip(tv0, w_v0_i)]
    de2_0 = [(wm * d1e0[b] + M_MASK) >> 30 for b, wm in zip(to0, w_mark0_i)]
    for z in z0:
        de1_0[z] = 0
        de2_0[z] = 0
    c1_e1_d2_0 = bwd_int_rows(de1_0, (), suppress_r1_pint=False)
    c1_e2_d2_0 = bwd_int_rows(de2_0, (), suppress_r1_pint=False)
    del d1_n0, d1e0, de1_0, de2_0

    def build_suff_int_pair(fdict):
        fd = dict(fdict)
        fd[0] = tuple(sorted(set(fd.get(0, ())) | {0}))
        max_fd = max(fd.keys())
        max_d = max(G, max_fd)
        dirty = [None] * (max_d + 2)
        dirty[max_d + 1] = B
        for d in range(max_d, 0, -1):
            if d > max_fd and d <= 3:
                dirty[d] = dirty0[d]
            else:
                fr = fd.get(d, ())
                sup_p = d == 1
                c1 = bwd_int_rows(dirty[d + 1], fr, suppress_r1_pint=sup_p)
                c1e = c1 + [0, S_V]
                if 0 in fr:
                    nx = [c1e[a] for a in tv0] if sup_p else [(wv * c1e[a] + M_MASK) >> 30 for a, wv in zip(tv0, w_v0_i)]
                else:
                    nx = (
                        [c1e[a] + ((wo * c1e[b] + M_MASK) >> 30) for a, b, wo in zip(tv0, to0, w_occ_i[0])]
                        if sup_p
                        else [(wv * c1e[a] + wo * c1e[b] + M_MASK) >> 30 for a, b, wv, wo in zip(tv0, to0, w_v0_i, w_occ_i[0])]
                    )
                for z in z0:
                    nx[z] = 0
                dirty[d] = nx
        c1_e1 = [None] * (G + 1)
        c1_e2 = [None] * (G + 1)
        for d in range(G, 0, -1):
            if d == 2 and max_fd < 2:
                c1_e1[2] = c1_e1_d2_0
                c1_e2[2] = c1_e2_d2_0
            else:
                fr = fd.get(d, ())
                fr_n = fd.get(d + 1, ())
                sup_p = d == 1
                d1_n = bwd_int_rows(dirty[d + 2] if d + 2 <= max_d + 1 else B, fr_n)
                d1e = d1_n + [0, S_V]
                de1 = [(wv * d1e[a] + M_MASK) >> 30 for a, wv in zip(tv0, w_v0_i)]
                de2 = [0] * n0 if (0 in fr_n) else [(wm * d1e[b] + M_MASK) >> 30 for b, wm in zip(to0, w_mark0_i)]
                for z in z0:
                    de1[z] = 0
                    de2[z] = 0
                c1_e1[d] = bwd_int_rows(de1, fr, suppress_r1_pint=sup_p)
                c1_e2[d] = bwd_int_rows(de2, fr, suppress_r1_pint=sup_p)

        def fin(w1_arr, w1v_arr, w2_arr, w2v_arr):
            cn = dirty[G + 1]
            for d in range(G, 0, -1):
                fr = fd.get(d, ())
                sup_p = d == 1
                c1_v = bwd_int_rows(cn, fr, suppress_r1_pint=sup_p)
                cve = c1_v + [0, S_V]
                if 0 in fr:
                    nxt0 = [cve[a] for a in tv0] if sup_p else [(wv * cve[a] + M_MASK) >> 30 for a, wv in zip(tv0, w_v0_i)]
                else:
                    w1, w1v = w1_arr[d - 1], w1v_arr[d - 1]
                    w2, w2v = w2_arr[d - 1], w2v_arr[d - 1]
                    ce1, ce2 = c1_e1[d], c1_e2[d]
                    if sup_p:
                        nxt0 = [
                            cve[a] + (((w1v * ce1[b] + w2v * ce2[b]) if hv else (w1 * ce1[b] + w2 * ce2[b])) + M_MASK >> 30)
                            for a, b, hv in zip(tv0, to0, mo0_v1)
                        ]
                    else:
                        nxt0 = [
                            (wv * cve[a] + ((w1v * ce1[b] + w2v * ce2[b]) if hv else (w1 * ce1[b] + w2 * ce2[b])) + M_MASK) >> 30
                            for a, b, wv, hv in zip(tv0, to0, w_v0_i, mo0_v1)
                        ]
                for z in z0:
                    nxt0[z] = 0
                cn = nxt0
            c1_0 = bwd_int_rows(cn, fd[0], suppress_r1_pint=True)
            c0e = c1_0 + [0, S_V]
            sf = [c0e[a] for a in tv0]
            for z in z0:
                sf[z] = 0
            return sf

        return fin(s1_pW1_i, s1_pW1_v_i, s2_pW2_i, s2_pW2_v_i), fin(s1_pL1_i, s1_pL1_v_i, s2_pL2_i, s2_pL2_v_i)

    nxt1_0 = [0] * (n1 + 2)
    for val, a, wv in zip(F, tv0, w_v0_i):
        if val:
            nxt1_0[a] += val * wv
    p0_base = fwd_int_rows([(v + M_MASK) >> 30 for v in nxt1_0[:n1]], (), reset_start=True, suppress_r1_pint=False)
    p0_dirty_d2 = fwd_int_col(F, (), reset_start=True, sup_p0=False)
    p0_clA_d2 = p0_base[:]
    p0_clB_d2 = p0_base[:]
    for sid, (val, s0) in enumerate(zip(p0_dirty_d2, s0_0)):
        if val:
            if s0 == 0:
                p0_clA_d2[sid] += (val * pW1_i[1] + M_MASK) >> 30
                p0_clB_d2[sid] += (val * pL1_i[1] + M_MASK) >> 30
            elif s0 == 1:
                p0_clA_d2[sid] += (val * pW2_i[1] + M_MASK) >> 30
                p0_clB_d2[sid] += (val * pL2_i[1] + M_MASK) >> 30
    del nxt1_0, p0_base

    pref_dirty_cache = {}

    def get_dirty_at(key_seq):
        v = pref_dirty_cache.get(key_seq)
        if v is None:
            prev = F if len(key_seq) == 1 else get_dirty_at(key_seq[:-1])
            v = fwd_int_col(prev, key_seq[-1], reset_start=True, sup_p0=False)
            pref_dirty_cache[key_seq] = v
        return v

    def build_pref_int_pair(fdict):
        fd = dict(fdict)
        fd[0] = tuple(sorted(set(fd.get(0, ())) | {0}))
        max_fd = max(fd.keys())
        if max_fd < 2:
            dirty = p0_dirty_d2[:]
            clA = p0_clA_d2[:]
            clB = p0_clB_d2[:]
            start_d = 1
        else:
            start_d = max(G, max_fd)
            if start_d > G:
                seq = tuple(fd.get(dd, ()) for dd in range(start_d, G, -1))
                dirty = get_dirty_at(seq)[:]
                start_d = G
            else:
                dirty = F[:]
            clA = [0] * n0
            clB = [0] * n0
        for d in range(start_d, -1, -1):
            fr = fd.get(d, ())
            sup_p = d == 0
            if d < G:
                for cl in (clA, clB):
                    nxt1 = [0] * (n1 + 2)
                    if sup_p:
                        for val, a in zip(cl, tv0):
                            if val:
                                nxt1[a] += val << 30
                    else:
                        for val, a, wv in zip(cl, tv0, w_v0_i):
                            if val:
                                nxt1[a] += val * wv
                    cl[:] = fwd_int_rows([(v + M_MASK) >> 30 for v in nxt1[:n1]], fr, reset_start=False, suppress_r1_pint=sup_p)
            elif d == G:
                nxt1 = [0] * (n1 + 2)
                for val, a, wv in zip(dirty, tv0, w_v0_i):
                    if val:
                        nxt1[a] += val * wv
                base_c = fwd_int_rows([(v + M_MASK) >> 30 for v in nxt1[:n1]], fr, reset_start=True, suppress_r1_pint=sup_p)
                clA = base_c[:]
                clB = base_c[:]
            dirty = fwd_int_col(dirty, fr, reset_start=True, sup_p0=sup_p)
            if 1 <= d <= G:
                w1a, w2a = pW1_i[d - 1], pW2_i[d - 1]
                w1b, w2b = pL1_i[d - 1], pL2_i[d - 1]
                for sid, (val, s0) in enumerate(zip(dirty, s0_0)):
                    if val:
                        if s0 == 0:
                            clA[sid] += (val * w1a + M_MASK) >> 30
                            clB[sid] += (val * w1b + M_MASK) >> 30
                        elif s0 == 1:
                            clA[sid] += (val * w2a + M_MASK) >> 30
                            clB[sid] += (val * w2b + M_MASK) >> 30
        return clA, clB

    nL = len(PATS_L6)
    nR = len(PATS_R6)
    assert PATS_L6[8][1] == PATS_L6[5][1]
    uniq_L = [i for i in range(nL) if i != 8]

    S1 = [None] * nR
    S2 = [None] * nR
    for j, (_, fd) in enumerate(PATS_R6):
        S1[j], S2[j] = build_suff_int_pair(fd)
    P1 = [None] * nL
    P2 = [None] * nL
    for i in uniq_L:
        P1[i], P2[i] = build_pref_int_pair(PATS_L6[i][1])
    P1[8], P2[8] = P1[5], P2[5]
    del dirty0, c1_e1_d2_0, c1_e2_d2_0, p0_dirty_d2, p0_clA_d2, p0_clB_d2, pref_dirty_cache, B, F

    p1_L = [Fraction(1), p_int, Fraction(1), pL1[0], pW1[0], pW1[0], Fraction(1), pL1[1], pW1[1], pW1[1]]
    p2_L = [Fraction(1), p_int, Fraction(1), pL2[0], pW2[0], pW2[0], Fraction(1), pL2[1], pW2[1], pW2[1]]
    p1_R = [Fraction(1), p_int, pL1[0], pW1[0], pL1[1], pW1[1], pW1[1]]
    p2_R = [Fraction(1), p_int, pL2[0], pW2[0], pL2[1], pW2[1], pW2[1]]
    w_map = {2: wL1, 3: wL2, 4: wWA, 5: wWB, 6: wL1_2, 7: wL2_2, 8: wWA_2, 9: wWB_2}
    i0_list = (0, 1, 3, 4, 5, 7, 8, 9)
    S_V2 = S_V * S_V
    C1 = (Q * s1) / beta
    C2 = (Q * s2) / (beta * beta)

    # Root-piece bottom-seam trivial-child condition:
    min_seam_factor = min(f2, f3, p_int) * p_int
    assert beta <= sc
    assert C1 * min_seam_factor >= 1
    assert C2 * min_seam_factor >= 1

    # 5. Exact l = 1 checks (single runs, BASE, gap-1 & gap-2 STEP-1 / FIRST-1)
    V1 = [None] * nL
    V1_f = [None] * nL
    for i in uniq_L:
        V1[i] = mark_col_int(P1[i], False)
        V1_f[i] = mark_col_int(P1[i], True)
    V1[8], V1_f[8] = V1[5], V1_f[5]
    U1_int = [None] * nL
    U1f_int = [None] * nL
    for i in uniq_L:
        U1_int[i] = [sum(a * b for a, b in zip(V1[i], S1[j])) for j in range(nR)]
        U1f_int[i] = [sum(a * b for a, b in zip(V1_f[i], S1[j])) for j in range(2)]
    U1_int[8], U1f_int[8] = U1_int[5], U1f_int[5]
    del V1, V1_f, P1, S1

    for i, j in EXT_PAIRS6:
        assert check_frac_le(U1_int[i][j], S_V2, C1 * p1_L[i] * p1_R[j])
    for s, ws in w_map.items():
        for j in range(nR):
            assert check_frac_le(U1_int[s][j], S_V2, ws * C1 * p1_R[j])
    for s, ws in w_map.items():
        assert U1_int[s][1] >= S_V2 and U1f_int[s][1] >= S_V2
        lhs = wL1 + Fraction(U1_int[s][1] - S_V2, S_V2) * wWA + Fraction(U1f_int[s][1] - S_V2, S_V2) * (wWB - wWA)
        assert lhs <= ws * C1 * f2
    for i0 in i0_list:
        assert U1_int[i0][1] >= S_V2 and U1f_int[i0][1] >= S_V2
        lhs = wL1 + Fraction(U1_int[i0][1] - S_V2, S_V2) * wWA + Fraction(U1f_int[i0][1] - S_V2, S_V2) * (wWB - wWA)
        assert lhs <= p1_L[i0] * C1 * f2
    for rp in (0, 1):
        pr = p1_R[rp]
        for s, ws in w_map.items():
            assert U1_int[s][rp] >= S_V2 and U1f_int[s][rp] >= S_V2
            lhs = wL1_2 + Fraction(U1_int[s][rp] - S_V2, S_V2) * wWA_2 + Fraction(U1f_int[s][rp] - S_V2, S_V2) * (wWB_2 - wWA_2)
            assert lhs <= ws * C1 * pr * f3
        for i0 in i0_list:
            assert U1_int[i0][rp] >= S_V2 and U1f_int[i0][rp] >= S_V2
            lhs = wL1_2 + Fraction(U1_int[i0][rp] - S_V2, S_V2) * wWA_2 + Fraction(U1f_int[i0][rp] - S_V2, S_V2) * (wWB_2 - wWA_2)
            assert lhs <= p1_L[i0] * C1 * pr * f3

    # 6. Exact l = 2..L_check checks
    prev_V = [None] * nL
    for i in uniq_L:
        prev_V[i] = mark_col_int(P2[i], False)
    prev_V[8] = prev_V[5]
    del P2

    def check_l_table(U_int, Uf_int):
        for i, j in EXT_PAIRS6:
            assert check_frac_le(U_int[i][j], S_V2, C2 * p2_L[i] * p2_R[j])
        for s, ws in w_map.items():
            for j in range(nR):
                assert check_frac_le(U_int[s][j], S_V2, ws * C2 * p2_R[j])
        for s, ws in w_map.items():
            lhs = Fraction(U_int[s][1], S_V2) * wWA + Fraction(Uf_int[s][1], S_V2) * (wL2 - wWA)
            assert lhs <= ws * C2 * f2
        for i0 in i0_list:
            lhs = Fraction(U_int[i0][1], S_V2) * wWA + Fraction(Uf_int[i0][1], S_V2) * (wL2 - wWA)
            assert lhs <= p2_L[i0] * C2 * f2
        for rp in (0, 1):
            pr = p2_R[rp]
            for s, ws in w_map.items():
                lhs = Fraction(U_int[s][rp], S_V2) * wWA_2 + Fraction(Uf_int[s][rp], S_V2) * (wL2_2 - wWA_2)
                assert lhs <= ws * C2 * pr * f3
            for i0 in i0_list:
                lhs = Fraction(U_int[i0][rp], S_V2) * wWA_2 + Fraction(Uf_int[i0][rp], S_V2) * (wL2_2 - wWA_2)
                assert lhs <= p2_L[i0] * C2 * pr * f3

    for l in range(2, L_check + 1):
        cur_V = [None] * nL
        cur_Vf = [None] * nL
        fn = mark_col_int if l == 2 else mark_col_norm_int
        for i in uniq_L:
            cur_V[i] = fn(prev_V[i], False)
            cur_Vf[i] = fn(prev_V[i], True)
        cur_V[8], cur_Vf[8] = cur_V[5], cur_Vf[5]
        U_int = [None] * nL
        Uf_int = [None] * nL
        for i in uniq_L:
            U_int[i] = [sum(a * b for a, b in zip(cur_V[i], S2[j])) for j in range(nR)]
            Uf_int[i] = [sum(a * b for a, b in zip(cur_Vf[i], S2[j])) for j in range(2)]
        U_int[8], Uf_int[8] = U_int[5], Uf_int[5]
        check_l_table(U_int, Uf_int)
        prev_V = cur_V

    # 7. Exact per-pattern monotone tail envelopes E[i] >= prev_V[i] with M_norm_hat(E[i]) <= E[i]
    E = [None] * nL
    for i in uniq_L:
        e = prev_V[i][:]
        ok_env = False
        for it_e in range(1, 81):
            ne = mark_col_norm_int(e, False)
            viol = 0
            if it_e <= 2:
                for k in range(n0):
                    if ne[k] > e[k]:
                        e[k] = ne[k]
                        viol += 1
            else:
                for k in range(n0):
                    if ne[k] > e[k]:
                        e[k] = ne[k] + ((ne[k] - e[k]) << 1) + (e[k] >> 14) + 1
                        viol += 1
            if viol == 0:
                ok_env = True
                break
        assert ok_env
        ne = mark_col_norm_int(e, False)
        assert all(e[k] >= prev_V[i][k] and ne[k] <= e[k] for k in range(n0))
        E[i] = e
    E[8] = E[5]
    del prev_V

    Ef = [None] * nL
    for i in uniq_L:
        Ef[i] = mark_col_norm_int(E[i], True)
    Ef[8] = Ef[5]
    Ut_int = [None] * nL
    Utf_int = [None] * nL
    for i in uniq_L:
        Ut_int[i] = [sum(a * b for a, b in zip(E[i], S2[j])) for j in range(nR)]
        Utf_int[i] = [sum(a * b for a, b in zip(Ef[i], S2[j])) for j in range(2)]
    Ut_int[8], Utf_int[8] = Ut_int[5], Utf_int[5]
    check_l_table(Ut_int, Utf_int)

    B_frac = Fraction(1)
    for r in range(1, W - 1):
        B_frac *= h_frac[r]
    for r in range(1, W):
        B_frac *= v_frac[r] ** 2
    Z_frac = Fraction(1)
    for r in range(1, W - 1):
        Z_frac *= z_frac[r]
    return beta * B_frac * Z_frac, Q * B_frac


def enclosure():
    """Verify self-tests and exact V6 strip certificates; return (lo, hi) as exact Fractions."""
    self_test_polyhexes()
    self_test_v6_automaton_W4()

    # Refereed lower bound from Voge & Guttmann (2003), Theoret. Comput. Sci. 307: 433-453.
    lo = Fraction(48049, 10000)
    hi = Fraction(53759, 10000)
    rho_p, rho_q = 171, 50  # Perimeter split rho = 171/50 = 3.42

    # Half 1: short bond perimeter P(S) <= rho * n (W = 10, D = 9, K_s >= 1)
    W_s, D_s = 10, 9
    z_s = sym_f(W_s, [Fraction(141, 1000), Fraction(143, 1000), Fraction(143, 1000), Fraction(143, 1000)], False)
    h_s = sym_f(W_s, [Fraction(121, 100), Fraction(124, 100), Fraction(124, 100), Fraction(124, 100)], False)
    v_s = sym_f(W_s, [Fraction(1), Fraction(123, 100), Fraction(124, 100), Fraction(124, 100), Fraction(124, 100)], True)
    J_s, K_s = certify_tri_v6_exact(
        W_s, z_s, h_s, v_s,
        Fraction(102, 100), Fraction(345, 1000), Fraction(34, 100),
        Fraction(12817, 25000), Fraction(69209, 100000), Fraction(87867, 100000),
        [Fraction(30937, 50000), Fraction(17197, 25000)],
        [Fraction(65817, 100000), Fraction(3603, 5000)],
        [Fraction(65343, 100000), Fraction(9147, 12500)],
        [Fraction(34329, 50000), Fraction(75859, 100000)],
        (
            Fraction(34919, 50000), Fraction(6693, 10000), Fraction(23019, 50000), Fraction(30877, 50000),
            Fraction(76823, 100000), Fraction(74437, 100000), Fraction(30877, 50000), Fraction(4401, 6250),
        ),
        Fraction(25319, 100000), Fraction(27143, 20000),
        L_check=8,
    )
    assert K_s >= 1
    assert (hi ** (6 * D_s * rho_q)) * (J_s ** (6 * rho_q)) >= K_s ** rho_p
    gc.collect()

    # Half 2: long bond perimeter P(S) >= rho * n (W = 12, D = 11, K_l <= 1)
    W_l, D_l = 12, 11
    z_l = sym_f(W_l, [Fraction(185, 1000), Fraction(1895, 10000), Fraction(1895, 10000), Fraction(1895, 10000), Fraction(1895, 10000)], False)
    h_l = sym_f(W_l, [Fraction(1)] * 5, False)
    v_l = sym_f(W_l, [Fraction(88, 100)] + [Fraction(1)] * 5, True)
    J_l, K_l = certify_tri_v6_exact(
        W_l, z_l, h_l, v_l,
        Fraction(108, 100), Fraction(37, 100), Fraction(345, 1000),
        Fraction(49273, 100000), Fraction(67813, 100000), Fraction(87819, 100000),
        [Fraction(61031, 100000), Fraction(4257, 6250)],
        [Fraction(32017, 50000), Fraction(70727, 100000)],
        [Fraction(64743, 100000), Fraction(7279, 10000)],
        [Fraction(67131, 100000), Fraction(1497, 2000)],
        (
            Fraction(13791, 20000), Fraction(33001, 50000), Fraction(43511, 100000), Fraction(30219, 50000),
            Fraction(76341, 100000), Fraction(73763, 100000), Fraction(30219, 50000), Fraction(69369, 100000),
        ),
        Fraction(2563, 10000), Fraction(3037, 2000),
        L_check=7,
    )
    assert K_l <= 1
    assert (hi ** (6 * D_l * rho_q)) * (J_l ** (6 * rho_q)) >= K_l ** rho_p

    return lo, hi


if __name__ == "__main__":
    lo, hi = enclosure()
    print(json.dumps({"interval": [str(Fraction(lo)), str(Fraction(hi))]}))
