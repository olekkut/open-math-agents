"""Certified enclosure for klarner-constant-polyomino-growth
(https://lefttosolve.com/physics/p/klarner-constant-polyomino-growth).

Certifies 400253/100000 <= lambda <= 41959/10000 (4.00253 <= lambda <= 4.1959)
for Klarner's square-lattice polyomino growth constant lambda = lim A(n)^(1/n).

Lower endpoint: 400253/100000 (refereed bound lambda > 4.00253 of Barequet,
Rote, and Shalah, ESA 2015, LNCS 9294, 83-94, and Commun. ACM 59(7), 2016, 88-95).

Upper endpoint: 41959/10000 (4.1959), proved here in 100% pure Python stdlib
with exact upward-rounded integer arithmetic (zero floating-point trust):
  1. Independent small-n self-tests verify A(1..7), the exact Fraction strip
     product identity with interior bond weights > 1, every V5 forbidden-cell
     rule across all 307 fixed polyominoes n=1..6, and the W=4 automaton
     encoding against brute-force strip-piece enumeration.
  2. Two-sided bond-perimeter split at exact rho = P_bond / n = 9/5:
       - Short perimeter (P_bond <= (9/5) n): width-10 strip (D=9, 24,306 states)
         with interior bond weights h_i, v_2..v_8 > 1 and v_1 = v_9 = 1 (K > 1).
       - Long perimeter  (P_bond >= (9/5) n): width-12 strip (D=11, 171,091 states)
         with v_1 = v_11 = 87/100 <= 1 and interior compensation (K < 1).
  3. On each strip, an untrusted floating-point oracle proposes forward and
     backward generating-function vectors F, B; all multipliers are rounded UP
     to exact integers at scale S_M = 2^30, and F, B (at scale S_V = 2^35) are
     verified entrywise in exact upward-rounded integer arithmetic to satisfy
     T_bwd_hat(B) <= B and T_fwd_hat(F) <= F.
  4. All reachable 2-sided restriction pairs (i, j) across all 7 forbidden-cell
     patterns (0, R1/int2, L1, L2_1, W1, L2_2, W2), the exact zero-lower-bound
     gap-1 singleton 2-case inequality (k = 2), and an exact rational 2x2
     transfer-matrix invariant cone proving ALL gap-1 singleton chains of
     arbitrary length k >= 3 are verified in exact integer/Fraction arithmetic
     for l = 1, l = 2..L_check, and for ALL l >= L_check to infinity via exact
     monotone tail envelopes E[i] >= V[i]^(L_check) with M_norm_hat(E[i]) <= E[i].
  5. Exact rational power inequalities verify both halves against U_hi = 41959/10000.

Prints ONE JSON line last: {"interval": ["400253/100000", "41959/10000"]}.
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


def ceil_mul(frac):
    """Exact upward-rounded integer multiplier ceil(frac * 2^30)."""
    assert frac >= 0
    return (frac.numerator * S_M + frac.denominator - 1) // frac.denominator


def check_frac_le(num_int, den_int, target_frac):
    """Exact rational check num_int / den_int <= target_frac using integers only."""
    return num_int * target_frac.denominator <= target_frac.numerator * den_int


def build_v5_automaton(W):
    """Build compact V5 column transfer automaton for a closed strip of width W (rows 0..W-1).

    Layer-0 seam state s0 (bottom row 0) and sW (top row W-1) in {0,1,2,3,4}:
      0: (c-1, seam) OCC, current seam run length == 1
      1: (c-1, seam) OCC, current seam run length >= 2
      2: (c-1, seam) VAC, (c-2, seam) OCC  [gap = 1 -> f_gap1 if (c, seam) OCC]
      3: (c-1, seam) VAC, (c-2, seam) VAC, (c-2, adj) OCC [left distance-2 interior bit -> p_int]
      4: (c-1, seam) VAC, (c-2, seam) VAC, (c-2, adj) VAC [unrestricted]
    Temporary codes resolved within one column (zero extra layer-0 states):
      - Layer 1 (s0): 5 (apply right p_int if (c,1) OCC, resolve->3),
                      6 (apply right p_int if (c,1) OCC, resolve->4).
      - Layer W-1 (sW): 5,6,7 encode old_sW in {2,3,4} with (c-1, W-2) OCC.

    Returns compact array('i')/array('B') transition tables with sentinels:
      tv == n_nr (dead/disconnected -> 0), tv == n_nr + 1 (accept single component -> 1).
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

    get_id(0, 4 | (4 << 4))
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
            tv_r = tv_raw[r]
            to_r = to_raw[r]
            mv_r = mv_raw[r]
            mo_r = mo_raw[r]
            z_r = zero_sids[r]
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

                if r == 0:
                    pi0 = 1 if part[1] else 0
                    if s0 <= 1:
                        ns0_v = 2
                    elif s0 == 2:
                        ns0_v = 5 if pi0 else 6
                    else:
                        ns0_v = 3 if pi0 else 4
                    ns0_o = 1 if s0 <= 1 else 0
                    nsW_v = sW
                    nsW_o = sW
                    m_vac = 0
                    m_occ = s0
                elif r == 1:
                    ap = 1 if s0 >= 5 else 0
                    rs0 = (3 if s0 == 5 else 4) if ap else s0
                    ns0_v = rs0
                    ns0_o = rs0
                    nsW_v = sW
                    nsW_o = sW
                    m_vac = 0
                    m_occ = (1 if lc else 0) | ((1 if uc else 0) << 1) | (ap << 2)
                elif r == W - 2:
                    piW = 1 if part[W - 2] else 0
                    ns0_v = s0
                    ns0_o = s0
                    if sW >= 2 and piW:
                        nsW_v = sW + 3
                        nsW_o = sW + 3
                    else:
                        nsW_v = sW
                        nsW_o = sW
                    m_vac = 0
                    m_occ = (1 if lc else 0) | ((1 if uc else 0) << 1)
                elif r == W - 1:
                    if sW >= 5:
                        old_sW = sW - 3
                        piW = 1
                    else:
                        old_sW = sW
                        piW = 0
                    ns0_v = s0
                    ns0_o = s0
                    ap = 1 if (old_sW == 2 and uc != 0) else 0
                    if old_sW <= 1:
                        nsW_v = 2
                    else:
                        nsW_v = 3 if piW else 4
                    nsW_o = 1 if old_sW <= 1 else 0
                    m_vac = ap
                    m_occ = old_sW | ((1 if uc else 0) << 3)
                else:
                    ns0_v = s0
                    ns0_o = s0
                    nsW_v = sW
                    nsW_o = sW
                    m_vac = 0
                    m_occ = (1 if lc else 0) | ((1 if uc else 0) << 1)

                if lc == 0:
                    tv = get_id(nr, (pbits << 8) | ns0_v | (nsW_v << 4))
                else:
                    appears = False
                    other_nz = False
                    for ii in range(W):
                        if ii != r:
                            val = part[ii]
                            if val:
                                other_nz = True
                                if val == lc:
                                    appears = True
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
                if lc == 0 and uc == 0:
                    lst[r] = 15
                elif lc != 0 and uc == 0:
                    lst[r] = lc
                elif lc == 0 and uc != 0:
                    lst[r] = uc
                else:
                    if lc != uc:
                        for ii in range(W):
                            if lst[ii] == uc:
                                lst[ii] = lc
                    lst[r] = lc
                to = get_id(nr, canon_pack(lst, ns0_o, nsW_o))
                tv_r.append(tv)
                to_r.append(to)
                mv_r.append(m_vac)
                mo_r.append(m_occ)

    lens = [len(states[r]) for r in range(W)]
    s0_layer0 = array("B", (key & 0xF for key in states[0]))
    del layers, states

    tv_arr = []
    to_arr = []
    mv_arr = []
    mo_arr = []
    for r in range(W):
        n_nr = lens[(r + 1) % W]
        dead_id = n_nr
        acc_id = n_nr + 1
        tv_arr.append(
            array("i", (acc_id if t == -1 else (dead_id if t == -2 else t) for t in tv_raw[r]))
        )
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


def self_test_polyominoes():
    """Independent verification on small fixed polyominoes:
    1. Counts A(1..7) == [1, 2, 6, 19, 63, 216, 760].
    2. Exact Fraction strip product identity prod_{r,ori} W_{r,ori}(S) == J^(2n) K^(-P/2)
       with interior bond weights h_i, v_2 > 1 and v_1 = v_D <= 1 on all 307 polyominoes n=1..6.
    3. Zero violations of every V5 forbidden-cell theorem (R1, L1, L2_1, L2_2, W1, W2,
       and left/right distance-2 interior bit p_int on both seams) on all 307 polyominoes n=1..6.
    """
    def nbrs(x, y):
        return ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))

    by_n = {1: [frozenset([(0, 0)])]}
    for n in range(2, 8):
        nxt = set()
        for p in by_n[n - 1]:
            root = min(p)
            for x, y in p:
                for w in nbrs(x, y):
                    if w not in p and w > root:
                        nxt.add(p | {w})
        by_n[n] = list(nxt)
    assert [len(by_n[n]) for n in range(1, 8)] == [1, 2, 6, 19, 63, 216, 760]

    D = 3
    z_t = [Fraction(0), Fraction(1, 4), Fraction(2, 9), Fraction(0)]
    h_t = [Fraction(0), Fraction(11, 10), Fraction(13, 10), Fraction(0)]
    v_t = [Fraction(0), Fraction(7, 8), Fraction(6, 5), Fraction(7, 8)]
    beta_t = Fraction(3, 11)
    Q_t = Fraction(17, 16)
    B_t = h_t[1] * h_t[2] * v_t[1] * v_t[2] * v_t[3]
    J_t = beta_t * B_t * z_t[1] * z_t[2]
    K_t = Q_t * B_t

    for n in range(1, 7):
        for S in by_n[n]:
            I_S = sum(1 for x, y in S for nx, ny in ((x + 1, y), (x, y + 1)) if (nx, ny) in S)
            P_S = 4 * n - 2 * I_S
            assert P_S % 2 == 0 and P_S <= 2 * n + 2
            prod_W = Fraction(1)
            for ori in (0, 1):
                S_ori = S if ori == 0 else frozenset((y, x) for x, y in S)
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

                    def visit(k, mark, mark_y, forb_set):
                        y_lo, y_hi = k * D, (k + 1) * D
                        comp = set(mark)
                        q = deque(mark)
                        while q:
                            cx, cy = q.popleft()
                            for nx, ny in nbrs(cx, cy):
                                if (
                                    y_lo <= ny <= y_hi
                                    and (nx, ny) in Sp
                                    and (nx, ny) not in comp
                                    and (nx, ny) not in visited
                                ):
                                    comp.add((nx, ny))
                                    q.append((nx, ny))
                        assert comp.isdisjoint(forb_set)
                        visited.update(comp)
                        for seam_y, p_adj, c_adj, c_adj2, nk in (
                            (y_lo, y_lo + 1, y_lo - 1, y_lo - 2, k - 1),
                            (y_hi, y_hi - 1, y_hi + 1, y_hi + 2, k + 1),
                        ):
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
                            int_f = {
                                (x, seam_y)
                                for x, y in comp
                                if y == p_adj and (x, seam_y) not in comp
                            }
                            nm_runs = [(a, b) for a, b in runs if (a, b) != m_ab]
                            prev_ab = None
                            prev_nt = False
                            for ir, (a, b) in enumerate(nm_runs):
                                f = set()
                                if prev_ab is not None and prev_ab[1] == a - 2:
                                    pa, pb = prev_ab
                                    if pa == pb:
                                        if prev_nt:
                                            f |= {
                                                (pb + 1, seam_y),
                                                (pb + 1, c_adj),
                                                (pb, seam_y),
                                                (pb, c_adj),
                                                (pb, c_adj2),
                                                (pb - 1, c_adj),
                                            }
                                        else:
                                            f |= {(pb, seam_y), (pb, c_adj)}
                                    else:
                                        f |= {
                                            (pb, seam_y),
                                            (pb, c_adj),
                                            (pb - 1, seam_y),
                                            (pb - 1, c_adj),
                                        }
                                if ir + 1 < len(nm_runs) and nm_runs[ir + 1][0] == b + 2:
                                    f.add((b + 2, seam_y))
                                if (a - 2, seam_y) in int_f:
                                    f.add((a - 2, seam_y))
                                if (b + 2, seam_y) in int_f:
                                    f.add((b + 2, seam_y))
                                if m_ab is not None:
                                    ma, mb = m_ab
                                    ml = mb - ma + 1
                                    if mb < a and a - mb - 1 in (1, 2):
                                        g = a - mb - 1
                                        if ml == 1:
                                            f |= {
                                                (mb + 1, c_adj),
                                                (mb, seam_y),
                                                (mb, c_adj),
                                                (mb, c_adj2),
                                                (mb - 1, c_adj),
                                            }
                                            if g == 1:
                                                f.add((mb + 1, seam_y))
                                        else:
                                            f |= {
                                                (mb, seam_y),
                                                (mb, c_adj),
                                                (mb - 1, seam_y),
                                                (mb - 1, c_adj),
                                            }
                                    if b < ma and ma - b - 1 in (1, 2):
                                        g = ma - b - 1
                                        if ml == 1:
                                            f |= {
                                                (ma - 1, c_adj),
                                                (ma, seam_y),
                                                (ma, c_adj),
                                                (ma, c_adj2),
                                                (ma + 1, c_adj),
                                            }
                                            if g == 1:
                                                f.add((ma - 1, seam_y))
                                        else:
                                            f |= {
                                                (ma, seam_y),
                                                (ma, c_adj),
                                                (ma + 1, seam_y),
                                                (ma + 1, c_adj),
                                            }
                                prev_nt = visit(
                                    nk, {(x, seam_y) for x in range(a, b + 1)}, seam_y, f
                                )
                                prev_ab = (a, b)
                        return len(comp) > len(mark)

                    visit(k0, {(rc[1], rc[0])}, None, set())
            assert prod_W == (J_t ** (2 * n)) / (K_t ** (P_S // 2))


def self_test_automaton_W4():
    """Verify build_v5_automaton(4) finite-column transfer matrix against brute-force
    connected strip-piece enumeration on [-2, 2] x [0, 3] for patterns 0, R1, L1, W1."""
    W = 4
    auto = build_v5_automaton(W)
    z_arr = [0.0, 0.23, 0.21, 0.0]
    h_arr = [0.0, 0.91, 1.07, 0.0]
    v_arr = [0.0, 0.83, 1.13, 0.83]
    s1, s2, sc = 1.15, 0.43, 0.39
    f2, p_int = 0.71, 0.89
    pW1 = [0.57, 0.69]
    pW2 = [0.64, 0.74]

    lens = auto["lens"]
    n0, n1 = lens[0], lens[1]
    tv_all, to_all, mv_all, mo_all = auto["tv"], auto["to"], auto["mv"], auto["mo"]
    zero_all, s0_0 = auto["zero"], auto["s0_0"]
    tv0, to0, z0 = tv_all[0], to_all[0], zero_all[0]

    w_seam = (s2 / s1, sc, s1 * f2, s1 * p_int, s1)
    w_occ = [None] * W
    w_r1_np = None
    w_vt = None
    for r in range(W):
        mo_r = mo_all[r]
        if r == 0:
            w_occ[0] = [w_seam[m] for m in mo_r]
        elif r == W - 1:
            wt = w_seam + (0.0, 0.0, 0.0) + tuple(w * v_arr[W - 1] for w in w_seam)
            w_occ[r] = [wt[m] for m in mo_r]
            w_vt = [p_int if m else 1.0 for m in mv_all[r]]
        else:
            zr, hr, vr = z_arr[r], h_arr[r], v_arr[r]
            base = (zr, zr * hr, zr * vr, zr * hr * vr)
            rw = base + tuple(w * p_int for w in base) if r == 1 else base
            w_occ[r] = [rw[m] for m in mo_r]
            if r == 1:
                w_r1_np = [rw[m & 3] for m in mo_r]

    def bwd_rows(vec0, forb_rows=(), sup_p=False):
        cur = vec0
        for r in range(W - 1, 0, -1):
            ce = cur + [0.0, 1.0]
            tv_r, to_r = tv_all[r], to_all[r]
            forb = r in forb_rows
            wo_r = w_r1_np if (r == 1 and sup_p) else w_occ[r]
            if r == W - 1:
                nxt = (
                    [wv * ce[a] for a, wv in zip(tv_r, w_vt)]
                    if forb
                    else [wv * ce[a] + wo * ce[b] for a, b, wv, wo in zip(tv_r, to_r, w_vt, wo_r)]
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
                    for val, a, wv in zip(cur, tv_r, w_vt):
                        if val:
                            nxt[a] += val * wv
                else:
                    for val, a, b, wv, wo in zip(cur, tv_r, to_r, w_vt, wo_r):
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

    def step_col_fwd(vec0, forb_rows=(), reset_start=True):
        nxt1 = [0.0] * (n1 + 2)
        if 0 in forb_rows:
            for val, a in zip(vec0, tv0):
                if val:
                    nxt1[a] += val
        else:
            for val, a, b, wo in zip(vec0, tv0, to0, w_occ[0]):
                if val:
                    nxt1[a] += val
                    nxt1[b] += val * wo
        return fwd_rows(nxt1[:n1], forb_rows, reset_start, False)

    c1e_emp = bwd_rows([0.0] * n0, (1, 2, 3), True) + [0.0, 1.0]
    bwd_emp = [c1e_emp[a] for a in tv0]
    for z in z0:
        bwd_emp[z] = 0.0

    def brute_box(fd_L, fd_R):
        forb = {(-1, 0), (1, 0)}
        for d, rows in fd_L.items():
            for r in rows:
                forb.add((-1 - d, r))
        for d, rows in fd_R.items():
            for r in rows:
                forb.add((1 + d, r))
        free = [
            (x, y)
            for x in range(-2, 3)
            for y in range(W)
            if (x, y) not in forb and (x, y) != (0, 0)
        ]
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
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if (nx, ny) in cells and (nx, ny) not in seen:
                        seen.add((nx, ny))
                        q.append((nx, ny))
            if len(seen) != len(cells):
                continue
            w = 1.0
            for x, y in cells:
                if 1 <= y <= W - 2:
                    w *= z_arr[y]
                    if (x - 1, y) in cells:
                        w *= h_arr[y]
                if y >= 1 and (x, y - 1) in cells:
                    w *= v_arr[y]
            for seam_y, adj_y, is_m in ((0, 1, True), (W - 1, W - 2, False)):
                xs = sorted(x for x, y in cells if y == seam_y)
                runs = []
                ii = 0
                while ii < len(xs):
                    jj = ii
                    while jj + 1 < len(xs) and xs[jj + 1] == xs[jj] + 1:
                        jj += 1
                    runs.append((xs[ii], xs[jj]))
                    ii = jj + 1
                nm = [(a, b) for a, b in runs if not (is_m and a == 0 and b == 0)]
                for ir, (a, b) in enumerate(nm):
                    rl = b - a + 1
                    w *= s1 if rl == 1 else s2 * (sc ** (rl - 2))
                    has_g1 = ir > 0 and nm[ir - 1][1] == a - 2
                    first_after = is_m and a > 0 and (ir == 0 or nm[ir - 1][1] < 0)
                    last_before = is_m and b < 0 and (ir == len(nm) - 1 or nm[ir + 1][0] >= 1)
                    if first_after and 1 <= a - 1 <= 2:
                        g = a - 1
                        w *= pW1[g - 1] if rl == 1 else pW2[g - 1]
                    elif has_g1:
                        w *= f2
                    elif (a - 2, seam_y) not in cells and (a - 2, adj_y) in cells:
                        w *= p_int
                    if last_before and 1 <= -b - 1 <= 2:
                        g = -b - 1
                        w *= pW1[g - 1] if rl == 1 else pW2[g - 1]
                    elif (b + 2, seam_y) not in cells and (b + 2, adj_y) in cells:
                        w *= p_int
            tot += w
        return tot

    def auto_box(fd_L, fd_R):
        fL = dict(fd_L)
        fL[0] = tuple(sorted(set(fL.get(0, ())) | {0}))
        fL[2] = (0, 1, 2, 3)
        dirty = [0.0] * n0
        dirty[0] = 1.0
        clean = [0.0] * n0
        for d in (2, 1, 0):
            fr = fL.get(d, ())
            sup_p = d == 0
            if d < 2:
                nx1 = [0.0] * (n1 + 2)
                for val, a in zip(clean, tv0):
                    if val:
                        nx1[a] += val
                clean = fwd_rows(nx1[:n1], fr, reset_start=False, sup_p=sup_p)
            else:
                nx1 = [0.0] * (n1 + 2)
                for val, a in zip(dirty, tv0):
                    if val:
                        nx1[a] += val
                clean = fwd_rows(nx1[:n1], fr, reset_start=True, sup_p=sup_p)
            dirty = step_col_fwd(dirty, fr, reset_start=True)
            if 1 <= d <= 2:
                for sid, (val, s0) in enumerate(zip(dirty, s0_0)):
                    if val:
                        if s0 == 0:
                            clean[sid] += val * pW1[d - 1]
                        elif s0 == 1:
                            clean[sid] += val * pW2[d - 1]
        nx1 = [0.0] * (n1 + 2)
        for val, b in zip(clean, to0):
            if val:
                nx1[b] += val
        cur = fwd_rows(nx1[:n1], (), reset_start=False, sup_p=True)

        fR = dict(fd_R)
        fR[0] = tuple(sorted(set(fR.get(0, ())) | {0}))
        fR[2] = (0, 1, 2, 3)
        db = [None] * 4
        db[3] = bwd_emp
        for d in (2, 1, 0):
            fr = fR.get(d, ())
            c1 = bwd_rows(db[d + 1], fr, sup_p=(d == 1))
            c1e = c1 + [0.0, 1.0]
            nx0 = (
                [c1e[a] for a in tv0]
                if (0 in fr)
                else [c1e[a] + wo * c1e[b] for a, b, wo in zip(tv0, to0, w_occ[0])]
            )
            for z in z0:
                nx0[z] = 0.0
            db[d] = nx0
        cn = db[3]
        for d in (2, 1):
            fr = fR.get(d, ())
            fr_n = fR.get(d + 1, ())
            c1v = bwd_rows(cn, fr, sup_p=(d == 1))
            cve = c1v + [0.0, 1.0]
            if d + 1 < 3:
                d1n = bwd_rows(db[d + 2], fr_n)
                d1e = d1n + [0.0, 1.0]
                de1 = [d1e[a] for a in tv0]
                de2 = [0.0] * n0 if (0 in fr_n) else [d1e[b] for b in to0]
                for z in z0:
                    de1[z] = 0.0
                    de2[z] = 0.0
            else:
                de1 = bwd_emp
                de2 = [0.0] * n0
            c1e1 = bwd_rows(de1, fr, sup_p=(d == 1))
            c1e2 = bwd_rows(de2, fr, sup_p=(d == 1))
            if 0 in fr:
                nx0 = [cve[a] for a in tv0]
            else:
                w1 = s1 * pW1[d - 1]
                w2 = s2 * pW2[d - 1]
                nx0 = [cve[a] + w1 * c1e1[b] + w2 * c1e2[b] for a, b in zip(tv0, to0)]
            for z in z0:
                nx0[z] = 0.0
            cn = nx0
        c10 = bwd_rows(cn, fR[0], sup_p=True)
        c0e = c10 + [0.0, 1.0]
        sf = [c0e[a] for a in tv0]
        for z in z0:
            sf[z] = 0.0
        return sum(a * b for a, b in zip(cur, sf))

    test_pats = [{}, {1: (0,)}, {1: (0, 1)}, {0: (0, 1), 1: (0, 1, 2)}]
    for fd in test_pats:
        bf = brute_box(fd, {})
        au = auto_box(fd, {})
        assert abs(bf - au) <= 1e-12 * max(1.0, bf)
        bf_r = brute_box({}, fd)
        au_r = auto_box({}, fd)
        assert abs(bf_r - au_r) <= 1e-12 * max(1.0, bf_r)


def certify_strip_exact(
    W, z_frac, h_frac, v_frac, s1, s2, sc, f2, p_int, pW1, pW2, pL1, pL2, beta, Q, L_check=7
):
    """Run 100% exact upward-rounded integer verification for width-W V5 strip.

    All inequalities (forward/backward supersolutions, all reachable 2-sided
    restriction pairs for l = 1..L_check, exact zero-lower-bound gap-1 singleton
    2-case inequality, and exact per-pattern monotone tail envelopes E[i] for
    ALL l >= L_check to infinity) are verified using exact Python integers and
    Fraction comparisons with zero floating-point trust.
    """
    assert W >= 4
    assert v_frac[1] <= 1 and v_frac[W - 1] <= 1
    assert all(z_frac[r] > 0 and h_frac[r] > 0 for r in range(1, W - 1))
    assert all(v_frac[r] > 0 for r in range(1, W))
    # Vertical reflection symmetry justifies placing the entry mark WLOG on row 0
    assert all(z_frac[r] == z_frac[W - 1 - r] for r in range(1, W - 1))
    assert all(h_frac[r] == h_frac[W - 1 - r] for r in range(1, W - 1))
    assert all(v_frac[r] == v_frac[W - r] for r in range(1, W))
    assert s1 > 0 and s2 > 0 and sc > 0 and beta > 0 and Q > 0
    assert 0 < p_int <= 1 and 0 < f2 <= 1
    G = 2
    assert len(pW1) == 2 and len(pW2) == 2 and len(pL1) == 2 and len(pL2) == 2
    assert all(0 < x <= 1 for x in pW1 + pW2 + pL1 + pL2)

    auto = build_v5_automaton(W)
    lens = auto["lens"]
    n0, n1 = lens[0], lens[1]
    tv_all, to_all, mv_all, mo_all = auto["tv"], auto["to"], auto["mv"], auto["mo"]
    zero_all, s0_0 = auto["zero"], auto["s0_0"]
    tv0, to0, z0 = tv_all[0], to_all[0], zero_all[0]
    assert z0 == [0], "State 0 must be the unique empty-partition layer-0 state"

    # 1. Exact upward-rounded integer multipliers at scale S_M = 2^30
    w_seam_f = (s2 / s1, sc, s1 * f2, s1 * p_int, s1)
    w_seam_i = tuple(ceil_mul(x) for x in w_seam_f)
    p_int_i = ceil_mul(p_int)
    w_occ_i = [None] * W
    w_r1_np_i = None
    w_vt_i = None
    for r in range(W):
        mo_r = mo_all[r]
        if r == 0:
            w_occ_i[0] = [w_seam_i[m] for m in mo_r]
        elif r == W - 1:
            wt_f = (
                w_seam_f
                + (Fraction(0), Fraction(0), Fraction(0))
                + tuple(x * v_frac[W - 1] for x in w_seam_f)
            )
            wt_i = tuple(ceil_mul(x) for x in wt_f)
            w_occ_i[r] = [wt_i[m] for m in mo_r]
            w_vt_i = [p_int_i if m else S_M for m in mv_all[r]]
        else:
            zr, hr, vr = z_frac[r], h_frac[r], v_frac[r]
            base_f = (zr, zr * hr, zr * vr, zr * hr * vr)
            rw_f = base_f + tuple(x * p_int for x in base_f) if r == 1 else base_f
            rw_i = tuple(ceil_mul(x) for x in rw_f)
            w_occ_i[r] = [rw_i[m] for m in mo_r]
            if r == 1:
                w_r1_np_i = [rw_i[m & 3] for m in mo_r]

    # 2. Untrusted floating-point oracle proposing candidate supersolutions F, B
    w_occ_fl = [[x / S_M for x in arr] for arr in w_occ_i]
    w_vt_fl = [x / S_M for x in w_vt_i]
    eps_pert = 1e-6

    def bwd_fl(vec):
        cur = vec
        for r in range(W - 1, -1, -1):
            ce = cur + [0.0, 1.0]
            tv_r, to_r, wo_r = tv_all[r], to_all[r], w_occ_fl[r]
            if r == W - 1:
                nxt = [wv * ce[a] + wo * ce[b] for a, b, wv, wo in zip(tv_r, to_r, w_vt_fl, wo_r)]
            else:
                nxt = [ce[a] + wo * ce[b] for a, b, wo in zip(tv_r, to_r, wo_r)]
            if r == 0:
                nxt = [v + eps_pert for v in nxt]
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
                for val, a, b, wv, wo in zip(cur, tv_r, to_r, w_vt_fl, wo_r):
                    if val:
                        nxt[a] += val * wv
                        nxt[b] += val * wo
            else:
                for val, a, b, wo in zip(cur, tv_r, to_r, wo_r):
                    if val:
                        nxt[a] += val
                        nxt[b] += val * wo
            cur = nxt[:n_nr]
        cur = [v + eps_pert for v in cur]
        for z in z0:
            cur[z] = 0.0
        cur[0] = 1.0
        return cur

    def accel_fl(init, fn):
        x = init[:]
        pn = 0.0
        for it in range(1, 120):
            nx = fn(x)
            mx = max(nx)
            if mx > 1e7 or not math.isfinite(mx):
                raise RuntimeError("Oracle diverged")
            norm = sum(abs(a - b) for a, b in zip(nx, x))
            if norm < 1e-9 * max(1.0, sum(nx)):
                return nx
            if it >= 8 and it % 5 == 0 and pn > 0:
                rh = norm / pn
                if 0.1 < rh < 0.995:
                    st = min(rh / (1.0 - rh), 60.0)
                    cand = [max(0.0, a + st * (a - b)) for a, b in zip(nx, x)]
                    if init[0] == 1.0:
                        cand[0] = 1.0
                    if max(cand) < 1e7:
                        x = cand
                        pn = 0.0
                        continue
            pn = norm
            x = nx
        raise RuntimeError("Oracle did not converge")

    bw_fl = accel_fl([0.0] * n0, bwd_fl)
    fw0 = [0.0] * n0
    fw0[0] = 1.0
    fw_fl = accel_fl(fw0, fwd_fl)
    del w_occ_fl, w_vt_fl

    z0_set = set(z0)
    B = [0 if i in z0_set else max(1, math.ceil(bw_fl[i] * S_V)) for i in range(n0)]
    F = [
        S_V if i == 0 else (0 if i in z0_set else max(1, math.ceil(fw_fl[i] * S_V)))
        for i in range(n0)
    ]
    del bw_fl, fw_fl

    # 3. Exact upward-rounded integer sweeps (zero floats from here onward!)
    def bwd_int_rows(vec0, forb_rows=(), suppress_r1_pint=False):
        cur = vec0
        for r in range(W - 1, 0, -1):
            ce = cur + [0, S_V]
            tv_r, to_r = tv_all[r], to_all[r]
            forb = r in forb_rows
            wo_r = w_r1_np_i if (r == 1 and suppress_r1_pint) else w_occ_i[r]
            if r == W - 1:
                if forb:
                    nxt = [(wv * ce[a] + M_MASK) >> 30 for a, wv in zip(tv_r, w_vt_i)]
                else:
                    nxt = [
                        (wv * ce[a] + wo * ce[b] + M_MASK) >> 30
                        for a, b, wv, wo in zip(tv_r, to_r, w_vt_i, wo_r)
                    ]
            else:
                if forb:
                    nxt = [ce[a] for a in tv_r]
                else:
                    nxt = [
                        ce[a] + ((wo * ce[b] + M_MASK) >> 30)
                        for a, b, wo in zip(tv_r, to_r, wo_r)
                    ]
            for z in zero_all[r]:
                nxt[z] = 0
            cur = nxt
        return cur

    def bwd_int_sweep(vec0):
        c1 = bwd_int_rows(vec0)
        ce = c1 + [0, S_V]
        nxt = [ce[a] + ((wo * ce[b] + M_MASK) >> 30) for a, b, wo in zip(tv0, to0, w_occ_i[0])]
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
                    for val, a, wv in zip(cur, tv_r, w_vt_i):
                        if val:
                            nxt[a] += val * wv
                else:
                    for val, a, b, wv, wo in zip(cur, tv_r, to_r, w_vt_i, wo_r):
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

    def fwd_int_col(vec0, forb_rows=(), reset_start=True):
        nxt1 = [0] * (n1 + 2)
        if 0 in forb_rows:
            for val, a in zip(vec0, tv0):
                if val:
                    nxt1[a] += val << 30
        else:
            for val, a, b, wo in zip(vec0, tv0, to0, w_occ_i[0]):
                if val:
                    nxt1[a] += val << 30
                    nxt1[b] += val * wo
        return fwd_int_rows([(v + M_MASK) >> 30 for v in nxt1[:n1]], forb_rows, reset_start, False)

    def mark_col_int(vec):
        nxt1 = [0] * (n1 + 2)
        for val, b in zip(vec, to0):
            if val:
                nxt1[b] += val
        return fwd_int_rows(nxt1[:n1], (), reset_start=False, suppress_r1_pint=True)

    beta_over_sc_i = ceil_mul(beta / sc)

    def mark_col_norm_int(vec):
        v = mark_col_int(vec)
        return [(val * beta_over_sc_i + M_MASK) >> 30 for val in v]

    # Exact verification of T_bwd_hat(B) <= B and T_fwd_hat(F) <= F
    TB = bwd_int_sweep(B)
    assert all(TB[i] <= B[i] for i in range(n0)), "Bwd supersolution check failed"
    TF = fwd_int_col(F)
    assert F[0] == S_V and all(TF[i] <= F[i] for i in range(n0)), "Fwd supersolution check failed"
    del TB, TF

    # 4. Exact integer prefixes and suffixes for all 7 forbidden-cell patterns
    pW1_i = [ceil_mul(x) for x in pW1]
    pW2_i = [ceil_mul(x) for x in pW2]
    pL1_i = [ceil_mul(x) for x in pL1]
    pL2_i = [ceil_mul(x) for x in pL2]
    s1_pW1_i = [ceil_mul(s1 * x) for x in pW1]
    s2_pW2_i = [ceil_mul(s2 * x) for x in pW2]
    s1_pL1_i = [ceil_mul(s1 * x) for x in pL1]
    s2_pL2_i = [ceil_mul(s2 * x) for x in pL2]

    # Precompute shared unrestricted dirty vectors for suffixes
    dirty0 = [None] * 4
    dirty0[3] = B
    for d in (2, 1):
        c1 = bwd_int_rows(dirty0[d + 1], (), suppress_r1_pint=(d == 1))
        c1e = c1 + [0, S_V]
        nx = [c1e[a] + ((wo * c1e[b] + M_MASK) >> 30) for a, b, wo in zip(tv0, to0, w_occ_i[0])]
        for z in z0:
            nx[z] = 0
        dirty0[d] = nx
    d1_n0 = bwd_int_rows(B, ())
    d1e0 = d1_n0 + [0, S_V]
    de1_0 = [d1e0[a] for a in tv0]
    de2_0 = [d1e0[b] for b in to0]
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
                c1 = bwd_int_rows(dirty[d + 1], fr, suppress_r1_pint=(d == 1))
                c1e = c1 + [0, S_V]
                if 0 in fr:
                    nx = [c1e[a] for a in tv0]
                else:
                    nx = [
                        c1e[a] + ((wo * c1e[b] + M_MASK) >> 30)
                        for a, b, wo in zip(tv0, to0, w_occ_i[0])
                    ]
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
                d1_n = bwd_int_rows(dirty[d + 2] if d + 2 <= max_d + 1 else B, fr_n)
                d1e = d1_n + [0, S_V]
                d_end1 = [d1e[a] for a in tv0]
                d_ext2 = [0] * n0 if (0 in fr_n) else [d1e[b] for b in to0]
                for z in z0:
                    d_end1[z] = 0
                    d_ext2[z] = 0
                c1_e1[d] = bwd_int_rows(d_end1, fr, suppress_r1_pint=(d == 1))
                c1_e2[d] = bwd_int_rows(d_ext2, fr, suppress_r1_pint=(d == 1))

        def fin(w1_arr, w2_arr):
            cn = dirty[G + 1]
            for d in range(G, 0, -1):
                fr = fd.get(d, ())
                c1_v = bwd_int_rows(cn, fr, suppress_r1_pint=(d == 1))
                cve = c1_v + [0, S_V]
                if 0 in fr:
                    nxt0 = [cve[a] for a in tv0]
                else:
                    w1, w2 = w1_arr[d - 1], w2_arr[d - 1]
                    ce1, ce2 = c1_e1[d], c1_e2[d]
                    nxt0 = [
                        cve[a] + ((w1 * ce1[b] + w2 * ce2[b] + M_MASK) >> 30)
                        for a, b in zip(tv0, to0)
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

        return fin(s1_pW1_i, s2_pW2_i), fin(s1_pL1_i, s2_pL2_i)

    # Precompute shared unrestricted prefix state at d=2
    nxt1_0 = [0] * (n1 + 2)
    for val, a in zip(F, tv0):
        if val:
            nxt1_0[a] += val
    p0_base = fwd_int_rows(nxt1_0[:n1], (), reset_start=True, suppress_r1_pint=False)
    p0_dirty_d2 = fwd_int_col(F, (), reset_start=True)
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
            dirty = F[:]
            clA = [0] * n0
            clB = [0] * n0
            start_d = max(G, max_fd)
        for d in range(start_d, -1, -1):
            fr = fd.get(d, ())
            sup_p = d <= G - 2
            if d < G:
                for cl in (clA, clB):
                    nxt1 = [0] * (n1 + 2)
                    for val, a in zip(cl, tv0):
                        if val:
                            nxt1[a] += val
                    cl[:] = fwd_int_rows(nxt1[:n1], fr, reset_start=False, suppress_r1_pint=sup_p)
            elif d == G:
                nxt1 = [0] * (n1 + 2)
                for val, a in zip(dirty, tv0):
                    if val:
                        nxt1[a] += val
                base_c = fwd_int_rows(nxt1[:n1], fr, reset_start=True, suppress_r1_pint=sup_p)
                clA = base_c[:]
                clB = base_c[:]
            dirty = fwd_int_col(dirty, fr, reset_start=True)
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

    patterns = [
        ("0", {}),
        ("R1", {1: (0,)}),
        ("L1", {1: (0, 1)}),
        ("L2_1", {1: (0, 1), 2: (0, 1)}),
        ("W1", {0: (0, 1), 1: (0, 1, 2), 2: (1,)}),
        ("L2_2", {2: (0, 1), 3: (0, 1)}),
        ("W2", {1: (1,), 2: (0, 1, 2), 3: (1,)}),
    ]
    npat = len(patterns)
    # After splitting every gap-1 cluster at each run of length >= 2 (justified by
    # p_int * pL[0] <= f2), every sub-chain R_1, ..., R_k (|R_1|=...=|R_{k-1}|=1,
    # |R_k| = l_k >= 1) is maximal on the left (not preceded by a gap-1 singleton).
    # Hence R_1's left pattern i0 is in {0, 1, 3} (non-mark) with any right pattern
    # j in {0, 1, 3, 4, 5, 6}, OR i0 is in {4, 5, 6} (entry mark on the left) with
    # j in {0, 1} (since the single entry mark cannot also lie on the right).
    ext_pairs = [
        (i, j)
        for i in (0, 1, 3, 4, 5, 6)
        for j in ((0, 1, 3, 4, 5, 6) if i <= 3 else (0, 1))
    ]

    S1 = [None] * npat
    S2 = [None] * npat
    P1 = [None] * npat
    P2 = [None] * npat
    for i, (_, fd) in enumerate(patterns):
        S1[i], S2[i] = build_suff_int_pair(fd)
        P1[i], P2[i] = build_pref_int_pair(fd)
    del dirty0, c1_e1_d2_0, c1_e2_d2_0, p0_dirty_d2, p0_clA_d2, p0_clB_d2, B, F

    p1_pat = [Fraction(1), p_int, Fraction(1), pL1[0], pW1[0], pL1[1], pW1[1]]
    p2_pat = [Fraction(1), p_int, Fraction(1), pL2[0], pW2[0], pL2[1], pW2[1]]
    S_V2 = S_V * S_V
    S_V4 = S_V2 * S_V2
    C1 = (Q * s1) / beta
    C2 = (Q * s2) / (beta * beta)
    assert p_int * pL1[0] <= f2 and p_int * pL2[0] <= f2

    # 5. Exact l = 1 checks for all reachable pairs (i, j) and gap-1 singleton chains
    V1 = [mark_col_int(P1[i]) for i in range(npat)]
    U1_int = [[sum(a * b for a, b in zip(V1[i], S1[j])) for j in range(npat)] for i in range(npat)]
    for i, j in ext_pairs:
        assert check_frac_le(U1_int[i][j], S_V2, C1 * p1_pat[i] * p1_pat[j])
    del V1, P1, S1

    # Exact rational 2x2 transfer-matrix invariant cone for arbitrary-length (k >= 3)
    # chains of consecutive gap-1 singletons R_1, ..., R_{k-1} (|R_m|=1), R_k (|R_k|=l_k).
    # Each interior singleton transitions (L1, W1) weights via M_gap1 = [[1, 1], [u_LR, u_WR]]
    # while receiving per-singleton allowance alpha_chain = C1 * f2.
    alpha_chain = C1 * f2
    u_LR = Fraction(max(0, U1_int[2][1] - S_V2), S_V2)
    u_WR = Fraction(max(0, U1_int[4][1] - S_V2), S_V2)
    assert alpha_chain > 1 and alpha_chain > u_WR
    r_lo = u_LR / (alpha_chain - u_WR)
    r_hi = alpha_chain - 1
    assert r_lo <= r_hi, "Gap-1 singleton chain spectral radius exceeds C1 * f2"
    r_mid = (r_lo + r_hi) / 2
    assert r_mid > 0 and 1 + r_mid <= alpha_chain and u_LR + u_WR * r_mid <= alpha_chain * r_mid
    chain_wL = {}
    chain_wW = {}
    for i0 in (0, 1, 3, 4, 5, 6):
        u_i0 = Fraction(max(0, U1_int[i0][1] - S_V2), S_V2)
        v2_L = (1 + u_i0) / alpha_chain
        v2_W = (u_LR + u_WR * u_i0) / alpha_chain
        c_i0 = max(v2_L, v2_W / r_mid)
        wL = c_i0
        wW = c_i0 * r_mid
        assert wL >= v2_L and wW >= v2_W
        assert wL + wW <= alpha_chain * wL and u_LR * wL + u_WR * wW <= alpha_chain * wW
        chain_wL[i0] = wL
        chain_wW[i0] = wW

    for i, j in ext_pairs:
        u1_ir = max(0, U1_int[i][1] - S_V2)
        rhs1 = C1 * C1 * p1_pat[i] * p1_pat[j] * f2
        # k = 2 (exact 2-case)
        assert check_frac_le(U1_int[2][j] * S_V2 + u1_ir * U1_int[4][j], S_V4, rhs1)
        # ALL k >= 3 (via exact invariant cone w(i) >= v^(k-1)(i) / alpha_chain^(k-2))
        assert (
            chain_wL[i] * Fraction(U1_int[2][j], S_V2)
            + chain_wW[i] * Fraction(U1_int[4][j], S_V2)
            <= rhs1
        )

    # 6. Exact l = 2..L_check checks (k = 1 single run, k = 2 pair, and ALL k >= 3 chains)
    cur_V = [mark_col_int(mark_col_int(P2[i])) for i in range(npat)]
    del P2
    for l in range(2, L_check + 1):
        if l > 2:
            cur_V = [mark_col_norm_int(v) for v in cur_V]
        for i, j in ext_pairs:
            dot = sum(a * b for a, b in zip(cur_V[i], S2[j]))
            assert check_frac_le(dot, S_V2, C2 * p2_pat[i] * p2_pat[j])
        uL1_j = [sum(a * b for a, b in zip(cur_V[2], S2[j])) for j in range(npat)]
        uW1_j = [sum(a * b for a, b in zip(cur_V[4], S2[j])) for j in range(npat)]
        for i, j in ext_pairs:
            u1_ir = max(0, U1_int[i][1] - S_V2)
            rhs2 = C1 * C2 * p1_pat[i] * p2_pat[j] * f2
            assert check_frac_le(uL1_j[j] * S_V2 + u1_ir * uW1_j[j], S_V4, rhs2)
            assert (
                chain_wL[i] * Fraction(uL1_j[j], S_V2)
                + chain_wW[i] * Fraction(uW1_j[j], S_V2)
                <= rhs2
            )

    # 7. Exact per-pattern monotone tail envelopes E[i] >= cur_V[i] with M_norm_hat(E[i]) <= E[i]
    #    By induction this proves the mark bound for ALL l >= L_check up to infinity!
    E = [None] * npat
    for i in range(npat):
        e = cur_V[i][:]
        ok_env = False
        for _ in range(60):
            ne = mark_col_norm_int(e)
            viol = 0
            for k in range(n0):
                if ne[k] > e[k]:
                    e[k] = ne[k] + ((ne[k] - e[k]) * 3) + (e[k] >> 10) + 1
                    viol += 1
            if viol == 0:
                ok_env = True
                break
        assert ok_env, f"Tail envelope E[{i}] did not close"
        ne = mark_col_norm_int(e)
        assert all(e[k] >= cur_V[i][k] and ne[k] <= e[k] for k in range(n0))
        E[i] = e
    del cur_V

    for i, j in ext_pairs:
        dot = sum(a * b for a, b in zip(E[i], S2[j]))
        assert check_frac_le(dot, S_V2, C2 * p2_pat[i] * p2_pat[j])
    uL1_t = [sum(a * b for a, b in zip(E[2], S2[j])) for j in range(npat)]
    uW1_t = [sum(a * b for a, b in zip(E[4], S2[j])) for j in range(npat)]
    for i, j in ext_pairs:
        u1_ir = max(0, U1_int[i][1] - S_V2)
        rhs2 = C1 * C2 * p1_pat[i] * p2_pat[j] * f2
        assert check_frac_le(uL1_t[j] * S_V2 + u1_ir * uW1_t[j], S_V4, rhs2)
        assert (
            chain_wL[i] * Fraction(uL1_t[j], S_V2)
            + chain_wW[i] * Fraction(uW1_t[j], S_V2)
            <= rhs2
        )

    # Exact rational J and K
    B_frac = Fraction(1)
    for r in range(1, W - 1):
        B_frac *= h_frac[r]
    for r in range(1, W):
        B_frac *= v_frac[r]
    Z_frac = Fraction(1)
    for r in range(1, W - 1):
        Z_frac *= z_frac[r]
    return beta * B_frac * Z_frac, Q * B_frac


def enclosure():
    """Verify self-tests and both halves of the bond-perimeter split, returning (lo, hi)."""
    self_test_polyominoes()
    self_test_automaton_W4()

    # Exact rational perimeter split rho = P_bond / n = 9 / 5
    rho_p, rho_q = 9, 5
    lo = Fraction(400253, 100000)  # Barequet, Rote & Shalah (2016)
    hi = Fraction(41959, 10000)    # 4.1959

    # --- Half 1: SHORT perimeter (P_bond <= (9/5) n), W = 10 (D = 9) ---
    W_s = 10
    D_s = W_s - 1
    z_s = [
        Fraction(0), Fraction(39, 200), Fraction(183, 1000), Fraction(112, 625),
        Fraction(71, 400), Fraction(71, 400), Fraction(112, 625), Fraction(183, 1000),
        Fraction(39, 200), Fraction(0),
    ]
    h_s = [
        Fraction(0), Fraction(59, 50), Fraction(127, 100), Fraction(13, 10),
        Fraction(33, 25), Fraction(33, 25), Fraction(13, 10), Fraction(127, 100),
        Fraction(59, 50), Fraction(0),
    ]
    v_s = [
        Fraction(0), Fraction(1), Fraction(5, 4), Fraction(13, 10), Fraction(33, 25),
        Fraction(33, 25), Fraction(33, 25), Fraction(13, 10), Fraction(5, 4), Fraction(1),
    ]
    J_s, K_s = certify_strip_exact(
        W=W_s,
        z_frac=z_s,
        h_frac=h_s,
        v_frac=v_s,
        s1=Fraction(86, 100),
        s2=Fraction(32, 100),
        sc=Fraction(40, 100),
        f2=Fraction(73861, 100000),
        p_int=Fraction(92093, 100000),
        pW1=[Fraction(3821, 6250), Fraction(70717, 100000)],
        pW2=[Fraction(34519, 50000), Fraction(38237, 50000)],
        pL1=[Fraction(38373, 50000), Fraction(79687, 100000)],
        pL2=[Fraction(641, 800), Fraction(84131, 100000)],
        beta=Fraction(28001, 100000),
        Q=Fraction(24379, 20000),
        L_check=7,
    )
    assert K_s >= 1
    assert (hi ** (4 * D_s * rho_q)) * (J_s ** (4 * rho_q)) >= (K_s ** rho_p)
    gc.collect()

    # --- Half 2: LONG perimeter (P_bond >= (9/5) n), W = 12 (D = 11) ---
    W_l = 12
    D_l = W_l - 1
    z_l = [
        Fraction(0), Fraction(244, 1000), Fraction(228, 1000), Fraction(238, 1000),
        Fraction(238, 1000), Fraction(238, 1000), Fraction(238, 1000), Fraction(238, 1000),
        Fraction(238, 1000), Fraction(228, 1000), Fraction(244, 1000), Fraction(0),
    ]
    h_l = [
        Fraction(0), Fraction(95, 100), Fraction(101, 100), Fraction(1006, 1000),
        Fraction(1006, 1000), Fraction(1006, 1000), Fraction(1006, 1000), Fraction(1006, 1000),
        Fraction(1006, 1000), Fraction(101, 100), Fraction(95, 100), Fraction(0),
    ]
    v_l = [
        Fraction(0), Fraction(87, 100), Fraction(105, 100), Fraction(1012, 1000),
        Fraction(1012, 1000), Fraction(1012, 1000), Fraction(1012, 1000), Fraction(1012, 1000),
        Fraction(1012, 1000), Fraction(1012, 1000), Fraction(105, 100), Fraction(87, 100),
    ]
    J_l, K_l = certify_strip_exact(
        W=W_l,
        z_frac=z_l,
        h_frac=h_l,
        v_frac=v_l,
        s1=Fraction(113, 100),
        s2=Fraction(41, 100),
        sc=Fraction(40, 100),
        f2=Fraction(7135, 10000),
        p_int=Fraction(9115, 10000),
        pW1=[Fraction(5836, 10000), Fraction(6805, 10000)],
        pW2=[Fraction(6724, 10000), Fraction(7465, 10000)],
        pL1=[Fraction(7422, 10000), Fraction(7738, 10000)],
        pL2=[Fraction(7825, 10000), Fraction(8248, 10000)],
        beta=Fraction(28020, 100000),
        Q=Fraction(10750, 10000),
        L_check=7,
    )
    assert K_l <= 1
    assert (hi ** (4 * D_l * rho_q)) * (J_l ** (4 * rho_q)) >= (K_l ** rho_p)

    assert lo < hi
    return lo, hi


if __name__ == "__main__":
    lo, hi = enclosure()
    print(json.dumps({"interval": [str(Fraction(lo)), str(Fraction(hi))]}))
