"""Certified enclosure for cubic-lattice-saw-connective-constant.

Problem: https://lefttosolve.com/physics/p/cubic-lattice-saw-connective-constant

Computes a fully self-contained, 100%-rigorous two-sided rational enclosure
[lo, hi] for the connective constant mu_3 of self-avoiding walks on Z^3
using only the Python 3.12 standard library (zero trust in floating-point
arithmetic; floating-point iterations are used solely as untrusted oracles
to propose positive integer witness vectors that are subsequently certified
in exact arbitrary-precision integer/rational/Decimal interval arithmetic).

Method summary:
  1. Turn-weighted non-backtracking walk on Z^3 with exact rational step
     weights x = 197/997 (straight) and y = 200/997 (turn), x + 4y = 1.
     Sherman-Morrison rank-1 reduction expresses the 6x6 Green matrix G(v)
     as a closed-form 1D local term plus a 1D Schwinger integral of products
     of 1D trigonometric integrals, certified via Decimal directed rounding
     (ROUND_FLOOR / ROUND_CEILING), dyadic composite Simpson quadrature with
     an exact C^4 bound, periodic Poisson strip + Gaussian cutoff error
     bounds, and a closed-form Gaussian enclosure for the infinite tail
     t >= 2^30. Verified against the exact lattice Green equation
     G(v) - sum_e T_{i,e} G(v - e) = delta_{v,0} I on all |v|_1 <= 8.
  2. Selective D4-reduced finite-memory SAW automaton (m_min = 9, extending
     to length 10 when |v_10|_2^2 <= 6 and length 11 when |v_11|_2^2 <= 1;
     91,518 canonical states, forbidding every loop of length <= 12).
  3. Exact integer residual certification of the loop-erasure restoration
     factors F(H, e) using M^{-1} = I - R_E (substochastic first-return
     matrix) and 0 <= ((I - R_E) G(E, (0, j)))_a <= G(a, (0, j)).
  4. Exact integer Collatz-Wielandt certification on the Holder-weighted
     transfer matrix T^(q) (q = 14) for the lower bound mu_3 >= Lambda^(-1/13)
     and on the unweighted automaton for the upper bound mu_3 <= U.

Prints ONE JSON line on stdout: {"interval": ["lo", "hi"]}.
"""
import json
import math
import sys
import time
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction
from operator import mul

# Directions: 0:+x, 1:-x, 2:+y, 3:-y, 4:+z, 5:-z
DX = (1, -1, 0, 0, 0, 0)
DY = (0, 0, 1, -1, 0, 0)
DZ = (0, 0, 0, 0, 1, -1)
ALLOWED_DIRS = (0, 2, 3, 4, 5)

# Turn-weighted non-backtracking walk: straight x = 197/997, turn y = 200/997.
X_NUM = 197
Y_NUM = 200
W_DEN = 997
X_F = Fraction(X_NUM, W_DEN)
Y_F = Fraction(Y_NUM, W_DEN)
assert X_F + 4 * Y_F == 1

# Delta(theta) = C_F - B_F * cos(theta) = C_F + |B_F| * cos(theta) (B_F < 0).
C_F = 1 + X_F * X_F - 2 * X_F * Y_F
B_F = 2 * (X_F - Y_F)
DELTA_MIN_F = C_F + B_F  # attained at cos(theta) = -1
DELTA_MAX_F = C_F - B_F  # attained at cos(theta) = +1
assert 0 < DELTA_MIN_F < 1 and DELTA_MIN_F < DELTA_MAX_F

# Selective finite-memory SAW automaton: m_min = 9, extend to len 10 if
# |v_10|_2^2 <= 6, and len 11 if |v_11|_2^2 <= 1 (exact L=12 loop avoidance).
M_MIN = 9
R2_CAPS = (6, 1)
MAX_LEN = M_MIN + len(R2_CAPS)  # 11
HOLDER_Q = 14
GREEN_R = 9  # Covers all |v_a|_1 <= 9 and |v_b - v_a|_1 <= 9 for len <= 11.

PREC = 30
S_WORK = 10**18   # Fixed-point scale during Green integral accumulation (divisible by 256)
S_G = 10**12      # Fixed-point scale for certified G_lo, G_hi
S_F = 10**12      # Fixed-point scale for integer witnesses f and Gav_hi
S_Q = 10**18      # Fixed-point scale for certified F(u, e)^q upper bounds
assert S_WORK % 256 == 0
SUB_STEP = S_WORK // 256
EXP_MAX_INT = 50  # exp(-50) < 2e-22 << 1 / S_WORK
assert (1 << 56) * 5040 > S_WORK  # Guarantees S_WORK * (1/256)^7 / 7! < 1


def d_floor(fn):
    with localcontext() as ctx:
        ctx.prec = PREC
        ctx.rounding = ROUND_FLOOR
        return fn()


def d_ceil(fn):
    with localcontext() as ctx:
        ctx.prec = PREC
        ctx.rounding = ROUND_CEILING
        return fn()


def iv_from_frac(f):
    n, d = Decimal(f.numerator), Decimal(f.denominator)
    return (d_floor(lambda: n / d), d_ceil(lambda: n / d))


def iv_add(a, b):
    return (d_floor(lambda: a[0] + b[0]), d_ceil(lambda: a[1] + b[1]))


def iv_sub(a, b):
    return (d_floor(lambda: a[0] - b[1]), d_ceil(lambda: a[1] - b[0]))


def iv_mul(a, b):
    return (
        d_floor(lambda: min(a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])),
        d_ceil(lambda: max(a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])),
    )


def iv_div(a, b):
    assert b[0] > 0 or b[1] < 0
    return (
        d_floor(lambda: min(a[0] / b[0], a[0] / b[1], a[1] / b[0], a[1] / b[1])),
        d_ceil(lambda: max(a[0] / b[0], a[0] / b[1], a[1] / b[0], a[1] / b[1])),
    )


def iv_pow(a, k):
    """Rigorous integer power a^k (k >= 0) for non-negative interval a."""
    assert k >= 0 and a[0] >= 0 and a[0] <= a[1]
    res = (Decimal(1), Decimal(1))
    for _ in range(k):
        res = iv_mul(res, a)
    return res


def iv_sqrt(a):
    """Rigorous enclosure of sqrt(x) for x in [a[0], a[1]] with 0 <= a[0] <= a[1].

    Decimal.sqrt() always rounds half-even regardless of context rounding mode, so it
    is used solely as an untrusted initial guess and certified in exact Fraction arithmetic.
    """
    assert a[0] >= 0 and a[0] <= a[1]
    fa0 = Fraction(a[0])
    fa1 = Fraction(a[1])
    with localcontext() as ctx:
        ctx.prec = PREC
        lo = a[0].sqrt() if a[0] > 0 else Decimal(0)
        hi = a[1].sqrt() if a[1] > 0 else Decimal(0)
        while lo > 0 and Fraction(lo) * Fraction(lo) > fa0:
            lo = ctx.next_minus(lo)
        if lo < 0:
            lo = Decimal(0)
        while Fraction(hi) * Fraction(hi) < fa1:
            hi = ctx.next_plus(hi)
    assert lo >= 0 and Fraction(lo) * Fraction(lo) <= fa0
    assert Fraction(hi) * Fraction(hi) >= fa1
    return (lo, hi)


_EXP_TAIL_REM = iv_from_frac(Fraction(2, (4**25) * math.factorial(25)))[1]


def iv_exp_point(x):
    """Rigorous enclosure of exp(x) for a single Decimal x without calling Decimal.exp().

    Reduces x = 2^m * y with |y| <= 1/4, evaluates the degree-24 Taylor polynomial in
    directed-rounding Decimal interval arithmetic with explicit remainder bound
    |sum_{n>=25} y^n/n!| <= 2 / (4^25 * 25!) < 1.3e-40, then squares m times.
    """
    ax = abs(x)
    m = 0
    scale = 1
    while ax * 4 > scale:
        m += 1
        scale <<= 1
    y_iv = iv_div((x, x), (Decimal(scale), Decimal(scale)))
    assert max(abs(y_iv[0]), abs(y_iv[1])) <= Decimal("0.25")
    s_iv = (Decimal(1), Decimal(1))
    term_iv = (Decimal(1), Decimal(1))
    fact = 1
    for n in range(1, 25):
        fact *= n
        term_iv = iv_mul(term_iv, y_iv)
        t_iv = iv_div(term_iv, (Decimal(fact), Decimal(fact)))
        s_iv = iv_add(s_iv, t_iv)
    e_iv = (
        d_floor(lambda: s_iv[0] - _EXP_TAIL_REM),
        d_ceil(lambda: s_iv[1] + _EXP_TAIL_REM),
    )
    assert e_iv[0] > 0
    for _ in range(m):
        e_iv = iv_mul(e_iv, e_iv)
    return e_iv


def iv_exp(x_iv):
    """Rigorous enclosure of exp([x_lo, x_hi]) via monotonicity of exp."""
    assert x_iv[0] <= x_iv[1]
    return (iv_exp_point(x_iv[0])[0], iv_exp_point(x_iv[1])[1])


def iv_pi():
    """Rigorous enclosure of pi via Machin's alternating series."""
    def atan_inv(m, terms):
        s_lo = Fraction(0)
        s_hi = Fraction(0)
        p = m
        for k in range(terms):
            term = Fraction(1, (2 * k + 1) * p)
            if k % 2 == 0:
                s_hi = s_lo + term
                s_lo = s_hi
            else:
                s_lo = s_hi - term
            p *= m * m
        return (iv_from_frac(s_lo)[0], iv_from_frac(s_hi)[1])

    a5 = atan_inv(5, 26)
    a239 = atan_inv(239, 10)
    return iv_sub(
        (d_floor(lambda: 16 * a5[0]), d_ceil(lambda: 16 * a5[1])),
        (d_floor(lambda: 4 * a239[0]), d_ceil(lambda: 4 * a239[1])),
    )


def iv_cos(th_iv):
    """Rigorous enclosure of cos(th) for th in [0, pi] via alternating Taylor series.

    For every x in [0, pi] and k >= 17, x^2 / ((2k+1)(2k+2)) < pi^2 / 1260 < 0.008 < 1,
    so the partial sum through k = 17 (degree 34) is a lower bound and through k = 18
    (degree 36) is an upper bound.
    """
    assert Decimal(0) <= th_iv[0] <= th_iv[1] <= Decimal(4)
    x2 = iv_mul(th_iv, th_iv)
    s_lo = (Decimal(1), Decimal(1))
    s_hi = (Decimal(1), Decimal(1))
    term = (Decimal(1), Decimal(1))
    fact = 1
    for k in range(1, 19):
        fact *= (2 * k - 1) * (2 * k)
        term = iv_mul(term, x2)
        t_div = (d_floor(lambda: term[0] / Decimal(fact)), d_ceil(lambda: term[1] / Decimal(fact)))
        if k % 2 == 1:
            s_lo = iv_sub(s_lo, t_div)
        else:
            s_hi = iv_add(s_lo, t_div)
            if k < 18:
                s_lo = s_hi
    return (max(Decimal(-1), s_lo[0]), min(Decimal(1), s_hi[1]))


def to_s(iv):
    """Convert Decimal interval to outward-rounded integer interval scaled by S_WORK."""
    return (
        math.floor(d_floor(lambda: iv[0] * S_WORK)),
        math.ceil(d_ceil(lambda: iv[1] * S_WORK)),
    )


def smul(a_lo, a_hi, b_lo, b_hi):
    p1 = a_lo * b_lo
    p2 = a_lo * b_hi
    p3 = a_hi * b_lo
    p4 = a_hi * b_hi
    mn = p1
    if p2 < mn:
        mn = p2
    if p3 < mn:
        mn = p3
    if p4 < mn:
        mn = p4
    mx = p1
    if p2 > mx:
        mx = p2
    if p3 > mx:
        mx = p3
    if p4 > mx:
        mx = p4
    return mn // S_WORK, -((-mx) // S_WORK)


def build_certified_green(R):
    """Compute certified integer enclosures [G_lo, G_hi] (scaled by S_G) for all |v|_1 <= R."""
    t0 = time.perf_counter()
    pi_iv = iv_pi()
    X_iv = iv_from_frac(X_F)
    Y_iv = iv_from_frac(Y_F)
    C_iv = iv_from_frac(C_F)
    B_iv = iv_from_frac(B_F)
    beta_iv = (-B_iv[1], -B_iv[0])  # |B_F| = 6/997 > 0
    Dmin_iv = iv_from_frac(DELTA_MIN_F)
    Dmax_iv = iv_from_frac(DELTA_MAX_F)
    Xp1_3_iv = iv_from_frac((1 + X_F) / 3)
    X_s = to_s(X_iv)
    X2_s = to_s(iv_from_frac(X_F * X_F))

    # Elementary lower bound h(th) >= alpha_min * th^2 on [0, pi], using 1 - cos(th) >= (2/pi^2) th^2.
    alpha_min_iv = iv_div(iv_from_frac(2 * (1 + X_F) / (3 * DELTA_MAX_F)), iv_mul(pi_iv, pi_iv))
    e_iv = iv_exp_point(Decimal(1))

    # Certified lookup tables for fast integer exp(-u) (u >= 0) in the inner quadrature loop.
    exp_int_l = [0] * EXP_MAX_INT
    exp_int_h = [0] * EXP_MAX_INT
    for a_i in range(EXP_MAX_INT):
        el_i, eh_i = to_s(iv_exp_point(Decimal(-a_i)))
        assert el_i >= 0 and el_i <= eh_i
        exp_int_l[a_i] = el_i
        exp_int_h[a_i] = eh_i
    assert d_ceil(lambda: iv_exp_point(Decimal(-EXP_MAX_INT))[1] * S_WORK) < 1

    exp_sub_l = [0] * 256
    exp_sub_h = [0] * 256
    for b_i in range(256):
        # -b_i / 256 is an exact terminating binary/decimal fraction.
        el_i, eh_i = to_s(iv_exp(iv_from_frac(Fraction(-b_i, 256))))
        assert el_i >= 0 and el_i <= eh_i
        exp_sub_l[b_i] = el_i
        exp_sub_h[b_i] = eh_i

    # 1. Exact closed-form Piece A (local block-diagonal term D(v)):
    #    (1/pi) int_0^pi cos(m th) / (c - b cos th) dth = rho^|m| / sqrt(c^2 - b^2).
    sq_iv = iv_sqrt(iv_from_frac(C_F * C_F - B_F * B_F))
    rho_iv = iv_div(B_iv, iv_add(C_iv, sq_iv))
    loc_I = [iv_div((Decimal(1), Decimal(1)), sq_iv)]
    for _ in range(R + 2):
        loc_I.append(iv_mul(loc_I[-1], rho_iv))
    XmY_iv = iv_from_frac(X_F - Y_F)
    loc_D = {}
    for v in range(-R, R + 1):
        iv_v = loc_I[abs(v)]
        iv_vp = loc_I[abs(v + 1)]
        iv_vm = loc_I[abs(v - 1)]
        d00 = iv_sub(iv_v, iv_mul(XmY_iv, iv_vp))
        d11 = iv_sub(iv_v, iv_mul(XmY_iv, iv_vm))
        d01 = iv_mul((-Y_iv[1], -Y_iv[0]), iv_vp)
        d10 = iv_mul((-Y_iv[1], -Y_iv[0]), iv_vm)
        loc_D[v] = (to_s(d00), to_s(d01), to_s(d10), to_s(d11))

    # 2. Certified uniform error bound for the inner theta-integral J_{m,k}(t):
    #    Periodic 2*N-point midpoint rule on [-pi, pi] with strip width sigma(t) = min(1/4, 1/sqrt(t)),
    #    N >= ceil(20 / sigma(t)) so 2*N*sigma >= 40, plus cutoff theta > 21/sqrt(t).
    sig_dec = Decimal("0.25")
    m_max = R + 2
    two_iv = (Decimal(2), Decimal(2))
    cosh_ms_iv = iv_div(
        iv_add(iv_exp_point(Decimal(m_max) * sig_dec), iv_exp_point(-Decimal(m_max) * sig_dec)),
        two_iv,
    )
    cosh_s_iv = iv_div(iv_add(iv_exp_point(sig_dec), iv_exp_point(-sig_dec)), two_iv)
    del_strip_lo = iv_sub(C_iv, iv_mul(beta_iv, cosh_s_iv))[0]
    assert del_strip_lo > Decimal("0.95")
    del_strip_iv = (del_strip_lo, del_strip_lo)
    # Re(h(th + i eta)) >= -c_re_h * eta^2, using C - beta = DELTA_MIN_F > 0.
    c_re_h_iv = iv_div(
        iv_mul(
            Xp1_3_iv,
            iv_add(
                iv_div(iv_mul(Dmin_iv, cosh_s_iv), two_iv),
                iv_mul(beta_iv, iv_mul(cosh_s_iv, cosh_s_iv)),
            ),
        ),
        iv_pow(del_strip_iv, 2),
    )
    exp_strip_hi = iv_exp_point(c_re_h_iv[1])[1]
    M_strip = iv_div(iv_mul(cosh_ms_iv, (exp_strip_hi, exp_strip_hi)), iv_pow(del_strip_iv, 2))[1]
    e40_iv = iv_exp_point(Decimal(40))
    poisson_err = iv_div(
        iv_mul(two_iv, (M_strip, M_strip)),
        iv_sub(e40_iv, (Decimal(1), Decimal(1))),
    )[1]
    Z_cut = 21
    cutoff_exp_lo = iv_mul((Decimal(Z_cut * Z_cut), Decimal(Z_cut * Z_cut)), alpha_min_iv)[0]
    cutoff_exp_val_hi = iv_exp_point(-cutoff_exp_lo)[1]
    cutoff_err = iv_div((cutoff_exp_val_hi, cutoff_exp_val_hi), iv_pow(Dmin_iv, 2))[1]
    inner_err_dec = iv_add((poisson_err, poisson_err), (cutoff_err, cutoff_err))[1]
    INNER_ERR_S = math.ceil(d_ceil(lambda: inner_err_dec * S_WORK))

    # 3. Certified closed-form Gaussian tail enclosure for t in [2^P, inf) via u = 1/sqrt(t):
    P = 30
    u0_f = Fraction(1, 2 ** (P // 2))
    u0_iv = iv_from_frac(u0_f)
    th_u_iv = iv_mul(u0_iv, iv_from_frac(Fraction(Z_cut)))
    cos_tail_lo = iv_sub(
        (Decimal(1), Decimal(1)),
        iv_div(iv_mul(iv_from_frac(Fraction(m_max * m_max)), iv_mul(th_u_iv, th_u_iv)), two_iv),
    )[0]
    assert cos_tail_lo > 0
    cos_thu_iv = iv_cos(th_u_iv)
    # Delta(th) = C_F + |B_F| cos(th) is decreasing on [0, pi], so Delta(th) >= Delta(th_u) >= C_lo + |B|_lo * cos_lo.
    del_tail_lo = iv_add(C_iv, iv_mul(beta_iv, cos_thu_iv))[0]
    del_tail_hi = Dmax_iv[1]
    assert 0 < del_tail_lo <= del_tail_hi
    A_lo = iv_mul(
        iv_div(iv_from_frac((1 + X_F) / 6), (del_tail_hi, del_tail_hi)),
        iv_sub((Decimal(1), Decimal(1)), iv_div(iv_mul(th_u_iv, th_u_iv), (Decimal(12), Decimal(12)))),
    )[0]
    A_hi = iv_div(iv_from_frac((1 + X_F) / 6), (del_tail_lo, del_tail_lo))[1]
    assert 0 < A_lo <= A_hi and A_hi >= alpha_min_iv[0]
    tail_z_hi = iv_div(
        (cutoff_exp_val_hi, cutoff_exp_val_hi),
        iv_mul(iv_mul((Decimal(2 * Z_cut), Decimal(2 * Z_cut)), pi_iv), alpha_min_iv),
    )[1]
    g_hi = iv_div((Decimal(1), Decimal(1)), iv_mul(two_iv, iv_sqrt(iv_mul(pi_iv, (A_lo, A_lo)))))[1]
    g_lo = iv_sub(
        iv_div((Decimal(1), Decimal(1)), iv_mul(two_iv, iv_sqrt(iv_mul(pi_iv, (A_hi, A_hi))))),
        (tail_z_hi, tail_z_hi),
    )[0]
    assert g_lo > 0 and g_lo <= g_hi
    psi_iv = []
    del_tail_iv = (del_tail_lo, del_tail_hi)
    for k in range(3):
        dk_iv = iv_pow(del_tail_iv, k)
        dmin_k_iv = iv_pow(Dmin_iv, k)
        tail_k_hi = iv_div((tail_z_hi, tail_z_hi), dmin_k_iv)[1]
        plo = iv_sub(
            iv_div(iv_mul((cos_tail_lo, cos_tail_lo), (g_lo, g_lo)), (dk_iv[1], dk_iv[1])),
            (tail_k_hi, tail_k_hi),
        )[0]
        phi = iv_add(
            iv_div((g_hi, g_hi), (dk_iv[0], dk_iv[0])),
            (tail_k_hi, tail_k_hi),
        )[1]
        assert plo <= phi
        psi_iv.append((plo, phi))
    tail_base = psi_iv[0]
    tail_U = iv_sub(psi_iv[1], iv_mul(X_iv, psi_iv[1]))
    tail_W = tail_U
    tail_UW00 = iv_add(
        iv_sub(psi_iv[2], iv_mul(iv_from_frac(2 * X_F), psi_iv[2])),
        iv_mul(iv_from_frac(X_F * X_F), psi_iv[2]),
    )
    tail_UW01 = iv_sub(
        iv_mul(iv_from_frac(1 + X_F * X_F), psi_iv[2]),
        iv_mul(iv_from_frac(2 * X_F), psi_iv[2]),
    )
    fac_tail = iv_from_frac(2 * Y_F * u0_f)
    tail_bb = iv_mul(tail_base, tail_base)
    tail_same_diag = to_s(iv_mul(fac_tail, iv_mul(tail_UW00, tail_bb)))
    tail_same_off = to_s(iv_mul(fac_tail, iv_mul(tail_UW01, tail_bb)))
    tail_diff = to_s(iv_mul(fac_tail, iv_mul(iv_mul(tail_U, tail_W), tail_base)))

    # 4. Dyadic composite Simpson integration on [0, 2^P] with exact Decimal C^4 bound.
    H_max_iv = iv_div(iv_from_frac(2 * (1 + X_F)), iv_mul((Decimal(3), Decimal(3)), Dmin_iv))
    C1_tot_iv = iv_from_frac((1 + X_F) ** 2)

    def bound_Jk_r_dec(a_dec, r):
        if a_dec <= 0:
            return iv_pow(H_max_iv, r)[1]
        a_iv = (a_dec, a_dec)
        if r == 0:
            denom_iv = iv_mul(two_iv, iv_sqrt(iv_mul(iv_mul(pi_iv, alpha_min_iv), a_iv)))
            b2 = iv_div((Decimal(1), Decimal(1)), denom_iv)[1]
            return min(Decimal(1), b2)
        gam = Fraction(2 * r, 2 * r + 1)
        gam_iv = iv_from_frac(gam)
        om_gam_iv = iv_from_frac(1 - gam)
        b1_base = iv_div((Decimal(r), Decimal(r)), iv_mul(iv_mul(gam_iv, e_iv), a_iv))
        b1 = min(iv_pow(H_max_iv, r)[1], iv_pow((b1_base[1], b1_base[1]), r)[1])
        b2_denom = iv_mul(two_iv, iv_sqrt(iv_mul(iv_mul(iv_mul(pi_iv, alpha_min_iv), om_gam_iv), a_iv)))
        b2 = min(Decimal(1), iv_div((Decimal(1), Decimal(1)), b2_denom)[1])
        return iv_mul((b1, b1), (b2, b2))[1]

    def bound_g4_dec(a_frac):
        a_dec = iv_from_frac(a_frac)[0]
        jr = [bound_Jk_r_dec(a_dec, r) for r in range(5)]
        tot = Decimal(0)
        fact = (1, 1, 2, 6, 24)
        for r1 in range(5):
            for r2 in range(5 - r1):
                r3 = 4 - r1 - r2
                coef = Decimal(24 // (fact[r1] * fact[r2] * fact[r3]))
                term_hi = iv_mul(
                    iv_mul((coef, coef), (jr[r1], jr[r1])),
                    iv_mul((jr[r2], jr[r2]), (jr[r3], jr[r3])),
                )[1]
                tot = iv_add((tot, tot), (term_hi, term_hi))[1]
        return iv_div(iv_mul(iv_mul(Y_iv, C1_tot_iv), (tot, tot)), iv_pow(Dmin_iv, 2))[1]

    panels = [(Fraction(0), Fraction(1))] + [(Fraction(2**p), Fraction(2 ** (p + 1))) for p in range(P)]
    triples = [
        (vx, vy, vz)
        for vx in range(R + 1)
        for vy in range(vx, R + 1 - vx)
        for vz in range(vy, R + 1 - vx - vy)
    ]
    nt = len(triples)
    acc_lo = [[[0] * 6 for _ in range(6)] for _ in range(nt)]
    acc_hi = [[[0] * 6 for _ in range(6)] for _ in range(nt)]

    grid_cache = {}

    def get_grid(Np, jlim):
        key = (Np, jlim)
        if key in grid_cache:
            return grid_cache[key]
        h_list = []
        invd1_s = []
        invd2_s = []
        cos_mid = [[0] * jlim for _ in range(R + 3)]
        cos_rad = [0] * (R + 3)
        for j in range(jlim):
            fj_iv = iv_from_frac(Fraction(2 * j + 1, 2 * Np))
            th_iv = iv_mul(fj_iv, pi_iv)
            ct_iv = iv_cos(th_iv)
            det_iv = iv_sub(C_iv, iv_mul(B_iv, ct_iv))
            invd1 = iv_div((Decimal(1), Decimal(1)), det_iv)
            invd2 = iv_mul(invd1, invd1)
            h_iv = iv_mul(iv_mul(Xp1_3_iv, iv_sub((Decimal(1), Decimal(1)), ct_iv)), invd1)
            assert h_iv[0] >= 0 and h_iv[0] <= h_iv[1]
            h_list.append(h_iv)
            invd1_s.append(to_s(invd1))
            invd2_s.append(to_s(invd2))
            cm = [(Decimal(1), Decimal(1)), ct_iv]
            two_ct = (d_floor(lambda: 2 * ct_iv[0]), d_ceil(lambda: 2 * ct_iv[1]))
            for m in range(2, R + 3):
                raw = iv_sub(iv_mul(two_ct, cm[-1]), cm[-2])
                clamped = (max(Decimal(-1), raw[0]), min(Decimal(1), raw[1]))
                assert clamped[0] <= clamped[1]
                cm.append(clamped)
            for m in range(R + 3):
                lo, hi = to_s(cm[m])
                assert -S_WORK <= lo <= hi <= S_WORK
                mid = (lo + hi) >> 1
                rad = max(mid - lo, hi - mid)
                cos_mid[m][j] = mid
                if rad > cos_rad[m]:
                    cos_rad[m] = rad
        res = (h_list, invd1_s, invd2_s, cos_mid, cos_rad)
        grid_cache[key] = res
        return res

    total_simpson_err = Decimal(0)
    xl, xh = X_s
    x2l, x2h = X2_s
    one_p_x2_l = S_WORK + x2l
    one_p_x2_h = S_WORK + x2h
    two_x_l = 2 * xl
    two_x_h = 2 * xh
    s_work_dec = Decimal(S_WORK)
    exp_max_s = EXP_MAX_INT * S_WORK

    for a, b in panels:
        m4_dec = bound_g4_dec(a)
        target = Decimal("3e-10")
        bma = float(b - a)
        n_S = max(4, int(math.ceil(((bma**5) * float(m4_dec) / (2880.0 * float(target))) ** 0.25)))
        bma_iv = iv_from_frac(b - a)
        panel_err = iv_div(
            iv_mul(iv_pow(bma_iv, 5), (m4_dec, m4_dec)),
            (Decimal(2880 * (n_S**4)), Decimal(2880 * (n_S**4))),
        )[1]
        total_simpson_err = iv_add((total_simpson_err, total_simpson_err), (panel_err, panel_err))[1]
        h_step = (b - a) / (2 * n_S)

        if b <= 16:
            Np = 80
            jlim = 80
        else:
            Np = int(math.ceil(20.0 * math.sqrt(float(b))))
            while Np * Np < 400 * b:
                Np += 1
            jlim = min(Np, int(math.ceil(Z_cut * Np / (math.pi * math.sqrt(float(a))))) + 2)
            if jlim < Np:
                th_cut_lo = iv_div(
                    iv_mul((Decimal(2 * jlim + 1), Decimal(2 * jlim + 1)), pi_iv),
                    (Decimal(2 * Np), Decimal(2 * Np)),
                )[0]
                chk = iv_mul(iv_mul(iv_from_frac(a), alpha_min_iv), iv_pow((th_cut_lo, th_cut_lo), 2))[0]
                assert chk >= cutoff_exp_lo
        h_list, invd1_s, invd2_s, cos_mid, cos_rad = get_grid(Np, jlim)
        NS = Np * S_WORK

        for i in range(2 * n_S + 1):
            ti = a + i * h_step
            w_mult = 1 if (i == 0 or i == 2 * n_S) else (4 if i % 2 == 1 else 2)
            wt_s = to_s(iv_from_frac(Y_F * h_step * w_mult / 3))
            ti_iv = iv_from_frac(ti)

            e0_m = [0] * jlim
            e1_m = [0] * jlim
            e2_m = [0] * jlim
            e0_r = e1_r = e2_r = 0
            sum_e0 = sum_e1 = sum_e2 = 0
            with localcontext() as ctx:
                ctx.prec = PREC
                t_lo, t_hi = ti_iv
                for j in range(jlim):
                    hlo, hhi = h_list[j]
                    ctx.rounding = ROUND_CEILING
                    u_hi_s = math.ceil((t_hi * hhi) * s_work_dec)
                    ctx.rounding = ROUND_FLOOR
                    u_lo_s = math.floor((t_lo * hlo) * s_work_dec)

                    # Certified lower bound el_s <= S_WORK * exp(-u_hi_s / S_WORK)
                    if u_hi_s >= exp_max_s:
                        el_s = 0
                    else:
                        a_i = u_hi_s // S_WORK
                        rem1 = u_hi_s - a_i * S_WORK
                        b_i = rem1 // SUB_STEP
                        r = rem1 - b_i * SUB_STEP
                        x2 = (r * r) // S_WORK
                        x3 = (x2 * r) // S_WORK
                        x4 = (x2 * x2) // S_WORK
                        x5 = (x3 * x2) // S_WORK
                        x6 = (x4 * x2) // S_WORK
                        er_lo = (
                            S_WORK
                            - r
                            + (x2 // 2)
                            - ((x3 + 7) // 6)
                            + (x4 // 24)
                            - ((x5 + 121) // 120)
                            + (x6 // 720)
                            - 1
                        )
                        ab_lo = (exp_int_l[a_i] * exp_sub_l[b_i]) // S_WORK
                        el_s = (ab_lo * er_lo) // S_WORK

                    # Certified upper bound eh_s >= S_WORK * exp(-u_lo_s / S_WORK)
                    if u_lo_s >= exp_max_s:
                        eh_s = 1
                    else:
                        a_i = u_lo_s // S_WORK
                        rem1 = u_lo_s - a_i * S_WORK
                        b_i = rem1 // SUB_STEP
                        r = rem1 - b_i * SUB_STEP
                        x2 = (r * r) // S_WORK
                        x3 = (x2 * r) // S_WORK
                        x4 = (x2 * x2) // S_WORK
                        x5 = (x3 * x2) // S_WORK
                        x6 = (x4 * x2) // S_WORK
                        er_hi = (
                            S_WORK
                            - r
                            + ((x2 + 2) // 2)
                            - (x3 // 6)
                            + ((x4 + 25) // 24)
                            - (x5 // 120)
                            + ((x6 + 721) // 720)
                        )
                        ab_hi = -((-(exp_int_h[a_i] * exp_sub_h[b_i])) // S_WORK)
                        eh_s = -((-(ab_hi * er_hi)) // S_WORK)

                    em = (el_s + eh_s) >> 1
                    er = max(em - el_s, eh_s - em)
                    e0_m[j] = em
                    sum_e0 += eh_s
                    if er > e0_r:
                        e0_r = er

                    d1l, d1h = invd1_s[j]
                    l1 = (el_s * d1l) // S_WORK
                    h1 = -((-(eh_s * d1h)) // S_WORK)
                    m1 = (l1 + h1) >> 1
                    r1 = max(m1 - l1, h1 - m1)
                    e1_m[j] = m1
                    sum_e1 += h1
                    if r1 > e1_r:
                        e1_r = r1

                    d2l, d2h = invd2_s[j]
                    l2 = (el_s * d2l) // S_WORK
                    h2 = -((-(eh_s * d2h)) // S_WORK)
                    m2 = (l2 + h2) >> 1
                    r2 = max(m2 - l2, h2 - m2)
                    e2_m[j] = m2
                    sum_e2 += h2
                    if r2 > e2_r:
                        e2_r = r2

            J0_lo = [0] * (R + 3)
            J0_hi = [0] * (R + 3)
            J1_lo = [0] * (R + 3)
            J1_hi = [0] * (R + 3)
            J2_lo = [0] * (R + 3)
            J2_hi = [0] * (R + 3)
            jS_e0 = jlim * S_WORK * e0_r
            jS_e1 = jlim * S_WORK * e1_r
            jS_e2 = jlim * S_WORK * e2_r
            for m in range(R + 3):
                cm = cos_mid[m]
                cr = cos_rad[m]
                err0 = jS_e0 + cr * sum_e0
                s0 = sum(map(mul, cm, e0_m))
                J0_lo[m] = (s0 - err0) // NS - INNER_ERR_S
                J0_hi[m] = -((-(s0 + err0)) // NS) + INNER_ERR_S

                err1 = jS_e1 + cr * sum_e1
                s1 = sum(map(mul, cm, e1_m))
                J1_lo[m] = (s1 - err1) // NS - INNER_ERR_S
                J1_hi[m] = -((-(s1 + err1)) // NS) + INNER_ERR_S

                err2 = jS_e2 + cr * sum_e2
                s2 = sum(map(mul, cm, e2_m))
                J2_lo[m] = (s2 - err2) // NS - INNER_ERR_S
                J2_hi[m] = -((-(s2 + err2)) // NS) + INNER_ERR_S

            base_l = J0_lo[: R + 1]
            base_h = J0_hi[: R + 1]
            U0_l = [0] * (R + 1)
            U0_h = [0] * (R + 1)
            U1_l = [0] * (R + 1)
            U1_h = [0] * (R + 1)
            W0_l = [0] * (R + 1)
            W0_h = [0] * (R + 1)
            W1_l = [0] * (R + 1)
            W1_h = [0] * (R + 1)
            UW_l = [[0] * 4 for _ in range(R + 1)]
            UW_h = [[0] * 4 for _ in range(R + 1)]
            for v in range(R + 1):
                vp1 = v + 1
                vm1 = abs(v - 1)
                vp2 = v + 2
                vm2 = abs(v - 2)
                pl, ph = smul(xl, xh, J1_lo[vp1], J1_hi[vp1])
                U0_l[v] = J1_lo[v] - ph
                U0_h[v] = J1_hi[v] - pl
                pl, ph = smul(xl, xh, J1_lo[vm1], J1_hi[vm1])
                U1_l[v] = J1_lo[v] - ph
                U1_h[v] = J1_hi[v] - pl
                pl, ph = smul(xl, xh, J1_lo[v], J1_hi[v])
                W0_l[v] = J1_lo[vm1] - ph
                W0_h[v] = J1_hi[vm1] - pl
                W1_l[v] = J1_lo[vp1] - ph
                W1_h[v] = J1_hi[vp1] - pl
                t1l, t1h = smul(two_x_l, two_x_h, J2_lo[v], J2_hi[v])
                t2l, t2h = smul(x2l, x2h, J2_lo[vp1], J2_hi[vp1])
                UW_l[v][0] = J2_lo[vm1] - t1h + t2l
                UW_h[v][0] = J2_hi[vm1] - t1l + t2h
                t2l, t2h = smul(x2l, x2h, J2_lo[vm1], J2_hi[vm1])
                UW_l[v][3] = J2_lo[vp1] - t1h + t2l
                UW_h[v][3] = J2_hi[vp1] - t1l + t2h
                a1l, a1h = smul(one_p_x2_l, one_p_x2_h, J2_lo[vp1], J2_hi[vp1])
                a2l, a2h = smul(xl, xh, J2_lo[v], J2_hi[v])
                a3l, a3h = smul(xl, xh, J2_lo[vp2], J2_hi[vp2])
                UW_l[v][1] = a1l - a2h - a3h
                UW_h[v][1] = a1h - a2l - a3l
                a1l, a1h = smul(one_p_x2_l, one_p_x2_h, J2_lo[vm1], J2_hi[vm1])
                a3l, a3h = smul(xl, xh, J2_lo[vm2], J2_hi[vm2])
                UW_l[v][2] = a1l - a2h - a3h
                UW_h[v][2] = a1h - a2l - a3l

            wl, wh = wt_s
            for idx_t in range(nt):
                vx, vy, vz = triples[idx_t]
                al = acc_lo[idx_t]
                ah = acc_hi[idx_t]
                bx_l, bx_h = base_l[vx], base_h[vx]
                by_l, by_h = base_l[vy], base_h[vy]
                bz_l, bz_h = base_l[vz], base_h[vz]
                bxy_l, bxy_h = smul(bx_l, bx_h, by_l, by_h)
                bxz_l, bxz_h = smul(bx_l, bx_h, bz_l, bz_h)
                byz_l, byz_h = smul(by_l, by_h, bz_l, bz_h)
                wb_yz = smul(wl, wh, byz_l, byz_h)
                wb_xz = smul(wl, wh, bxz_l, bxz_h)
                wb_xy = smul(wl, wh, bxy_l, bxy_h)
                w_bx = smul(wl, wh, bx_l, bx_h)
                w_by = smul(wl, wh, by_l, by_h)
                w_bz = smul(wl, wh, bz_l, bz_h)
                for p in range(2):
                    for q in range(2):
                        k = 2 * p + q
                        pl, ph = smul(wb_yz[0], wb_yz[1], UW_l[vx][k], UW_h[vx][k])
                        al[p][q] += pl
                        ah[p][q] += ph
                        pl, ph = smul(wb_xz[0], wb_xz[1], UW_l[vy][k], UW_h[vy][k])
                        al[2 + p][2 + q] += pl
                        ah[2 + p][2 + q] += ph
                        pl, ph = smul(wb_xy[0], wb_xy[1], UW_l[vz][k], UW_h[vz][k])
                        al[4 + p][4 + q] += pl
                        ah[4 + p][4 + q] += ph
                ux = ((U0_l[vx], U0_h[vx]), (U1_l[vx], U1_h[vx]))
                uy = ((U0_l[vy], U0_h[vy]), (U1_l[vy], U1_h[vy]))
                uz = ((U0_l[vz], U0_h[vz]), (U1_l[vz], U1_h[vz]))
                wx = ((W0_l[vx], W0_h[vx]), (W1_l[vx], W1_h[vx]))
                wy = ((W0_l[vy], W0_h[vy]), (W1_l[vy], W1_h[vy]))
                wz = ((W0_l[vz], W0_h[vz]), (W1_l[vz], W1_h[vz]))
                for p in range(2):
                    for q in range(2):
                        t1, t2 = smul(ux[p][0], ux[p][1], wy[q][0], wy[q][1])
                        pl, ph = smul(w_bz[0], w_bz[1], t1, t2)
                        al[p][2 + q] += pl
                        ah[p][2 + q] += ph
                        t1, t2 = smul(uy[p][0], uy[p][1], wx[q][0], wx[q][1])
                        pl, ph = smul(w_bz[0], w_bz[1], t1, t2)
                        al[2 + p][q] += pl
                        ah[2 + p][q] += ph
                        t1, t2 = smul(ux[p][0], ux[p][1], wz[q][0], wz[q][1])
                        pl, ph = smul(w_by[0], w_by[1], t1, t2)
                        al[p][4 + q] += pl
                        ah[p][4 + q] += ph
                        t1, t2 = smul(uz[p][0], uz[p][1], wx[q][0], wx[q][1])
                        pl, ph = smul(w_by[0], w_by[1], t1, t2)
                        al[4 + p][q] += pl
                        ah[4 + p][q] += ph
                        t1, t2 = smul(uy[p][0], uy[p][1], wz[q][0], wz[q][1])
                        pl, ph = smul(w_bx[0], w_bx[1], t1, t2)
                        al[2 + p][4 + q] += pl
                        ah[2 + p][4 + q] += ph
                        t1, t2 = smul(uz[p][0], uz[p][1], wy[q][0], wy[q][1])
                        pl, ph = smul(w_bx[0], w_bx[1], t1, t2)
                        al[4 + p][2 + q] += pl
                        ah[4 + p][2 + q] += ph

    simp_err_s = math.ceil(d_ceil(lambda: total_simpson_err * S_WORK))
    div_out = S_WORK // S_G
    canon_lo = {}
    canon_hi = {}
    for idx_t, (vx, vy, vz) in enumerate(triples):
        glo = [[0] * 6 for _ in range(6)]
        ghi = [[0] * 6 for _ in range(6)]
        for i in range(6):
            ai, pi = i >> 1, i & 1
            for j in range(6):
                aj, pj = j >> 1, j & 1
                tl, th = tail_same_diag if (ai == aj and pi == pj) else (tail_same_off if ai == aj else tail_diff)
                lo = acc_lo[idx_t][i][j] + tl - simp_err_s
                hi = acc_hi[idx_t][i][j] + th + simp_err_s
                if ai == aj:
                    other = (vy + vz) if ai == 0 else ((vx + vz) if ai == 1 else (vx + vy))
                    if other == 0:
                        va = vx if ai == 0 else (vy if ai == 1 else vz)
                        d_blk = loc_D[va][2 * pi + pj]
                        lo += d_blk[0]
                        hi += d_blk[1]
                if lo < 0:
                    lo = 0
                glo[i][j] = lo // div_out
                ghi[i][j] = -((-hi) // div_out)
        canon_lo[(vx, vy, vz)] = glo
        canon_hi[(vx, vy, vz)] = ghi

    # Expand canonical triples to all |vx| + |vy| + |vz| <= R by O_h symmetry.
    side = 2 * R + 1
    tot_cells = side * side * side
    G_lo = [None] * tot_cells
    G_hi = [None] * tot_cells
    G_fl = [None] * tot_cells
    inv_sg = 1.0 / S_G
    for vx in range(-R, R + 1):
        for vy in range(-(R - abs(vx)), R - abs(vx) + 1):
            rem = R - abs(vx) - abs(vy)
            for vz in range(-rem, rem + 1):
                coords = (vx, vy, vz)
                order = sorted((0, 1, 2), key=lambda a: abs(coords[a]))
                cv = (abs(coords[order[0]]), abs(coords[order[1]]), abs(coords[order[2]]))
                dmap = [0] * 6
                for ca in range(3):
                    aa = order[ca]
                    neg = 1 if coords[aa] < 0 else 0
                    dmap[2 * ca] = 2 * aa + neg
                    dmap[2 * ca + 1] = 2 * aa + (1 - neg)
                clo = canon_lo[cv]
                chi = canon_hi[cv]
                mlo = [[0] * 6 for _ in range(6)]
                mhi = [[0] * 6 for _ in range(6)]
                mfl = [[0.0] * 6 for _ in range(6)]
                for ci in range(6):
                    ai = dmap[ci]
                    for cj in range(6):
                        aj = dmap[cj]
                        vlo = clo[ci][cj]
                        vhi = chi[ci][cj]
                        mlo[ai][aj] = vlo
                        mhi[ai][aj] = vhi
                        mfl[ai][aj] = 0.5 * (vlo + vhi) * inv_sg
                idx = ((vx + R) * side + (vy + R)) * side + (vz + R)
                G_lo[idx] = mlo
                G_hi[idx] = mhi
                G_fl[idx] = mfl

    # Self-verify exact lattice Green equation on every |v|_1 <= R - 1.
    for vx in range(-(R - 1), R):
        for vy in range(-(R - 1 - abs(vx)), R - abs(vx)):
            rem = R - 1 - abs(vx) - abs(vy)
            for vz in range(-rem, rem + 1):
                idx = ((vx + R) * side + (vy + R)) * side + (vz + R)
                mlo = G_lo[idx]
                mhi = G_hi[idx]
                for i in range(6):
                    for j in range(6):
                        slo = shi = 0
                        for e in range(6):
                            if e == (i ^ 1):
                                continue
                            wn = X_NUM if e == i else Y_NUM
                            nidx = ((vx - DX[e] + R) * side + (vy - DY[e] + R)) * side + (vz - DZ[e] + R)
                            slo += wn * G_lo[nidx][e][j]
                            shi += wn * G_hi[nidx][e][j]
                        tgt = (W_DEN * S_G) if (vx == 0 and vy == 0 and vz == 0 and i == j) else 0
                        assert W_DEN * mlo[i][j] - shi <= tgt <= W_DEN * mhi[i][j] - slo

    print(
        f"[stage 1] Certified Green table (R={R}) in {time.perf_counter() - t0:.2f}s "
        f"(Simpson err <= {total_simpson_err:.2e}, inner err <= {inner_err_dec:.2e})",
        file=sys.stderr,
    )
    return G_lo, G_hi, G_fl, side


def build_automaton():
    """Build canonical D4-reduced selective history automaton (m_min=9, caps=(6,1))."""
    t0 = time.perf_counter()
    d4_dir = []
    for sw in (0, 1):
        for sy in (1, -1):
            for sz in (1, -1):
                row = [0] * 6
                for e in range(6):
                    nx = DX[e]
                    ny = sy * (DZ[e] if sw else DY[e])
                    nz = sz * (DY[e] if sw else DZ[e])
                    for f in range(6):
                        if DX[f] == nx and DY[f] == ny and DZ[f] == nz:
                            row[e] = f
                            break
                d4_dir.append(tuple(row))
    rot = (
        (0, 1, 2, 3, 4, 5),
        (1, 0, 3, 2, 4, 5),
        (3, 2, 0, 1, 4, 5),
        (2, 3, 1, 0, 4, 5),
        (5, 4, 2, 3, 0, 1),
        (4, 5, 2, 3, 1, 0),
    )

    def canon_code(code, length):
        best = 1 << (3 * length)
        for dmap in d4_dir:
            c2 = 0
            tmp = code
            sh = 0
            for _ in range(length):
                c2 |= dmap[tmp & 7] << sh
                tmp >>= 3
                sh += 3
            if c2 < best:
                best = c2
        return best

    def trim_len(code, length):
        x = y = z = 0
        keep = M_MIN if length >= M_MIN else length
        tmp = code
        for i in range(1, length + 1):
            d = tmp & 7
            tmp >>= 3
            x -= DX[d]
            y -= DY[d]
            z -= DZ[d]
            if i > M_MIN and x * x + y * y + z * z <= R2_CAPS[i - M_MIN - 1]:
                keep = i
        return keep

    state_id = {}
    states = []
    cur_v = [(0, 0, 0), (-1, 0, 0)]
    cur_set = {(0, 0, 0), (-1, 0, 0)}

    def seed_dfs(step, code, prev_d):
        if step == M_MIN:
            cc = canon_code(code, M_MIN)
            key = (cc, M_MIN)
            if key not in state_id:
                state_id[key] = len(states)
                states.append(key)
            return
        lx, ly, lz = cur_v[-1]
        opp_p = prev_d ^ 1
        sh = 3 * step
        for d in range(6):
            if d == opp_p:
                continue
            nv = (lx - DX[d], ly - DY[d], lz - DZ[d])
            if nv in cur_set:
                continue
            cur_v.append(nv)
            cur_set.add(nv)
            seed_dfs(step + 1, code | (d << sh), d)
            cur_set.remove(nv)
            cur_v.pop()

    seed_dfs(1, 0, 0)

    adj = []
    u = 0
    while u < len(states):
        code, length = states[u]
        assert (code & 7) == 0
        vs_list = []
        vs = set()
        x = y = z = 0
        tmp = code
        for _ in range(length):
            d = tmp & 7
            tmp >>= 3
            x -= DX[d]
            y -= DY[d]
            z -= DZ[d]
            v = (x, y, z)
            vs_list.append(v)
            vs.add(v)
        assert len(vs) == length and (0, 0, 0) not in vs and (-1, 0, 0) in vs
        for a_i in range(length):
            ax, ay, az = vs_list[a_i]
            assert abs(ax) + abs(ay) + abs(az) <= GREEN_R
            for b_i in range(a_i + 1, length):
                bx, by, bz = vs_list[b_i]
                assert abs(ax - bx) + abs(ay - by) + abs(az - bz) <= GREEN_R
        row = [-1, -1, -1, -1, -1]
        for slot, e in enumerate(ALLOWED_DIRS):
            if (DX[e], DY[e], DZ[e]) in vs:
                continue
            nlen = length + 1 if length < MAX_LEN else MAX_LEN
            rmap = rot[e]
            nc = 0
            tmp = code
            sh = 3
            for _ in range(nlen - 1):
                nc |= rmap[tmp & 7] << sh
                tmp >>= 3
                sh += 3
            nlen = trim_len(nc, nlen)
            nc &= (1 << (3 * nlen)) - 1
            cc = canon_code(nc, nlen)
            key = (cc, nlen)
            nid = state_id.get(key)
            if nid is None:
                nid = len(states)
                state_id[key] = nid
                states.append(key)
            row[slot] = nid
        adj.append(tuple(row))
        u += 1

    print(f"[stage 2] Automaton built: N={len(states)} states in {time.perf_counter() - t0:.2f}s", file=sys.stderr)
    return states, adj, d4_dir


def certify_F_table(states, d4_dir, G_lo, G_hi, G_fl, side, R):
    """Compute certified integer upper bounds F_q_all[u][slot] >= F(u, e)^q * S_Q."""
    t0 = time.perf_counter()
    N = len(states)
    S_F_f = float(S_F)
    S_Q_den = (S_F * W_DEN) ** HOLDER_Q

    d4_coord = [(sw, sy, sz) for sw in (0, 1) for sy in (1, -1) for sz in (1, -1)]
    idx0 = (R * side + R) * side + R
    G0_hi = G_hi[idx0][0]
    side2 = side * side

    cache_Fq = {}
    F_q_all = [None] * N
    uniq_solves = 0
    max_j0_diff = 0

    for u in range(N):
        code, length = states[u]
        vs = []
        x = y = z = 0
        tmp = code
        for _ in range(length):
            d = tmp & 7
            tmp >>= 3
            x -= DX[d]
            y -= DY[d]
            z -= DZ[d]
            vs.append((x, y, z))

        best_S = None
        best_s = 0
        for s_idx, (sw, sy, sz) in enumerate(d4_coord):
            if sw:
                T = tuple(sorted((px, sy * pz, sz * py) for (px, py, pz) in vs))
            else:
                T = tuple(sorted((px, sy * py, sz * pz) for (px, py, pz) in vs))
            if best_S is None or T < best_S:
                best_S = T
                best_s = s_idx

        cached = cache_Fq.get(best_S)
        if cached is None:
            uniq_solves += 1
            S_set = set(best_S)
            assert len(S_set) == len(best_S) == length
            assert (0, 0, 0) not in S_set
            assert (-1, 0, 0) in S_set
            E_x = []
            E_y = []
            E_z = []
            E_d = []
            for vx, vy, vz in best_S:
                for d in range(6):
                    if (vx - DX[d], vy - DY[d], vz - DZ[d]) not in S_set:
                        E_x.append(vx)
                        E_y.append(vy)
                        E_z.append(vz)
                        E_d.append(d)
            m = len(E_x)
            M_f = [None] * m
            M_hi = [None] * m
            b_f = [0.0] * m
            b_lo = [0] * m
            inv_diag = [0.0] * m
            for c in range(m):
                cx = E_x[c]
                cy = E_y[c]
                cz = E_z[c]
                cd = E_d[c]
                idx_c = (cx + R) * side2 + (cy + R) * side + (cz + R)
                b_f[c] = G_fl[idx_c][0][cd]
                b_lo[c] = G_lo[idx_c][0][cd]
                row_f = [0.0] * m
                row_hi = [0] * m
                base_c = (cx + R) * side2 + (cy + R) * side + (cz + R)
                for a in range(m):
                    idx_ca = base_c - E_x[a] * side2 - E_y[a] * side - E_z[a]
                    ad = E_d[a]
                    row_f[a] = G_fl[idx_ca][ad][cd]
                    row_hi[a] = G_hi[idx_ca][ad][cd]
                M_f[c] = row_f
                M_hi[c] = row_hi
                inv_diag[c] = 1.0 / row_f[c]

            # Untrusted float Gauss-Seidel (7 sweeps) to propose non-negative witness f_int.
            f = [0.0] * m
            for _ in range(7):
                for c in range(m):
                    val = f[c] + (b_f[c] - sum(map(mul, M_f[c], f))) * inv_diag[c]
                    f[c] = val if val > 0.0 else 0.0
            f_int = [int(round(val * S_F_f)) if val > 0.0 else 0 for val in f]
            assert min(f_int) >= 0

            # Exact integer residual bound (zero floating-point trust):
            #   G_avoid_S(0->j) <= G0_hi[j] - sum_a f_a g_lo[a,j] + sum_c max(-r_lo[c], 0) g_hi[c,j].
            Gav_num = [G0_hi[j] * S_F for j in range(6)]
            pen_acc = [0] * 6
            for c in range(m):
                r_lo = b_lo[c] * S_F - sum(map(mul, f_int, M_hi[c]))
                neg_idx = (-E_x[c] + R) * side2 + (-E_y[c] + R) * side + (-E_z[c] + R)
                cd = E_d[c]
                fc = f_int[c]
                if fc:
                    gl_row = G_lo[neg_idx][cd]
                    for j in range(6):
                        Gav_num[j] -= fc * gl_row[j]
                if r_lo < 0:
                    pen = -r_lo
                    gh_row = G_hi[neg_idx][cd]
                    for j in range(6):
                        pen_acc[j] += pen * gh_row[j]

            Gav_hi = [0] * 6
            for j in range(6):
                num_gsf = Gav_num[j] + (pen_acc[j] + S_G - 1) // S_G
                val_sf = (num_gsf + S_G - 1) // S_G
                assert val_sf >= 0
                Gav_hi[j] = val_sf
            # Verify residual bound for j=0 is >= 1, then apply exact identity Gav(0->0) = 1
            # (since (-1,0,0) in S, no non-empty loop avoiding S can return via step +x).
            assert Gav_hi[0] >= S_F
            diff0 = Gav_hi[0] - S_F
            if diff0 > max_j0_diff:
                max_j0_diff = diff0
            Gav_hi[0] = S_F

            Fq_c = [0] * 6
            for e in ALLOWED_DIRS:
                fe_num = 0
                opp_e = e ^ 1
                for j in range(6):
                    if j == opp_e:
                        continue
                    fe_num += Gav_hi[j] * (X_NUM if j == e else Y_NUM)
                Fq_c[e] = ((fe_num**HOLDER_Q) * S_Q + S_Q_den - 1) // S_Q_den
            cached = tuple(Fq_c)
            cache_Fq[best_S] = cached

        dmap = d4_dir[best_s]
        F_q_all[u] = tuple(cached[dmap[e]] for e in ALLOWED_DIRS)

    print(
        f"[stage 3] Certified F^q for {N} states ({uniq_solves} unique S) in {time.perf_counter() - t0:.2f}s "
        f"(max Gav[0]-1 = {max_j0_diff / S_F:.2e})",
        file=sys.stderr,
    )
    return F_q_all


def certify_bounds(adj, F_q_all):
    """Propose integer witness vectors via float power iteration, then certify in exact int arithmetic."""
    t0 = time.perf_counter()
    N = len(adj)
    V_SCALE = 10**12

    # 1. Lower bound via Holder + Collatz-Wielandt on T^(q)
    inv_sq = 1.0 / S_Q
    W_fl = [tuple(w * inv_sq for w in row) for row in F_q_all]
    v = [1.0] * N
    nv = [0.0] * N
    for _ in range(200):
        mx = 0.0
        for u in range(N):
            au = adj[u]
            wu = W_fl[u]
            s = 0.0
            for k in range(5):
                t = au[k]
                if t >= 0:
                    s += wu[k] * v[t]
            nv[u] = s
            if s > mx:
                mx = s
        inv_mx = 1.0 / mx
        v = [x * inv_mx for x in nv]

    v_int = [max(1, int(round(x * V_SCALE))) for x in v]
    assert min(v_int) >= 1
    best_num = 0
    best_den = 1
    for u in range(N):
        au = adj[u]
        wu = F_q_all[u]
        s = 0
        for k in range(5):
            t = au[k]
            if t >= 0:
                s += wu[k] * v_int[t]
        den = S_Q * v_int[u]
        if s * best_den > best_num * den:
            best_num = s
            best_den = den
    assert best_num > 0 and best_den > 0

    q_m1 = HOLDER_Q - 1
    est = (best_den / best_num) ** (1.0 / q_m1)
    LO_DEN = 10**7
    lo_num = int(est * LO_DEN) + 5
    while (lo_num**q_m1) * best_num > (LO_DEN**q_m1) * best_den:
        lo_num -= 1
    assert lo_num > 0 and (lo_num**q_m1) * best_num <= (LO_DEN**q_m1) * best_den
    lo_frac = Fraction(lo_num, LO_DEN)

    # 2. Upper bound via exact Collatz-Wielandt on the unweighted automaton (forbids all <=12-loops).
    vu = [1.0] * N
    nvu = [0.0] * N
    for _ in range(200):
        mx = 0.0
        for u in range(N):
            au = adj[u]
            s = 0.0
            for k in range(5):
                t = au[k]
                if t >= 0:
                    s += vu[t]
            nvu[u] = s
            if s > mx:
                mx = s
        inv_mx = 1.0 / mx
        vu = [x * inv_mx for x in nvu]

    vu_int = [max(1, int(round(x * V_SCALE))) for x in vu]
    assert min(vu_int) >= 1
    ub_num = 0
    ub_den = 1
    for u in range(N):
        au = adj[u]
        s = 0
        for k in range(5):
            t = au[k]
            if t >= 0:
                s += vu_int[t]
        den = vu_int[u]
        if s * ub_den > ub_num * den:
            ub_num = s
            ub_den = den
    assert ub_num > 0 and ub_den > 0
    HI_DEN = 10**7
    hi_num = (ub_num * HI_DEN + ub_den - 1) // ub_den
    assert hi_num * ub_den >= ub_num * HI_DEN
    hi_frac = Fraction(hi_num, HI_DEN)

    print(
        f"[stage 4] Certified in {time.perf_counter() - t0:.2f}s: "
        f"lo = {lo_num / LO_DEN:.7f} ({lo_frac}), hi = {hi_num / HI_DEN:.7f} ({hi_frac})",
        file=sys.stderr,
    )
    return lo_frac, hi_frac


def enclosure():
    t_all = time.perf_counter()
    G_lo, G_hi, G_fl, side = build_certified_green(GREEN_R)
    states, adj, d4_dir = build_automaton()
    F_q_all = certify_F_table(states, d4_dir, G_lo, G_hi, G_fl, side, GREEN_R)
    lo, hi = certify_bounds(adj, F_q_all)
    print(f"[total] Finished in {time.perf_counter() - t_all:.2f}s", file=sys.stderr)
    return lo, hi


if __name__ == "__main__":
    lo, hi = enclosure()
    print(json.dumps({"interval": [str(lo), str(hi)]}))
