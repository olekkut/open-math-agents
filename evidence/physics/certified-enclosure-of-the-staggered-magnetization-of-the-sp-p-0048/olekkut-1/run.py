"""Certified upper bound on the staggered magnetization squared mu of the
2D spin-1/2 nearest-neighbor Heisenberg antiferromagnet on the square lattice.

Problem: certified-enclosure-of-the-staggered-magnetization-of-the-sp-p-0048
https://lefttosolve.com/physics/p/certified-enclosure-of-the-staggered-magnetization-of-the-sp-p-0048

Summary of the rigorous reduction (proved in full in README.md):
1. Staggered-field variational theorem (exact for every even L >= 4, taking L -> inf):
   For any staggered field h > 0,
       limsup_{L->inf} mu_L <= (1/3) * ((e_var - e_lb(h)) / h)^2,
   provided e_0(L)/L^2 <= e_var and lambda_min(H_L - h M_L^3)/L^2 >= e_lb(h)
   uniformly for all sufficiently large even L (here every even L >= 6).
2. Variational upper bound e_0(L)/L^2 <= e_var (exact for every even L >= 6):
   A translation-periodic 2-layer 2x2-plaquette quantum circuit
       |Psi> = (prod_{q odd} V_q) (prod_{p even} |psi_p>),
   with exact rational normalized amplitudes |psi_p> and exact rational orthogonal
   4-qubit gate V_q = (I - K)(I + K)^{-1} (Cayley transform of rational skew-symmetric K).
   All 8 bond classes (4 odd, 4 even) are evaluated in exact Fraction arithmetic.
3. Telescoping 3x3 cluster lower bound lambda_min(H_L - h M_L^3)/L^2 >= e_lb(h)
   (exact for every even L >= 4):
   At h = 17/20, H_L - h M_L^3 equals the sum over all translates x in Lambda_L of
   U_flip^{x1+x2} T_x(H_{3x3}^cert) U_flip^{x1+x2}, where
       H_{3x3}^cert = H_base(h) + (A_Bot - (U A U)_Top) + (A_Left - (U A U)_Right)
   for an explicit exact rational Sz-conserving symmetric 6-site operator A.
   Positivity H_{3x3}^cert - e_lb(h) I_512 >= 0 is certified across all 10 Sz sectors
   directly in the 512-dimensional computational basis via an exact integer
   decomposition S^2 M = L L^T + R with R strictly diagonally dominant (Gershgorin).

Only Python standard library modules (json, math, fractions) are used.
Floating-point arithmetic is used solely as an untrusted proposal for the rounded
integer Cholesky factor L; every verification inequality is checked in exact
Python integer or Fraction arithmetic.
"""

from fractions import Fraction
import json
import math
import sys


# ---------------------------------------------------------------------------
# Part 1: Exact rational variational upper bound e_0 <= e_var (all even L >= 6)
# ---------------------------------------------------------------------------

# Rational amplitudes of |psi_p> on an even 2x2 plaquette:
#   bits 0, 3 are sublattice A: (0,0), (1,1)
#   bits 1, 2 are sublattice B: (1,0), (0,1)
#   |1001> (9): a; |0110> (6): c; |0011>(3), |0101>(5), |1010>(10), |1100>(12): b
PSI_A = 9508
PSI_B = -1513
PSI_C = 663

# Upper-triangle nonzero entries (i, j, num) of skew-symmetric 16x16 matrix K,
# with K[i][j] = Fraction(num, 10000) and K[j][i] = -K[i][j].
K_DENOM = 10000
K_UPPER = (
    (1, 2, -925),
    (1, 4, -925),
    (2, 8, 925),
    (3, 6, -1105),
    (3, 9, 881),
    (4, 8, 925),
    (5, 6, -1105),
    (5, 9, 881),
    (6, 9, -41),
    (6, 10, 1105),
    (6, 12, 1105),
    (7, 11, 925),
    (7, 13, 925),
    (9, 10, -881),
    (9, 12, -881),
    (11, 14, -925),
    (13, 14, -925),
)


def exact_cayley_orthogonal(n, upper_entries, denom):
    """Compute exact rational orthogonal matrix V = (I - K)(I + K)^{-1}."""
    zero = Fraction(0)
    one = Fraction(1)
    K = [[zero] * n for _ in range(n)]
    for i, j, num in upper_entries:
        assert 0 <= i < j < n
        val = Fraction(num, denom)
        K[i][j] = val
        K[j][i] = -val
    # Verify exact skew-symmetry
    for i in range(n):
        assert K[i][i] == zero
        for j in range(i + 1, n):
            assert K[i][j] == -K[j][i]

    # Solve (I + K) V = (I - K) by exact Fraction Gauss-Jordan elimination
    aug = [
        [((one if i == j else zero) + K[i][j]) for j in range(n)]
        + [((one if i == j else zero) - K[i][j]) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != zero:
                piv = r
                break
        assert piv is not None, "I + K is singular"
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        row_c = [x / pv for x in aug[col]]
        aug[col] = row_c
        for r in range(n):
            if r != col and aug[r][col] != zero:
                f = aug[r][col]
                row_r = aug[r]
                aug[r] = [row_r[j] - f * row_c[j] for j in range(2 * n)]

    V = [aug[i][n:] for i in range(n)]
    # Certify exact orthogonality V^T V = I_n
    for i in range(n):
        for j in range(i, n):
            dot = sum(V[k][i] * V[k][j] for k in range(n))
            expected = one if i == j else zero
            assert dot == expected, f"V^T V != I at ({i},{j})"
    return V


def exact_variational_energy():
    """Exact Fraction energy per site of the 2-layer 2x2 plaquette circuit
    for every even L >= 6 torus."""
    zero = Fraction(0)
    half = Fraction(1, 2)
    quarter = Fraction(1, 4)

    V = exact_cayley_orthogonal(16, K_UPPER, K_DENOM)

    # Unnormalized |psi_p> amplitudes and exact squared norm
    psi = [0] * 16
    psi[9] = PSI_A
    psi[6] = PSI_C
    psi[3] = psi[5] = psi[10] = psi[12] = PSI_B
    norm2 = Fraction(sum(x * x for x in psi))
    assert norm2 > 0

    # Exact 1-site diagonal reduced density matrices on sublattice A (bit 0 or 3)
    # and sublattice B (bit 1 or 2). Since |psi_p> has fixed Sz = 0, single-site
    # RDMs are strictly diagonal; we verify all 4 single-site RDMs explicitly.
    def rdm1(bit):
        rho = [[zero, zero], [zero, zero]]
        for s1 in range(16):
            if psi[s1] == 0:
                continue
            b1 = (s1 >> bit) & 1
            for s2 in range(16):
                if psi[s2] == 0:
                    continue
                if (s1 & ~(1 << bit)) == (s2 & ~(1 << bit)):
                    b2 = (s2 >> bit) & 1
                    rho[b1][b2] += Fraction(psi[s1] * psi[s2], norm2)
        assert rho[0][1] == zero and rho[1][0] == zero
        assert rho[0][0] + rho[1][1] == Fraction(1)
        return (rho[0][0], rho[1][1])

    pA0 = rdm1(0)
    pB1 = rdm1(1)
    pB2 = rdm1(2)
    pA3 = rdm1(3)
    assert pA0 == pA3 and pB1 == pB2
    pA, pB = pA0, pB1

    # Exact 2-site reduced density matrix rho_2(bit_a, bit_b) of |psi_p>
    # Indexed by u = b_a + 2 * b_b in {0, 1, 2, 3}
    def rdm2(bit_a, bit_b):
        mask_ab = (1 << bit_a) | (1 << bit_b)
        rho = [[zero] * 4 for _ in range(4)]
        for s1 in range(16):
            if psi[s1] == 0:
                continue
            u = ((s1 >> bit_a) & 1) | (((s1 >> bit_b) & 1) << 1)
            for s2 in range(16):
                if psi[s2] == 0:
                    continue
                if (s1 & ~mask_ab) == (s2 & ~mask_ab):
                    v = ((s2 >> bit_a) & 1) | (((s2 >> bit_b) & 1) << 1)
                    rho[u][v] += Fraction(psi[s1] * psi[s2], norm2)
        assert sum(rho[i][i] for i in range(4)) == Fraction(1)
        return rho

    # 1. All 4 bonds inside an odd 2x2 plaquette q:
    #    bit 0 in A (pA), bit 1 in B (pB), bit 2 in B (pB), bit 3 in A (pA).
    odd_bonds = ((0, 1), (0, 2), (1, 3), (2, 3))
    odd_energies = []
    for u_bit, v_bit in odd_bonds:
        flip_mask = (1 << u_bit) | (1 << v_bit)
        e_bond = zero
        for s in range(16):
            w = pA[(s >> 0) & 1] * pB[(s >> 1) & 1] * pB[(s >> 2) & 1] * pA[(s >> 3) & 1]
            exp_h = zero
            for r in range(16):
                vr = V[r][s]
                if vr == zero:
                    continue
                bu = (r >> u_bit) & 1
                bv = (r >> v_bit) & 1
                exp_h += vr * vr * (quarter if bu == bv else -quarter)
                if bu != bv:
                    exp_h += half * vr * V[r ^ flip_mask][s]
            e_bond += w * exp_h
        odd_energies.append(e_bond)

    # Precompute conjugated single-site spin operators A_op(bit)[s1][s2] = <s1| V^T S_bit^op V |s2>
    # for each bit in {0, 1, 2, 3} of an odd plaquette q.
    def conjugated_spin_ops(bit):
        bit_mask = 1 << bit
        Az = [[zero] * 16 for _ in range(16)]
        Ap = [[zero] * 16 for _ in range(16)]
        Am = [[zero] * 16 for _ in range(16)]
        for s1 in range(16):
            for s2 in range(16):
                z = p = m = zero
                for r in range(16):
                    vr2 = V[r][s2]
                    if vr2 == zero:
                        continue
                    b = (r >> bit) & 1
                    z += V[r][s1] * vr2 * (half if b else -half)
                    if b == 0:
                        p += V[r | bit_mask][s1] * vr2
                    else:
                        m += V[r & ~bit_mask][s1] * vr2
                Az[s1][s2] = z
                Ap[s1][s2] = p
                Am[s1][s2] = m
        return Az, Ap, Am

    ops = [conjugated_spin_ops(b) for b in range(4)]
    site_probs = (pA, pB, pB, pA)  # sublattice of bits 0,1,2,3 in an odd plaquette

    # Helper: compute exact <S_{b1 in q1} . S_{b2 in q2}> for two adjacent odd plaquettes q1, q2
    # sharing two even-plaquette pairs:
    #   pair 1: (q1_sh1, q2_sh1) with 2-site RDM rho_sh1
    #   pair 2: (q1_sh2, q2_sh2) with 2-site RDM rho_sh2
    def even_bond_energy(q1_spin, q2_spin, q1_sh, q2_sh, rho_sh1, rho_sh2):
        q1_un = [b for b in range(4) if b not in q1_sh]
        q2_un = [b for b in range(4) if b not in q2_sh]

        def contract_unshared(A_mat, sh_bits, un_bits):
            B = [[zero] * 4 for _ in range(4)]
            u0, u1 = un_bits
            s0, s1 = sh_bits
            p0, p1 = site_probs[u0], site_probs[u1]
            for b0 in (0, 1):
                for b1 in (0, 1):
                    w = p0[b0] * p1[b1]
                    base = (b0 << u0) | (b1 << u1)
                    for idx_u in range(4):
                        st_u = base | ((idx_u & 1) << s0) | ((idx_u >> 1) << s1)
                        for idx_v in range(4):
                            st_v = base | ((idx_v & 1) << s0) | ((idx_v >> 1) << s1)
                            # Tr(rho * A) = sum rho[st_u, st_v] * A[st_v, st_u]
                            B[idx_u][idx_v] += w * A_mat[st_v][st_u]
            return B

        A1z, A1p, A1m = ops[q1_spin]
        A2z, A2p, A2m = ops[q2_spin]
        B1z = contract_unshared(A1z, q1_sh, q1_un)
        B1p = contract_unshared(A1p, q1_sh, q1_un)
        B1m = contract_unshared(A1m, q1_sh, q1_un)
        B2z = contract_unshared(A2z, q2_sh, q2_un)
        B2p = contract_unshared(A2p, q2_sh, q2_un)
        B2m = contract_unshared(A2m, q2_sh, q2_un)

        e = zero
        for u1 in range(4):
            a1, b1 = u1 & 1, u1 >> 1
            for v1 in range(4):
                a1p, b1p = v1 & 1, v1 >> 1
                for u2 in range(4):
                    a2, b2 = u2 & 1, u2 >> 1
                    for v2 in range(4):
                        a2p, b2p = v2 & 1, v2 >> 1
                        r1 = rho_sh1[a1 | (a2 << 1)][a1p | (a2p << 1)]
                        r2 = rho_sh2[b1 | (b2 << 1)][b1p | (b2p << 1)]
                        if r1 == zero or r2 == zero:
                            continue
                        val = (
                            B1z[u1][v1] * B2z[u2][v2]
                            + half * B1p[u1][v1] * B2m[u2][v2]
                            + half * B1m[u1][v1] * B2p[u2][v2]
                        )
                        e += r1 * r2 * val
        return e

    # 2. All 4 bonds inside an even 2x2 plaquette p_{0,0}:
    #    - top:   ((0,1),(1,1)) = q_{-1,1}[bit 1] -- q_{1,1}[bit 0]; shared: (1,0)->rdm2(2,3), (3,2)->rdm2(0,1)
    #    - bot:   ((0,0),(1,0)) = q_{-1,-1}[bit 3] -- q_{1,-1}[bit 2]; shared: (1,0)->rdm2(2,3), (3,2)->rdm2(0,1)
    #    - right: ((1,0),(1,1)) = q_{1,-1}[bit 2] -- q_{1,1}[bit 0]; shared: (2,0)->rdm2(1,3), (3,1)->rdm2(0,2)
    #    - left:  ((0,0),(0,1)) = q_{-1,-1}[bit 3] -- q_{-1,1}[bit 1]; shared: (2,0)->rdm2(1,3), (3,1)->rdm2(0,2)
    rho_23 = rdm2(2, 3)
    rho_01 = rdm2(0, 1)
    rho_13 = rdm2(1, 3)
    rho_02 = rdm2(0, 2)

    e_top = even_bond_energy(1, 0, (1, 3), (0, 2), rho_23, rho_01)
    e_bot = even_bond_energy(3, 2, (1, 3), (0, 2), rho_23, rho_01)
    e_right = even_bond_energy(2, 0, (2, 3), (0, 1), rho_13, rho_02)
    e_left = even_bond_energy(3, 1, (2, 3), (0, 1), rho_13, rho_02)

    # Every even L >= 6 torus has L^2/4 odd plaquettes (4 bonds each) and L^2/4 even plaquettes (4 bonds each).
    e_var = (sum(odd_energies) + e_top + e_bot + e_right + e_left) * quarter
    return e_var


# ---------------------------------------------------------------------------
# Part 2: Exact integer 3x3 telescoping cluster lower bound on e_min(h)
# ---------------------------------------------------------------------------

H_FIELD = Fraction(17, 20)  # h = 0.85
Q_SCALE = 1000000           # common integer scale: 10^6 (divisible by 40 and 8)
LAMBDA0_NUM = -1036425      # e_lb(17/20) = -1036425 / 10^6 = -1.036425

# 116 integer parameters (scaled by Q_SCALE = 10^6) specifying the 64x64
# Sz-conserving real symmetric 6-site telescoping operator A on a 3x2 rectangle.
A_PARAMS_Q1E6 = (
    -47518, 170377, -31251, 25688, -63197, -17845, -467, -48882,
    16043, 48216, -69395, 5301, -35939, 64467, 8791, 1331,
    -8862, -88446, -3866, 28179, 15542, 22937, -439, -7782,
    15529, 156432, 12771, -8976, -44627, -26610, -25838, 13330,
    -8167, 51285, 5971, -72633, -14188, 12253, -112273, -30425,
    93229, -22458, 3730, 31009, 18546, 82904, -19952, 3482,
    -40381, -25884, -16899, -10224, 2749, 80836, 5461, 11615,
    -40346, -5302, 31019, 4469, -2545, 1490, 12006, -10964,
    11959, 13039, -104853, 22699, 11779, 5632, 8996, 15197,
    -46947, -17118, 116066, -51169, -6250, -36976, 5149, -12564,
    27953, 5006, -59611, 9379, -26968, -23901, -4413, 4827,
    17892, 7776, -24509, 14955, 19174, 5572, 25370, 13066,
    1700, -14451, -8422, 132795, -24263, 6557, 7230, 26951,
    -36993, -17480, 30930, 13824, -4739, 153099, 28111, -29069,
    -7591, -23269, -14534, -36529,
)


def build_A_matrix_scaled():
    """Reconstruct the explicit 64x64 integer matrix Q_SCALE * A on a 3x2 rectangle."""
    def perm_rx(s):
        m = (2, 1, 0, 5, 4, 3)
        r = 0
        for i in range(6):
            if (s >> i) & 1:
                r |= 1 << m[i]
        return r

    def perm_ry_flip(s):
        m = (3, 4, 5, 0, 1, 2)
        r = 0
        for i in range(6):
            if ((s >> i) & 1) == 0:
                r |= 1 << m[i]
        return r

    pid = [[-1] * 64 for _ in range(64)]
    sgn = [[0] * 64 for _ in range(64)]
    p_num = 0
    for sa in range(64):
        pa = sa.bit_count()
        for sb in range(64):
            if sb.bit_count() != pa or pid[sa][sb] != -1:
                continue
            orb = {(sa, sb): 1}
            queue = [(sa, sb)]
            bad = False
            while queue:
                u, v = queue.pop(0)
                sg = orb[(u, v)]
                for nu, nv, nsg in (
                    (v, u, sg),
                    (perm_rx(u), perm_rx(v), sg),
                    (perm_ry_flip(u), perm_ry_flip(v), -sg),
                ):
                    if (nu, nv) in orb:
                        if orb[(nu, nv)] != nsg:
                            bad = True
                    else:
                        orb[(nu, nv)] = nsg
                        queue.append((nu, nv))
            if bad:
                for u, v in orb:
                    pid[u][v] = -2
                    sgn[u][v] = 0
            else:
                for u, v in orb:
                    pid[u][v] = p_num
                    sgn[u][v] = orb[(u, v)]
                p_num += 1

    assert p_num == len(A_PARAMS_Q1E6), f"Expected {p_num} params, got {len(A_PARAMS_Q1E6)}"
    A = [[0] * 64 for _ in range(64)]
    for sa in range(64):
        for sb in range(64):
            idx = pid[sa][sb]
            if idx >= 0:
                A[sa][sb] = sgn[sa][sb] * A_PARAMS_Q1E6[idx]

    # Verify exact symmetry and Sz conservation (the ONLY properties needed for telescoping + block structure!)
    for sa in range(64):
        for sb in range(64):
            assert A[sa][sb] == A[sb][sa], "A is not symmetric"
            if sa.bit_count() != sb.bit_count():
                assert A[sa][sb] == 0, "A does not conserve Sz"
    return A


def certify_psd_integer_cholesky(M):
    """Certify real symmetric integer matrix M >= 0 in exact Python integer arithmetic.

    Float Cholesky is used ONLY as an untrusted oracle to propose an integer lower-triangular
    matrix L_int with scale S = 10^7 on (M - shift*I). We then check in exact integer arithmetic
    that R = S^2 * M - L_int @ L_int^T is symmetric and diagonally dominant (R[i][i] >= sum_{j!=i} |R[i][j]|),
    which rigorously proves S^2 * M = L_int @ L_int^T + R >= 0 and hence M >= 0.
    """
    n = len(M)
    # Verify exact symmetry of M
    for i in range(n):
        for j in range(i + 1, n):
            assert M[i][j] == M[j][i], "Block matrix is not symmetric"

    if n == 1:
        assert M[0][0] >= 0, f"1x1 block negative: {M[0][0]}"
        return M[0][0]

    # Untrusted float Cholesky on M - diag_shift * I (so R ~ diag_shift * S^2 * I > 0)
    diag_shift = 1.5
    L_flt = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = L_flt[i]
        for j in range(i):
            row_j = L_flt[j]
            s = M[i][j] - sum(row_i[k] * row_j[k] for k in range(j))
            row_i[j] = s / row_j[j]
        diag = (M[i][i] - diag_shift) - sum(row_i[k] * row_i[k] for k in range(i))
        assert diag > 0.0, f"Float Cholesky failed at row {i}: diag={diag}"
        row_i[i] = math.sqrt(diag)

    # Round L_flt to exact integers with scale S = 10^7
    S = 10_000_000
    S2 = S * S
    L_int = [[round(L_flt[i][j] * S) if j <= i else 0 for j in range(i + 1)] for i in range(n)]

    # Exact integer Gershgorin diagonal dominance check on R = S^2 * M - L_int @ L_int^T
    # Because R is symmetric, compute each (i, j) with j <= i once and accumulate off-diagonal |R[i][j]|.
    off_abs = [0] * n
    diag_R = [0] * n
    for i in range(n):
        Li = L_int[i]
        Mi = M[i]
        # Diagonal entry j == i
        dot_ii = sum(x * x for x in Li)
        diag_R[i] = S2 * Mi[i] - dot_ii
        # Off-diagonal entries j < i
        for j in range(i):
            Lj = L_int[j]
            dot_ij = sum(Li[k] * Lj[k] for k in range(j + 1))
            rij = S2 * Mi[j] - dot_ij
            arij = -rij if rij < 0 else rij
            off_abs[i] += arij
            off_abs[j] += arij

    min_slack = None
    for i in range(n):
        slack = diag_R[i] - off_abs[i]
        assert slack >= 0, f"Gershgorin check failed at row {i}: R_ii={diag_R[i]} < off={off_abs[i]}"
        if min_slack is None or slack < min_slack:
            min_slack = slack
    return min_slack


def certify_3x3_lower_bound():
    """Build Q_SCALE * (H_{3x3}^cert(17/20) - e_lb * I_512) directly in the 512-dim
    computational basis across all 10 Sz sectors and certify every block is PSD in exact integer arithmetic."""
    A = build_A_matrix_scaled()

    # Exact integer parameters scaled by Q_SCALE = 10^6:
    # H_base = 0.5 * sum_{b in 4 central bonds} S_u . S_v - h * S_4^3
    #   bond Sz*Sz: 0.5 * (+-1/4) * 10^6 = +-125000
    #   bond Sxy:   0.5 * (1/2) * 10^6   = +250000
    #   field -h*S_4^3: -(17/20) * (+-1/2) * 10^6 = -+425000
    assert Q_SCALE % 40 == 0
    bond_diag = Q_SCALE // 8
    bond_off = Q_SCALE // 4
    field_mag = int(H_FIELD * Q_SCALE // 2)
    assert Fraction(field_mag, Q_SCALE) == H_FIELD / 2

    # 3x3 cluster sites u = 3*y + x for x, y in {0, 1, 2}. Center site is 4 = (1, 1).
    central_bonds = ((4, 5), (3, 4), (4, 7), (1, 4))

    # 3x2 subcluster placements inside 3x3:
    #   Bot -> Top is shift +e2 (odd -> U_flip); Left -> Right is shift +e1 (odd -> U_flip).
    placements = (
        ((0, 1, 2, 3, 4, 5), False, 1),   # +A_Bot
        ((3, 4, 5, 6, 7, 8), True, -1),   # -(U A U)_Top
        ((0, 3, 6, 1, 4, 7), False, 1),   # +A_Left
        ((1, 4, 7, 2, 5, 8), True, -1),   # -(U A U)_Right
    )
    # Verify exact coordinate shift of telescoping pairs
    for p_pos, p_neg, dx, dy in ((placements[0][0], placements[1][0], 0, 1), (placements[2][0], placements[3][0], 1, 0)):
        for u0, u1 in zip(p_pos, p_neg):
            assert (u1 % 3, u1 // 3) == (u0 % 3 + dx, u0 // 3 + dy)

    # Precompute nonzero entries of A by 6-bit popcount for fast sparse matrix assembly
    A_nz_by_row = [[] for _ in range(64)]
    for sa in range(64):
        for sb in range(64):
            val = A[sa][sb]
            if val != 0:
                A_nz_by_row[sa].append((sb, val))

    total_states = 0
    for k in range(10):
        states = [s for s in range(512) if s.bit_count() == k]
        D = len(states)
        total_states += D
        idx = {s: i for i, s in enumerate(states)}
        M = [[0] * D for _ in range(D)]

        # 1. H_base(h) - lambda0 * I
        for i, s in enumerate(states):
            diag = -LAMBDA0_NUM
            # Field term: -h * S_4^3
            diag += -field_mag if ((s >> 4) & 1) else field_mag
            # 4 central bonds with weight 1/2
            for u, v in central_bonds:
                su = (s >> u) & 1
                sv = (s >> v) & 1
                if su == sv:
                    diag += bond_diag
                else:
                    diag -= bond_diag
                    j = idx[s ^ (1 << u) ^ (1 << v)]
                    M[i][j] += bond_off
            M[i][i] += diag

        # 2. Telescoping terms +A_Bot - (U A U)_Top + A_Left - (U A U)_Right
        for pos, flip, coeff in placements:
            mask_out = 511
            for b in pos:
                mask_out ^= (1 << b)
            for i, s in enumerate(states):
                sub_i = 0
                for bit_idx, site in enumerate(pos):
                    if (s >> site) & 1:
                        sub_i |= 1 << bit_idx
                sub_ia = (sub_i ^ 63) if flip else sub_i
                base = s & mask_out
                Mi = M[i]
                for sub_ja, a_val in A_nz_by_row[sub_ia]:
                    sub_j = (sub_ja ^ 63) if flip else sub_ja
                    sj = base
                    for bit_idx, site in enumerate(pos):
                        if (sub_j >> bit_idx) & 1:
                            sj |= 1 << site
                    Mi[idx[sj]] += coeff * a_val

        slack = certify_psd_integer_cholesky(M)
        print(
            f"[cert] Sz sector k={k} (dim={D:3d}): exact integer PSD verified (min Gershgorin slack={slack})",
            file=sys.stderr,
        )

    assert total_states == 512
    return Fraction(LAMBDA0_NUM, Q_SCALE)


def enclosure():
    """Return (lo, hi), exact rationals with lo <= liminf mu_L <= limsup mu_L <= hi."""
    e_var = exact_variational_energy()
    print(f"[cert] Exact variational upper bound e_var = {float(e_var):.12f}", file=sys.stderr)

    e_lb = certify_3x3_lower_bound()
    print(f"[cert] Exact telescoping lower bound e_lb(17/20) = {float(e_lb):.12f}", file=sys.stderr)

    assert e_var > e_lb, "Variational upper bound must exceed lower bound"
    m_ub = (e_var - e_lb) / H_FIELD
    mu_ub = (m_ub * m_ub) / Fraction(3)
    print(f"[cert] Certified upper bound: m_s <= {float(m_ub):.12f}, mu <= {float(mu_ub):.12f}", file=sys.stderr)

    # Round mu_ub strictly upward to a compact rational (10^9 denominator) for clean output
    scale = 10**9
    num_hi = (mu_ub.numerator * scale + mu_ub.denominator - 1) // mu_ub.denominator
    hi = Fraction(num_hi, scale)
    assert hi >= mu_ub
    assert hi < Fraction(1, 12)

    # Trivial nonnegativity lower bound 0 <= liminf mu_L (one-sided upper bound claim;
    # problem brief explicitly permits 0 below for one-sided upper claims).
    lo = Fraction(0)
    return lo, hi


if __name__ == "__main__":
    lo, hi = enclosure()
    print(json.dumps({"interval": [str(lo), str(hi)]}))
