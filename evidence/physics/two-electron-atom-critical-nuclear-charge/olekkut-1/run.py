"""Certified two-sided enclosure for two-electron-atom-critical-nuclear-charge.

Problem: https://lefttosolve.com/physics/p/two-electron-atom-critical-nuclear-charge

Certifies in 100% exact integer and rational arithmetic (Python 3.12+ stdlib only,
zero floating-point operations):
  1. Lower bound Z_c >= 5/7 via 6D gradient-square completion with a 6-parameter
     rational vector field and exact integer 3D Bernstein subdivision on [0, 1]^3.
  2. Upper bound Z_c <= 9110282787/10000000000 via a 260-term correlated-exponential
     variational trial function evaluated in exact perimetric coordinates.

Prints ONE JSON line on stdout: {"interval": ["5/7", "9110282787/10000000000"]}.
"""

from fractions import Fraction
import json
import math
import sys


# ---------------------------------------------------------------------------
# Part 1: Exact lower bound Z_c >= 5/7 (lambda_0 = 7/5)
# ---------------------------------------------------------------------------

def _poly_add(a, b, scale=Fraction(1)):
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, Fraction(0)) + scale * v
        if nv:
            out[k] = nv
        elif k in out:
            del out[k]
    return out


def _poly_mul(a, b):
    out = {}
    for (i1, j1, k1), v1 in a.items():
        for (i2, j2, k2), v2 in b.items():
            key = (i1 + i2, j1 + j2, k1 + k2)
            out[key] = out.get(key, Fraction(0)) + v1 * v2
    return {k: v for k, v in out.items() if v != 0}


def _poly_scale(a, s):
    s = Fraction(s)
    if s == 0:
        return {}
    return {k: v * s for k, v in a.items()}


def _split_1d_int(arr):
    """Exact integer De Casteljau midpoint split scaled by 2^n."""
    n = len(arr) - 1
    cur = list(arr)
    left = [cur[0] << n]
    right = [cur[n] << n]
    for r in range(1, n + 1):
        cur = [cur[i] + cur[i + 1] for i in range(n - r + 1)]
        shift = n - r
        left.append(cur[0] << shift)
        right.append(cur[-1] << shift)
    right.reverse()
    return left, right


def _split_3d_int(tensor, axis):
    na = len(tensor)
    nb = len(tensor[0])
    nt = len(tensor[0][0])
    if axis == 0:
        left = [[[0] * nt for _ in range(nb)] for _ in range(na)]
        right = [[[0] * nt for _ in range(nb)] for _ in range(na)]
        for j in range(nb):
            for k in range(nt):
                l_col, r_col = _split_1d_int([tensor[i][j][k] for i in range(na)])
                for i in range(na):
                    left[i][j][k] = l_col[i]
                    right[i][j][k] = r_col[i]
        return left, right
    if axis == 1:
        left = [[[0] * nt for _ in range(nb)] for _ in range(na)]
        right = [[[0] * nt for _ in range(nb)] for _ in range(na)]
        for i in range(na):
            for k in range(nt):
                l_col, r_col = _split_1d_int([tensor[i][j][k] for j in range(nb)])
                for j in range(nb):
                    left[i][j][k] = l_col[j]
                    right[i][j][k] = r_col[j]
        return left, right
    left = [[None] * nb for _ in range(na)]
    right = [[None] * nb for _ in range(na)]
    for i in range(na):
        for j in range(nb):
            left[i][j], right[i][j] = _split_1d_int(tensor[i][j])
    return left, right


def certify_lower_bound():
    """Certify h(7/5) + 1/2 >= 0 on H^1(R^6), hence Z_c >= 5/7."""
    lam = Fraction(7, 5)
    c = Fraction(22, 25)
    p = Fraction(21, 10)
    q = Fraction(37, 20)
    alpha = Fraction(2, 5)
    beta = Fraction(2, 5)
    gamma = Fraction(3, 20)
    s0 = Fraction(4, 1)

    assert lam > 0 and c > 0 and p > 0 and q > 0
    assert alpha > 0 and beta > 0 and gamma > 0 and s0 > 0

    # Perimetric coordinates on {r1 >= r2 > 0, |r1-r2| <= u <= r1+r2}:
    #   r1 = (S/2)*(1 - a*b/2), r2 = (S/2)*(1 - a + a*b/2), u = (S/2)*a
    # Monomial key (i, j, k) represents a^i * b^j * S^k.
    R1 = {(0, 0, 1): Fraction(1, 2), (1, 1, 1): Fraction(-1, 4)}
    R2 = {(0, 0, 1): Fraction(1, 2), (1, 0, 1): Fraction(-1, 2), (1, 1, 1): Fraction(1, 4)}
    U = {(1, 0, 1): Fraction(1, 2)}
    ONE = {(0, 0, 0): Fraction(1)}
    C_pol = {(0, 0, 0): c}

    R1c = _poly_add(R1, C_pol)
    R2c = _poly_add(R2, C_pol)

    # D1 = q*r1^2 + p*r1*(r2+c) + (r2+c)^2, N1 = D1 - q*r1^2 = p*r1*(r2+c) + (r2+c)^2
    D1 = _poly_add(_poly_add(_poly_scale(_poly_mul(R1, R1), q), _poly_scale(_poly_mul(R1, R2c), p)), _poly_mul(R2c, R2c))
    D2 = _poly_add(_poly_add(_poly_scale(_poly_mul(R2, R2), q), _poly_scale(_poly_mul(R2, R1c), p)), _poly_mul(R1c, R1c))
    N1 = _poly_add(D1, _poly_scale(_poly_mul(R1, R1), -q))
    N2 = _poly_add(D2, _poly_scale(_poly_mul(R2, R2), -q))

    # d_{r1} B1 = -q * r1 * (p*r1*(r2+c) + 2*(r2+c)^2) / D1^2
    d1B1_num = _poly_scale(_poly_mul(R1, _poly_add(_poly_scale(_poly_mul(R1, R2c), p), _poly_scale(_poly_mul(R2c, R2c), 2))), -q)
    d2B2_num = _poly_scale(_poly_mul(R2, _poly_add(_poly_scale(_poly_mul(R2, R1c), p), _poly_scale(_poly_mul(R1c, R1c), 2))), -q)

    # 2*D1^2 * ((B1-1)/r1 + 1/2*d1B1 - 1/2*B1^2) = -2*q*r1*D1 + d1B1_num - N1^2
    T1_num = _poly_add(_poly_add(_poly_scale(_poly_mul(R1, D1), -2 * q), d1B1_num), _poly_mul(N1, N1), -1)
    T2_num = _poly_add(_poly_add(_poly_scale(_poly_mul(R2, D2), -2 * q), d2B2_num), _poly_mul(N2, N2), -1)
    D1sq = _poly_mul(D1, D1)
    D2sq = _poly_mul(D2, D2)

    # 2*D1^2*D2^2 * [ (B1-1)/r1 + (B2-1)/r2 + 1/2*(d1B1 + d2B2 + 1 - B1^2 - B2^2) ]
    Rad_num = _poly_add(_poly_add(_poly_mul(T1_num, D2sq), _poly_mul(T2_num, D1sq)), _poly_mul(D1sq, D2sq))

    # Correlation factor Df = 1 + beta*u + gamma*u^2
    Df = _poly_add(_poly_add(ONE, _poly_scale(U, beta)), _poly_scale(_poly_mul(U, U), gamma))
    Dfsq = _poly_mul(Df, Df)

    # u*Df^2 * [ (lam - 2*f)/u - f'(u) - f(u)^2 ]
    C_uDfsq = _poly_add(
        _poly_mul(_poly_add(_poly_scale(Df, lam), {(0, 0, 0): -2 * alpha}), Df),
        _poly_add(
            _poly_scale(_poly_mul(U, _poly_add({(0, 0, 0): beta}, _poly_scale(U, 2 * gamma))), alpha),
            _poly_scale(U, -alpha * alpha),
        ),
    )

    # Cleared numerator P_tot = 2 * R1 * R2 * U * D1^2 * D2^2 * Df^2 * Q
    P1 = _poly_mul(_poly_mul(_poly_mul(R1, R2), _poly_mul(U, Dfsq)), Rad_num)
    P2 = _poly_scale(_poly_mul(_poly_mul(_poly_mul(R1, R2), _poly_mul(D1sq, D2sq)), C_uDfsq), 2)
    num_c1 = _poly_add(_poly_add(_poly_mul(R1, R1), _poly_mul(U, U)), _poly_mul(R2, R2), -1)
    num_c2 = _poly_add(_poly_add(_poly_mul(R2, R2), _poly_mul(U, U)), _poly_mul(R1, R1), -1)
    P3 = _poly_scale(
        _poly_mul(
            _poly_mul(Df, _poly_mul(D1, D2)),
            _poly_add(
                _poly_mul(_poly_mul(R2, N1), _poly_mul(D2, num_c1)),
                _poly_mul(_poly_mul(R1, N2), _poly_mul(D1, num_c2)),
            ),
        ),
        alpha,
    )
    P_tot = _poly_add(_poly_add(P1, P2), P3)

    min_s = min(k for (_, _, k) in P_tot)
    max_s = max(k for (_, _, k) in P_tot)
    deg_a = max(i for (i, _, _) in P_tot)
    deg_b = max(j for (_, j, _) in P_tot)
    deg_t = max_s - min_s
    assert min_s == 2 and deg_t > 0

    # Substitute S = s0 * t / (1 - t), divide by S^min_s > 0, multiply by (1 - t)^deg_t > 0,
    # and convert directly to the 3D Bernstein basis on [0, 1]^3.
    B_rat = [[[Fraction(0) for _ in range(deg_t + 1)] for _ in range(deg_b + 1)] for _ in range(deg_a + 1)]
    for (i, j, k_raw), val in P_tot.items():
        k = k_raw - min_s
        vt = val * (s0 ** k) / math.comb(deg_t, k)
        for I in range(i, deg_a + 1):
            ca = Fraction(math.comb(I, i), math.comb(deg_a, i))
            for J in range(j, deg_b + 1):
                cb = Fraction(math.comb(J, j), math.comb(deg_b, j))
                B_rat[I][J][k] += vt * ca * cb

    common_den = 1
    for I in range(deg_a + 1):
        for J in range(deg_b + 1):
            for K in range(deg_t + 1):
                common_den = math.lcm(common_den, B_rat[I][J][K].denominator)
    assert common_den > 0

    B_int = [
        [[int(B_rat[I][J][K] * common_den) for K in range(deg_t + 1)] for J in range(deg_b + 1)]
        for I in range(deg_a + 1)
    ]

    # Exact integer Bernstein subdivision covering all of [0, 1]^3.
    stack = [(B_int, 0)]
    leaves = 0
    max_depth = 0
    while stack:
        box, depth = stack.pop()
        all_nonneg = True
        for plane in box:
            for row in plane:
                for val in row:
                    if val < 0:
                        all_nonneg = False
                        break
                if not all_nonneg:
                    break
            if not all_nonneg:
                break
        if all_nonneg:
            leaves += 1
            if depth > max_depth:
                max_depth = depth
            continue
        if depth >= 30:
            raise AssertionError("Bernstein lower-bound subdivision exceeded depth limit")
        left, right = _split_3d_int(box, depth % 3)
        stack.append((right, depth + 1))
        stack.append((left, depth + 1))

    z_lo = Fraction(1, 1) / lam
    print(
        f"Lower bound certified: Z_c >= {z_lo} "
        f"(exact integer Bernstein proof: {leaves} leaves, max depth {max_depth})",
        file=sys.stderr,
    )
    return z_lo


# ---------------------------------------------------------------------------
# Part 2: Exact upper bound Z_c <= 9110282787 / 10000000000
# ---------------------------------------------------------------------------

UPPER_Z_NUM = 9110282787
UPPER_Z_DEN = 10000000000
EXP_DEN = 10000
CEIL_SCALE = 10 ** 25

# 260 correlated exponential terms: (a_num, b_num, c_num, coeff)
# representing phi_k(r1, r2, u) = exp(-(a*r1 + b*r2 + c*u)/EXP_DEN)
#                               + exp(-(b*r1 + a*r2 + c*u)/EXP_DEN)
TRIAL_TERMS = [
    (17548, 21239, -2751, -8071124074921569733),
    (12143, -281, 5748, -1050213544722504790),
    (19786, 8044, 495, -41210452846728196905),
    (8977, 7761, -508, 851761722777699491),
    (11216, 29807, 2738, 41465583996530945901),
    (26502, -2060, 10234, 2784719640830850838),
    (23336, 6867, 3978, 100000000000000000000),
    (33218, 5852, 1972, -4068329554578210605),
    (24648, 25604, 4215, -10126423690234548228),
    (29125, -4346, 10707, -747714241122230746),
    (15150, 3720, 3449, 21074450123049576440),
    (14223, 3954, 439, -27778678523152282076),
    (26343, 12542, 1679, -16066134431960346929),
    (20011, 17864, 7168, 7062153665539843794),
    (26727, 25055, -1093, 7740443982227515864),
    (14991, 17578, -5106, -1810780571499830634),
    (16302, 8399, -4869, -11779027357253326367),
    (30661, 5661, -383, -407999866736170764),
    (26568, -4061, 8352, 526678960591729942),
    (35523, 15094, 3337, -4570844143722473731),
    (26025, 1860, 2571, -1392761511630238931),
    (29575, -426, 6054, -1101047332996285510),
    (14673, 8100, -4214, 73588537211765470434),
    (12818, 6409, 7767, 3694757007695667300),
    (24011, 22124, 5998, 15581081641069356072),
    (16752, 21858, 8477, -13760852479485977741),
    (22541, 20587, -2793, 3442786558852505210),
    (9877, -2509, 8185, 62088396775841144),
    (10261, 4151, 5412, 2801435213491403902),
    (23693, 1873, 6889, -11831888195223455536),
    (18673, 9751, -5385, 4746671239122871933),
    (26700, 6900, 4590, -70107800252859675803),
    (16275, 15629, 814, 9146652223864018354),
    (18898, 11509, 1288, 1157263429227184962),
    (34568, -595, 6011, 305861567581492278),
    (31786, 15124, -3017, 8174566756373401447),
    (10552, 4513, 10204, -239019397028775427),
    (33866, 54, 9675, -663765815783735784),
    (7227, 38577, -4606, 21185870162502848),
    (25136, 3277, 3363, 6801092858812725596),
    (24593, 9275, -2418, 2605606655912068330),
    (5598, 7801, -3951, -14201369650356614),
    (31150, 12652, -1234, -13935809302233198429),
    (6750, 12684, 5731, -11415144628715333809),
    (26898, 17204, -1054, -12477065570762427724),
    (28593, 11292, -3589, 390721668165363363),
    (11836, 21280, -1876, 18542450750326413921),
    (8127, 22495, 4087, -37127151441946199144),
    (17466, 23503, -3701, 3275612529659323358),
    (8352, -2739, 10760, -22040665810410123),
    (12286, 23694, -6530, -1828277086105219796),
    (29268, 21543, -1570, -4422310606226924731),
    (27798, 4999, 7639, 12896929518604738772),
    (7875, 1251, 3097, 508597200329809828),
    (32500, 5099, 2804, 6624219257208718292),
    (12312, 753, 1056, 256647752734666635),
    (14935, 2751, 3167, -55093312790490103487),
    (14371, 4055, 1333, 33947394122967634376),
    (10618, 5810, -4445, -1062039523324487781),
    (12676, 8233, -4167, 183414550778512176),
    (11547, 1205, 2166, -33330738636471646635),
    (7229, 499, 4554, 1679563584560118387),
    (8723, -890, 2998, -3560555403618153355),
    (7029, 4093, -2502, 39340720220130372),
    (11147, 4119, -1947, -931379941346231195),
    (12076, 699, 4664, 3286234413829340648),
    (9817, 6355, -2670, 6402714812612230107),
    (13370, 8527, -3948, 3269086483483827093),
    (13735, 755, 829, 1344291800559740279),
    (10911, 4778, 1662, -27890310163065139235),
    (13900, 2571, -1450, 619620480948852898),
    (13700, 801, 1493, 7819761151666548189),
    (10311, 814, 493, -47676168367973183824),
    (12735, 5798, -4453, 191954082651735295),
    (11970, 5850, -3342, -5731052339376906502),
    (8017, -2523, 3823, -41909110866168210),
    (9876, 4175, -2955, 2486254643981732943),
    (8546, 5748, -3678, -212474483110939927),
    (13029, 4695, 1654, 16568822401798517571),
    (14323, 2380, 3042, 31568101822594205227),
    (12428, 803, 485, -5949090368446804890),
    (7346, -385, 3984, -1028882263914408529),
    (8075, -740, 3538, 1884187587120771255),
    (14616, 4786, -852, -5264819386053946493),
    (8969, 726, 813, -30756835893255856824),
    (9134, 2555, -1466, 4473665125954182155),
    (15110, -916, 2311, 245244220029097314),
    (8898, 1088, 2143, -5811903706939205065),
    (8498, 4052, -1970, 218242802956639693),
    (13910, 2454, -27, -22055982222230969962),
    (7133, 7145, -2029, 591800568175631256),
    (15169, 976, 2025, 4989683681231728306),
    (11015, 1050, 2135, 15250862364832001674),
    (12674, 7815, -1700, 11100165656617406987),
    (11145, 2746, 520, 54198952171000326409),
    (15427, 4359, -1204, 14096912877653535110),
    (7521, 2387, 3128, -942384541271619437),
    (14427, -833, 3515, 997190956812588185),
    (9144, 2402, -42, 1879334183152609322),
    (9673, 1298, 2456, 12600337931342127889),
    (7015, 653, 1009, -679130171774610675),
    (10167, 5713, -4382, 311267004350965396),
    (10132, 5645, -3717, 6900261971318342688),
    (6908, 2049, 3003, -1350175175636770951),
    (9496, 7905, -4221, -1750142174820238193),
    (8896, 248, 4610, -2394026522983250955),
    (14108, 2286, -503, 1617104103646093770),
    (7131, 745, 439, 237937750443153396),
    (14966, 3985, -2564, -671481289150557571),
    (10613, 2597, 490, -36943529389999672064),
    (12072, 2267, -402, 11414141866489524219),
    (10342, -2723, 4763, 218494230513343438),
    (14424, 8051, -4018, -74994379498383204264),
    (15318, -1038, 3258, -2702960917041864193),
    (13024, 5620, -3412, 2801970415969902478),
    (7542, 8002, -4025, 180982130424089133),
    (7871, 576, 1416, 3997760655709076222),
    (14012, -1108, 2914, 430643893894361762),
    (7965, 2492, 467, -273920137769998809),
    (7729, -2725, 4075, 28625636785116927),
    (8369, -1233, 1673, -7467709820934470),
    (9108, 1218, -981, -2955745615889103106),
    (10216, -1257, 1537, -327540907772770975),
    (8693, -1999, 2729, -102565327778707538),
    (10540, -2129, 2594, -568478735853197602),
    (9756, -480, 1131, -912586494708365364),
    (9341, 1881, -1659, 422354730977174973),
    (9295, 786, 725, 50573930520730846421),
    (9619, -1502, 1781, 169287089255389470),
    (10312, -494, 1510, -12103681152490100037),
    (8375, 994, -88, 3889302870668182840),
    (9807, 4790, -3013, -11199843716382431680),
    (8608, 1618, -766, -3971412757746472895),
    (10778, 745, 155, 1220583460703029589),
    (10318, 484, -251, 76109315849275750),
    (10227, 3171, -1985, -920584401448652121),
    (10505, 28, 1454, -63249137197246884659),
    (8153, 3386, -2933, 100015018680360),
    (9170, 2452, -2148, 61153282101264039),
    (10557, 3140, -2690, 134671051737277018),
    (9312, -478, 1941, 7086855349425382188),
    (8437, 2419, -1255, 1121557489573920910),
    (10931, -496, 722, 9652429973352396),
    (10795, -500, 1371, -3969324815318928197),
    (8028, 126, 694, -936520612453564002),
    (8630, 3009, -1310, 1744010781590151202),
    (9602, -998, 1858, -612062849208904018),
    (10943, 3759, -2801, -11994740536817458),
    (9653, 2547, -2286, -170583886357743934),
    (8732, 4507, -3099, 436770193724956031),
    (8181, -1055, 1261, -2933303659908711),
    (10999, 2804, -2206, -254130789539142490),
    (8187, 925, -500, -153119706505556557),
    (8744, 784, -122, 56067947168390755),
    (9670, 1323, -1070, -25583303855831951),
    (10965, 3557, -3345, 4679019735275653),
    (9630, 840, -448, 756757878926228303),
    (8664, 469, 1123, -9730242151153338663),
    (8067, 216, 1366, 2298031513175616959),
    (10840, 102, 282, 344267111321626661),
    (10982, 2334, -2129, -14003153894704793),
    (8493, -392, 633, 183526232754126813),
    (9374, -1443, 2068, 254108373533031533),
    (10624, -1781, 2176, 526765768316915973),
    (9243, -407, 957, -390259588114979268),
    (8232, 3274, -1590, -258360593319398551),
    (10589, 224, 1037, 74363577125939854261),
    (10317, -2105, 2336, -32285692765670),
    (10413, -1472, 2309, 7529753724161255527),
    (10879, -213, 954, 263669810953495543),
    (8714, 3173, -1728, -3428514025762884306),
    (9919, -74, 763, 1321687527623639088),
    (8492, -1205, 1927, 276627602867365363),
    (10436, -97, 1764, 25043517118253348031),
    (9748, 667, 274, 1886499428146182270),
    (9430, 3711, -2544, -1736718880835030496),
    (9481, 542, -188, -814522663817128615),
    (9901, -604, 840, 399900123580072311),
    (10691, -194, 542, -488255921029522178),
    (8850, 2206, -1084, -4565046498110553292),
    (10378, -1576, 2463, -4457572822558887048),
    (9276, 3359, -1817, 8550503833007269896),
    (8543, 1579, -924, 980089819956514654),
    (8179, 1971, -1358, -12317311866888885),
    (8185, 4381, -3119, -46474823593248940),
    (9047, 1675, -1527, -33526527050999258),
    (8840, 1183, -981, 336433855851255289),
    (8980, 263, -161, 65506243040624940),
    (9466, -741, 931, 504315501096194401),
    (9400, 1135, -1003, 15668512162186749),
    (8780, -300, 635, 1296350308260550660),
    (9406, 1069, -753, -1973924323515024058),
    (9479, -1322, 1432, -15939447737159455),
    (8999, -449, 590, -339870854259204202),
    (8866, 46, 21, 54548687701528543),
    (9079, 393, -274, -91663247496581241),
    (8739, 374, -297, -29906415414480150),
    (8745, 232, -46, -396512890254510409),
    (9098, -312, 477, 990969628253846289),
    (8898, -1220, 1274, -6622185466331924),
    (9044, 1022, -956, -7936148846326427),
    (9537, -92, 387, 539132731444727740),
    (9477, 1346, -1297, -1090509320671875),
    (8863, -292, 592, -2185179211224044345),
    (9496, 614, -546, -924324627674859),
    (9576, 1467, -1410, -3212944314200460),
    (9102, -1122, 1298, -76448652755472102),
    (8975, -778, 980, -174744471228940886),
    (9194, -850, 935, 18940962198892139),
    (8861, -1029, 1163, 49034918428298492),
    (8874, 1713, -1636, 4489327246505349),
    (9233, 1027, -862, -48227669829708727),
    (9039, -55, 185, -125042223432003262),
    (9192, 2174, -1794, -202447192715235164),
    (8791, 242, -201, -1884441369762843),
    (8738, 1798, -1634, -20186874891229467),
    (9030, -265, 505, 754918680734853762),
    (8770, 513, -382, 80377998730568173),
    (8856, 1260, -996, 291483612524800085),
    (9288, 1533, -1337, 11598048431603888),
    (9168, 1459, -1405, -9252439776589698),
    (9394, 1254, -1199, 15121742589759521),
    (9066, 928, -721, 708776489829300378),
    (9086, 256, 31, 793325651186510646),
    (9452, -908, 1055, 32090989946375641),
    (9264, 1227, -947, 3013365596878193483),
    (9423, -428, 624, -1688987854702801502),
    (9029, 883, -832, 21119379338173646),
    (8982, -1236, 1285, 6635172616286096),
    (9281, -202, 375, 232175055614615281),
    (9091, -403, 427, 4354333470240136),
    (9023, -48, 80, 4503036690044451),
    (9097, 452, -439, -31433321821948),
    (8961, -43, 68, 401385113288499),
    (8966, -388, 402, 37574073497776),
    (9113, -527, 562, -10554141835759066),
    (9051, -523, 550, -451253644522729),
    (9129, -358, 364, 5269984356763),
    (8999, 1, 5, -138458592170),
    (9010, 558, -527, 868082820729623),
    (9162, 77, -32, 95811567476211865),
    (9105, -270, 289, -653848764909945),
    (9190, -400, 437, 3225399560751924),
    (9065, -391, 412, -1473339422129951),
    (9081, -155, 214, -112150536733811912),
    (9239, 205, -157, -59245199141497005),
    (9187, -487, 498, 55309645581764),
    (9277, 232, -220, -46519477904962),
    (9158, -26, 89, 76278622071678008),
    (9180, -219, 225, -6301594538147),
    (8993, -145, 187, 16045948073168700),
    (9297, 29, -23, 2448170115775),
    (9042, 460, -407, -35338442110425156),
    (9278, -226, 236, -28889549183947),
    (8955, 503, -495, -1376264956301),
    (9124, 230, -198, 5490660859711261),
    (9083, 111, -75, -36096667921598713),
    (9184, 137, -125, 138429607171925),
    (9076, 368, -348, -71027622058204),
    (9108, -446, 455, -19878003432830),
]


def _pair_shifted_energy_and_overlap(a1, b1, c1, a2, b2, c2, zn, zd, d):
    """Exact integer numerators and common denominators for a single exponential pair.

    Returns (num_E, num_S, den_E, den_S) with den_E > 0, den_S > 0 such that:
      <f1 | H_Z + Z^2/2 | f2> / (16 * pi^2 * d^4) = num_E / den_E
      <f1 | f2>               / (32 * pi^2 * d^6) = num_S / den_S
    """
    AL = b1 + b2 + c1 + c2
    BE = a1 + a2 + c1 + c2
    GA = a1 + a2 + b1 + b2
    assert AL > 0 and BE > 0 and GA > 0

    AL2 = AL * AL
    BE2 = BE * BE
    GA2 = GA * GA

    t_aab = BE * GA2
    t_abb = AL * GA2
    t_aag = BE2 * GA
    t_abg = AL * BE * GA
    t_bbg = AL2 * GA
    t_agg = BE2 * AL
    t_bgg = AL2 * BE

    s_ov = t_aab + t_abb + t_aag + t_abg + t_bbg + t_agg + t_bgg
    s_c1 = t_aab + t_abb - t_aag + t_abg + t_bbg - t_agg + t_bgg
    s_c2 = t_aab + t_abb + t_aag + t_abg - t_bbg + t_agg - t_bgg

    T_s = (
        (a1 * a2 + b1 * b2 + 2 * c1 * c2) * s_ov
        + (a1 * c2 + a2 * c1) * s_c1
        + (b1 * c2 + b2 * c1) * s_c2
    )
    sum_abg = AL + BE + GA
    inv_r1_s = d * (2 * BE2 * GA2 + t_abg * sum_abg)
    inv_r2_s = d * (2 * AL2 * GA2 + t_abg * sum_abg)
    inv_u_s = d * (2 * AL2 * BE2 + t_abg * sum_abg)

    zd2 = zd * zd
    num_E = zd2 * (T_s + inv_u_s) - (zn * zd) * (inv_r1_s + inv_r2_s) + (zn * zn * d * d) * s_ov
    den_S = (AL2 * AL) * (BE2 * BE) * (GA2 * GA)
    den_E = zd2 * den_S
    return num_E, s_ov, den_E, den_S


def certify_upper_bound():
    """Certify <psi | H_Z + Z^2/2 | psi> < 0 and <psi | psi> > 0 at Z = UPPER_Z_NUM / UPPER_Z_DEN."""
    zn = UPPER_Z_NUM
    zd = UPPER_Z_DEN
    d = EXP_DEN
    m_scale = CEIL_SCALE
    n_terms = len(TRIAL_TERMS)
    assert zn > 0 and zd > 0 and d > 0 and n_terms > 0

    # Verify form-domain membership (all perimetric exponents strictly positive) for every basis term.
    for a, b, c, _ in TRIAL_TERMS:
        assert b + c > 0 and a + c > 0 and a + b > 0

    energy_upper = 0
    norm_lower = 0
    for i in range(n_terms):
        ai, bi, ci, wi = TRIAL_TERMS[i]
        for j in range(i, n_terms):
            aj, bj, cj, wj = TRIAL_TERMS[j]
            w = wi * wj * (1 if i == j else 2)

            # Direct pair (ai, bi, ci) with (aj, bj, cj)
            nE1, nS1, dE1, dS1 = _pair_shifted_energy_and_overlap(ai, bi, ci, aj, bj, cj, zn, zd, d)
            # Exchanged pair (ai, bi, ci) with (bj, aj, cj)
            nE2, nS2, dE2, dS2 = _pair_shifted_energy_and_overlap(ai, bi, ci, bj, aj, cj, zn, zd, d)

            # Exact integer ceiling for shifted energy upper bound: -((-p) // q) == ceil(p / q)
            energy_upper += -((-m_scale * w * nE1) // dE1)
            energy_upper += -((-m_scale * w * nE2) // dE2)

            # Exact integer floor for norm lower bound: p // q == floor(p / q)
            norm_lower += (m_scale * w * nS1) // dS1
            norm_lower += (m_scale * w * nS2) // dS2

    assert norm_lower > 0, f"Failed to certify positive norm: {norm_lower}"
    assert energy_upper < 0, f"Failed to certify negative shifted energy: {energy_upper}"

    z_hi = Fraction(zn, zd)
    print(
        f"Upper bound certified: Z_c <= {z_hi} "
        f"(norm_lower={norm_lower} > 0, shifted_energy_upper={energy_upper} < 0)",
        file=sys.stderr,
    )
    return z_hi


def enclosure():
    lo = certify_lower_bound()
    hi = certify_upper_bound()
    assert lo < hi
    return lo, hi


if __name__ == "__main__":
    lo, hi = enclosure()
    print(json.dumps({"interval": [str(Fraction(lo)), str(Fraction(hi))]}))
