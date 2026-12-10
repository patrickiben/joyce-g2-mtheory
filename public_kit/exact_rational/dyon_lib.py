"""Pure-Fraction outward-rounded interval arithmetic, rational linear algebra,
and exact Witten-effect dyon / 3D M5-domain-wall solver on frozen Joyce manifold 1ab3381d
(zero IEEE floats, zero bare assert).
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import isqrt


from core_math import require


# ---------------------------------------------------------------------------
# Pure-Fraction outward-rounded interval arithmetic (zero IEEE floats)
# ---------------------------------------------------------------------------
def floor_dec(val, digits):
    scale = 10 ** digits
    n = (val.numerator * scale) // val.denominator
    neg = n < 0
    if neg:
        n = -n
    ip, fp = divmod(n, scale)
    return f"{'-' if neg else ''}{ip}.{fp:0{digits}d}"


def ceil_dec(val, digits):
    scale = 10 ** digits
    n = -((-val.numerator * scale) // val.denominator)
    neg = n < 0
    if neg:
        n = -n
    ip, fp = divmod(n, scale)
    return f"{'-' if neg else ''}{ip}.{fp:0{digits}d}"


def fmt_iv(iv, digits=6):
    require(iv[0] <= iv[1], "invalid interval order")
    return f"[{floor_dec(iv[0], digits)}, {ceil_dec(iv[1], digits)}]"


def fmt_sci_iv(iv, sig=6):
    lo, hi = iv
    require(lo > 0 and lo <= hi, "positive sci interval required")
    exp = 0
    t = lo
    while t >= 10:
        t /= 10
        exp += 1
    while t < 1:
        t *= 10
        exp -= 1
    scale = F(10) ** exp
    return f"[{floor_dec(lo / scale, sig)}, {ceil_dec(hi / scale, sig)}]e{exp:+03d}"


def iv_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def iv_sub(a, b):
    return (a[0] - b[1], a[1] - b[0])


def iv_mul(a, b):
    ps = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return (min(ps), max(ps))


def iv_div(a, b):
    require(b[0] > 0 or b[1] < 0, "division by interval containing 0")
    return iv_mul(a, (F(1) / b[1], F(1) / b[0]))


def sqrt_rat_iv(q, bits=120):
    require(q >= 0, "sqrt of negative rational")
    if q == 0:
        return (F(0), F(0))
    scale = 1 << (2 * bits)
    lo_int = isqrt((q.numerator * scale) // q.denominator)
    hi_int = isqrt(-((-q.numerator * scale) // q.denominator))
    if hi_int * hi_int * q.denominator < q.numerator * scale:
        hi_int += 1
    den = 1 << bits
    lo, hi = F(lo_int, den), F(hi_int, den)
    require(lo * lo <= q <= hi * hi, "sqrt enclosure check failed")
    return (lo, hi)


def iv_sqrt_pos(iv, bits=120):
    require(iv[0] >= 0 and iv[0] <= iv[1], "invalid positive sqrt interval")
    return (sqrt_rat_iv(iv[0], bits)[0], sqrt_rat_iv(iv[1], bits)[1])


def cbrt_rat_iv(q, bits=96):
    require(q > 0, "cbrt requires positive rational")
    scale = 1 << (3 * bits)
    num_lo = (q.numerator * scale) // q.denominator
    num_hi = -((-q.numerator * scale) // q.denominator)

    def icbrt_floor(n):
        x = 1 << ((n.bit_length() + 2) // 3)
        while True:
            nx = (2 * x + n // (x * x)) // 3
            if nx >= x:
                break
            x = nx
        while (x + 1) ** 3 <= n:
            x += 1
        while x ** 3 > n:
            x -= 1
        return x

    lo_i = icbrt_floor(num_lo)
    hi_i = icbrt_floor(num_hi)
    if hi_i ** 3 < num_hi:
        hi_i += 1
    den = 1 << bits
    lo, hi = F(lo_i, den), F(hi_i, den)
    require(lo ** 3 <= q <= hi ** 3, "cbrt enclosure check failed")
    return (lo, hi)


def iv_cbrt_pos(iv, bits=96):
    require(iv[0] > 0 and iv[0] <= iv[1], "invalid positive cbrt interval")
    return (cbrt_rat_iv(iv[0], bits)[0], cbrt_rat_iv(iv[1], bits)[1])


def atan_unit_iv(inv_m, terms=35):
    s = F(0)
    p = F(1, inv_m)
    inv_m2 = F(1, inv_m * inv_m)
    for k in range(terms):
        t = p / (2 * k + 1)
        s = s + t if k % 2 == 0 else s - t
        p *= inv_m2
    nxt = p / (2 * terms + 1)
    return (s, s + nxt) if terms % 2 == 0 else (s - nxt, s)


def pi_iv():
    a5 = atan_unit_iv(5, 35)
    a239 = atan_unit_iv(239, 15)
    return iv_sub(iv_mul((F(16), F(16)), a5), iv_mul((F(4), F(4)), a239))


def exp_small_pos_iv(x, terms=20):
    require(F(0) <= x <= F(1, 2), f"exp arg out of range {x}")
    s = F(1)
    term = F(1)
    for k in range(1, terms + 1):
        term = term * x / k
        s += term
    rem = term * x / (terms + 1) * F(2)
    return (s, s + rem)


def inv_det_q(mat):
    n = len(mat)
    A = [list(row) + [F(1 if i == j else 0) for j in range(n)] for i, row in enumerate(mat)]
    det = F(1)
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col] != 0), None)
        require(piv is not None, f"singular matrix at col {col}")
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            det = -det
        pv = A[col][col]
        det *= pv
        A[col] = [x / pv for x in A[col]]
        for r in range(n):
            if r != col and A[r][col] != 0:
                fac = A[r][col]
                A[r] = [A[r][j] - fac * A[col][j] for j in range(2 * n)]
    return [row[n:] for row in A], det


# ---------------------------------------------------------------------------
# Part 1: Exact Witten-Effect Dyon Spectrum, Dyonic sWGC & 3D M5-Wall TQFT
# ---------------------------------------------------------------------------
def run_witten_dyon_and_wall_audit(h2_halving_map, c_el_gens, r_val):
    C = [[F(0)] * 12 for _ in range(12)]
    for A in range(12):
        if A in h2_halving_map:
            for a_ in h2_halving_map[A]:
                C[A][a_] = F(1)
        else:
            C[A][A] = F(2)
    C_inv, det_C = inv_det_q(C)
    require(abs(det_C) == 32, f"expected |det(C)|=32, got {det_C}")
    G_Om = [[sum(C[A][a_] * F(1, 2) * C[B][a_] for a_ in range(12)) for B in range(12)] for A in range(12)]
    _, det_G = inv_det_q(G_Om)
    require(det_G == F(1, 4), f"expected det(G_Om)=1/4, got {det_G}")
    require([[G_Om[0][0], G_Om[0][1]], [G_Om[1][0], G_Om[1][1]]] == [[F(1), F(1)], [F(1), F(2)]], "alpha block")

    C_el_code = set()
    for bits in product((0, 1), repeat=len(c_el_gens)):
        v = [0] * 12
        for b_, g in zip(bits, c_el_gens):
            if b_:
                for i in g:
                    v[i] ^= 1
        C_el_code.add(tuple(v))
    require(len(C_el_code) == 32, "expected 32 C_el codewords")

    def solve_dyon_ground_states(dq_Om):
        dq_bolt = [sum(C_inv[a_][A] * dq_Om[A] for A in range(12)) for a_ in range(12)]
        best_n2 = None
        best_opts = []
        for c in C_el_code:
            opts_a = []
            n2 = F(0)
            for a_ in range(12):
                x = dq_bolt[a_] + F(c[a_], 2)
                fl = x.numerator // x.denominator
                rem = x - fl
                if rem < F(1, 2):
                    opts_a.append((rem,))
                    n2 += rem * rem
                elif rem > F(1, 2):
                    opts_a.append((rem - 1,))
                    n2 += (rem - 1) * (rem - 1)
                else:
                    opts_a.append((F(-1, 2), F(1, 2)))
                    n2 += F(1, 4)
            if best_n2 is None or n2 < best_n2:
                best_n2 = n2
                best_opts = [opts_a]
            elif n2 == best_n2:
                best_opts.append(opts_a)
        seen = set()
        for opts_a in best_opts:
            for vec in product(*opts_a):
                seen.add(vec)
        for vec in seen:
            require(tuple(-x for x in vec) in seen, f"CP pairing Q -> -Q broken on {vec}")
        pairs = tuple(sorted({tuple(i for i, v in enumerate(vec) if v != 0) for vec in seen}))
        return best_n2, len(seen), pairs

    def parity_key(m_Om, n1, n2):
        return (
            n1 * ((m_Om[4] + m_Om[6]) & 1),
            n1 * ((m_Om[8] + m_Om[10]) & 1),
            n2 * ((m_Om[0] + m_Om[2]) & 1),
            n2 * (m_Om[5] & 1),
        )

    coset_cache = {}
    for p46, p810, p02, p5 in product((0, 1), repeat=4):
        dq = [F(0)] * 12
        if p810:
            dq[4] = dq[6] = F(-1, 2)
        if p46:
            dq[8] = dq[10] = F(-1, 2)
        if p5:
            dq[0] = dq[2] = F(-1, 2)
        if p02:
            dq[5] = F(-1, 2)
        coset_cache[(p46, p810, p02, p5)] = solve_dyon_ground_states(dq)

    vac_stats = {}
    for vac_lbl, n1, n2 in (("[0]", 0, 0), ("[t_1]", 1, 0), ("[t_2]", 0, 1), ("[t_1+t_2]", 1, 1)):
        dist = Counter()
        unshifted = 0
        for bits in product((0, 1), repeat=12):
            q2_min, deg, _ = coset_cache[parity_key(bits, n1, n2)]
            dist[(q2_min, deg)] += 1
            if q2_min == 0:
                unshifted += 1
        require((1 << 12) % unshifted == 0, "unshifted sublattice index non-integral")
        vac_stats[vac_lbl] = ((1 << 12) // unshifted, sorted(dist.items()))
    require([vac_stats[k][0] for k in ("[0]", "[t_1]", "[t_2]", "[t_1+t_2]")] == [1, 4, 4, 16], "sublattice indices")

    def m_bolt_to_Om(mb):
        m_Om = [sum(mb[a_] * C_inv[a_][A] for a_ in range(12)) for A in range(12)]
        require(all(x.denominator == 1 for x in m_Om), f"non-integral m_Om for {mb}")
        return [int(x) for x in m_Om]

    for a_ in range(12):
        m_Om = m_bolt_to_Om([2 if i == a_ else 0 for i in range(12)])
        for n1, n2 in ((0, 0), (1, 0), (0, 1), (1, 1)):
            require(coset_cache[parity_key(m_Om, n1, n2)][0] == 0, f"bolt {a_} unscreenable")
    for fam_set in ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)):
        m_Om = m_bolt_to_Om([1 if i in fam_set else 0 for i in range(12)])
        for n1, n2 in ((0, 0), (1, 0), (0, 1), (1, 1)):
            require(coset_cache[parity_key(m_Om, n1, n2)][0] == 0, f"all-fam {fam_set} unscreenable")

    dyon_specs = [
        ("M5_(0,1)", (0, 1), (0, 1), 16, ((4, 5), (6, 7), (8, 9), (10, 11))),
        ("M5_(2,3)", (2, 3), (0, 1), 16, ((4, 5), (6, 7), (8, 9), (10, 11))),
        ("M5_(4,5)", (4, 5), (1, 0), 8, ((8, 10), (9, 11))),
        ("M5_(6,7)", (6, 7), (1, 0), 8, ((8, 10), (9, 11))),
        ("M5_(8,9)", (8, 9), (1, 0), 8, ((4, 6), (5, 7))),
        ("M5_(10,11)", (10, 11), (1, 0), 8, ((4, 6), (5, 7))),
        ("M5_(5,7,9,11)", (5, 7, 9, 11), (0, 1), 16, ((0, 2), (0, 3), (1, 2), (1, 3))),
        ("M5_(4,6,8,10)", (4, 6, 8, 10), (0, 1), 16, ((0, 2), (0, 3), (1, 2), (1, 3))),
    ]
    for name, supp, active_vac, exp_deg, exp_pairs in dyon_specs:
        m_Om = m_bolt_to_Om([1 if i in supp else 0 for i in range(12)])
        q2_a, deg_a, pairs_a = coset_cache[parity_key(m_Om, active_vac[0], active_vac[1])]
        q2_b, _, _ = coset_cache[parity_key(m_Om, 1 - active_vac[0], 1 - active_vac[1])]
        q2_ab, deg_ab, pairs_ab = coset_cache[parity_key(m_Om, 1, 1)]
        require(q2_a == F(1, 2) and deg_a == exp_deg and pairs_a == exp_pairs, f"{name} active dyon mismatch: {pairs_a}")
        require(q2_b == 0 and q2_ab == F(1, 2) and deg_ab == exp_deg and pairs_ab == exp_pairs, f"{name} other vac mismatch")

    # Pure-Fraction outward-rounded g_1 dyonic sWGC & 3D M5-domain-wall tension
    a = F(1, 250)
    b = F(1, 20)
    k0 = F("1.000027308778")
    A_core = F("0.00117001427520")
    pi = pi_iv()
    pi2 = iv_mul(pi, pi)
    sqrt2 = iv_sqrt_pos((F(2), F(2)))
    sqrt_a = iv_sqrt_pos((a, a))
    a32 = iv_mul((a, a), sqrt_a)
    V_iv = (F("0.12497603087300"), F("0.12500199340410"))
    sqrt_V = iv_sqrt_pos(V_iv)
    MP_GeV = (F("2.43532e18"), F("2.43537e18"))

    ga_xi1 = iv_mul(iv_mul((F(4), F(4)), pi2), iv_mul(sqrt2, a32))
    alpha_xi1 = iv_div(iv_mul(ga_xi1, ga_xi1), iv_mul((F(4), F(4)), pi))
    alpha2_xi1 = iv_mul(alpha_xi1, alpha_xi1)
    dyon_rel_shift_w2 = iv_div(alpha2_xi1, iv_add(iv_sqrt_pos(iv_add((F(1), F(1)), alpha2_xi1)), (F(1), F(1))))

    s_glob = r_val + r_val * r_val / (2 * (1 - r_val))
    mult3_hi = (k0 ** 3) * exp_small_pos_iv(s_glob)[1]
    vol_P_g1 = (F(1, 2) / mult3_hi, F(1, 2) * mult3_hi)

    two_pi = iv_mul((F(2), F(2)), pi)
    two_pi_7 = two_pi
    for _ in range(6):
        two_pi_7 = iv_mul(two_pi_7, two_pi)
    two_V = iv_mul((F(2), F(2)), V_iv)
    two_V_32 = iv_mul(two_V, iv_sqrt_pos(two_V))
    a_15_2 = iv_mul((a ** 7, a ** 7), sqrt_a)
    T_wall_MP3 = iv_mul(iv_div(iv_mul(two_pi_7, a_15_2), two_V_32), vol_P_g1)

    string_pref = iv_div(iv_mul((F(4) * (a ** 3), F(4) * (a ** 3)), iv_mul(pi2, pi)), V_iv)
    L_MP = iv_div(iv_sqrt_pos(two_V), iv_mul(iv_mul((F(16), F(16)), iv_mul(pi2, pi2)), iv_mul((a ** 4, a ** 4), sqrt_a)))
    T_wall_cross = iv_mul(iv_div(string_pref, L_MP), vol_P_g1)
    require(T_wall_MP3[0] <= T_wall_cross[1] and T_wall_cross[0] <= T_wall_MP3[1], "T_wall cross-check")
    T_wall_cbrt_MP = iv_cbrt_pos(T_wall_MP3)
    T_wall_cbrt_GeV = iv_mul(T_wall_cbrt_MP, MP_GeV)

    sqrt10_3 = iv_div(iv_sqrt_pos((F(10), F(10))), (F(3), F(3)))[1]
    s_core = A_core + A_core * A_core / (2 * (1 - A_core))
    exp_core5 = exp_small_pos_iv(sqrt10_3 * s_core)[1]
    ext5_hi = (k0 ** 5) * exp_small_pos_iv(sqrt10_3 * s_glob)[1]
    core_w2 = iv_add(iv_mul(pi, (b * b - a * a, b * b - a * a)), iv_mul(iv_mul((F(2), F(2)), pi2), (b ** 4 - a ** 4, b ** 4 - a ** 4)))
    ext_w2 = iv_sub(iv_sub((F(1, 4), F(1, 4)), iv_mul(pi, (b * b, b * b))), iv_mul(iv_mul((F(2), F(2)), pi2), (b ** 4, b ** 4)))
    vol5_w2 = iv_add((core_w2[0] / exp_core5, core_w2[1] * exp_core5), (ext_w2[0] / ext5_hi, ext_w2[1] * ext5_hi))
    R_mag_w2 = iv_div(iv_mul(sqrt2, sqrt_V), vol5_w2)
    R_dyon_diff_w2 = iv_mul(R_mag_w2, dyon_rel_shift_w2)
    R_dyon_w2 = iv_add(R_mag_w2, R_dyon_diff_w2)
    require(R_dyon_diff_w2[0] > 0 and R_dyon_w2[0] > sqrt2[1], "R_dyon_w2 > R_mag_w2 > sqrt(2)")

    return {
        "vac_stats": vac_stats,
        "R_mag_w2": R_mag_w2,
        "R_dyon_w2": R_dyon_w2,
        "R_dyon_diff_w2": R_dyon_diff_w2,
        "dyon_rel_shift_w2": dyon_rel_shift_w2,
        "vol_P_g1": vol_P_g1,
        "T_wall_MP3": T_wall_MP3,
        "T_wall_cbrt_MP": T_wall_cbrt_MP,
        "T_wall_cbrt_GeV": T_wall_cbrt_GeV,
    }
