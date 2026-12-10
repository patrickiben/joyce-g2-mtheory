"""Core pure-Fraction exact-rational library, Paper 1 input loader,
orbifold lattice builder, and exact Paper 1 -> Paper 2 metric corollaries.

Zero IEEE-754 floats, zero bare assert statements, zero external packages.
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import gcd, isqrt, prod
from pathlib import Path
import json

KIT_DIR = Path(__file__).resolve().parent.parent
INPUTS_DIR = KIT_DIR / "inputs"
CERTS_DIR = INPUTS_DIR / "certificates"

N = 7
DIM = 43
FREE = -1
ALL = tuple(range(N))


class VerificationError(RuntimeError):
    """Fail-loud verification exception."""


def require(cond, msg):
    if not cond:
        raise VerificationError(f"VERIFICATION FAILED: {msg}")


def _reject_float(tok):
    raise VerificationError(f"Forbidden JSON float token encountered: {tok}")


def load_json_exact(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_float=_reject_float)


def load_p1_inputs():
    return load_json_exact(INPUTS_DIR / "paper1_frozen_inputs.json")


def load_cert(name):
    return load_json_exact(CERTS_DIR / name)


def q_from(val):
    require(isinstance(val, (str, int)) and not isinstance(val, bool), f"expected exact rational string/int, got {type(val).__name__}")
    return F(val)


# ---------------------------------------------------------------------------
# Pure-Fraction outward-rounded decimal formatting & interval arithmetic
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
    require(b[0] > 0 or b[1] < 0, "interval division crossing zero")
    return iv_mul(a, (F(1, 1) / b[1], F(1, 1) / b[0]))


def iv_pow_int(a, n):
    if n == 0:
        return (F(1), F(1))
    if n < 0:
        return iv_div((F(1), F(1)), iv_pow_int(a, -n))
    require(a[0] >= 0, "iv_pow_int requires nonnegative interval")
    return (a[0] ** n, a[1] ** n)


def sqrt_bounds(x, bits=120):
    x = F(x)
    require(x >= 0, "sqrt of negative rational")
    if x == 0:
        return (F(0), F(0))
    scale = 1 << (2 * bits)
    scaled = (x.numerator * scale) // x.denominator
    r = isqrt(scaled)
    lo = F(r, 1 << bits)
    hi = F(r + 1, 1 << bits)
    while lo * lo > x:
        lo -= F(1, 1 << bits)
    while hi * hi < x:
        hi += F(1, 1 << bits)
    require(lo * lo <= x <= hi * hi, "sqrt enclosure invariant")
    return (lo, hi)


def iv_sqrt(a, bits=120):
    require(a[0] >= 0 and a[0] <= a[1], "iv_sqrt invalid domain")
    return (sqrt_bounds(a[0], bits)[0], sqrt_bounds(a[1], bits)[1])


def cbrt_bounds(x, bits=100):
    x = F(x)
    require(x > 0, "cbrt of nonpositive rational")
    scale = 1 << (3 * bits)
    n = (x.numerator * scale) // x.denominator
    lo_i = 0
    hi_i = 1 << ((n.bit_length() + 2) // 3 + 1)
    while lo_i + 1 < hi_i:
        mid = (lo_i + hi_i) // 2
        if mid * mid * mid <= n:
            lo_i = mid
        else:
            hi_i = mid
    lo = F(lo_i, 1 << bits)
    hi = F(lo_i + 1, 1 << bits)
    while lo ** 3 > x:
        lo -= F(1, 1 << bits)
    while hi ** 3 < x:
        hi += F(1, 1 << bits)
    require(lo ** 3 <= x <= hi ** 3, "cbrt enclosure invariant")
    return (lo, hi)


def iv_cbrt(a, bits=100):
    require(a[0] > 0 and a[0] <= a[1], "iv_cbrt domain")
    return (cbrt_bounds(a[0], bits)[0], cbrt_bounds(a[1], bits)[1])


def arctan_bounds(x, terms=20):
    x = F(x)
    require(0 < x <= F(1, 2), "arctan_bounds domain (0, 1/2]")
    s = F(0)
    for k in range(terms):
        term = (x ** (2 * k + 1)) / (2 * k + 1)
        if k % 2 == 0:
            s += term
        else:
            s -= term
    nxt = (x ** (2 * terms + 1)) / (2 * terms + 1)
    if terms % 2 == 0:
        return (s, s + nxt)
    return (s - nxt, s)


def pi_bounds(terms=24):
    a5 = arctan_bounds(F(1, 5), terms)
    a239 = arctan_bounds(F(1, 239), max(8, terms // 2))
    lo = 16 * a5[0] - 4 * a239[1]
    hi = 16 * a5[1] - 4 * a239[0]
    require(F(31415926535, 10**10) < lo < hi < F(31415926536, 10**10), "pi sanity")
    return (lo, hi)


def ln_1_plus_x_bounds(x, terms=24):
    x = F(x)
    require(-F(1, 2) <= x <= F(1, 2), "ln(1+x) small-x domain")
    if x == 0:
        return (F(0), F(0))
    if x > 0:
        s = F(0)
        for k in range(1, terms + 1):
            term = (x ** k) / k
            s = s + term if k % 2 == 1 else s - term
        nxt = (x ** (terms + 1)) / (terms + 1)
        return (s, s + nxt) if terms % 2 == 0 else (s - nxt, s)
    y = -x
    s = sum((y ** k) / k for k in range(1, terms + 1))
    rem = (y ** (terms + 1)) / ((terms + 1) * (1 - y))
    return (-(s + rem), -s)


def ln_bounds(x, terms=24):
    x = F(x)
    require(x > 0, "ln domain")
    # Argument reduction via powers of 2 and (1+u)/(1-u)
    k = 0
    y = x
    while y >= 2:
        y /= 2
        k += 1
    while y < F(1, 2):
        y *= 2
        k -= 1
    # ln(2) = 2 * atanh(1/3) = 2 * sum_{m>=0} (1/3)^{2m+1}/(2m+1)
    def atanh_pos(u):
        require(0 <= u <= F(1, 2), "atanh domain")
        s = sum((u ** (2 * m + 1)) / (2 * m + 1) for m in range(terms))
        rem = (u ** (2 * terms + 1)) / ((2 * terms + 1) * (1 - u * u))
        return (s, s + rem)
    ln2_lo, ln2_hi = (2 * v for v in atanh_pos(F(1, 3)))
    u = (y - 1) / (y + 1)
    if u >= 0:
        a_lo, a_hi = atanh_pos(u)
        lny = (2 * a_lo, 2 * a_hi)
    else:
        a_lo, a_hi = atanh_pos(-u)
        lny = (-2 * a_hi, -2 * a_lo)
    if k >= 0:
        return (lny[0] + k * ln2_lo, lny[1] + k * ln2_hi)
    return (lny[0] + k * ln2_hi, lny[1] + k * ln2_lo)


def iv_ln(a, terms=24):
    require(a[0] > 0 and a[0] <= a[1], "iv_ln domain")
    return (ln_bounds(a[0], terms)[0], ln_bounds(a[1], terms)[1])


def log10_bounds(x, terms=24):
    return iv_div(ln_bounds(x, terms), ln_bounds(10, terms))


def iv_log10(a, terms=24):
    return iv_div(iv_ln(a, terms), ln_bounds(10, terms))


def exp_bounds(x, terms=18):
    x = F(x)
    require(-F(1, 2) <= x <= F(1, 2), "exp_bounds small-x domain [-1/2, 1/2]")
    if x >= 0:
        s = F(0)
        fact = 1
        for k in range(terms):
            if k > 0:
                fact *= k
            s += (x ** k) / fact
        fact *= terms
        rem = (x ** terms) / (fact * (1 - x / (terms + 1)))
        return (s, s + rem)
    # x < 0: alternating series
    s = F(0)
    fact = 1
    for k in range(terms):
        if k > 0:
            fact *= k
        s += (x ** k) / fact
    fact *= terms
    nxt = ((-x) ** terms) / fact
    return (s, s + nxt) if terms % 2 == 0 else (s - nxt, s)


# ---------------------------------------------------------------------------
# Exact orbifold group Gamma & lattice helpers (zero bare asserts)
# ---------------------------------------------------------------------------
def group_from_inputs(p1=None):
    if p1 is None:
        p1 = load_p1_inputs()
    gens = p1["orbifold_generators"]
    identity = (tuple([1] * N), tuple([0] * N))
    group = [identity]
    for label in ("alpha", "beta", "gamma"):
        signs = tuple(int(v) for v in gens[label]["signs"])
        shifts = tuple(int(q_from(s) * 8) for s in gens[label]["shifts_mod1"])
        require(len(signs) == N and len(shifts) == N, f"generator {label} length")
        group += [
            (
                tuple(s * t for s, t in zip(signs, old_s)),
                tuple((s * d + e) % 8 for s, d, e in zip(signs, old_d, shifts)),
            )
            for old_s, old_d in group
        ]
    require(len(group) == 8 and len(set(group)) == 8, "Gamma must have exact order 8")
    return group


def image(plane, g):
    return tuple(FREE if v == FREE else (s * v + d) % 8 for v, s, d in zip(plane, *g))


def singular_orbits(group):
    axes = []
    for mask in (1, 2, 4):
        signs, offsets = group[mask]
        normal = tuple(i for i in ALL if signs[i] < 0)
        tangent = tuple(i for i in ALL if signs[i] > 0)
        centers = {
            tuple(
                FREE if i in tangent else offsets[i] // 2 + 4 * bits[normal.index(i)]
                for i in ALL
            )
            for bits in product(range(2), repeat=4)
        }
        while centers:
            axis = min(centers)
            orbit = {image(axis, g) for g in group}
            require(len(orbit) == 4, f"singular orbit size must be 4, got {len(orbit)}")
            centers -= orbit
            axes.append((mask, axis, normal, tangent))
    require(len(axes) == 12, "expected exactly 12 quotient singular tubes")
    return axes


def bulk_triples(group):
    tris = [a for a in combinations(ALL, 3) if all(prod(s[i] for i in a) == 1 for s, _ in group)]
    require(len(tris) == 7, "expected 7 invariant bulk 3-forms")
    return tris


def bezout(a, b):
    u, v, p, q = 1, 0, 0, 1
    while b:
        k = a // b
        a, b = b, a - k * b
        u, p = p, u - k * p
        v, q = q, v - k * q
    return (a, u, v) if a > 0 else (-a, -u, -v)


def row_basis(rows):
    basis = [[8 * int(i == j) for j in range(DIM)] for i in range(DIM)]
    for item in sorted(rows):
        vec = list(item)
        for i in range(DIM):
            v = vec[i]
            if not v:
                continue
            row = basis[i]
            g, u, z = bezout(row[i], v)
            if row[i] == g:
                vec = [x - (v // g) * y for x, y in zip(vec, row)]
            else:
                new = [u * y + z * x for x, y in zip(vec, row)]
                vec = [(row[i] // g) * x - (v // g) * y for x, y in zip(vec, row)]
                basis[i] = new
        for i in reversed(range(DIM)):
            row = basis[i]
            for j in range(i + 1, DIM):
                if row[j] < 0 or row[j] >= basis[j][j]:
                    k = row[j] // basis[j][j]
                    for c in range(j, DIM):
                        row[c] -= k * basis[j][c]
    return basis


def integral_pairing(z3, z4):
    return 8 * sum(a * b for a, b in zip(z3[:7], z4[:7])) + 2 * sum(a * b for a, b in zip(z3[7:], z4[7:]))


# ---------------------------------------------------------------------------
# Paper 1 -> Paper 2 exact rational corollaries (A_pt, Vol(M_7, g_1), B)
# ---------------------------------------------------------------------------
def verify_paper1_corollaries(p1=None):
    if p1 is None:
        p1 = load_p1_inputs()
    sc = p1["geometry_scales"]
    wit = p1["paper1_witness"]
    mc = p1["paper1_metric_caps"]
    p2c = p1["paper2_chosen_caps"]

    a = q_from(sc["a"])
    b = q_from(sc["b"])
    s_ch = q_from(sc["s_chord"])
    require(a == F(1, 250) and b == F(1, 20) and s_ch == F(1, 10000), "geometry scales")

    # 1. Verify k_g (Paper 1 Cert 2.6) < k_0 (conservative exterior cap used in Paper 2)
    #    and strict k_0^7 > k_g^9 so k_0^7 dominates both exterior volume (k_g^7) and Dirichlet-energy (k_g^9) ratios
    k_g = q_from(mc["k_g_cert26"])
    k_0 = q_from(p2c["k_0_conservative"])
    require(k_g < k_0, "Paper 1 Certificate 2.6 k_g must be strictly below conservative k_0")
    require((k_0 ** 7) > (k_g ** 9), "k_0^7 must strictly dominate exterior Dirichlet distortion k_g^9")

    # 2. Verify Paper 1 contraction at r_theorem1 AND repricing at r_star = 731/500000
    W = q_from(wit["W_exact"])
    W_pt = q_from(wit["W_pt_24"])
    D0 = q_from(wit["D0"])
    K_inf = q_from(wit["K_inf"])
    K_half = q_from(wit["K_half"])
    K = K_inf + K_half
    kappa = q_from(wit["kappa"])
    kappa_local_pt = q_from(wit["kappa_local_pt"])
    kappa_holder_local = q_from(wit["kappa_holder_local"])
    kappa_pt = q_from(wit["kappa_pt"])
    kappa_pt_tot = kappa_local_pt + kappa_pt
    require(kappa_holder_local < kappa_pt_tot, "local Holder coeff strictly below total pointwise coeff")
    beta = q_from(wit["beta"])
    a0 = q_from(wit["a0"])
    b0 = q_from(wit["b0"])
    r = q_from(wit["r_theorem1"])
    r_star = q_from(p2c["r_star_repriced"])
    A_cap = q_from(p2c["A_global_pointwise_cap"])

    L = W + K * D0
    # Theorem 1.1 gate at r
    require(r + s_ch * beta <= F(1, 100), "Paper 1 radius domain gate")
    f_r = L + kappa * (a0 + b0 * r) * r * r / 2
    slope_r = kappa * (a0 + b0 * r) * r
    require(f_r < r and slope_r < 1, "Paper 1 contraction at r")

    # Repriced contraction at r_star = 731/500000
    require(r_star < r, "r_star < r")
    f_rs = L + kappa * (a0 + b0 * r_star) * r_star * r_star / 2
    slope_rs = kappa * (a0 + b0 * r_star) * r_star
    require(f_rs < r_star and slope_rs < 1, "Repriced Paper 1 contraction at r_star")
    # Global pointwise bound at unique fixed point w* in B_{r_star} <= B_r,
    # including Paper 1's Step 6 local point/singlet term kappa_local_pt = 1.400300160001
    A_pt_strict = W_pt + K_inf * D0 + kappa_pt_tot * (a0 + b0 * r_star) * r_star * r_star / 2
    A_pt_cons = W + K_inf * D0 + kappa_pt_tot * (a0 + b0 * r_star) * r_star * r_star / 2
    require(A_pt_strict < A_pt_cons <= A_cap, "Global pointwise bound A_pt <= A_cap")

    # 3. Exact Vol(M_7, g_1) enclosure from Paper 1 Cor 3.3(b), k_0, and Hitchin second variation
    pi_iv = pi_bounds()
    V0_lo = (F(1, 8) - 3 * pi_iv[1] * pi_iv[1] * (a ** 4)) / (k_0 ** 7)
    V0_hi = q_from(mc["V_quot_g0_upper_cor33"])
    require(V0_lo < V0_hi, "background volume ordering")
    # s_r = -ln(1 - r)
    s_r_iv = (-ln_1_plus_x_bounds(-r)[1], -ln_1_plus_x_bounds(-r)[0])
    sq31_iv = sqrt_bounds(31)
    v0_hi = s_r_iv[1] * sq31_iv[1] / 3
    ev0_hi = exp_bounds(v0_hi)[1]
    V1_lo = V0_lo * (1 - F(2, 9) * ev0_hi * r * r)
    V1_hi = V0_hi * (1 + F(1, 6) * ev0_hi * r * r)
    V1_pub = (F(12497603087300, 10**14), F(12500199340410, 10**14))
    require(V1_pub[0] < V1_lo and V1_hi < V1_pub[1], "Vol(M_7, g_1) strictly inside published enclosure")

    # 4. Exact global Loewner 3-form/4-form metric-equivalence factors B_r and B_A:
    #    B = B_bg(g_0 <-> D) * exp(s * sqrt(31)/3), where B_bg = 1.000603383 is imported from AXION43.json
    ax43 = load_cert("AXION43.json")
    B_bg = q_from(ax43["metric"]["bulk_background_factor_upper"])
    require(B_bg == F(1000603383, 10**9), f"unexpected AXION43 bulk_background_factor_upper: {B_bg}")
    B_r_path_hi = exp_bounds(v0_hi)[1]
    B_r_tot_hi = B_bg * B_r_path_hi
    require(B_r_tot_hi < F(1003533, 10**6), f"B_bg * exp(s_r sqrt(31)/3) = {ceil_dec(B_r_tot_hi, 9)} >= 1.003533")
    s_A_hi = -ln_1_plus_x_bounds(-A_cap)[0]
    B_A_path_hi = exp_bounds(s_A_hi * sq31_iv[1] / 3)[1]
    B_A_tot_hi = B_bg * B_A_path_hi
    require(B_A_tot_hi < F(1002779784, 10**9), f"B_bg * exp(s_A sqrt(31)/3) = {ceil_dec(B_A_tot_hi, 12)} >= 1.002779784")

    return {
        "a": a, "b": b, "r": r, "r_star": r_star,
        "A_pt_strict": A_pt_strict, "A_pt_cons": A_pt_cons, "A_cap": A_cap,
        "kappa_pt_tot": kappa_pt_tot,
        "k_g": k_g, "k_0": k_0, "B_bg": B_bg,
        "V1_exact_iv": (V1_lo, V1_hi), "V1_iv": V1_pub,
        "B_r": F(1003533, 10**6), "B_A": F(1002779784, 10**9),
        "pi_iv": pi_iv,
        "MP_GeV_iv": (q_from(p1["physical_benchmarks"]["M_P_GeV_lo"]), q_from(p1["physical_benchmarks"]["M_P_GeV_hi"])),
        "t_P_red_s_iv": (q_from(p1["physical_benchmarks"]["t_P_red_s_lo"]), q_from(p1["physical_benchmarks"]["t_P_red_s_hi"])),
    }


if __name__ == "__main__":
    res = verify_paper1_corollaries()
    print("CORE_MATH_UNIT_CHECK=PASS")
    print(f"  k_g={floor_dec(res['k_g'],12)} < k_0={floor_dec(res['k_0'],12)}")
    print(f"  A_pt_strict={ceil_dec(res['A_pt_strict'],16)} < A_pt_cons={ceil_dec(res['A_pt_cons'],16)} <= A_cap={floor_dec(res['A_cap'],14)}")
    print(f"  Vol(M_7,g_1) exact={fmt_iv(res['V1_exact_iv'],14)} subset {fmt_iv(res['V1_iv'],14)}")
