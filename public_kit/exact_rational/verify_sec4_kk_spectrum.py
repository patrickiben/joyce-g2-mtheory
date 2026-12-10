"""Standalone Tier 1 exact-rational verifier for Paper 2 v6 Section 4:
Massless 4D N=1 spectrum, dim H^2(M_7, R)^{G_sym} = 0/12 character proof,
bolt S^2 area & classical W-boson upper-bound mass, 12-tube parity comass
lower bound on nonzero exceptional electric charges, and complete continuum
two-sided enclosure of the isolated 4-mode spin-2 KK graviton cluster on g_1
(Theorem 4.1 and Lemmas 4.2-4.5).

Pure standard library (zero floats, zero bare asserts, zero external paths).
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import factorial

import core_math as cm
from core_math import require


def check_kk_gap(lam4_hi, lam5_lo):
    """Verify strict spectral separation lambda_5(g_1) > lambda_4(g_1)."""
    gap = lam5_lo - lam4_hi
    if gap <= 0:
        require(False, f"KK spectral gap collapsed: lam5_lo={cm.floor_dec(lam5_lo, 6)} <= lam4_hi={cm.ceil_dec(lam4_hi, 6)}")
    return gap


def run_verify(p1=None):
    if p1 is None:
        p1 = cm.load_p1_inputs()
    cor = cm.verify_paper1_corollaries(p1)
    group = cm.group_from_inputs(p1)
    axes = cm.singular_orbits(group)

    # 1. Exact dim H^2(M_7, R)^{G_sym} = 0/12 + explicit 12 nontrivial 1D characters
    # Convert group and axes to mod-4 (1/4-period) units for clean half-translation shifts (+2 mod 4)
    grp4 = [(s, tuple(d // 4 for d in shifts)) for s, shifts in group]  # t in {0, 1} (half-shifts)
    axes4 = []
    for mask, ax, norm, tang in axes:
        rep4 = tuple(-1 if v == -1 else v // 2 for v in ax)
        axes4.append((mask, rep4, norm, tang))

    projected_h2 = {}
    for t_idx, (mask, rep, norm, tang) in enumerate(axes4):
        for sg, tg in grp4:
            lift = tuple(-1 if rep[i] == -1 else (sg[i] * rep[i] + 2 * tg[i]) % 4 for i in range(7))
            ori = sg[norm[0]] * sg[norm[1]]
            require(ori == sg[norm[2]] * sg[norm[3]], "consistent EH bolt orientation")
            key = (mask, lift)
            require(key not in projected_h2 or projected_h2[key] == (t_idx, ori), "H^2 action")
            projected_h2[key] = (t_idx, ori)

    tr_sum = 0
    for h in range(128):
        for t_idx, (mask, rep, norm, tang) in enumerate(axes4):
            shifted = tuple(-1 if rep[i] == -1 else (rep[i] + 2 * ((h >> i) & 1)) % 4 for i in range(7))
            tgt, ori = projected_h2[(mask, shifted)]
            if tgt == t_idx:
                tr_sum += ori
    require(tr_sum == 0, f"dim H^2(M_7,R)^G_sym must be 0, got trace sum {tr_sum}")

    # 2. Bolt S^2 area & classical mass M_W (using repriced A_r3 <= A_cap = 0.00117001427520)
    a, b = cor["a"], cor["b"]
    r_val, A_cap, k0 = cor["r"], cor["A_cap"], cor["k_0"]
    pi_iv = cor["pi_iv"]
    pi2 = cm.iv_mul(pi_iv, pi_iv)
    V_iv = cor["V1_iv"]
    MP_GeV = cor["MP_GeV_iv"]
    sqrt_2V = cm.iv_sqrt((2 * V_iv[0], 2 * V_iv[1]))
    a32 = cm.iv_sqrt((a ** 3, a ** 3))

    s_core_hi = A_cap + A_cap * A_cap / (2 * (1 - A_cap))
    sq7_3_hi = cm.sqrt_bounds(7)[1] / 3
    exp_core2_hi = cm.exp_bounds(sq7_3_hi * s_core_hi)[1]
    area_bolt_g0 = cm.iv_mul(pi_iv, (a * a, a * a))
    area_bolt_g1 = (area_bolt_g0[0] / exp_core2_hi, area_bolt_g0[1] * exp_core2_hi)
    require(cm.fmt_sci_iv(area_bolt_g1, 6) == "[5.021361, 5.031741]e-05", f"Area_g1(E_t): {cm.fmt_sci_iv(area_bolt_g1, 6)}")
    MW_MP = cm.iv_div(cm.iv_mul((F(4), F(4)), cm.iv_mul(pi2, cm.iv_mul(a32, area_bolt_g1))), sqrt_2V)
    MW_GeV = cm.iv_mul(MW_MP, MP_GeV)
    require(cm.fmt_sci_iv(MW_GeV, 6) == "[2.442607, 2.447962]e+12", f"M_W GeV: {cm.fmt_sci_iv(MW_GeV, 6)}")

    # 3. 12-tube parity comass lower bound on nonzero exceptional electric charges
    #    Smoothed Thom forms F_t = -d(h(R) sigma_3)/(4*pi), h(R) = a^2(R^{-2} - R^2/b^4)/(1 - q), q = (a/b)^4.
    q_ab4 = (a / b) ** 4
    s_r_iv = (-cm.ln_1_plus_x_bounds(-r_val)[1], -cm.ln_1_plus_x_bounds(-r_val)[0])
    x_2pl_hi = s_r_iv[1] * sq7_3_hi
    k_2pl_lo = cm.exp_bounds(-x_2pl_hi)[0]
    frac_q = (1 - q_ab4) / (1 + q_ab4)
    # m_cl * L >= xi^3 / (4 * pi * a) * k_2pl * (1-q)/(1+q)
    mcl_coeff_lo = (F(1) / (4 * pi_iv[1] * a)) * k_2pl_lo * frac_q
    require(mcl_coeff_lo > F(198651276, 10**7), f"m_cl*L / xi^3 coeff: {cm.floor_dec(mcl_coeff_lo, 8)}")
    mcl_xi23_lo = mcl_coeff_lo * (23 ** 3)
    require(mcl_xi23_lo > 241699, f"m_cl*L at xi=23: {cm.floor_dec(mcl_xi23_lo, 6)}")

    # 4. Lemma 4.2: Exhaustive flat-orbifold spectrum on T^7/Gamma (|k|^2 = 1..4)
    shells = {}
    ground_modes = []
    for m in range(1, 5):
        ks = [k for k in product(range(-2, 3), repeat=7) if sum(x * x for x in k) == m]
        tot = 0
        for s, t in grp4:
            for k in ks:
                if all(s[i] * k[i] == k[i] for i in range(7)):
                    phase = sum(k[i] * t[i] for i in range(7)) % 2
                    tot += -1 if phase else 1
        require(tot % 8 == 0, "character projection integer")
        shells[m] = (len(ks), tot // 8)
        if m == 1:
            seen = set()
            for k in ks:
                if k in seen:
                    continue
                orbit = {}
                for s, t in grp4:
                    sk = tuple(s[i] * k[i] for i in range(7))
                    ph = -1 if (sum(k[i] * t[i] for i in range(7)) % 2) else 1
                    orbit[sk] = orbit.get(sk, 0) + ph
                for sk in orbit:
                    seen.add(sk)
                nz = sorted(sk for sk, v in orbit.items() if v != 0)
                if nz:
                    ground_modes.append(nz)
    require(shells == {1: (14, 4), 2: (84, 13), 3: (280, 38), 4: (574, 77)}, f"flat shells: {shells}")
    expected_ground = [[tuple(-1 if j == i else 0 for j in range(7)), tuple(1 if j == i else 0 for j in range(7))] for i in range(4)]
    require(sorted(ground_modes) == sorted(expected_ground), "m=1 modes != cos(2pi x_1..4)")

    norm_counts = {}
    for i in range(4):
        c_n = 0
        for _, rep, norm, _ in axes4:
            if i in norm:
                c_n += 1
                require(rep[i] in (0, 2), f"x_{i+1} center not in {{0, 1/2}}")
        norm_counts[i + 1] = c_n
    require(norm_counts == {1: 4, 2: 4, 3: 8, 4: 4}, f"normal tube counts: {norm_counts}")

    # 5. Lemma 4.3: Sherman-Morrison Courant-Fischer transfer C_CF = exp((sqrt(19)+sqrt(7))s/3)
    sq7 = cm.sqrt_bounds(7)
    sq19 = cm.sqrt_bounds(19)
    exp_arg_hi = (sq19[1] + sq7[1]) * s_r_iv[1] / 3
    C_CF = cm.exp_bounds(exp_arg_hi)
    C_CF_lo = cm.exp_bounds((sq19[0] + sq7[0]) * s_r_iv[0] / 3)[0]
    C_CF_iv = (C_CF_lo, C_CF[1])
    require(cm.fmt_iv(C_CF_iv, 6) == "[1.003683, 1.003684]", f"C_CF: {cm.fmt_iv(C_CF_iv, 6)}")

    # 6. Lemma 4.4: Bolt-canceling radial diffeomorphism + Tonelli-Hardy lower bounds
    c_ext = F(3, 25)
    c_u = F(3, 40)
    k0_7 = k0 ** 7
    eps2 = (a / b) ** 2
    beta = F(1) - eps2
    gamma_dir = F(1) / beta
    require(gamma_dir == F(625, 621) and gamma_dir > k0_7, "gamma_dir = 625/621 > k0^7")
    r_star_sq = (b * b) / (F(2) - eps2)
    a2, b2 = a * a, b * b
    A_coef = F(1) / (beta * beta) - F(1)
    W_tot = (a2 / (2 * beta * beta)) * (r_star_sq - a2) - (A_coef / 4) * (r_star_sq * r_star_sq - a2 * a2)
    require(W_tot > 0, "W_tot > 0")
    alpha_sh = (4 * W_tot) / (c_ext ** 4 - b ** 4)

    ln_c1 = cm.ln_bounds((r_star_sq + a2) / (2 * a2))
    I_core1 = cm.iv_sub(
        cm.iv_mul((a2 / (4 * beta * beta), a2 / (4 * beta * beta)), ln_c1),
        ((A_coef / 8) * (r_star_sq - a2), (A_coef / 8) * (r_star_sq - a2)),
    )
    ln_c2 = cm.ln_bounds(((b2 - a2) * (r_star_sq + a2)) / ((b2 + a2) * (r_star_sq - a2)))
    I_core2 = cm.iv_mul((W_tot / (4 * a2), W_tot / (4 * a2)), ln_c2)
    I_sh_q = W_tot * (c_ext * c_ext - b2) / (2 * b2 * (c_ext * c_ext + b2))
    I_tot = cm.iv_add(cm.iv_add(I_core1, I_core2), (I_sh_q, I_sh_q))
    require(I_core1[0] > 0 and I_core2[0] > 0 and I_sh_q > 0, "Hardy pieces positive")

    lower = {}
    for lbl, mult_pi2, delta_q in (("lam_1", 4, F(241, 100)), ("lam_5", 8, F(341, 100)), ("lam_18", 12, F(418, 100))):
        lam_fl = (mult_pi2 * pi2[0], mult_pi2 * pi2[1])
        num1 = gamma_dir * (k0_7 + (F(1) + delta_q) * alpha_sh)
        term1 = cm.iv_div((num1, num1), lam_fl)
        fac2 = (F(1) + F(1) / delta_q) * k0_7
        term2 = (fac2 * I_tot[0], fac2 * I_tot[1])
        lam0_lo = F(1) / cm.iv_add(term1, term2)[1]
        lam1_lo = lam0_lo / C_CF_iv[1]
        lower[lbl] = (lam0_lo, lam1_lo)

    # 7. Lemma 4.5: H-orthogonal inv_R6 Rayleigh-Ritz upper bounds
    pi6 = cm.iv_pow_int(pi_iv, 6)
    b_m6 = b ** (-6)
    D_r6 = b_m6 - (c_u ** (-6))
    ln_cu_b = cm.ln_bounds(c_u / b)
    r6_int = cm.iv_add((F(2) / D_r6, F(2) / D_r6), cm.iv_mul((24 * b_m6 / (D_r6 * D_r6), 24 * b_m6 / (D_r6 * D_r6)), ln_cu_b))
    exc_1tube = cm.iv_mul(cm.iv_div(pi6, (F(2), F(2))), r6_int)

    upper = {}
    for lbl, n_norm in (("lam_1_to_3", 4), ("lam_4", 8)):
        dir_flat_hi = cm.iv_add(cm.iv_div(pi2, (F(4), F(4))), (n_norm * exc_1tube[0], n_norm * exc_1tube[1]))[1]
        dir_g0_hi = k0_7 * dir_flat_hi
        l2_flat_lo = F(1, 16) - F(12 + n_norm, 8) * (a ** 4) * pi2[1]
        require(l2_flat_lo > 0, "L2 denom positive")
        lam0_hi = dir_g0_hi / (l2_flat_lo / k0_7)
        lam1_hi = lam0_hi * C_CF_iv[1]
        upper[lbl] = (lam0_hi, lam1_hi)

    lam13_g0 = (lower["lam_1"][0], upper["lam_1_to_3"][0])
    lam4_g0 = (lower["lam_1"][0], upper["lam_4"][0])
    lam13_g1 = (lower["lam_1"][1], upper["lam_1_to_3"][1])
    lam4_g1 = (lower["lam_1"][1], upper["lam_4"][1])
    lam5_g1_lo = lower["lam_5"][1]
    lam18_g1_lo = lower["lam_18"][1]
    gap_g1_lo = check_kk_gap(lam4_g1[1], lam5_g1_lo)
    ratio_54_lo = lam5_g1_lo / lam4_g1[1]
    m54_lo = cm.sqrt_bounds(ratio_54_lo)[0]

    require(cm.fmt_iv(lam13_g0, 6) == "[39.173368, 39.500195]", f"lam1..3(g0): {cm.fmt_iv(lam13_g0, 6)}")
    require(cm.fmt_iv(lam4_g0, 6) == "[39.173368, 39.506874]", f"lam4(g0): {cm.fmt_iv(lam4_g0, 6)}")
    require(cm.fmt_iv(lam13_g1, 6) == "[39.029584, 39.645714]", f"lam1..3(g1): {cm.fmt_iv(lam13_g1, 6)}")
    require(cm.fmt_iv(lam4_g1, 6) == "[39.029584, 39.652417]", f"lam4(g1): {cm.fmt_iv(lam4_g1, 6)}")
    require(cm.floor_dec(lam5_g1_lo, 6) == "77.999236", f"lam5(g1): {cm.floor_dec(lam5_g1_lo, 6)}")
    require(cm.floor_dec(lam18_g1_lo, 6) == "116.914430", f"lam18(g1): {cm.floor_dec(lam18_g1_lo, 6)}")
    require(cm.floor_dec(gap_g1_lo, 6) == "38.346819", f"gap: {cm.floor_dec(gap_g1_lo, 6)}")
    require(cm.floor_dec(ratio_54_lo, 6) == "1.967073", f"ratio54: {cm.floor_dec(ratio_54_lo, 6)}")
    require(cm.floor_dec(m54_lo, 6) == "1.402524", f"m5/m4: {cm.floor_dec(m54_lo, 6)}")

    m1_ratio = cm.iv_div(cm.iv_sqrt(lam13_g1), (2 * pi_iv[0], 2 * pi_iv[1]))
    two_pi_5 = cm.iv_pow_int((2 * pi_iv[0], 2 * pi_iv[1]), 5)
    a_9_2 = cm.iv_sqrt((a ** 9, a ** 9))
    mkk_canon_mp = cm.iv_div(cm.iv_mul(two_pi_5, a_9_2), sqrt_2V)
    m_grav1_mp = cm.iv_mul(mkk_canon_mp, m1_ratio)
    m_grav1_gev = cm.iv_mul(m_grav1_mp, MP_GeV)
    require(cm.fmt_iv(m1_ratio, 6) == "[0.994299, 1.002117]", f"m1/(2pi/L): {cm.fmt_iv(m1_ratio, 6)}")
    require(cm.fmt_sci_iv(m_grav1_mp, 6) == "[3.152919, 3.178039]e-07", f"m1/MP: {cm.fmt_sci_iv(m_grav1_mp, 6)}")
    require(cm.fmt_sci_iv(m_grav1_gev, 6) == "[7.678368, 7.739701]e+11", f"m1 GeV: {cm.fmt_sci_iv(m_grav1_gev, 6)}")

    print("SEC4_KK_SPECTRUM_VERIFIER=PASS")
    print(f"  H2_GSYM_INV_DIM=0/12 AREA_BOLT_G1={cm.fmt_sci_iv(area_bolt_g1,6)} M_W={cm.fmt_sci_iv(MW_GeV,6)} GeV*xi^(-3/2)")
    print(f"  PARITY_COMASS_LOWER_BOUND: m_cl*L > {cm.floor_dec(mcl_coeff_lo,7)}*xi^3 (> {int(mcl_xi23_lo)} at xi=23)")
    print(f"  FLAT_SHELLS_1_TO_4={[shells[m][1] for m in range(1,5)]} C_CF={cm.fmt_iv(C_CF_iv,6)}")
    print(f"  G1_KK_CLUSTER: lam1..3={cm.fmt_iv(lam13_g1,6)} lam4={cm.fmt_iv(lam4_g1,6)} lam5>={cm.floor_dec(lam5_g1_lo,6)} lam18>={cm.floor_dec(lam18_g1_lo,6)}")
    print(f"  G1_KK_MASS: m1/(2pi/L)={cm.fmt_iv(m1_ratio,6)} m1/MP={cm.fmt_sci_iv(m_grav1_mp,6)} m1={cm.fmt_sci_iv(m_grav1_gev,6)} GeV*xi^(-9/2)")
    return {
        "MW_MP": MW_MP, "area_bolt_g1": area_bolt_g1, "mkk_canon_mp": mkk_canon_mp,
        "lam13_g0": lam13_g0, "lam4_g0": lam4_g0, "lam13_g1": lam13_g1, "lam4_g1": lam4_g1,
        "lam5_g1_lo": lam5_g1_lo, "lam18_g1_lo": lam18_g1_lo, "gap_g1_lo": gap_g1_lo,
        "m1_ratio": m1_ratio, "m_grav1_mp": m_grav1_mp, "m_grav1_gev": m_grav1_gev,
    }


if __name__ == "__main__":
    run_verify()
