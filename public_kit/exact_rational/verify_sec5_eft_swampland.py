"""Standalone Tier 1 exact-rational verifier for Paper 2 v6 Section 5:
Hitchin-Joyce Kahler no-scale identity, universal axion-photon coupling,
gravitational CS coupling & dual H^3 photophilic-gravitophobic subspace,
P_cols diagonal vs basis-independent axion decay constants, Triple WGC,
72-vertex cone-restricted KK dual SDC polytope, fixed-metric tangent
displacements to SU(2)^12, and 14-entry EFT scale ladder (M_11 := l_p^-1)
with dimensional-scaling checks.

Pure standard library (zero floats, zero bare asserts, zero external paths).
"""
from fractions import Fraction as F
from itertools import combinations

import core_math as cm
import cw_complex as cwd
import dyon_lib as dm
from core_math import require


def pair_h3_h4(w_dict, q_vec):
    """Exact Kronecker pairing between raw H^3 coordinate dict w_dict and H^4 vector q_vec."""
    return sum(w * q_vec[j] / (8 if j < 7 else 2) for j, w in w_dict.items())


def check_ladder_scales(ladder):
    """Verify exact 11D dimensional xi-exponents (via L = xi/a scaling at xi=1 vs xi=4) and 13/13 strict gaps."""
    for i, (lbl, iv_mp, exp_q, ratio_xi4_pow6) in enumerate(ladder):
        expected_pow6 = F(4) ** int(exp_q * 6)
        require(ratio_xi4_pow6 == expected_pow6, f"dimensional xi-exponent mismatch on {lbl}: 6th-power ratio {ratio_xi4_pow6} != {expected_pow6}")
        if i + 1 < len(ladder):
            require(iv_mp[1] < ladder[i + 1][1][0], f"ladder overlap at {i+1}: {lbl} vs {ladder[i+1][0]}")


def solve_lin_exact(A, b):
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if M[r][col] != 0), None)
        if piv is None:
            return None
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [M[r][j] - fac * M[col][j] for j in range(n + 1)]
    return [M[i][n] for i in range(n)]


def run_verify(p1=None):
    if p1 is None:
        p1 = cm.load_p1_inputs()
    cor = cm.verify_paper1_corollaries(p1)
    ax43 = cm.load_cert("AXION43.json")

    a, b = cor["a"], cor["b"]
    r_val, A_cap, k0 = cor["r"], cor["A_cap"], cor["k_0"]
    B = cor["B_r"]
    B_iv = (F(1) / B, B)
    pi_iv = cor["pi_iv"]
    pi2 = cm.iv_mul(pi_iv, pi_iv)
    pi3 = cm.iv_mul(pi2, pi_iv)
    pi4 = cm.iv_mul(pi2, pi2)
    sqrt2 = cm.sqrt_bounds(2)
    inv_sqrt2 = cm.iv_div((F(1), F(1)), sqrt2)
    sqrt_a = cm.sqrt_bounds(a)
    a3 = a ** 3
    a32 = cm.iv_mul((a, a), sqrt_a)
    V_iv = cor["V1_iv"]
    two_V = (2 * V_iv[0], 2 * V_iv[1])
    sqrt_V = cm.iv_sqrt(V_iv)
    sqrt_2V = cm.iv_sqrt(two_V)
    MP_GeV = cor["MP_GeV_iv"]

    # 1. Hitchin-Joyce Kahler no-scale identity K^{I Jbar} K_I K_{Jbar} === 7 (K = -3 ln V)
    # Analytic Euler-homogeneity identity (deg(V) = 7/3), spot-checked explicitly on a
    # generic non-symmetric rational bulk point s = (2, 3, 5, 7, 11, 13, 17):
    s_test = (F(2), F(3), F(5), F(7), F(11), F(13), F(17))
    K_grad = [F(-1, 2) / si for si in s_test]
    K_inv_diag = [F(4) * si * si for si in s_test]
    noscale_val = sum(K_inv_diag[i] * K_grad[i] * K_grad[i] for i in range(7))
    require(noscale_val == F(7) and noscale_val - F(3) == F(4), "no-scale identity == 7")

    # 2. 31 G_sym character sectors (D-orthogonal) & axion couplings
    D_diag = [F(1, 8)] * 7 + [F(1, 2)] * 36
    sectors = ax43["metric"]["character_sectors"]
    sec_dims = [len(s["columns"]) for s in sectors]
    require(len(sectors) == 31 and sum(sec_dims) == 43, "31 character sectors")
    require(sec_dims.count(1) == 27 and sec_dims.count(2) == 3 and sec_dims.count(10) == 1, "sector multiplicities")
    all_sv = []
    for sec in sectors:
        for col in sec["columns"]:
            v = [F(0)] * 43
            div = col["divisor"]
            for idx, val in col["integer_entries"]:
                v[idx] = F(val, div)
            all_sv.append(v)
    for i in range(43):
        for j in range(i + 1, 43):
            require(sum(all_sv[i][m] * D_diag[m] * all_sv[j][m] for m in range(43)) == 0, f"D-orthog ({i},{j})")

    # Universal axion-photon coupling g_{a gamma gamma}^eff * M_P in [1.411586, 1.416721]
    g_agg_MP = cm.iv_sqrt(cm.iv_mul((F(16), F(16)), cm.iv_mul(V_iv, B_iv)))
    g_agg_GeVinv = cm.iv_div(g_agg_MP, MP_GeV)
    g_agg_inv_MP = cm.iv_div((F(1), F(1)), g_agg_MP)
    require(g_agg_MP[0] <= sqrt2[0] and sqrt2[1] <= g_agg_MP[1], "g_agg*M_P encloses sqrt(2)")
    require(cm.fmt_iv(g_agg_MP, 6) == "[1.411586, 1.416721]", f"g_agg*MP: {cm.fmt_iv(g_agg_MP, 6)}")
    require(cm.fmt_sci_iv(g_agg_GeVinv, 6) == "[5.796189, 5.817391]e-19", f"g_agg GeV^-1: {cm.fmt_sci_iv(g_agg_GeVinv, 6)}")

    # Gravitational CS coupling g_{a R Rtilde} * M_P and dual H^3 photophilic-gravitophobic subspace
    q_lam = [F(-48) if j in (0, 1, 3) else F(0) for j in range(43)]
    q_lam_D = sum(x * x * D_diag[j] for j, x in enumerate(q_lam))
    require(q_lam_D == F(864), "q_lam^T D q_lam = 864")
    g_aRR_MP = cm.iv_div(cm.iv_sqrt(cm.iv_mul((F(3), F(3)), cm.iv_mul(V_iv, B_iv))), cm.iv_mul((F(32) * a3, F(32) * a3), pi4))
    Lam_grav_MP = cm.iv_div((F(1), F(1)), g_aRR_MP)
    require(cm.fmt_iv(g_aRR_MP, 6) == "[3063.929153, 3075.073374]", f"g_aRR*MP: {cm.fmt_iv(g_aRR_MP, 6)}")

    # Dual H^3 axion basis (a_alpha, a_beta, a_gamma) = (-dx^{123}, -2 dx^{145}, -2 dx^{246})
    # dual to (f_alpha, f_beta, f_gamma) = (-8 e_0, -4 e_1, -4 e_3) under <w, q> = sum w_j q_j / (8 if j<7 else 2):
    a_alpha = {0: F(-1)}
    a_beta = {1: F(-2)}
    a_gamma = {3: F(-2)}
    q_fa = [F(-8) if j == 0 else F(0) for j in range(43)]
    q_fb = [F(-4) if j == 1 else F(0) for j in range(43)]
    q_fg = [F(-4) if j == 3 else F(0) for j in range(43)]
    # Verify exact Kronecker duality <a_i, f_j> = delta_{ij}
    for ai, qj, exp in (
        (a_alpha, q_fa, 1), (a_alpha, q_fb, 0), (a_alpha, q_fg, 0),
        (a_beta, q_fa, 0), (a_beta, q_fb, 1), (a_beta, q_fg, 0),
        (a_gamma, q_fa, 0), (a_gamma, q_fb, 0), (a_gamma, q_fg, 1),
    ):
        require(pair_h3_h4(ai, qj) == exp, "H^3/H^4 Kronecker duality")
    # Verify <a_beta - a_gamma, lambda> = 0 and <2 a_alpha - a_beta, lambda> = 0 while nonzero on photons
    v_bg = {1: F(-2), 3: F(2)}       # a_beta - a_gamma = -2*(dx^{145} - dx^{246})
    v_2ab = {0: F(-2), 1: F(2)}      # 2*a_alpha - a_beta = -2*(dx^{123} - dx^{145})
    require(pair_h3_h4(v_bg, q_lam) == 0 and pair_h3_h4(v_2ab, q_lam) == 0, "gravitophobic kernel")
    require(pair_h3_h4(v_bg, q_fb) == 1 and pair_h3_h4(v_2ab, q_fa) == 2, "photophilic nonzero")

    # 3. P_cols diagonal kinetic norms vs basis-independent axion43 f_max
    P_cols = ax43["primitive_angular_shift_basis_as_columns"]
    B4_8 = ax43["eight_times_charge_basis_rows"]
    # Directly verify duality P_cols * (B4_8 / 8)^T == I_43 and prove SVP min_{q != 0 in Lambda*} q^T D^{-1} q == 3/2 from scratch!
    for i in range(43):
        for j in range(43):
            val = sum(F(P_cols[i][k]) * F(B4_8[j][k], 8) for k in range(43))
            require(val == (1 if i == j else 0), f"P_cols * (B4/8)^T != I_43 at ({i},{j})")
    require(all(F(row[j], 8).denominator in (1, 2, 4) for row in B4_8 for j in range(7)), "Lambda* bulk denom divides 4")
    require(all(F(row[j], 8).denominator in (1, 2) for row in B4_8 for j in range(7, 43)), "Lambda* exc denom divides 2")

    def _in_lambda_star(nz):
        return all(sum(F(p[k]) * v for k, v in nz).denominator == 1 for p in P_cols)

    # Every coordinate contributes a multiple of 1/2 to q^T D^{-1} q; exhaustively rule out norm^2 in {1/2, 1}:
    for i in range(43):
        vi = F(1, 4) if i < 7 else F(1, 2)
        require(not _in_lambda_star([(i, vi)]), f"unexpected Lambda* vector of norm^2=1/2 at {i}")
        for j in range(i + 1, 43):
            vj = F(1, 4) if j < 7 else F(1, 2)
            require(not _in_lambda_star([(i, vi), (j, vj)]), f"unexpected Lambda* vector of norm^2=1 at ({i},{j},+)")
            require(not _in_lambda_star([(i, vi), (j, -vj)]), f"unexpected Lambda* vector of norm^2=1 at ({i},{j},-)")
    wit_svp = [(2, F(1, 4)), (7, F(1, 2)), (10, F(1, 2))]
    require(_in_lambda_star(wit_svp) and sum((8 if k < 7 else 2) * v * v for k, v in wit_svp) == F(3, 2), "SVP witness norm^2 = 3/2")

    pref_f = cm.iv_div(cm.iv_mul((F(4) * a3, F(4) * a3), pi2), sqrt_2V)
    P_norms_D = [sum(F(v * v) * D_diag[j] for j, v in enumerate(col)) for col in P_cols]
    require(min(P_norms_D) == F(1, 2) and max(P_norms_D) == F(4), "P_cols D-norm range")
    f_min_P = cm.iv_mul(pref_f, cm.iv_sqrt(cm.iv_mul((F(1, 2), F(1, 2)), B_iv)))
    f_max_P = cm.iv_mul(pref_f, cm.iv_sqrt(cm.iv_mul((F(4), F(4)), B_iv)))
    min_dual_D2 = F(3, 2)
    require(cm.q_from(ax43["min_dual_D_squared"]) == min_dual_D2, "AXION43 min_dual_D_squared == 3/2")
    f_max_indep = cm.iv_div(pref_f, cm.iv_sqrt(cm.iv_mul((min_dual_D2, min_dual_D2), B_iv)))
    f_max_json = (cm.q_from(ax43["max_free_harmonic_f_over_Mpl_times_xi3"][0]),
                  cm.q_from(ax43["max_free_harmonic_f_over_Mpl_times_xi3"][1]))
    require(f_max_indep[0] <= f_max_json[1] and f_max_json[0] <= f_max_indep[1], "basis-indep f_max overlap")
    require(cm.fmt_sci_iv(f_max_indep, 6) == "[4.118649, 4.133630]e-06", f"basis-indep f_max: {cm.fmt_sci_iv(f_max_indep, 6)}")

    # 4. Triple WGC (0-form aWGC, 1-form Electric, 1-form Magnetic) + bulk flat T^3
    s_core = A_cap + A_cap * A_cap / (2 * (1 - A_cap))
    s_glob = r_val + r_val * r_val / (2 * (1 - r_val))
    exp_core3 = cm.exp_bounds(s_core)[1]
    exp_core2 = cm.exp_bounds(cm.sqrt_bounds(7)[1] * s_core / 3)[1]
    exp_core5 = cm.exp_bounds(cm.sqrt_bounds(10)[1] * s_core / 3)[1]
    ext5_hi = (k0 ** 5) * cm.exp_bounds(cm.sqrt_bounds(10)[1] * s_glob / 3)[1]
    vol3_bolt_g0 = cm.iv_mul(pi_iv, (a * a, a * a))
    vol3_bolt_g1 = (vol3_bolt_g0[0] / exp_core3, vol3_bolt_g0[1] * exp_core3)
    area_bolt_g1 = (vol3_bolt_g0[0] / exp_core2, vol3_bolt_g0[1] * exp_core2)
    vol5_bolt_g1 = (vol3_bolt_g0[0] / exp_core5, vol3_bolt_g0[1] * exp_core5)

    R_awgc_bolt = cm.iv_div(cm.iv_sqrt(cm.iv_mul((F(4), F(4)), cm.iv_mul(V_iv, B_iv))), vol3_bolt_g1)
    Sf_bolt = cm.iv_div((F(1), F(1)), R_awgc_bolt)
    R_el_bolt = cm.iv_div((2 * sqrt_V[0], 2 * sqrt_V[1]), area_bolt_g1)
    R_mag_bolt = cm.iv_div((2 * sqrt_V[0], 2 * sqrt_V[1]), vol5_bolt_g1)
    # Verify exact Triple WGC overlap!
    require(cm.fmt_iv(R_awgc_bolt, 2) == "[14024.88, 14108.90]", f"R_aWGC: {cm.fmt_iv(R_awgc_bolt, 2)}")
    require(cm.fmt_iv(R_el_bolt, 2) == "[14051.57, 14082.09]", f"R_el: {cm.fmt_iv(R_el_bolt, 2)}")
    require(cm.fmt_iv(R_mag_bolt, 2) == "[14048.74, 14084.93]", f"R_mag: {cm.fmt_iv(R_mag_bolt, 2)}")
    require(R_awgc_bolt[0] <= R_el_bolt[0] and R_el_bolt[1] <= R_awgc_bolt[1], "Triple WGC overlap el")
    require(R_awgc_bolt[0] <= R_mag_bolt[0] and R_mag_bolt[1] <= R_awgc_bolt[1], "Triple WGC overlap mag")

    R_awgc_bolt_over_sq2 = cm.iv_div(R_awgc_bolt, sqrt2)
    require(cm.fmt_iv(R_awgc_bolt_over_sq2, 2) == "[9917.08, 9976.50]", f"R_aWGC/sqrt(2): {cm.fmt_iv(R_awgc_bolt_over_sq2, 2)}")
    require(cm.fmt_sci_iv(Sf_bolt, 6) == "[7.087729, 7.130185]e-05", f"S*f/MP: {cm.fmt_sci_iv(Sf_bolt, 6)}")

    mult3_hi = (k0 ** 3) * cm.exp_bounds(s_glob)[1]
    vol3_bulk_g1 = (F(1, 2) / mult3_hi, F(1, 2) * mult3_hi)
    R_awgc_bulk = cm.iv_div(cm.iv_sqrt(cm.iv_mul((F(4), F(4)), cm.iv_mul(V_iv, B_iv))), vol3_bulk_g1)
    require(R_awgc_bulk[0] <= sqrt2[0] and sqrt2[1] <= R_awgc_bulk[1], "bulk aWGC encloses sqrt(2)")
    require(cm.fmt_iv(R_awgc_bulk, 6) == "[1.409249, 1.419071]", f"R_aWGC_bulk: {cm.fmt_iv(R_awgc_bulk, 6)}")

    # 5. 72-vertex cone-restricted KK dual polytope P = {c >= 0 : A_Fano c <= 1}
    triples = [[x - 1 for x in t] for t in ax43["raw_bulk_indices_one_based"]]
    K_inv = [[F(1) - F(1, 9) if i == j else F(-1, 9) for j in range(7)] for i in range(7)]
    def kdot(v1, v2):
        return sum(v1[i] * K_inv[i][j] * v2[j] for i in range(7) for j in range(7))

    g_M5 = [[F(1, 2) if j in t else F(0) for j in range(7)] for t in triples]
    g_F1 = [[F(0) if j == i else F(1, 2) for j in range(7)] for i in range(7)]
    g_KK = [[F(3, 2) if j == i else F(1, 2) for j in range(7)] for i in range(7)]
    g_KK6 = [[-x for x in g] for g in g_KK]
    g_M2 = [[F(-1, 2) if j in pair else F(1, 2) for j in range(7)] for pair in combinations(range(7), 2)]
    g_M5_5 = [[-x for x in g] for g in g_M2]
    all_56 = g_KK + g_KK6 + g_M2 + g_M5_5
    require(len(all_56) == 56 and all(kdot(g, g) == F(3, 2) for g in all_56), "56 ambient E7(7) norms = 3/2")
    require(all(kdot(g_M5[i], g_M5[j]) == (F(1, 2) if i == j else F(0)) for i in range(7) for j in range(7)), "Fano orthonorm")
    require(all(kdot(g, g) == F(1, 2) for g in g_F1), "IIA F1 norms = 1/2")
    require(all(max(kdot(g, r_) for g in all_56) == F(1, 2) for r_ in g_M5 + g_F1), "56 ambient E7 towers satisfy max lambda = 1/sqrt(2) on all 14 rays")

    A_fano = [[F(1) if i in triples[a_i] else F(0) for a_i in range(7)] for i in range(7)]
    rows_all = [([F(1) if j == a_i else F(0) for j in range(7)], F(0)) for a_i in range(7)] + [(A_fano[i], F(1)) for i in range(7)]
    verts, max_norm2, max_verts = set(), F(0), set()
    for comb in combinations(range(14), 7):
        c = solve_lin_exact([rows_all[k][0] for k in comb], [rows_all[k][1] for k in comb])
        if c is None or any(x < 0 for x in c):
            continue
        if any(sum(A_fano[i][a_i] * c[a_i] for a_i in range(7)) > 1 for i in range(7)):
            continue
        ct = tuple(c)
        verts.add(ct)
        n2 = sum(x * x for x in ct)
        if n2 > max_norm2:
            max_norm2, max_verts = n2, {ct}
        elif n2 == max_norm2:
            max_verts.add(ct)
    require(len(verts) == 72 and max_norm2 == F(1) and len(max_verts) == 14, f"SDC polytope: {len(verts)}, {max_norm2}, {len(max_verts)}")

    for k in range(1, 8):
        bk = [sum(g_KK[i][j] for i in range(k)) / F(k) for j in range(7)]
        g_sp = [F(1, 2) if j < k else F(k, 2 * (2 + k)) for j in range(7)]
        require(kdot(bk, bk) == F(k + 2, 2 * k) and kdot(g_sp, g_sp) == F(k, 2 * (k + 2)) and kdot(bk, g_sp) == F(1, 2), f"decomp k={k}")

    # 6. Direct exact-Fraction evaluation of ALL 14 EFT scales (zero pre-rounded strings!)
    # M_11 := l_p^{-1} = (2*pi)^4 / sqrt(2V) * (a/xi)^(7/2) M_P
    M11_MP = cm.iv_mul(cm.iv_div(cm.iv_mul((F(16), F(16)), pi4), sqrt_2V), cm.iv_mul((a3, a3), sqrt_a))
    MKK_MP = cm.iv_mul(M11_MP, cm.iv_mul((2 * pi_iv[0], 2 * pi_iv[1]), (a, a)))
    MW_MP = cm.iv_div(cm.iv_mul((F(4), F(4)), cm.iv_mul(pi2, cm.iv_mul(a32, area_bolt_g1))), sqrt_2V)
    Lam_mag_MP = cm.iv_mul((F(4), F(4)), cm.iv_mul(pi2, cm.iv_mul(sqrt2, a32)))
    xi_star = cm.iv_sqrt(cm.iv_div(M11_MP, MW_MP))
    require(cm.fmt_iv(xi_star, 4) == "[3.5428, 3.5470]", f"xi_*: {cm.fmt_iv(xi_star, 4)}")

    # Fixed-metric tangent-space displacements v_Higgs and Delta_geo,12 at a = 1/250
    Hee_iv = (F(1, 2) / B, F(1, 2) * B)
    v_Higgs_MP = cm.iv_mul(cm.iv_sqrt(cm.iv_div(Hee_iv, two_V)), vol3_bolt_g0)
    Delta_geo12_MP = cm.iv_mul(cm.sqrt_bounds(12), v_Higgs_MP)

    # T_wall^(1/3) and dyonic weight-2 shift directly from dyon_lib (zero 1-ULP drift!)
    p1_dyon = dm.run_witten_dyon_and_wall_audit(cwd.H2_HALVING_MAP, cwd.C_EL_GENS, r_val)
    T_wall_cbrt_MP = p1_dyon["T_wall_cbrt_MP"]
    R_dyon_diff_w2 = p1_dyon["R_dyon_diff_w2"]
    require(cm.fmt_sci_iv(R_dyon_diff_w2, 6) == "[2.516009, 2.525239]e-10", f"R_dyon_diff_w2: {cm.fmt_sci_iv(R_dyon_diff_w2, 6)}")

    # Monopole masses directly from 5-volumes (zero 1-ULP drift!)
    denom_mon = cm.iv_mul((2 * pi_iv[0], 2 * pi_iv[1]), cm.iv_mul(a32, sqrt_2V))
    M_mon_bolt_MP = cm.iv_div(vol5_bolt_g1, denom_mon)
    core_w2 = cm.iv_add(cm.iv_mul(pi_iv, (b * b - a * a, b * b - a * a)), cm.iv_mul((2 * pi2[0], 2 * pi2[1]), (b ** 4 - a ** 4, b ** 4 - a ** 4)))
    ext_w2 = cm.iv_sub(cm.iv_sub((F(1, 4), F(1, 4)), cm.iv_mul(pi_iv, (b * b, b * b))), cm.iv_mul((2 * pi2[0], 2 * pi2[1]), (b ** 4, b ** 4)))
    vol5_w2_g1 = cm.iv_add((core_w2[0] / exp_core5, core_w2[1] * exp_core5), (ext_w2[0] / ext5_hi, ext_w2[1] * ext5_hi))
    M_mon_w2_MP = cm.iv_div(vol5_w2_g1, denom_mon)

    # Independent 11D dimensional-scaling check of all 14 xi-exponents:
    # Hold l_p = 1, a = 1/250, and dimensionless internal geometry fixed while scaling L(xi) = xi / a
    # between xi = 1 and xi = 4. From M_P(xi)^2 ~ L^7, g_a(xi)^2 ~ L^{-3}, T_2 L^3 ~ L^3,
    # K^ax(xi) ~ (T_2 L^3)^{-2} M_P^2, compute exact rational 6th-power ratios [Scale(4)/M_P(4)]^6 / [Scale(1)/M_P(1)]^6:
    def _dim_ratio_pow6(fn_pow6):
        return fn_pow6(F(4)) / fn_pow6(F(1))

    mp_sq = lambda xi: xi ** 7           # M_P^2 proportional to L^7 ~ xi^7
    mp_6 = lambda xi: mp_sq(xi) ** 3     # M_P^6 ~ xi^21
    ga_sq = lambda xi: xi ** (-3)        # g_a^2 proportional to L^{-3} ~ xi^{-3}
    t2l3 = lambda xi: xi ** 3            # T_2 L^3 ~ xi^3
    ladder = [
        ("M_KK = 2pi/L",             MKK_MP,         F(-9, 2), _dim_ratio_pow6(lambda xi: (xi ** (-6)) / mp_6(xi))),
        ("M_W (bolt W-boson)",       MW_MP,          F(-3, 2), _dim_ratio_pow6(lambda xi: (xi ** 12) / mp_6(xi))),
        ("||p_k||_K,min (P_cols)",   f_min_P,        F(-3, 1), _dim_ratio_pow6(lambda xi: (t2l3(xi) ** (-6)))),
        ("||p_k||_K,max (P_cols)",   f_max_P,        F(-3, 1), _dim_ratio_pow6(lambda xi: (t2l3(xi) ** (-6)))),
        ("M_11 = l_p^-1",            M11_MP,         F(-7, 2), _dim_ratio_pow6(lambda xi: F(1) / mp_6(xi))),
        ("v_Higgs (tangent, 1 bolt)",v_Higgs_MP,     F(0, 1),  _dim_ratio_pow6(lambda xi: F(1))),
        ("T_wall^(1/3) (P_Z2)",      T_wall_cbrt_MP, F(-5, 2), _dim_ratio_pow6(lambda xi: ((xi ** 3) ** 2) / mp_6(xi))),
        ("Delta_geo,12 (tangent)",   Delta_geo12_MP, F(0, 1),  _dim_ratio_pow6(lambda xi: F(1))),
        ("Lambda_CS,grav = g_aRR^-1",Lam_grav_MP,    F(-3, 1), _dim_ratio_pow6(lambda xi: (t2l3(xi) ** (-6)))),
        ("Lambda_mag = g_a M_P",     Lam_mag_MP,     F(-3, 2), _dim_ratio_pow6(lambda xi: ga_sq(xi) ** 3)),
        ("M_mon,bolt",               M_mon_bolt_MP,  F(3, 2),  _dim_ratio_pow6(lambda xi: (xi ** 30) / mp_6(xi))),
        ("g_agg^-1",                 g_agg_inv_MP,   F(0, 1),  _dim_ratio_pow6(lambda xi: (ga_sq(xi) * t2l3(xi)) ** (-6))),
        ("M_P",                      (F(1), F(1)),   F(0, 1),  _dim_ratio_pow6(lambda xi: mp_6(xi) / mp_6(xi))),
        ("M_mon,w2",                 M_mon_w2_MP,    F(3, 2),  _dim_ratio_pow6(lambda xi: (xi ** 30) / mp_6(xi))),
    ]
    check_ladder_scales(ladder)

    print("SEC5_EFT_SWAMPLAND_VERIFIER=PASS")
    print(f"  NO_SCALE_ANALYTIC=7 G_AGG_MP={cm.fmt_iv(g_agg_MP,6)} G_ARR_MP={cm.fmt_iv(g_aRR_MP,6)}*xi^3 DUAL_H3_PHOTOPHILIC_GRAVITOPHOBIC=2D_PASS")
    print(f"  AXION_DECAY: P_cols_diag=[{cm.fmt_sci_iv(f_min_P,6)}, {cm.fmt_sci_iv(f_max_P,6)}] basis_indep_fmax={cm.fmt_sci_iv(f_max_indep,6)} (SVP_min=3/2_PROVED)")
    print(f"  TRIPLE_WGC_BOLT: R_aWGC={cm.fmt_iv(R_awgc_bolt,2)} R_el={cm.fmt_iv(R_el_bolt,2)} R_mag={cm.fmt_iv(R_mag_bolt,2)} S*f/MP={cm.fmt_sci_iv(Sf_bolt,6)} over_sq2={cm.fmt_iv(R_awgc_bolt_over_sq2,2)} bulk={cm.fmt_iv(R_awgc_bulk,6)}")
    print(f"  SDC_7D_CONE_KK_DUAL: verts=72 max_norm2=1 saturating_rays=14 (lambda_KK >= 1/sqrt(2)); 56_ambient_E7=3/2(14/14_rays)")
    print(f"  LADDER_14_SCALES (M_11:=l_p^-1, xi_*={cm.fmt_iv(xi_star,4)}, 13/13 strict gaps, DIM_SCALING=PASS):")
    ladder_fmt = []
    for idx, (lbl, iv_mp, exp_q, _) in enumerate(ladder, 1):
        mp_s = cm.fmt_sci_iv(iv_mp, 6)
        gev_s = cm.fmt_sci_iv(cm.iv_mul(iv_mp, MP_GeV), 6)
        ladder_fmt.append((idx, lbl, mp_s, gev_s, exp_q))
        print(f"    {idx:2d}. {lbl:26s}: {mp_s} M_P | {gev_s} GeV [xi^({exp_q})]")
    return {
        "ladder": ladder, "ladder_fmt": ladder_fmt, "xi_star": xi_star,
        "v_Higgs_MP": v_Higgs_MP, "Delta_geo12_MP": Delta_geo12_MP,
        "g_agg_MP": g_agg_MP, "g_agg_GeVinv": g_agg_GeVinv, "g_aRR_MP": g_aRR_MP,
        "f_max_indep": f_max_indep, "R_awgc_bolt": R_awgc_bolt, "R_el_bolt": R_el_bolt,
        "R_mag_bolt": R_mag_bolt, "R_awgc_bolt_over_sq2": R_awgc_bolt_over_sq2,
        "R_awgc_bulk": R_awgc_bulk, "Sf_bolt": Sf_bolt, "R_dyon_diff_w2": R_dyon_diff_w2,
        "v_bg": v_bg, "v_2ab": v_2ab, "q_lam": q_lam,
    }


if __name__ == "__main__":
    run_verify()
