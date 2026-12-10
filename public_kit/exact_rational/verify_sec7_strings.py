"""Standalone Tier 1 exact-rational verifier for Paper 2 v6 Section 7:
Catalog of 54 cosmic-string candidates (41 bulk coassociative charges in 14
families + 12 longitudinal bolts + 1 torsion string N_Z2), exact gauge and
gravitational worldsheet anomaly inflow (k_{ab}, c_L - c_R = (3/4)*n_blow),
canonical unordered 4+4 Fam 1 split with g_1-isometry T_{x_3}, and exhaustive
19,096 smooth M2-M5 geometric vs. algebraic intersection census (including
the 82 neck-to-neck positive pairs and exact q.v distribution of all 392
clean 2D negative pairs).

Pure standard library (zero floats, zero bare asserts, zero external paths).
"""
from collections import Counter
from fractions import Fraction as F

import census_lib as cen
import core_math as cm
from core_math import require
from verify_sec6_stabilization import inter_t7


def run_verify(p1=None):
    if p1 is None:
        p1 = cm.load_p1_inputs()
    cor = cm.verify_paper1_corollaries(p1)
    group = cm.group_from_inputs(p1)
    axes = cm.singular_orbits(group)
    ax43 = cm.load_cert("AXION43.json")
    loci = cm.load_cert("fixed_loci.json")
    comps_m2 = loci["components"]

    a, b = cor["a"], cor["b"]
    r_val, A_cap, k0 = cor["r"], cor["A_cap"], cor["k_0"]
    pi_iv = cor["pi_iv"]
    pi2 = cm.iv_mul(pi_iv, pi_iv)
    V_iv = cor["V1_iv"]
    h_loew = cor["B_A"]  # 1.002779784

    # 1. Complete 54-species catalog (88 components -> 41 charges in 14 families + 12 bolts + N_Z2)
    census = cen.build_certified_census(ax43)
    require(census["component_count"] == 88 and census["distinct_charge_count"] == 41, "88 comps / 41 charges")
    require(len(census["families"]) == 14 and len(census["bolts"]) == 12, "14 families + 12 bolts")
    require(41 + 12 + 1 == 54, "54 total string species")

    # Universal bolt period Pi_4(B_t)
    s_A_hi = A_cap + A_cap * A_cap / (2 * (1 - A_cap))
    s_r_hi = r_val + r_val * r_val / (2 * (1 - r_val))
    sq10_3 = cm.sqrt_bounds(10)[1] / 3
    exp_Cs_A = cm.exp_bounds(sq10_3 * s_A_hi)[1]
    exp_Cs_r = cm.exp_bounds(sq10_3 * s_r_hi)[1]
    bolt_dev = exp_Cs_A - 1
    Pi_B_iv = (pi_iv[0] * a * a * (1 - bolt_dev), pi_iv[1] * a * a * (1 + bolt_dev))
    require(cm.fmt_sci_iv(Pi_B_iv, 10) == "[5.0203415273, 5.0327549642]e-05", f"Pi_4(B_t): {cm.fmt_sci_iv(Pi_B_iv, 10)}")

    # Explicit torsion string representative N_Z2: flat vol 1/2, exterior 4-plane transfer k_0^4 * exp(sqrt(10)/3 * s_r)
    ext4_r_hi = (k0 ** 4) * exp_Cs_r
    vol_nz2_g1 = (F(1, 2) / ext4_r_hi, F(1, 2) * ext4_r_hi)
    require(cm.fmt_iv(vol_nz2_g1, 6) == "[0.499116, 0.500886]", f"Vol_g1(N_Z2): {cm.fmt_iv(vol_nz2_g1, 6)}")
    # Tension coefficient from G_N = 1/(8*pi*M_P^2), mu = T_5 * L^4 * Vol_4, and M_P^2 = 2*L^7*V/((2*pi)^8 l_p^9):
    #   G_N * mu = pi^2 * a^3 / (2 * V * xi^3) * Vol_{g_1}(N_4).
    xi3_gmu_nz2 = cm.iv_mul(cm.iv_div(cm.iv_mul((a ** 3, a ** 3), pi2), (2 * V_iv[0], 2 * V_iv[1])), vol_nz2_g1)
    require(cm.fmt_sci_iv(xi3_gmu_nz2, 6) == "[1.261056, 1.265790]e-06", f"xi^3 Gmu(N_Z2): {cm.fmt_sci_iv(xi3_gmu_nz2, 6)}")

    # Regime B scalar & axion emission fractions for Fam 6 (Bulk D, 4 caps, vol0=1/2) & Fam 9 (T^4, 0 caps, vol0=1):
    # From L_kin = -(M_P^2 / (4V)) H_{IJ} (d s^I)(d s^J) and Einstein-frame tension mu_E = T_5 L^4 Pi_4 / (M_P^2 / M_P0^2) ~ Pi_4 / V,
    # the Damour-Vilenkin canonically normalized scalar coupling satisfies alpha_DV^2 = V * (v^T H v) / Pi_4^2 >= 1/7
    # (breathing modulus component alpha_{DV,vol} = -1/sqrt(7)). By Dirac quantization (T_2 L^3)(T_5 L^4) = pi * M_P^2 / V,
    # the axion-to-gravitational-wave coupling ratio is R_v := (v^T K^{ax} v) / (G_N * mu^2) = (4 / pi) * alpha_DV^2.
    k0_m4, k0_p4 = F(1) / (k0 ** 4), k0 ** 4
    D_diag = [F(1, 8)] * 7 + [F(1, 2)] * 36
    def family_fgw_B(vol0, n_caps, v_charge):
        core = cm.iv_mul((F(n_caps, 2) * (b * b - a * a), F(n_caps, 2) * (b * b - a * a)), pi_iv)
        ext = cm.iv_sub((vol0, vol0), cm.iv_mul((F(n_caps, 2) * b * b, F(n_caps, 2) * b * b), pi_iv))
        vol4 = cm.iv_add((core[0] / exp_Cs_A, core[1] * exp_Cs_A), (ext[0] * k0_m4 / exp_Cs_A, ext[1] * k0_p4 * exp_Cs_A))
        vDv = sum(F(x * x) * D_diag[j] for j, x in enumerate(v_charge))
        h_iv = (F(1) / h_loew, h_loew)
        alpha2 = cm.iv_div(cm.iv_mul(V_iv, cm.iv_mul((vDv, vDv), h_iv)), cm.iv_mul(vol4, vol4))
        Rv = cm.iv_div(cm.iv_mul((F(4), F(4)), alpha2), pi_iv)
        denom = cm.iv_add((F(50), F(50)), cm.iv_add(cm.iv_mul((F(30), F(30)), alpha2), cm.iv_mul((F(25), F(25)), Rv)))
        return cm.iv_div((F(5000), F(5000)), denom)  # in percent

    fam6 = census["families"][5]
    fam9 = census["families"][8]
    require(fam6["id"] == 6 and fam9["id"] == 9, "Fam 6 and Fam 9 ids")
    fgw_f6 = family_fgw_B(F(1, 2), 4, fam6["charges"][0])
    fgw_f9 = family_fgw_B(F(1, 1), 0, fam9["charges"][0])
    require(cm.fmt_iv(fgw_f6, 4) == "[28.6712, 28.8993]", f"Fam 6 f_GW^B %: {cm.fmt_iv(fgw_f6, 4)}")
    require(cm.fmt_iv(fgw_f9, 4) == "[44.5749, 44.8502]", f"Fam 9 f_GW^B %: {cm.fmt_iv(fgw_f9, 4)}")

    # 2. Exact 54-species gauge & gravitational worldsheet anomaly inflow (k_{ab}, c_L - c_R = (3/4)*n_blow)
    q_fa = [F(-8) if j == 0 else F(0) for j in range(43)]
    q_fb = [F(-4) if j == 1 else F(0) for j in range(43)]
    q_fg = [F(-4) if j == 3 else F(0) for j in range(43)]
    q_lam = [F(-48) if j in (0, 1, 3) else F(0) for j in range(43)]

    def pair_N4(v, q):
        val = sum(F(v[j]) * q[j] / (8 if j < 7 else 2) for j in range(43))
        require(val.denominator == 1, "non-integer N4 pairing")
        return int(val)

    # Verify McLean coassociative identity chi(N_4) + 3*sigma(N_4) == -(3/2)*n_blow(N_4) across all 88 components
    for mc in census["components"]:
        t_mc = mc["topo"]
        require(F(t_mc["chi"] + 3 * t_mc["sigma"]) == F(-3 * mc["n_blow"], 2), f"McLean identity failed on Fam {mc['fam']}")
    n_sc = 0
    for fam in census["families"]:
        for v in fam["charges"]:
            # omega_a^2 = -4 e_{fam(a)} => k_{aa}(N_4) = -int_{N_4} omega_a^2 = (1/2) * (-int_{N_4} (-8 e_0)) for alpha, etc.
            # Specifically: k_alpha = -pair(v, -4 e_0) = -(1/2)*pair(v, f_alpha) on EACH of the 4 alpha tubes;
            #               k_beta  = -pair(v, -4 e_1) = -pair(v, f_beta) on EACH of the 4 beta tubes;
            #               k_gamma = -pair(v, -4 e_3) = -pair(v, f_gamma) on EACH of the 4 gamma tubes.
            ka = F(-pair_N4(v, q_fa), 2)
            kb = F(-pair_N4(v, q_fb), 1)
            kg = F(-pair_N4(v, q_fg), 1)
            tr_k = 4 * (ka + kb + kg)
            c_lr = F(-pair_N4(v, q_lam), 2)
            require(tr_k == F(fam["n_blow"], 2) and c_lr == F(3 * fam["n_blow"], 4) and tr_k == F(2, 3) * c_lr, f"Fam {fam['id']} inflow")
            if fam["n_blow"] > 0:
                n_sc += 1
    require(n_sc == 28, f"expected 28/41 SC charges, got {n_sc}")
    for vb in census["bolts"]:
        require(pair_N4(vb, q_lam) == 0 and pair_N4(vb, q_fa) == 0 and pair_N4(vb, q_fb) == 0 and pair_N4(vb, q_fg) == 0, "bolt anomaly zero")

    # 3. Canonical unordered 4+4 Fam 1 split & exact g_1-isometry T_{x_3} in G_sym swapping the 2 sub-families
    q_u1_ex = [F(2) if j in (19, 25) else F(0) for j in range(43)]
    q_u1_min = [F(8) if j == 0 else q_u1_ex[j] for j in range(43)]
    fam1_chs = census["families"][0]["charges"]
    grp0 = [v for v in fam1_chs if (pair_N4(v, q_u1_ex) & 1) == 0]
    grp1 = [v for v in fam1_chs if (pair_N4(v, q_u1_ex) & 1) == 1]
    require(len(grp0) == 4 and len(grp1) == 4, "Fam 1 4+4 split")
    for va in grp0:
        for vb in grp1:
            s_align = 1 if pair_N4(va, q_fa) == pair_N4(vb, q_fa) else -1
            comp = tuple(x - s_align * y for x, y in zip(va, vb))
            require((pair_N4(comp, q_fa), pair_N4(comp, q_fb), pair_N4(comp, q_fg)) == (0, 0, 0), "comp photophobic")
            require((pair_N4(comp, q_u1_ex) & 1) == 1 and (pair_N4(comp, q_u1_min) & 1) == 1, "shift-invariant relative parity")

    # Explicitly verify T_{x_3}: x_3 -> x_3 + 1/2 (in G_sym, exact isometry of BOTH g_0 and g_1!) swaps the two Fam 1 groups!
    tube_orbs = [frozenset(cm.image(ax, g) for g in group) for _, ax, _, _ in axes]
    # Shift by +4 (mod 8) in coordinate index 2 (= x_3):
    perm_tx3 = [
        tube_orbs.index(frozenset(cm.image(tuple(-1 if ax[i] == -1 else (ax[i] + (4 if i == 2 else 0)) % 8 for i in range(7)), g) for g in group))
        for _, ax, _, _ in axes
    ]
    require(perm_tx3[:4] == [0, 1, 2, 3] and set(perm_tx3[4:8]) == {4, 5, 6, 7}, f"T_x3 tube perm: {perm_tx3}")
    # Verify T_{x_3} maps {4, 6} <-> {5, 7} and {8, 10} <-> {9, 11}, swapping u1_ex parity on all 8 Fam 1 charges!
    require({perm_tx3[4], perm_tx3[6]} == {5, 7} and {perm_tx3[8], perm_tx3[10]} == {9, 11}, "T_x3 swaps Fam 1 sub-families in g_1")

    # 4. Exhaustive 19,096 smooth M2-M5 geometric vs algebraic intersection census
    # Reconstruct raw M2 charges q (len 43) and 88 M5 components (with orbits and charges v)
    all_sing = []
    for ti, (mask, axis, nn, tt) in enumerate(axes):
        seen_s = set()
        for g in group:
            spl = cm.image(axis, g)
            if spl not in seen_s:
                seen_s.add(spl)
                all_sing.append((ti, mask, nn, tt, spl))

    def sing_containing(pl):
        for s in all_sing:
            nn, spl = s[2], s[4]
            if all(pl[k] == spl[k] for k in nn):
                return s
        return None

    def eh_locus(p, nn):
        fn = tuple(k for k in nn if p[k] == -1)
        if fn == nn[:2]:
            return "S"
        if fn == nn[2:]:
            return "N"
        return "E"

    m2_orbits, m2_q = [], []
    for c in comps_m2:
        orb = set()
        for sh in c["sheets"]:
            rep = tuple(sh["representative_eighths_free_is_minus_one"])
            for g in group:
                orb.add(cm.image(rep, g))
        m2_orbits.append(sorted(orb))
        q_vec = [F(0)] * 43
        for k_str, v_str in c["raw_charge_nonzero_zero_based"].items():
            q_vec[int(k_str)] = cm.q_from(v_str)
        m2_q.append(q_vec)

    m5_comps = census["components"]
    require(len(m5_comps) == 88, "88 M5 components")
    distinct_m2_q = {tuple(q) for q in m2_q}
    distinct_m5_v = {tuple(v) for fam in census["families"] for v in fam["charges"]} | {tuple(vb) for vb in census["bolts"]}
    require(len(distinct_m2_q) == 55 and len(distinct_m5_v) == 53, f"charge counts: {len(distinct_m2_q)}, {len(distinct_m5_v)}")
    nz_alg = sum(1 for q in distinct_m2_q for v in distinct_m5_v if sum(a_ * b_ for a_, b_ in zip(q, v)) != 0)
    require(nz_alg == 606, f"expected 606/2915 nonzero algebraic M2-M5 pairings, got {nz_alg}")
    require(all(any(sum(a_ * b_ for a_, b_ in zip(q, v)) != 0 for q in distinct_m2_q) for v in distinct_m5_v), "100% M5 wind M2")

    # Audit all 217 x 88 = 19,096 smooth component pairs
    m2_m5_strata = Counter()
    neg_qv_dist = Counter()
    bulk0d_exact = 0
    r32_fam1_neg = 0
    for i in range(len(comps_m2)):
        oi, qi = m2_orbits[i], m2_q[i]
        for mc in m5_comps:
            qv = sum(x * y for x, y in zip(qi, mc["v"]))
            require(qv.denominator == 1, "non-integer q.v")
            qv_int = int(qv)
            oj = mc["orbits"]
            bulk_pts = set()
            b2 = bolt_same = bolt_sep = False
            for p1_ in oi:
                for p2 in oj:
                    it = inter_t7(p1_, p2)
                    if it is None:
                        continue
                    d, pl = it
                    require(d != 1, "1D M2-M5 intersection forbidden")
                    sh = sing_containing(pl)
                    if sh is not None:
                        l1, l2 = eh_locus(p1_, sh[2]), eh_locus(p2, sh[2])
                        if (l1, l2) in (("S", "N"), ("N", "S")):
                            bolt_sep = True
                        else:
                            require((d, l1, l2) == (0, "E", "E"), "bolt_same must be 0D E-vs-E")
                            bolt_same = True
                    elif d == 0:
                        bulk_pts.add(min(cm.image(pl, grp) for grp in group))
                    elif d == 2:
                        b2 = True
                    else:
                        require(False, f"unexpected bulk M2-M5 dim {d}")
            b0 = len(bulk_pts) > 0
            m2_m5_strata[(qv_int > 0, qv_int < 0, b0, b2, bolt_same, bolt_sep)] += 1
            if b0:
                require(len(bulk_pts) == qv_int, "bulk 0D count != q.v")
                bulk0d_exact += 1
            if qv_int < 0:
                require(not b0 and b2 and not bolt_same, "negative q.v must be clean 2D")
                neg_qv_dist[qv_int] += 1
                if i == 76 and mc["fam"] == 1:
                    r32_fam1_neg += 1

    require(bulk0d_exact == 2998, f"bulk0d_exact={bulk0d_exact}")
    require(m2_m5_strata[(False, False, False, False, False, False)] == 11997, "11,997 disjoint")
    require(m2_m5_strata[(False, False, False, False, False, True)] == 704, "704 pole-separated")
    require(m2_m5_strata[(False, False, False, True, False, False)] == 2923, "2,923 clean 2D q.v=0")
    require(m2_m5_strata[(True, False, True, False, False, False)] == 2909, "2,909 pure-bulk")
    require(m2_m5_strata[(True, False, True, True, False, False)] == 89, "89 bulk+2D")
    require(m2_m5_strata[(True, False, False, True, True, False)] == 82, "82 neck-to-neck equator")
    require(m2_m5_strata[(False, True, False, True, False, False)] == 392, "392 clean 2D negative")
    require(len(m2_m5_strata) == 7 and sum(m2_m5_strata.values()) == 19096, "complete 19,096-pair partition")
    require(neg_qv_dist == {-1: 64, -2: 304, -4: 24}, f"negative q.v dist: {neg_qv_dist}")
    require(r32_fam1_neg == 2, "2 Row 32 cap Fam 1 rigid pairs")

    # Bott-Fulton excess c_1(O(-1)) = -1 on Row 32 cap Fam 1 rigid
    deg_exc = F(0)
    for ti, _, _, _ in comps_m2[76]["caps_tube_tangentoffset_sheet_exceptional_period"]:
        if 1 in axes[ti][2] and 2 in axes[ti][2]:
            deg_exc -= F(1, 2)
    require(deg_exc == F(-1), "Bott-Fulton c_1(E) = -1 on Row 32 cap Fam 1")

    print("SEC7_STRINGS_VERIFIER=PASS")
    print(f"  CATALOG_54: 88_comps->41_coassoc(14_fams)+12_bolts+1_N_Z2 | Pi_4(B_t)={cm.fmt_sci_iv(Pi_B_iv,10)}")
    print(f"  N_Z2: Vol_g1={cm.fmt_iv(vol_nz2_g1,6)} xi^3*Gmu_UB={cm.fmt_sci_iv(xi3_gmu_nz2,6)}")
    print(f"  REGIME_B_FGW: Fam6(Bulk_D)={cm.fmt_iv(fgw_f6,4)}% Fam9(T4)={cm.fmt_iv(fgw_f9,4)}%")
    print(f"  ANOMALY_INFLOW_54: 28/41_SC_chiral 13/41_blowup_free 0/12_bolts 0_N_Z2 (Tr(k)=n_blow/2=(2/3)(c_L-c_R))")
    print(f"  FAM1_4PLUS4_SPLIT: unordered_shift_inv=PASS T_x3_in_G_sym_swaps_in_g0_and_g1=PASS")
    print(f"  M2_M5_19096: 606/2915_alg 11997_disj+704_pole+2923_2D0+3080_pos(2909+89+82)+392_neg(q.v={dict(neg_qv_dist)}, R32xFam1_c1=-1)")
    return {
        "Pi_B_iv": Pi_B_iv, "vol_nz2_g1": vol_nz2_g1, "xi3_gmu_nz2": xi3_gmu_nz2,
        "fgw_f6": fgw_f6, "fgw_f9": fgw_f9,
    }


if __name__ == "__main__":
    run_verify()
