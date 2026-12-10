"""Live manuscript-claim verifier and 18 fail-loud negative controls for Paper 2 v6.

Pure Python standard-library exact integer and Fraction arithmetic:
zero float literals, zero float() calls, zero bare asserts, zero third-party imports.
"""
import argparse
from fractions import Fraction as F
import pathlib
import re

import core_math as cm
import verify_sec3_gauge_symtft as sec3
import verify_sec4_kk_spectrum as sec4
import verify_sec5_eft_swampland as sec5
from core_math import require


def _sci_tex_parts(iv, digits):
    """Return (lo_str, hi_str, exp_int) matching cm.fmt_sci_iv(iv, digits)."""
    s = cm.fmt_sci_iv(iv, digits)
    m = re.fullmatch(r"\[([0-9.]+), ([0-9.]+)\]e([+-]\d+)", s)
    require(m is not None, f"unexpected sci format: {s}")
    return m.group(1), m.group(2), int(m.group(3))


def run_negative_controls(live=None):
    """Execute 18 fail-loud negative controls perturbing live verifier data and check functions."""
    if live is None:
        import run_all_tier1
        live = run_all_tier1.run_all_sections()
    p1 = live["p1"]
    cor = live["cor"]
    r2, r3, r4, r5, r6 = live["r2"], live["r3"], live["r4"], live["r5"], live["r6"]
    ax43 = cm.load_cert("AXION43.json")
    fl = cm.load_cert("fixed_loci.json")
    passed = []

    def expect_fail(tag, fn):
        try:
            fn()
        except cm.VerificationError:
            passed.append(tag)
            return
        raise cm.VerificationError(f"NEGATIVE CONTROL FAILED TO TRIGGER: {tag}")

    # NC01: Perturb Paper 2 k_0 down to Certificate 2.6 k_g -> verify_paper1_corollaries must fail
    def _nc01():
        p1_bad = {
            **p1,
            "paper2_chosen_caps": {**p1["paper2_chosen_caps"], "k_0_conservative": p1["paper1_metric_caps"]["k_g_cert26"]},
        }
        cm.verify_paper1_corollaries(p1_bad)

    expect_fail("NC01_perturbed_k0_below_kg", _nc01)

    # NC02: Shrink repriced contraction ball r_* to 730/500000 -> verify_paper1_corollaries must fail
    def _nc02():
        p1_bad = {
            **p1,
            "paper2_chosen_caps": {**p1["paper2_chosen_caps"], "r_star_repriced": "730/500000"},
        }
        cm.verify_paper1_corollaries(p1_bad)

    expect_fail("NC02_repriced_ball_too_small", _nc02)

    # NC03: Inflate live AXION43 background factor B_bg by +1/1000 -> Loewner bound B_bg*exp(s_r sqrt(31)/3) < B_r must fail
    def _nc03():
        s_r_hi = -cm.ln_1_plus_x_bounds(-cor["r"])[0]
        b_path = cm.exp_bounds(s_r_hi * cm.sqrt_bounds(31)[1] / 3)[1]
        require((cor["B_bg"] + F(1, 1000)) * b_path < cor["B_r"], "inflated B_bg violates B_r")

    expect_fail("NC03_inflated_B_bg_violates_Br", _nc03)

    # NC04: Mutate live sigma_0* H^3 eigenvalues to -I_43 -> Lefschetz trace L(sigma_0) != chi(Fix(sigma_0))
    def _nc04():
        h3_bad = [-1 for _ in r2["h3_eigs"]]
        tr_h2 = sum(r2["h2_eigs"])
        tr_h3_bad = sum(h3_bad)
        tr_h4_bad, tr_h5 = -tr_h3_bad, -tr_h2
        lef_bad = 1 + tr_h2 - tr_h3_bad + tr_h4_bad - tr_h5 - (-1)
        require(lef_bad == r2["chi_fix_s0"], f"mutated sigma_0 parity gives L={lef_bad} != {r2['chi_fix_s0']}")

    expect_fail("NC04_wrong_sigma0_parity_L112", _nc04)

    # NC05: Swap live bounding 4-chains (W4a, W4b) -> live linking pairing <c_t1_raw, (W4b, W4a)> fails (0, 1)
    def _nc05():
        c_t1 = r2["c_t1_raw"]
        W4a, W4b = r2["W4a"], r2["W4b"]
        swapped = (
            sum(v * c_t1.get(c4, 0) for c4, v in W4b.items()) % 2,
            sum(v * c_t1.get(c4, 0) for c4, v in W4a.items()) % 2,
        )
        require(swapped == r2["t1_on_W"], f"swapped linking pairing {swapped} != {r2['t1_on_W']}")

    expect_fail("NC05_swapped_t1_t2_linking", _nc05)

    # NC06: Mutate live SymTFT term degree from 5 to 6 and invoke sec3.check_symtft_action
    def _nc06():
        bad_terms = list(r3["symtft_terms"])
        bad_terms[1] = (bad_terms[1][0], bad_terms[1][1] + 1)
        sec3.check_symtft_action(bad_terms, n_bf_pairs=r3["n_bf_pairs"])

    expect_fail("NC06_degree6_symtft_term", _nc06)

    # NC07: Decrement live BF pair count from 2 to 1 and invoke sec3.check_symtft_action
    def _nc07():
        sec3.check_symtft_action(r3["symtft_terms"], n_bf_pairs=r3["n_bf_pairs"] - 1)

    expect_fail("NC07_single_bf_two_vacua", _nc07)

    # NC08: Perturb live gauge kinetic diagonal G_ab[0] by +1/1000 and invoke sec3.check_det_GZ
    def _nc08():
        bad_g = list(r3["g_diag"])
        bad_g[0] = bad_g[0] + F(1, 1000)
        sec3.check_det_GZ(bad_g, det_M=r3["det_M"])

    expect_fail("NC08_perturbed_G_ab", _nc08)

    # NC09: Halve live lambda_5(g_1) lower bound and pass into sec4.check_kk_gap -> spectral separation fails
    def _nc09():
        sec4.check_kk_gap(r4["lam4_g1"][1], r4["lam5_g1_lo"] / 2)

    expect_fail("NC09_kk_gap_collapse", _nc09)

    # NC10: Shift live g_agg*M_P enclosure downward by 1/100 -> fails to enclose sqrt(2)
    def _nc10():
        sq2 = cm.sqrt_bounds(2)
        g_bad = (r5["g_agg_MP"][0] - F(1, 100), r5["g_agg_MP"][1] - F(1, 100))
        require(g_bad[0] <= sq2[0] and sq2[1] <= g_bad[1], "shifted g_agg*M_P excludes sqrt(2)")

    expect_fail("NC10_gagg_excludes_sqrt2", _nc10)

    # NC11: Perturb live dual H^3 vector v_2ab = 2*a_alpha - a_beta to a_alpha - 2*a_beta in live pair_h3_h4
    def _nc11():
        bad_v = {0: r5["v_2ab"][0] / 2, 1: r5["v_2ab"][1] * 2}
        require(sec5.pair_h3_h4(bad_v, r5["q_lam"]) == 0, "perturbed dual H^3 vector is not gravitophobic")

    expect_fail("NC11_wrong_gravitophobic_vector", _nc11)

    # NC12: Inward-rounded (non-enclosing) upper bound 9976.48 on live R_aWGC_bolt / sqrt(2)
    def _nc12():
        over_sq2 = r5["R_awgc_bolt_over_sq2"]
        require(over_sq2[1] <= F(997648, 100), "inward-rounded 9976.48 fails to enclose R_aWGC/sqrt(2)")

    expect_fail("NC12_non_enclosing_9976_48", _nc12)

    # NC13: Inward-rounded (non-enclosing) bulk aWGC interval [1.410993, 1.417440] on live R_aWGC_bulk
    def _nc13():
        bulk_iv = r5["R_awgc_bulk"]
        require(bulk_iv[0] >= F(1410993, 10**6) and bulk_iv[1] <= F(1417440, 10**6), "narrow interval fails to enclose R_aWGC_bulk")

    expect_fail("NC13_non_enclosing_bulk_aWGC", _nc13)

    # NC14: Claiming ANY weight-1 dual vector of norm^2 = 1/2 belongs to Lambda* (contradicts live P_cols integrality across all 43 slots)
    def _nc14():
        P_cols = ax43["primitive_angular_shift_basis_as_columns"]
        D_diag = [F(1, 8)] * 7 + [F(1, 2)] * 36
        found_norm_half = False
        for idx in range(43):
            step = F(1, 4) if idx < 7 else F(1, 2)
            require((step * step) / D_diag[idx] == F(1, 2), "expected norm^2 == 1/2")
            if all((F(p[idx]) * step).denominator == 1 for p in P_cols):
                found_norm_half = True
                break
        require(found_norm_half, "no weight-1 dual vector of norm^2=1/2 lies in Lambda*")

    expect_fail("NC14_svp_norm_half_rejected", _nc14)

    # NC15: Perturb live ladder Row 1 (M_KK) xi-exponent from -9/2 to -7/2 against live xi=4 ratio
    def _nc15():
        bad_ladder = list(r5["ladder"])
        lbl, iv_mp, _exp_q, ratio_p6 = bad_ladder[0]
        bad_ladder[0] = (lbl, iv_mp, F(-7, 2), ratio_p6)
        sec5.check_ladder_scales(bad_ladder)

    expect_fail("NC15_wrong_mkk_xi_exponent", _nc15)

    # NC16: Row 32 dual norm miscomputed as 5/2 instead of live 7/2 from fixed_loci.json
    def _nc16():
        r32 = fl["components"][76]
        D_diag = [F(1, 8)] * 7 + [F(1, 2)] * 36
        q_norm_sq = sum((cm.q_from(v) ** 2) / D_diag[int(k)] for k, v in r32["raw_charge_nonzero_zero_based"].items())
        require(q_norm_sq == F(5, 2), f"Row 32 true q^T D^-1 q is {q_norm_sq}, not 5/2")

    expect_fail("NC16_row32_wrong_dual_norm_5_over_2", _nc16)

    # NC17: Bulk D unglued proxy ratio 31,250/pi omitting -2 cap subtraction vs live r6["proxy_unglued_iv"]
    def _nc17():
        true_iv = r6["proxy_unglued_iv"]
        wrong_iv = cm.iv_div((F(31250), F(31250)), cor["pi_iv"])
        require(true_iv[1] >= wrong_iv[0], "31250/pi omits -2 cap subtraction")

    expect_fail("NC17_bulkD_proxy_missing_minus_2", _nc17)

    # NC18: Perturb k_0 to 1.000025 (> k_g, but k_0^7 < k_g^9) -> verify_paper1_corollaries must fail
    def _nc18():
        p1_bad = {
            **p1,
            "paper2_chosen_caps": {**p1["paper2_chosen_caps"], "k_0_conservative": "1.000025"},
        }
        cm.verify_paper1_corollaries(p1_bad)

    expect_fail("NC18_k0_7_below_kg_9", _nc18)

    require(len(passed) == 18, f"expected 18 negative controls, got {len(passed)}")
    print(f"NEGATIVE_CONTROLS=PASS ({len(passed)}/18 live-perturbation controls triggered VerificationError)")
    return passed


def verify_manuscript_tex(tex_path, live=None, bib_path=None):
    """Cross-check Paper 2 v6 LaTeX source directly against LIVE computed Tier 1 exact-rational values."""
    if live is None:
        import run_all_tier1
        live = run_all_tier1.run_all_sections()

    tex_path = pathlib.Path(tex_path)
    raw = tex_path.read_text(encoding="utf-8")

    # 1. Abstract character limit (arXiv <= 1920)
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", raw, re.S)
    require(m_abs is not None, "missing abstract environment")
    abs_clean = re.sub(r"\s+", " ", m_abs.group(1).strip())
    require(len(abs_clean) <= 1920, f"abstract length {len(abs_clean)} exceeds arXiv 1920 limit")

    # 2. Manuscript formatting hygiene (no local machine paths, no TODO/FIXME placeholders)
    require(re.search(r"/Users/|/Volumes/|/home/[a-zA-Z0-9_.-]+/", raw) is None, "local machine path leaked")
    require(re.search(r"\b(?:TODO|FIXME)\b", raw) is None, "placeholder marker in manuscript")

    # 4. Internal labels, refs, and BibTeX coverage
    labels = set(re.findall(r"\\label\{([^}]+)\}", raw))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", raw))
    missing_refs = sorted(refs - labels)
    require(not missing_refs, f"undefined LaTeX refs: {missing_refs}")

    cite_keys = set()
    for grp in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", raw):
        for k in grp.split(","):
            cite_keys.add(k.strip())
    if bib_path is None:
        cand = tex_path.parent / "references.bib"
        if cand.is_file():
            bib_path = cand
    bib_checked = False
    if bib_path is not None and pathlib.Path(bib_path).is_file():
        bib_txt = pathlib.Path(bib_path).read_text(encoding="utf-8")
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
        missing_cites = sorted(cite_keys - bib_keys)
        unused_bib = sorted(bib_keys - cite_keys)
        require(not missing_cites, f"undefined citations: {missing_cites}")
        require(not unused_bib, f"uncited bibliography entries: {unused_bib}")
        bib_checked = True

    # 5. LIVE exact-rational value checks across Sections 1-7 & ALL 14 rows of Table 4!
    cor, r3, r4, r5, r6, r7 = live["cor"], live["r3"], live["r4"], live["r5"], live["r6"], live["r7"]

    def _iv_in_tex(iv, digits, label):
        lo = cm.floor_dec(iv[0], digits)
        hi = cm.ceil_dec(iv[1], digits)
        pat = re.escape(lo) + r",\s*(?:\\[,;]\s*)?" + re.escape(hi)
        require(re.search(pat, raw) is not None, f"LIVE mismatch for {label}: expected [{lo}, {hi}] in manuscript")

    def _sci_in_tex(iv, digits, label):
        lo, hi, exp = _sci_tex_parts(iv, digits)
        pat = (
            re.escape(lo) + r",\s*(?:\\[,;]\s*)?" + re.escape(hi)
            + r"\]\s*\\times\s*10\^\{" + str(exp) + r"\}"
        )
        require(re.search(pat, raw) is not None, f"LIVE sci mismatch for {label}: expected [{lo}, {hi}] x 10^{{{exp}}} in manuscript")

    n_live = 0
    # Sec 1 live checks
    for tok, lbl in (
        (cm.floor_dec(cor["k_g"], 12), "k_g"),
        (cm.floor_dec(cor["k_0"], 12), "k_0"),
        (cm.ceil_dec(cor["A_pt_strict"], 9), "A_pt"),
        (cm.floor_dec(cor["A_cap"], 14), "A_cap"),
        (cm.floor_dec(cor["B_bg"], 9), "B_bg"),
    ):
        require(tok in raw, f"LIVE Sec 1 scalar missing ({lbl}): {tok}")
        n_live += 1
    _iv_in_tex(cor["V1_iv"], 14, "Vol(M_7, g_1)")
    n_live += 1

    # Sec 3 live checks
    _iv_in_tex(r3["inv_ga2"], 4, "1/g_a^2")
    _iv_in_tex(r3["inv_alpha"], 3, "1/alpha_a")
    _iv_in_tex(r3["p1_dyon"]["vol_P_g1"], 6, "Vol_g1(P_i)")
    _sci_in_tex(r3["p1_dyon"]["T_wall_MP3"], 6, "T_wall/M_P^3")
    _sci_in_tex(r3["p1_dyon"]["T_wall_cbrt_GeV"], 6, "T_wall^(1/3) GeV")
    n_live += 5

    # Sec 4 live checks
    _iv_in_tex(r4["lam13_g0"], 6, "lam1..3(g0)")
    _iv_in_tex(r4["lam4_g0"], 6, "lam4(g0)")
    _iv_in_tex(r4["lam13_g1"], 6, "lam1..3(g1)")
    _iv_in_tex(r4["lam4_g1"], 6, "lam4(g1)")
    for val, lbl in (
        (cm.floor_dec(r4["lam5_g1_lo"], 6), "lam5(g1)"),
        (cm.floor_dec(r4["lam18_g1_lo"], 6), "lam18(g1)"),
        (cm.floor_dec(r4["gap_g1_lo"], 6), "gap(g1)"),
    ):
        require(val in raw, f"LIVE Sec 4 scalar missing ({lbl}): {val}")
    _iv_in_tex(r4["m1_ratio"], 6, "m1/(2pi/L)")
    _sci_in_tex(r4["m_grav1_mp"], 6, "m1/MP")
    _sci_in_tex(r4["m_grav1_gev"], 6, "m1 GeV")
    n_live += 10

    # Sec 5 live checks (including BOTH previously unverified WGC intervals + ALL 14 Table 4 rows in M_P & GeV!)
    _iv_in_tex(r5["g_agg_MP"], 6, "g_agg*MP")
    _sci_in_tex(r5["g_agg_GeVinv"], 6, "g_agg GeV^-1")
    _iv_in_tex(r5["g_aRR_MP"], 6, "g_aRR*MP")
    _sci_in_tex(r5["f_max_indep"], 6, "basis-indep f_max")
    _iv_in_tex(r5["R_awgc_bolt"], 2, "R_aWGC_bolt")
    _iv_in_tex(r5["R_el_bolt"], 2, "R_el_bolt")
    _iv_in_tex(r5["R_mag_bolt"], 2, "R_mag_bolt")
    _iv_in_tex(r5["R_awgc_bolt_over_sq2"], 2, "R_aWGC_bolt/sqrt(2)")
    _iv_in_tex(r5["R_awgc_bulk"], 6, "R_aWGC_bulk")
    _sci_in_tex(r5["Sf_bolt"], 6, "S_bolt*f_bolt/MP")
    _sci_in_tex(r5["R_dyon_diff_w2"], 6, "R_dyon_diff_w2")
    _iv_in_tex(r5["xi_star"], 4, "xi_star")
    n_live += 12
    MP_GeV = cor["MP_GeV_iv"]
    for idx_row, (lbl, iv_mp, _, _) in enumerate(r5["ladder"], 1):
        _sci_in_tex(iv_mp, 6, f"Table4 Row {idx_row} M_P ({lbl})")
        _sci_in_tex(cm.iv_mul(iv_mp, MP_GeV), 6, f"Table4 Row {idx_row} GeV ({lbl})")
        n_live += 2

    # Sec 6 live checks
    _iv_in_tex(r6["S_r32"], 6, "S(Row 32)/xi^3")
    _iv_in_tex(r6["log10_t_r32"], 2, "Row 32 log10(t_wall/s)")
    _iv_in_tex(r6["S_triple"], 6, "S(triple)/xi^3")
    require(cm.floor_dec(r6["lb_triple"], 2) in raw, "triple log10(t_wall/s) LB missing")
    _iv_in_tex(r6["ratio_DB"], 2, "Pi_D/Pi_B")
    require("9{,}920" in raw and "24{,}601{,}600" in raw, "pure-1 G_4 integer floor missing")
    _iv_in_tex(r6["log10_gc"], 4, "log10(M_KK/Lambda_GC)")
    n_live += 7

    # Sec 7 live checks
    _sci_in_tex(r7["Pi_B_iv"], 10, "Pi_4(B_t)")
    _iv_in_tex(r7["vol_nz2_g1"], 6, "Vol_g1(N_Z2)")
    _sci_in_tex(r7["xi3_gmu_nz2"], 6, "xi^3*Gmu(N_Z2)")
    _iv_in_tex(r7["fgw_f6"], 4, "f_GW^B(Fam 6)")
    _iv_in_tex(r7["fgw_f9"], 4, "f_GW^B(Fam 9)")
    n_live += 5

    # Structural exact identities check
    structural_tokens = [
        "10.5281/\\allowbreak zenodo.24940466",
        "18{,}304",
        "13{,}744",
        "(+1)^{16} \\oplus (-1)^{27}",
        "(+1)^{27} \\oplus (-1)^{16}",
        "L(\\sigma_0) = 48",
        "6 f_\\alpha + 12 f_\\beta + 12 f_\\gamma",
        "b_0^{(1)} \\smile \\delta D_4^{(2)} + b_0^{(2)} \\smile \\delta D_4^{(1)}",
        "\\{a_\\beta - a_\\gamma,\\, 2 a_\\alpha - a_\\beta\\}",
        "31{,}250/\\pi - 2",
        "19{,}096",
        "3{,}080",
        "392",
    ]
    missing_struct = [tok for tok in structural_tokens if tok not in raw]
    require(not missing_struct, f"missing structural identities in manuscript: {missing_struct}")

    print(
        f"MANUSCRIPT_CLAIMS=PASS (tex_abstract={len(abs_clean)}<=1920; "
        f"{n_live}/{n_live} LIVE exact-rational interval strings matched incl. all 14 Table 4 rows; "
        f"{len(structural_tokens)}/{len(structural_tokens)} structural identities; "
        f"{len(refs)} refs resolved; cites={len(cite_keys)} bib_checked={bib_checked})"
    )


def main():
    ap = argparse.ArgumentParser(description="Verify Paper 2 v6 manuscript claims against live Tier 1 results and run 18 negative controls.")
    ap.add_argument("--manuscript", default=None, help="Path to paper2_v6.tex (optional; auto-detected if beside kit)")
    args = ap.parse_args()

    tex = None
    if args.manuscript:
        tex = pathlib.Path(args.manuscript)
        require(tex.is_file(), f"specified manuscript not found: {tex}")
    else:
        cand = cm.KIT_DIR.parent / "manuscript" / "paper2_v6.tex"
        if cand.is_file():
            tex = cand

    if tex is not None:
        import run_all_tier1
        live = run_all_tier1.run_all_sections()
        print("")
        run_negative_controls(live=live)
        verify_manuscript_tex(tex, live=live)
    else:
        run_negative_controls(live=None)
        print("MANUSCRIPT_CLAIMS=SKIPPED (standalone kit run without --manuscript paper2_v6.tex)")


if __name__ == "__main__":
    main()
