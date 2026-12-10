"""Optional Tier 2 [CONDITIONAL] NANOGrav 15-year (ceffyl v2.0.0 HD, 14 bins,
P=1, STABLE-N) pulsar-timing and CMB dark-radiation audit for Paper 2 v6.

Strictly separated from Tier 1 exact-rational proofs: reads external public
IEEE-754 .npy / .dat datasets (Zenodo 10.5281/zenodo.21844115 for ceffyl v2.0.0
and Zenodo 10.5281/zenodo.8084351 for g_star.dat) supplied via --inputs-dir,
together with the bundled 311-point radiation-era loop-power spectrum
bpo2017_Pn_rad_from_1709.02693_eps.npz (decoded from the arXiv:1709.02693 EPS
figure of Blanco-Pillado & Olum 2017) in tier2_pta/, and requires numpy + scipy.

Transparently evaluates BOTH the wide uniform prior log10(G*mu) in [-14, -6]
AND the physical EFT bolt prior xi >= 1 (log10(G*mu) in [-14.0, -9.896]),
where Bolt Regime A1 attains B_10 = 1.716 (K_max = 7.602 at log10(G*mu) = -10.20).
"""
from hashlib import sha256
from pathlib import Path
import argparse
import sys

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
KIT_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(KIT_DIR / "exact_rational"))

import core_math as cm
from core_math import require
from vos_spectrum import VOSBackground, H0_SI, H_PARAM, F_EFF, OM_RAD0, T0_GEV
from pta_likelihood import CeffylDataset

BPO2017_SHIPPED_NAME = "bpo2017_Pn_rad_from_1709.02693_eps.npz"
BPO2017_SHIPPED_SHA256 = "7802cc53658d3f4f7819c1643580c68e955e0d9bf5caf70aadd5c61e6b903919"

PUBLIC_DATA_SHA256 = {
    "models_8084351/models_1.0.0/models_data/g_star.dat":
        "33df10ea30302cda2d83eeb5bc8067be5b2224ff95ec86964dce331877c05ff2",
    "ceffyl_v2.0.0/ceffyl_data/30f_fs{hd}_ceffyl /density.npy":
        "cfe082373e7bebd09d556771d556491193ab5d4c6d2081348e662429f478d44d",
    "ceffyl_v2.0.0/ceffyl_data/30f_fs{hd}_ceffyl /freqs.npy":
        "1189fd8c985ffa30d977a309fe82ae08f2300dd893f981233058f5b70e933aaa",
    "ceffyl_v2.0.0/ceffyl_data/30f_fs{hd}_ceffyl /log10rhogrid.npy":
        "0bbe4b393a75646aa4d37662f144ee2a9f2c9992f094e9f018ead8c06fb5fd58",
}


def main():
    ap = argparse.ArgumentParser(description="Tier 2 conditional NANOGrav 15-year ceffyl v2.0.0 audit.")
    ap.add_argument("--inputs-dir", required=True, help="Directory containing public ceffyl v2.0.0 (Zenodo 21844115) and g_star.dat (Zenodo 8084351).")
    args = ap.parse_args()
    in_dir = Path(args.inputs_dir)

    pn_path = HERE / BPO2017_SHIPPED_NAME
    require(pn_path.is_file(), f"Missing bundled Tier 2 loop-power table: {pn_path}")
    pn_sha = sha256(pn_path.read_bytes()).hexdigest()
    require(pn_sha == BPO2017_SHIPPED_SHA256, f"SHA-256 mismatch on {BPO2017_SHIPPED_NAME}: {pn_sha}")

    for rel, expected in PUBLIC_DATA_SHA256.items():
        p = in_dir / rel
        require(p.is_file(), f"Missing public Tier 2 input: {p}")
        actual = sha256(p.read_bytes()).hexdigest()
        require(actual == expected, f"SHA-256 mismatch on {rel}: {actual} != {expected}")

    # Load Tier 1 certified tension bounds for N_Z2 and longitudinal bolts directly from exact_rational
    cor = cm.verify_paper1_corollaries()
    a, r_val, A_cap, k0 = cor["a"], cor["r"], cor["A_cap"], cor["k_0"]
    pi_iv = cor["pi_iv"]
    pi2 = cm.iv_mul(pi_iv, pi_iv)
    V_iv = cor["V1_iv"]
    sq10_3 = cm.sqrt_bounds(10)[1] / 3
    s_r = r_val + r_val * r_val / (2 * (1 - r_val))
    s_A = A_cap + A_cap * A_cap / (2 * (1 - A_cap))
    ext4_r = (k0 ** 4) * cm.exp_bounds(sq10_3 * s_r)[1]
    vol_nz2 = (cm.F(1, 2) / ext4_r, cm.F(1, 2) * ext4_r)
    pref_gmu = cm.iv_div(cm.iv_mul((a ** 3, a ** 3), pi2), (2 * V_iv[0], 2 * V_iv[1]))
    mu_nz2_iv = cm.iv_mul(pref_gmu, vol_nz2)
    mu_nz2_lo, mu_nz2_hi = float(mu_nz2_iv[0]), float(mu_nz2_iv[1])

    bolt_dev = cm.exp_bounds(sq10_3 * s_A)[1] - 1
    Pi_B_iv = (pi_iv[0] * a * a * (1 - bolt_dev), pi_iv[1] * a * a * (1 + bolt_dev))
    mu_bolt_iv = cm.iv_mul(pref_gmu, Pi_B_iv)
    mu_bolt_mid = 0.5 * (float(mu_bolt_iv[0]) + float(mu_bolt_iv[1]))
    lg_bolt_xi1 = float(np.log10(mu_bolt_mid))

    gstar_path = in_dir / "models_8084351/models_1.0.0/models_data/g_star.dat"
    v2_hd_dir = in_dir / "ceffyl_v2.0.0/ceffyl_data/30f_fs{hd}_ceffyl "

    vos = VOSBackground(gstar_path, pn_path)
    ds_hd = CeffylDataset(v2_hd_dir, n_bins=14)
    phi_eqA1, W_eqA1 = ds_hd.build_bhb_quadrature(prior="eqA1", n_bhb=121)

    # Check exact null-posterior clamping weight at the lower ceffyl grid edge log10(rho) = -9.0
    lrho_null = 0.5 * np.log10(np.maximum(phi_eqA1, 1e-300))
    idx_null = np.searchsorted(ds_hd.binedges, lrho_null) - 1
    oob_lo_null = idx_null < 0
    oob_hi_null = np.any(idx_null >= ds_hd.n_grid, axis=1)
    ll_null = np.sum(ds_hd.dens[ds_hd._bin_rows, np.clip(idx_null, 0, ds_hd.n_grid - 1)], axis=1)
    ll_null = np.where(oob_hi_null, -1e30, ll_null)
    w_post_null = W_eqA1 * np.exp(ll_null - np.max(ll_null))
    w_post_null /= np.sum(w_post_null)
    clamp_pct = [100.0 * float(np.sum(w_post_null[oob_lo_null[:, b]])) for b in range(14)]
    require(clamp_pct[13] < 0.55 and max(clamp_pct[:11]) < 1e-3, f"unexpected ceffyl clamping: {clamp_pct}")

    # 1. Base VOS STABLE-N grid and spline scaling
    lg_base = np.linspace(-14.0, -5.0, 181)
    h2om_base = vos.compute_spectrum_grid(
        ds_hd.freqs, lg_base, Gamma_GW=50.0, Gamma_tot_fn=None, E_fn=None,
        model="stable_n", kmax=100000, n_f1=360, n_t=6000,
    )
    splines = [CubicSpline(lg_base, np.log10(np.maximum(h2om_base[:, j], 1e-300))) for j in range(14)]

    def scaled_table(lg_eval, f_gw):
        lg_arg = lg_eval - np.log10(f_gw)
        out = np.empty((len(lg_eval), 14), dtype=np.float64)
        add_log = 2.0 * np.log10(f_gw)
        for j in range(14):
            out[:, j] = 10.0 ** (splines[j](lg_arg) + add_log)
        return out

    # 2. Wide uniform prior [-14, -6] vs Physical EFT bolt prior xi >= 1 ([-14, lg_bolt_xi1])
    # Use the exact same 0.05-dex grid points under both priors so K_max at -10.20 is identical.
    lg_wide = np.linspace(-14.0, -6.0, 161)
    fit_A1_wide = ds_hd.evaluate_1d_fit(lg_wide, scaled_table(lg_wide, 1.0), phi_eqA1, W_eqA1, include_np_only=False)["joint"]
    fit_B_nz2 = ds_hd.evaluate_1d_fit(lg_wide, scaled_table(lg_wide, 0.625), phi_eqA1, W_eqA1, include_np_only=False)["joint"]

    lg_bolt_phys = np.unique(np.concatenate([lg_wide[lg_wide <= lg_bolt_xi1], np.array([lg_bolt_xi1])]))
    fit_bolt_A1_phys = ds_hd.evaluate_1d_fit(lg_bolt_phys, scaled_table(lg_bolt_phys, 1.0), phi_eqA1, W_eqA1, include_np_only=False)["joint"]

    # Bolt Regime B1/B integrated templates computed from Tier 1 V_iv and Pi_B_iv (v_B^T D v_B = 2)
    V_mid = 0.5 * (float(V_iv[0]) + float(V_iv[1]))
    Pi_B_mid = 0.5 * (float(Pi_B_iv[0]) + float(Pi_B_iv[1]))
    alpha_bolt_sq = (V_mid * 2.0) / (Pi_B_mid ** 2)
    f_gw_bolt_B1 = 50.0 / (50.0 + 30.0 * alpha_bolt_sq)
    f_gw_bolt_B = 50.0 / (50.0 + (30.0 + 100.0 / np.pi) * alpha_bolt_sq)
    h2om_bolt_B1_phys = vos.compute_spectrum_grid(
        ds_hd.freqs, lg_bolt_phys, Gamma_GW=50.0,
        Gamma_tot_fn=lambda g, e: 50.0 / f_gw_bolt_B1, E_fn=None,
        model="stable_n", kmax=100000, n_f1=360, n_t=6000,
    )
    fit_bolt_B1_phys = ds_hd.evaluate_1d_fit(lg_bolt_phys, h2om_bolt_B1_phys, phi_eqA1, W_eqA1, include_np_only=False)["joint"]
    h2om_bolt_B_phys = vos.compute_spectrum_grid(
        ds_hd.freqs, lg_bolt_phys, Gamma_GW=50.0,
        Gamma_tot_fn=lambda g, e: 50.0 / f_gw_bolt_B, E_fn=None,
        model="stable_n", kmax=100000, n_f1=360, n_t=6000,
    )
    fit_bolt_B_phys = ds_hd.evaluate_1d_fit(lg_bolt_phys, h2om_bolt_B_phys, phi_eqA1, W_eqA1, include_np_only=False)["joint"]

    xi_k01_A1 = ((mu_nz2_lo / (10.0 ** fit_A1_wide["k01"])) ** (1.0 / 3.0),
                 (mu_nz2_hi / (10.0 ** fit_A1_wide["k01"])) ** (1.0 / 3.0))
    xi_k01_B = ((mu_nz2_lo / (10.0 ** fit_B_nz2["k01"])) ** (1.0 / 3.0),
                (mu_nz2_hi / (10.0 ** fit_B_nz2["k01"])) ** (1.0 / 3.0))
    require(abs(xi_k01_A1[0] - 18.133) < 0.002 and abs(xi_k01_A1[1] - 18.156) < 0.002, f"N_Z2 A1 K=0.1: {xi_k01_A1}")
    require(abs(xi_k01_B[0] - 13.085) < 0.002 and abs(xi_k01_B[1] - 13.102) < 0.002, f"N_Z2 B K=0.1: {xi_k01_B}")
    require(fit_A1_wide["B10"] < 1.0 and fit_bolt_A1_phys["B10"] > 1.7, "prior sensitivity check")
    require(abs(fit_bolt_B1_phys["B10"] - 1.0) < 1e-10 and abs(fit_bolt_B_phys["B10"] - 1.0) < 1e-10, "Bolt B1/B B10")

    # 3. Bolt CMB Dark Radiation Delta N_eff (SM-only g_*(T)) across xi in {1, 2, 5, 10}:
    #    Evaluate BOTH at the physical 4D EFT ceiling T_form = M_KK(xi) AND the conventional GUT upper benchmark T_form = 10^16 GeV.
    A1_u = cumulative_trapezoid(vos.a_u * vos.t_u, vos.lt_u, initial=0.0)
    gdat = np.loadtxt(gstar_path)
    T_tab, gs_tab, grho_tab = gdat[:, 0], gdat[:, 2], gdat[:, 3]
    gs0, grho0 = float(gs_tab[0]), float(grho_tab[0])

    def t_of_T_GeV(T_GeV):
        gs = float(np.interp(T_GeV, T_tab, gs_tab))
        a_val = (T0_GEV / T_GeV) * (gs0 / gs) ** (1.0 / 3.0)
        return float(np.exp(np.interp(np.log(a_val), vos.la_u, vos.lt_u)))

    t_CMB = t_of_T_GeV(3e-10)
    h2_Om_1nu_CMB = (H_PARAM ** 2) * OM_RAD0 * ((7.0 / 4.0) * (4.0 / 11.0) ** (4.0 / 3.0) / grho0)
    # Derive M_KK(xi=1) in GeV directly from Tier 1 certified intervals: M_KK = 32*pi^5 / sqrt(2V) * a^(9/2) * M_P
    pi4 = cm.iv_mul(pi2, pi2)
    sqrt_2V = cm.iv_sqrt((2 * V_iv[0], 2 * V_iv[1]))
    sqrt_a = cm.iv_sqrt((a, a))
    M11_MP_iv = cm.iv_mul(cm.iv_div(cm.iv_mul((cm.F(16), cm.F(16)), pi4), sqrt_2V), cm.iv_mul((a ** 3, a ** 3), sqrt_a))
    MKK_GeV_iv = cm.iv_mul(cm.iv_mul(M11_MP_iv, cm.iv_mul((2 * pi_iv[0], 2 * pi_iv[1]), (a, a))), cor["MP_GeV_iv"])
    MKK_xi1_GeV = 0.5 * (float(MKK_GeV_iv[0]) + float(MKK_GeV_iv[1]))

    def eval_dr(xi_v, T_form_GeV):
        t_form = t_of_T_GeV(T_form_GeV)
        Gmu = mu_bolt_mid / (xi_v ** 3)
        Gamma_tot = 50.0 / f_gw_bolt_B
        gamma = Gamma_tot * Gmu
        m = (vos.t_u >= t_form) & (vos.t_u <= t_CMB)
        lt, ts, a_s, C_s, alp_s = vos.lt_u[m], vos.t_u[m], vos.a_u[m], vos.C_u[m], vos.alp_u[m]
        td = np.minimum(t_CMB, (1.0 + alp_s / gamma) * ts)
        dA1 = np.maximum(np.interp(np.log(td), vos.lt_u, A1_u) - np.interp(lt, vos.lt_u, A1_u), 0.0)
        om_loops = float((8.0 * np.pi / (3.0 * H0_SI ** 2)) * (H_PARAM ** 2) * Gamma_tot * (Gmu ** 2) * np.trapezoid((F_EFF * C_s / (alp_s * ts ** 3)) * (a_s ** 3) * dA1, lt))
        om_dir = float((8.0 * np.pi / (3.0 * H0_SI ** 2)) * (H_PARAM ** 2) * Gmu * np.trapezoid((np.sqrt(2.0) - F_EFF) * C_s * (a_s ** 4) / (ts ** 2), lt))
        return (((1.0 - f_gw_bolt_B) * om_loops) / h2_Om_1nu_CMB, om_dir / h2_Om_1nu_CMB)

    dr_gut = {}
    dr_mkk = {}
    for xi_v in (1.0, 2.0, 5.0, 10.0):
        dr_gut[int(xi_v)] = eval_dr(xi_v, 1e16)
        dr_mkk[int(xi_v)] = eval_dr(xi_v, MKK_xi1_GeV * (xi_v ** (-4.5)))
        require(dr_gut[int(xi_v)][0] < dr_gut[int(xi_v)][1], f"GUT loop < dir_max failed at xi={xi_v}")
        require(dr_mkk[int(xi_v)][0] < dr_mkk[int(xi_v)][1], f"M_KK loop < dir_max failed at xi={xi_v}")

    print("TIER2_PTA_AUDIT=PASS (CONDITIONAL IEEE-754 OBSERVATIONAL FIT)")
    print(f"  CEFFYL_LOWER_EDGE_CLAMP: bin14={clamp_pct[13]:.4f}% (<0.55%) max_bins_1_11={max(clamp_pct[:11]):.6f}% (<1e-3%)")
    print(f"  WIDE_PRIOR_[-14,-6]_A1:  B10={fit_A1_wide['B10']:.4f} K_max={fit_A1_wide['K_max']:.3f} at log10(Gmu)={fit_A1_wide['map']:.3f} K01={fit_A1_wide['k01']:.3f}")
    print(f"  WIDE_PRIOR_[-14,-6]_NZ2_B(fGW=5/8): B10={fit_B_nz2['B10']:.4f} K_max={fit_B_nz2['K_max']:.3f}")
    print(f"  BOLT_PHYS_PRIOR_[-14,{lg_bolt_xi1:.3f}]_A1: B10={fit_bolt_A1_phys['B10']:.4f} K_max={fit_bolt_A1_phys['K_max']:.3f} at log10(Gmu)={fit_bolt_A1_phys['map']:.3f}")
    print(f"  BOLT_PHYS_PRIOR_B1/B:    B10_B1={fit_bolt_B1_phys['B10']:.10f} B10_B={fit_bolt_B_phys['B10']:.10f}")
    print(f"  N_Z2_K01_EQA1: A1 xi>=[{xi_k01_A1[0]:.3f}, {xi_k01_A1[1]:.3f}] | B xi>=[{xi_k01_B[0]:.3f}, {xi_k01_B[1]:.3f}] (flat-bulk proxy)")
    print(f"  BOLT_CMB_DNEFF(T_form=M_KK(xi),SM_g*): xi=1 loop={dr_mkk[1][0]:.3e} dir_max={dr_mkk[1][1]:.3e} | xi=5 loop={dr_mkk[5][0]:.3e} dir_max={dr_mkk[5][1]:.3e}")
    print(f"  BOLT_CMB_DNEFF(T_form=1e16GeV,SM_g*):  xi=1 loop={dr_gut[1][0]:.3e} dir_max={dr_gut[1][1]:.3e} | xi=5 loop={dr_gut[5][0]:.3e} dir_max={dr_gut[5][1]:.3e}")


if __name__ == "__main__":
    main()
