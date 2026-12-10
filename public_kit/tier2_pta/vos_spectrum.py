"""Independent frequency-resolved VOS + LambdaCDM + Saikawa-Shirai cosmic-string SGWB solver.

Computes h^2 Omega_GW(f) across radiation and matter domination (including surviving
loops formed in radiation era decaying in matter era, exact VOS correlation length
and velocity ODEs with alpha_dot*t_* Jacobian, Saikawa-Shirai g_*(T)/g_*s(T), and
exact harmonic summation over Blanco-Pillado & Olum (2017) numerical radiation-era
P_k or pure cusp q=4/3 weights).
"""
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid

# Planck 2018 cosmological parameters (matching PTArcade models_utils.py)
H_PARAM = 0.674
H0_OVER_H = 100.0 * 1e3 / 3.085677581491367e22  # s^-1
H0_SI = H_PARAM * H0_OVER_H
OM_LAMBDA = 0.6847
OM_MATTER = 0.3153
OM_RAD0 = 9.2188e-5
T0_GEV = 2.7255 * 8.617333262e-14  # GeV

# VOS network parameters (Afzal et al. 2306.16219 S5.4, Eqs. 43-45)
C_TILDE = 0.23
ALPHA_L = 0.37
F_EFF = 0.1


class VOSBackground:
    """Precomputed LambdaCDM + Saikawa-Shirai + VOS network evolution."""

    def __init__(self, gstar_path, pn_npz_path, n_a=25000, n_lt=40000):
        gdat = np.loadtxt(gstar_path)
        T_tab, gs_tab, grho_tab = gdat[:, 0], gdat[:, 2], gdat[:, 3]
        gs0, grho0 = gs_tab[0], grho_tab[0]

        a_tab = ((T0_GEV / T_tab) * (gs0 / gs_tab) ** (1.0 / 3.0))[::-1]
        G_tab = ((grho_tab / grho0) * (gs0 / gs_tab) ** (4.0 / 3.0))[::-1]
        self.la_tab = np.log(a_tab)
        self.G_tab = G_tab

        self.la_grid = np.linspace(np.log(1e-30), 0.0, n_a)
        H_grid = self.H_of_la(self.la_grid)
        t_grid = 0.5 / H_grid[0] + cumulative_trapezoid(1.0 / H_grid, self.la_grid, initial=0.0)
        lt_grid = np.log(t_grid)
        self.t0 = float(t_grid[-1])

        def k_vos(v):
            return (
                (2.0 * np.sqrt(2.0) / np.pi)
                * (1.0 - v**2)
                * (1.0 + 2.0 * np.sqrt(2.0) * v**3)
                * (1.0 - 8.0 * v**6)
                / (1.0 + 8.0 * v**6)
            )

        def vos_rhs(la, y):
            xic, v = y
            H = self.H_of_la(la)
            t = np.exp(np.interp(la, self.la_grid, lt_grid))
            Ht = H * t
            dxic = ((1.0 + v**2) * Ht * xic + 0.5 * C_TILDE * v - xic) / Ht
            dv = (1.0 - v**2) * (k_vos(v) / xic - 2.0 * Ht * v) / Ht
            return [dxic, dv]

        sol = solve_ivp(vos_rhs, (self.la_grid[0], 0.0), [0.271, 0.662],
                        t_eval=self.la_grid, rtol=1e-10, atol=1e-12)
        if not sol.success:
            raise RuntimeError(f"VOS ODE integration failed: {sol.message}")
        xic_g, v_g = sol.y[0], sol.y[1]
        alpha_g = ALPHA_L * xic_g
        C_g = (C_TILDE / np.sqrt(2.0)) * v_g / (xic_g**3)
        dalp_g = np.gradient(alpha_g, lt_grid)

        self.rad_fixed = (float(xic_g[100]), float(v_g[100]), float(C_g[100]), float(alpha_g[100]))
        self.today_vals = (float(xic_g[-1]), float(v_g[-1]), float(C_g[-1]), float(alpha_g[-1]))

        # Resample onto a uniform ln(t) grid for O(1) linear lookup during loop integration
        self.lt_u = np.linspace(lt_grid[0], lt_grid[-1], n_lt)
        self.dlt_u = float(self.lt_u[1] - self.lt_u[0])
        self.t_u = np.exp(self.lt_u)
        self.la_u = np.interp(self.lt_u, lt_grid, self.la_grid)
        self.a_u = np.exp(self.la_u)
        self.alp_u = np.interp(self.lt_u, lt_grid, alpha_g)
        self.C_u = np.interp(self.lt_u, lt_grid, C_g)
        self.dalp_u = np.interp(self.lt_u, lt_grid, dalp_g)
        self.lt_grid = lt_grid

        # Load exact Blanco-Pillado & Olum (2017) radiation-era numerical P_n curve
        pn = np.load(pn_npz_path)
        self.ln_pts = pn["log10_n"]
        self.y_pts = pn["n43_Pn"]

    def H_of_la(self, la):
        a = np.exp(la)
        G = np.interp(la, self.la_tab, self.G_tab, left=self.G_tab[0], right=1.0)
        return H0_SI * np.sqrt(OM_LAMBDA + OM_MATTER * a ** (-3) + OM_RAD0 * G * a ** (-4))

    def harmonic_weights(self, model="stable_n", kmax=100000):
        k = np.arange(1, kmax + 1, dtype=np.float64)
        if model == "stable_n":
            Pk = np.interp(np.log10(k), self.ln_pts, self.y_pts) * (k ** (-4.0 / 3.0))
        elif model == "stable_c":
            Pk = k ** (-4.0 / 3.0)
        elif model == "stable_k":
            Pk = k ** (-5.0 / 3.0)
        elif model == "stable_m":
            Pk = np.zeros_like(k)
            Pk[0] = 1.0
        else:
            raise ValueError(f"Unknown harmonic model {model!r}")
        return k, Pk / np.sum(Pk)

    def compute_spectrum_single(self, freqs_hz, Gmu_eff, Gamma_GW=50.0, Gamma_tot=50.0,
                                model="stable_n", kmax=100000, n_f1=360, n_t=6000):
        """Compute h^2 Omega_GW(freqs_hz) for a single effective tension and radiation rates."""
        k_arr, wk_arr = self.harmonic_weights(model=model, kmax=kmax)
        lf1_grid = np.linspace(
            np.log10(freqs_hz[0] / float(kmax)) - 0.05,
            np.log10(freqs_hz[-1]) + 0.05,
            n_f1,
        )
        f1_grid = 10.0**lf1_grid
        lt_int = np.linspace(np.log(1e-34), self.lt_grid[-1], n_t)
        t_int = np.exp(lt_int)
        a_int = np.exp(np.interp(lt_int, self.lt_grid, self.la_grid))
        a2t_int = (a_int**2) * t_int  # = a^5 * a^-3 * t

        gamma = Gamma_tot * Gmu_eff
        l_star_rhs = (self.alp_u + gamma) * self.t_u
        if not np.all(np.diff(l_star_rhs) > 0):
            raise RuntimeError("Non-monotone loop formation time map (alpha+gamma)*t*")
        ln_rhs = np.log(l_star_rhs)
        K_star_u = (
            F_EFF
            * self.C_u
            * (self.a_u**3)
            / (self.alp_u * (self.alp_u + gamma + self.dalp_u) * (self.t_u**4))
        )
        pref = (8.0 * np.pi / (3.0 * H0_SI**2)) * (Gmu_eff**2) * Gamma_GW * (H_PARAM**2)
        om1 = np.zeros(n_f1, dtype=np.float64)
        lt_min_cut = np.log(1e-36)
        lt_u0 = self.lt_u[0]
        inv_dlt = 1.0 / self.dlt_u
        max_idx = len(self.lt_u) - 2

        for jf, f in enumerate(f1_grid):
            rhs = (2.0 / f) * a_int + gamma * t_int
            m = (rhs >= l_star_rhs[0]) & (rhs <= l_star_rhs[-1])
            if not np.any(m):
                continue
            lt_s = np.interp(np.log(rhs[m]), ln_rhs, self.lt_u)
            val = (lt_s < lt_int[m]) & (lt_s > lt_min_cut)
            if not np.any(val):
                continue
            lt_sv = lt_s[val]
            u_idx = (lt_sv - lt_u0) * inv_dlt
            i0 = np.clip(u_idx.astype(np.int32), 0, max_idx)
            fr = u_idx - i0
            Ks = K_star_u[i0] * (1.0 - fr) + K_star_u[i0 + 1] * fr
            ig = np.zeros(n_t, dtype=np.float64)
            ig[np.where(m)[0][val]] = a2t_int[m][val] * Ks
            om1[jf] = pref * (2.0 / f) * np.trapezoid(ig, lt_int)

        lom1 = np.log10(np.maximum(om1, 1e-300))
        out = np.zeros(len(freqs_hz), dtype=np.float64)
        for j, fj in enumerate(freqs_hz):
            lfk = np.log10(fj / k_arr)
            u = (lfk - lf1_grid[0]) / (lf1_grid[1] - lf1_grid[0])
            iu = np.clip(np.floor(u).astype(np.int32), 0, n_f1 - 2)
            fr = np.clip(u - iu, 0.0, 1.0)
            vals = lom1[iu] * (1.0 - fr) + lom1[iu + 1] * fr
            out[j] = np.sum(wk_arr * (10.0**vals))
        return out

    def compute_spectrum_grid(self, freqs_hz, lg_grid, Gamma_GW=50.0, Gamma_tot_fn=None,
                              E_fn=None, model="stable_n", kmax=100000, n_f1=360, n_t=6000):
        """Compute full (len(lg_grid), len(freqs_hz)) table of h^2 Omega_GW(f)."""
        k_arr, wk_arr = self.harmonic_weights(model=model, kmax=kmax)
        lf1_grid = np.linspace(
            np.log10(freqs_hz[0] / float(kmax)) - 0.05,
            np.log10(freqs_hz[-1]) + 0.05,
            n_f1,
        )
        f1_grid = 10.0**lf1_grid
        lt_int = np.linspace(np.log(1e-34), self.lt_grid[-1], n_t)
        t_int = np.exp(lt_int)
        a_int = np.exp(np.interp(lt_int, self.lt_grid, self.la_grid))
        a2t_int = (a_int**2) * t_int

        h_idx_list = []
        df1 = lf1_grid[1] - lf1_grid[0]
        for fj in freqs_hz:
            lfk = np.log10(fj / k_arr)
            u = (lfk - lf1_grid[0]) / df1
            iu = np.clip(np.floor(u).astype(np.int32), 0, n_f1 - 2)
            fr = np.clip(u - iu, 0.0, 1.0)
            h_idx_list.append((iu, fr))

        lt_min_cut = np.log(1e-36)
        lt_u0 = self.lt_u[0]
        inv_dlt = 1.0 / self.dlt_u
        max_idx = len(self.lt_u) - 2
        out = np.zeros((len(lg_grid), len(freqs_hz)), dtype=np.float64)

        for idx_g, lg in enumerate(lg_grid):
            Gmu_core = 10.0**lg
            E_val = 1.0 if E_fn is None else float(E_fn(Gmu_core))
            Gmu_eff = Gmu_core * E_val
            Gamma_tot = Gamma_GW if Gamma_tot_fn is None else float(Gamma_tot_fn(Gmu_core, E_val))
            gamma = Gamma_tot * Gmu_eff
            l_star_rhs = (self.alp_u + gamma) * self.t_u
            if not np.all(np.diff(l_star_rhs) > 0):
                raise RuntimeError(f"Non-monotone formation time map at lg={lg}")
            ln_rhs = np.log(l_star_rhs)
            K_star_u = (
                F_EFF
                * self.C_u
                * (self.a_u**3)
                / (self.alp_u * (self.alp_u + gamma + self.dalp_u) * (self.t_u**4))
            )
            pref = (8.0 * np.pi / (3.0 * H0_SI**2)) * (Gmu_eff**2) * Gamma_GW * (H_PARAM**2)
            om1 = np.zeros(n_f1, dtype=np.float64)

            for jf, f in enumerate(f1_grid):
                rhs = (2.0 / f) * a_int + gamma * t_int
                m = (rhs >= l_star_rhs[0]) & (rhs <= l_star_rhs[-1])
                if not np.any(m):
                    continue
                lt_s = np.interp(np.log(rhs[m]), ln_rhs, self.lt_u)
                val = (lt_s < lt_int[m]) & (lt_s > lt_min_cut)
                if not np.any(val):
                    continue
                lt_sv = lt_s[val]
                u_idx = (lt_sv - lt_u0) * inv_dlt
                i0 = np.clip(u_idx.astype(np.int32), 0, max_idx)
                fr = u_idx - i0
                Ks = K_star_u[i0] * (1.0 - fr) + K_star_u[i0 + 1] * fr
                ig = np.zeros(n_t, dtype=np.float64)
                ig[np.where(m)[0][val]] = a2t_int[m][val] * Ks
                om1[jf] = pref * (2.0 / f) * np.trapezoid(ig, lt_int)

            lom1 = np.log10(np.maximum(om1, 1e-300))
            for j, (iu, fr) in enumerate(h_idx_list):
                vals = lom1[iu] * (1.0 - fr) + lom1[iu + 1] * fr
                out[idx_g, j] = np.sum(wk_arr * (10.0**vals))
        return out
