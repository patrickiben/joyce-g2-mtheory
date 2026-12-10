"""Compressed 14-bin Ceffyl KDE likelihood and deterministic 2D SMBHB quadrature.

Re-implements the ceffyl v2.0.0 compressed-likelihood grid evaluation
(searchsorted bin lookup, lower-edge clamping to bin 0, asymmetric upper cutoff
idx >= n_grid -> -1e30, and finite NaN density floor -36.0) together with the
Afzal et al. (2306.16219, Eq. A1) SMBHB power-law foreground quadrature.
An optional importance-sampled Monte Carlo helper (build_bhb_mc) is retained
for standalone diagnostics and is not executed during the default audit.
"""
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_trapezoid

H0_OVER_H = 100.0 * 1e3 / 3.085677581491367e22  # s^-1
F_YR = 1.0 / (365.25 * 86400.0)  # Hz

# Exact Eq. A1 of Afzal et al. (2306.16219) and PTArcade full-precision equivalent
MU_EQ_A1 = np.array([-15.6, 4.7], dtype=np.float64)
COV_EQ_A1 = 0.1 * np.array([[2.8, -0.026], [-0.026, 1.2]], dtype=np.float64)
MU_PTARCADE = np.array([-15.61492963, 4.70709637], dtype=np.float64)
COV_PTARCADE = np.array([[0.27871359, -0.00263617], [-0.00263617, 0.12415383]], dtype=np.float64)


class CeffylDataset:
    """Loaded 14-bin Ceffyl KDE free-spectrum dataset."""

    def __init__(self, dirpath, n_bins=14):
        d = Path(dirpath)
        self.name = str(d.name)
        self.freqs = np.load(d / "freqs.npy")[:n_bins]
        self.grid = np.load(d / "log10rhogrid.npy")
        dens = np.load(d / "density.npy")[0, :n_bins, :]
        self.dens = np.nan_to_num(dens, nan=-36.0)
        self.db = float(self.grid[1] - self.grid[0])
        self.binedges = np.append(self.grid - 0.5 * self.db, self.grid[-1])
        self.Tspan = float(1.0 / self.freqs[0])
        self.n_bins = n_bins
        self.n_grid = int(self.grid.shape[0])
        self.conv = (H0_OVER_H**2) / (8.0 * np.pi**4 * (self.freqs**5) * self.Tspan)
        self._bin_rows = np.arange(n_bins)[None, :]

    def build_bhb_quadrature(self, prior="eqA1", n_bhb=161, z_max=6.0):
        """Return (phi_bhb [M, 14], weights [M]) for deterministic 2D foreground integration."""
        if prior == "eqA1":
            mu, cov = MU_EQ_A1, COV_EQ_A1
            L = np.linalg.cholesky(cov)
            z = np.linspace(-z_max, z_max, n_bhb)
            dz = z[1] - z[0]
            w1 = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi) * dz
            w1 /= np.sum(w1)
            Z1, Z2 = np.meshgrid(z, z, indexing="ij")
            W = (w1[:, None] * w1[None, :]).ravel()
            pts = mu[:, None] + L @ np.vstack([Z1.ravel(), Z2.ravel()])
            logA, gam = pts[0], pts[1]
        elif prior == "ptarcade":
            mu, cov = MU_PTARCADE, COV_PTARCADE
            L = np.linalg.cholesky(cov)
            z = np.linspace(-z_max, z_max, n_bhb)
            dz = z[1] - z[0]
            w1 = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi) * dz
            w1 /= np.sum(w1)
            Z1, Z2 = np.meshgrid(z, z, indexing="ij")
            W = (w1[:, None] * w1[None, :]).ravel()
            pts = mu[:, None] + L @ np.vstack([Z1.ravel(), Z2.ravel()])
            logA, gam = pts[0], pts[1]
        elif prior == "flat":
            a_g = np.linspace(-18.0, -12.0, n_bhb)
            g_g = np.linspace(0.0, 7.0, n_bhb)
            A2, G2 = np.meshgrid(a_g, g_g, indexing="ij")
            logA, gam = A2.ravel(), G2.ravel()
            W = np.full(logA.size, 1.0 / logA.size, dtype=np.float64)
        else:
            raise ValueError(f"Unknown SMBHB prior {prior!r}")

        phi_bhb = (
            ((10.0**logA)[:, None] ** 2)
            / (12.0 * np.pi**2)
            * (F_YR ** (gam[:, None] - 3.0))
            * (self.freqs[None, :] ** (-gam[:, None]))
            / self.Tspan
        )
        return phi_bhb, W

    def build_bhb_mc(self, prior="eqA1", n_draws=200000, seed=20261204):
        """Independent unbiased importance-sampled MC cross-check for Eq. A1."""
        rng = np.random.default_rng(seed)
        if prior != "eqA1":
            raise ValueError("MC cross-check implemented for eqA1")
        # Proposal covers both Eq. A1 prior and NANOGrav high-likelihood tail (~3 sigma away)
        mu_p, cov_p = MU_EQ_A1, COV_EQ_A1
        mu_q = np.array([-15.0, 4.0], dtype=np.float64)
        cov_q = 2.5 * cov_p
        pts = rng.multivariate_normal(mu_q, cov_q, size=n_draws)
        logA, gam = pts[:, 0], pts[:, 1]
        # Exact log Radon-Nikodym importance weights log(p(x)/q(x))
        dp = pts - mu_p[None, :]
        dq = pts - mu_q[None, :]
        inv_p = np.linalg.inv(cov_p)
        inv_q = np.linalg.inv(cov_q)
        det_p = np.linalg.det(cov_p)
        det_q = np.linalg.det(cov_q)
        log_p = -0.5 * (np.sum((dp @ inv_p) * dp, axis=1) + np.log(det_p))
        log_q = -0.5 * (np.sum((dq @ inv_q) * dq, axis=1) + np.log(det_q))
        log_w = log_p - log_q
        m_w = np.max(log_w)
        W = np.exp(log_w - m_w)
        W /= np.sum(W)
        phi_bhb = (
            ((10.0**logA)[:, None] ** 2)
            / (12.0 * np.pi**2)
            * (F_YR ** (gam[:, None] - 3.0))
            * (self.freqs[None, :] ** (-gam[:, None]))
            / self.Tspan
        )
        return phi_bhb, W

    def _log_marg_L(self, phi_bhb, W, phi_cs_14):
        phi_tot = phi_bhb + phi_cs_14[None, :]
        lrho = 0.5 * np.log10(np.maximum(phi_tot, 1e-300))
        idx = np.searchsorted(self.binedges, lrho) - 1
        oob_hi = np.any(idx >= self.n_grid, axis=1)
        idx = np.clip(idx, 0, self.n_grid - 1)
        ll = np.sum(self.dens[self._bin_rows, idx], axis=1)
        ll = np.where(oob_hi, -1e30, ll)
        m_max = np.max(ll)
        return float(m_max + np.log(np.sum(W * np.exp(ll - m_max))))

    def _log_L_np_only(self, phi_cs_14):
        lrho = 0.5 * np.log10(np.maximum(phi_cs_14, 1e-300))
        idx = np.searchsorted(self.binedges, lrho) - 1
        if np.any(idx >= self.n_grid):
            return -1e30
        idx = np.clip(idx, 0, self.n_grid - 1)
        return float(np.sum(self.dens[np.arange(self.n_bins), idx]))

    def evaluate_1d_fit(self, lg_grid, h2om_table, phi_bhb, W, include_np_only=True):
        """Evaluate marginalized K(lg), Bayes factors, HPD intervals, q95, and K=0.1 crossing."""
        logZ0 = self._log_marg_L(phi_bhb, W, np.zeros(self.n_bins))
        logL_joint = np.array(
            [self._log_marg_L(phi_bhb, W, h2om * self.conv) for h2om in h2om_table],
            dtype=np.float64,
        )
        K_joint = np.exp(logL_joint - logZ0)
        res = {"logZ0": logZ0, "K_joint": K_joint, "joint": summarize_K_curve(lg_grid, K_joint)}
        if include_np_only:
            logL_np = np.array(
                [self._log_L_np_only(h2om * self.conv) for h2om in h2om_table],
                dtype=np.float64,
            )
            K_np = np.exp(np.clip(logL_np - logZ0, -700.0, 700.0))
            res["np_only"] = summarize_K_curve(lg_grid, K_np)
        return res


def summarize_K_curve(lg_grid, K_arr, n_fine=32001):
    """Exact 1D posterior summary from K(lg) = P(D|lg)/P(D|null) on flat prior [lg_min, lg_max]."""
    lg_fine = np.linspace(lg_grid[0], lg_grid[-1], n_fine)
    dl = float(lg_fine[1] - lg_fine[0])
    K_fine = np.interp(lg_fine, lg_grid, K_arr)
    area = float(np.trapezoid(K_fine, lg_fine))
    B10 = area / float(lg_grid[-1] - lg_grid[0])
    post = K_fine / area
    mean = float(np.trapezoid(lg_fine * post, lg_fine))
    std = float(np.sqrt(max(0.0, np.trapezoid((lg_fine - mean) ** 2 * post, lg_fine))))
    # Piecewise-linear interpolation attains its global peak on an exact node of lg_grid.
    peak_raw_i = int(np.argmax(K_arr))
    lg_map = float(lg_grid[peak_raw_i])
    K_max = float(K_arr[peak_raw_i])
    peak_i = int(np.argmax(K_fine))
    cdf = cumulative_trapezoid(post, lg_fine, initial=0.0)
    q95 = float(np.interp(0.95, cdf, lg_fine))

    def exact_hpd(level):
        order = np.argsort(post)[::-1]
        cs = np.cumsum(post[order]) * dl
        k_idx = int(np.searchsorted(cs, level))
        thr = float(post[order[min(k_idx, len(order) - 1)]])
        # Check if threshold coincides with flat left plateau (Footnote 6 of Afzal et al. 2306.16219)
        plateau_hit = bool(thr <= post[0] * (1.0 + 1e-5))
        if plateau_hit and K_max > 1.02:
            right = np.where((K_fine[peak_i:-1] >= 1.0) & (K_fine[peak_i + 1 :] < 1.0))[0]
            if len(right) > 0:
                ir = peak_i + int(right[-1])
                u_fn6 = float(
                    lg_fine[ir] + (1.0 - K_fine[ir]) / (K_fine[ir + 1] - K_fine[ir]) * dl
                )
                cu = float(np.interp(u_fn6, lg_fine, cdf))
                # Only valid if total mass left of u_fn6 is at least `level`!
                if cu >= level:
                    lo_fn6 = float(np.interp(cu - level, cdf, lg_fine))
                    return {"lo": lo_fn6, "hi": u_fn6, "disjoint": False, "fn6_plateau": True}
        mask = post >= thr
        idx = np.where(mask)[0]
        disjoint = bool(np.any(np.diff(idx) > 1))
        return {"lo": float(lg_fine[idx[0]]), "hi": float(lg_fine[idx[-1]]),
                "disjoint": disjoint, "fn6_plateau": False}

    h68 = exact_hpd(0.68)
    h95 = exact_hpd(0.95)
    # Rightmost crossing of K = 0.1 (from >= 0.1 to < 0.1)
    cross = np.where((K_fine[:-1] >= 0.1) & (K_fine[1:] < 0.1))[0]
    if len(cross) > 0:
        ic = int(cross[-1])
        k01 = float(lg_fine[ic] + (0.1 - K_fine[ic]) / (K_fine[ic + 1] - K_fine[ic]) * dl)
    else:
        k01 = float("nan")
    return {
        "B10": B10,
        "mean": mean,
        "std": std,
        "map": lg_map,
        "K_max": K_max,
        "hpd68": h68,
        "hpd95": h95,
        "q95": q95,
        "k01": k01,
    }
