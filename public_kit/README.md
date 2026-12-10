# Public Verification Kit for Paper 2 (v6): M-Theory on a Joyce $G_2$-Manifold at $a = 1/250$

This folder is the standalone verification kit (`27` files including `SHA256SUMS.txt`, MIT License in `LICENSE`) for the manuscript:

> **Exact topology, generalized symmetries, Kaluza--Klein spectrum, and Swampland structure of M-theory on a Joyce $G_2$-manifold at $a = 1/250$**.

The kit imports typed rational scalars from the companion computer-assisted existence proof (Paper 1, frozen edition SHA-256 `1ab3381dbdc97d169370dc5b55f08487c6f6b60a7564a50d4cbbb1c24aa4a047`; Tier 1 verification kit archived on Zenodo, DOI `10.5281/zenodo.24940466`) and five active pure-integer/exact-rational witness certificates in `inputs/certificates/`. Every file in `inputs/` is loaded and checked at runtime (zero unused certificate files).

## Quick Start (~15 Seconds, Python 3 Standard Library Only)

### Tier 1 Prerequisites
- Python 3.9+ (standard library only; zero `pip` packages required)

### Run All Tier 1 Verification Checks

```bash
bash replay_all.sh
```

In roughly 15 seconds on a single CPU, `replay_all.sh`:
1. Verifies all `26` tracked files against `SHA256SUMS.txt` (enforcing the exact pinned file set).
2. Runs an abstract syntax tree (AST) purity audit across all `12` scripts in `exact_rational/` (`0` bare `assert` statements, `0` floating-point literals, `0` `float()` calls, `0` third-party numerical imports) and rejects any floating-point token across all `6` JSON files in `inputs/`.
3. Re-proves the Paper 1 metric corollaries (`k_g < k_0`, strict `k_0^7 > k_g^9`, repriced pointwise bound $A_{\mathrm{pt}} < A_{\mathrm{cap}}$ at $r_* = 731/500000$ including Paper 1's local point term $1.400300160001$, $\mathrm{Vol}(M_7, g_1)$, and global harmonic Loewner factors $B_r, B_A$ combining the imported `AXION43.json` background factor $B_{\mathrm{bg}} = 1.000603383$ with $\exp(s\sqrt{31}/3)$).
4. Executes all six section verifiers (`verify_sec2_topology.py` through `verify_sec7_strings.py`) from scratch in pure exact integer and `fractions.Fraction` arithmetic (including exact integer Smith normal form across all `18,304` CW cells and exact `im_Z(delta_3)` integral-cohomology verification of all 78 cup pairs in $H^4(M_7,\mathbb{Z})$).
5. Runs `18` fail-loud live-perturbation negative controls (catching `VerificationError` exclusively) and, when `G2_PAPER2_TEX` is set or `../manuscript/paper2_v6.tex` is present, checks that all 73 live computed exact-rational interval strings (including all 14 rows of Table 4 in $M_P$ and GeV) appear in `paper2_v6.tex` (in standalone mode without the manuscript, it explicitly reports `MANUSCRIPT_CLAIMS=SKIPPED`).
6. Leaves this directory completely unmodified (zero `__pycache__` files created).

You may also verify file integrity manually with:

```bash
shasum -a 256 -c SHA256SUMS.txt   # macOS
# sha256sum -c SHA256SUMS.txt    # Linux
```

A clean-room standalone reference output is saved in `REFERENCE_VERIFICATION.txt`. If you save your own output log, redirect it to a separate path such as `/tmp/my_replay.log` so you do not modify `REFERENCE_VERIFICATION.txt`.

## Optional Manuscript Cross-Check

When running from a standalone unpacked copy of `public_kit/`, you can cross-check the manuscript LaTeX source explicitly:

```bash
G2_PAPER2_TEX=/path/to/paper2_v6.tex bash replay_all.sh
```

## Optional Tier 2 Observational PTA Audit (~35 Seconds, IEEE-754)

The pulsar-timing array (PTA) Bayes factor and cosmic microwave background (CMB) dark-radiation calculations in Section 7 necessarily read external public IEEE-754 `.npy`/`.dat` datasets and require `numpy` and `scipy`. They are strictly quarantined in `tier2_pta/`.

The 311-point radiation-era loop-power spectrum `tier2_pta/bpo2017_Pn_rad_from_1709.02693_eps.npz` (11 KB, decoded from the public `arXiv:1709.02693` EPS figure of Blanco-Pillado & Olum 2017) is bundled directly inside `tier2_pta/` and verified by SHA-256. To run Tier 2 alongside Tier 1, download the two public Zenodo archives (`10.5281/zenodo.21844115` for `ceffyl` v2.0.0 and `10.5281/zenodo.8084351` for `models_1.0.0.tar.gz`) and point `G2_PTA_INPUTS_DIR` to a directory containing these four SHA-256-authenticated public files checked in `tier2_pta/run_pta_audit.py` (`PUBLIC_DATA_SHA256`):
- `models_8084351/models_1.0.0/models_data/g_star.dat` (Zenodo DOI `10.5281/zenodo.8084351`, `models_1.0.0.tar.gz`)
- `ceffyl_v2.0.0/ceffyl_data/30f_fs{hd}_ceffyl /density.npy` (Zenodo DOI `10.5281/zenodo.21844115`; note the literal trailing space in the upstream Zenodo directory name `30f_fs{hd}_ceffyl `)
- `ceffyl_v2.0.0/ceffyl_data/30f_fs{hd}_ceffyl /freqs.npy`
- `ceffyl_v2.0.0/ceffyl_data/30f_fs{hd}_ceffyl /log10rhogrid.npy`

```bash
G2_PTA_INPUTS_DIR=/path/to/public_pta_inputs bash replay_all.sh
```

When `G2_PTA_INPUTS_DIR` is unset, `replay_all.sh` explicitly prints `TIER2_PTA_AUDIT=SKIPPED`.

## What Tier 1 Recomputes vs. What It Imports

- **Directly recomputed from scratch:** Paper 1 contraction/repricing corollaries ($k_g < k_0$, $k_0^7 > k_g^9$, $A_{\mathrm{pt}} < A_{\mathrm{cap}}$ including the local point term), $\mathrm{Vol}(M_7, g_1)$, full $18{,}304$-cell CW complex ($k=0,\dots,7$, $\chi=0$, all $\partial_k\partial_{k+1}=0$), exact integral homology $H_k(M_7,\mathbb{Z})$ via exact integer Smith normal form across all 8 degrees, exact $\mathbb{F}_2$ Betti ranks, $13{,}744$-cell integral diagonal $\Delta$, smooth-probe linking numbers $\mathrm{lk}(\tau_2, N_{\mathbb{Z}_2})=1/2$ and $\mathrm{lk}(P_i, P_j)=\bigl(\begin{smallmatrix}0&1/2\\1/2&0\end{smallmatrix}\bigr)$, triviality of all 7 half-translation generators on all 4 torsion classes, non-tautological $t_1/t_2$ identification, Steenrod squares on $H^*(M_7,\mathbb{F}_2)$, rational $\sigma_0^*$ cohomology parity and fixed-set Euler characteristic $L(\sigma_0)=\chi(\operatorname{Fix}(\sigma_0))=48$ (with exact stabilizers $2 \times \langle\beta\rangle + 2 \times \langle\gamma\rangle$ on the four $\chi=0$ components; $\bar{\nu}=0$ and $\nu \equiv 24 \pmod{48}$ are proved analytically in Section 2), dual $[12,5]/[12,7]$ codes, local $\mathbb{RP}^3$ extension, $4{,}096$-coset dyon table, KK spectral enclosures, exact SVP proof that $\min_{q \neq 0 \in \Lambda^*} q^\top D^{-1} q = 3/2$, 72-vertex bulk-cone KK SDC polytope & 56 ambient $E_{7(7)}$ ray checks, 14-scale ladder & dynamic $\xi \in \{1,4\}$ 11D dimensional-scaling checks, $\mathrm{Cl}(7)$ chirality, full from-scratch reconstruction of all 217 symmetry-fixed associative components directly from $\Gamma$ (68 nonempty half-translations, 402 sheets, exact cap/neck tuples, periods, 43D charges, from-scratch $b_1 \ge 1$, and 8/68 normal-bundle degrees, verified in exact 217/217 bijection against `fixed_loci.json`), exact tube separations ($1/2, 1/4$) and Almgren confinement numerical margin ($> 2.23$), all 23,436 pairwise associative audits, exhaustive search over all 20,159 bulk-0D triples, 54-species anomaly inflow & McLean $\chi + 3\sigma = -\frac{3}{2} n_{\mathrm{blow}}$ check across all 88 components, `Fam 1` $4+4$ split, and all 19,096 M2--M5 pair strata.
- **Imported witness certificates (checked for internal algebraic invariants, not regenerated from raw upstream solver runs):** Paper 1 scalar caps in `inputs/paper1_frozen_inputs.json`; the `g_0 <-> D` background Loewner bound $B_{\mathrm{bg}} = 1.000603383$ and lattice bases in `AXION43.json` (duality `P_cols * (B4/8)^T = I_43`, $D$-orthogonality, and SVP minimality are re-proved in-kit); `fixed_loci.json` (cross-checked in exact 217/217 bijection against the from-scratch $\Gamma$ reconstruction in-kit); and the sparse bounding/cocycle chains `W3, W4a_1, W4b_1, W4a_W0, W4b_W0, U1_Z, U2_Z` (whose exact boundary/coboundary equations are verified in-kit).
