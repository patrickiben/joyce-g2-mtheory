# M-theory on a Joyce G₂ manifold

**Which features of four-dimensional physics can you infer from the shape of seven extra dimensions?** On a Joyce manifold, the answer depends on what you know about the space. Its topology constrains the symmetries. To separate the lowest vibration modes, you also need quantitative control of distances.

The paper connects an exact topological calculation to a study of the Kaluza–Klein spectrum. The two results have different assumptions, so you can follow either argument separately.

[Read the M-theory paper](manuscript/paper2_v6.pdf) · [Verification kit and inputs](public_kit/README.md)

## Where this fits in the G₂ program

- **Topology.** The integral cohomology calculation describes how the underlying space fits together. It does not require a choice of metric.
- **Geometry and physics.** The paper uses bounds from the [a = 1/250 construction](https://github.com/patrickiben/joyce-g2-a250) to separate the four lowest positive eigenvalues of the scalar Laplacian from the fifth. This gap matters for the Kaluza–Klein spectrum. The result depends on the geometric assumptions of that construction.

The shared tutorial and companion below introduce the geometry through the [later proof at a = 1/300](https://github.com/patrickiben/joyce-g2-a300). Applying the physics analysis at a different scale would require checking the metric bounds again.

**[Background on the 1/300 example · YouTube, 5:16](https://youtu.be/dUPDVfj7xZI)** · **[Interactive module](https://patrickiben.github.io/patrickiben/g2/)** · **[Educational companion (PDF)](https://github.com/patrickiben/joyce-g2-a300/blob/main/education/G2_A300_Companion.pdf)** · [Chapters and transcript](https://patrickiben.github.io/patrickiben/g2/tutorial/transcript.html)

<a href="https://youtu.be/dUPDVfj7xZI"><img src="https://raw.githubusercontent.com/patrickiben/patrickiben/main/docs/g2/tutorial/cover.png" width="448" alt="Watch G₂ Geometry: How Small Is Small Enough?"></a>

[Explore the 1/300 contraction lab](https://patrickiben.github.io/patrickiben/g2/tutorial/lab.html#sec-sandbox)

**Related work.** The [G₂ interval project](https://github.com/patrickiben/joyce-g2-interval) follows the period as the scale varies from 1/300 to 1/100. [Watch the interval tutorial](https://youtu.be/aqZXUMOGEQg) or [explore the interactive lab](https://patrickiben.github.io/joyce-g2-interval/education/Marked_G2_Interactive_Lab.html).

## Exact Topology, Generalized Symmetries, KK Spectrum, and Swampland Structure of M-Theory on a Joyce $G_2$-Manifold at $a = 1/250$ (Paper 2, v6)

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24955849.svg)](https://doi.org/10.5281/zenodo.24955849)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)

Standalone research repository for:

> **Patrick Iben**, *Exact topology, generalized symmetries, Kaluza-Klein spectrum, and Swampland structure of M-theory on a Joyce $G_2$-manifold at $a = 1/250$* (v6, December 2026; ORCID [0009-0005-2443-7973](https://orcid.org/0009-0005-2443-7973)).

- **Manuscript (`26` pages A4):** [`manuscript/paper2_v6.pdf`](manuscript/paper2_v6.pdf) (complete LaTeX source in [`manuscript/paper2_v6.tex`](manuscript/paper2_v6.tex), [`manuscript/references.bib`](manuscript/references.bib), [`manuscript/paper2_v6.bbl`](manuscript/paper2_v6.bbl)).
- **Permanent Software & Paper Archive (Zenodo):** [https://doi.org/10.5281/zenodo.24955849](https://doi.org/10.5281/zenodo.24955849) (all `27` files inside [`public_kit/`](public_kit/README.md) are byte-identical to `public_kit.zip` in that Zenodo deposit).
- **Companion Fixed-Scale Joyce $G_2$ Existence Proofs:**
  - Paper 1 v2 at $a = 1/250$: [**patrickiben/joyce-g2-a250**](https://github.com/patrickiben/joyce-g2-a250) (Zenodo [10.5281/zenodo.24940466](https://doi.org/10.5281/zenodo.24940466)).
  - Subsequent clean-room zero-archived-receipt existence proof at $a = 1/300$: [**patrickiben/joyce-g2-a300**](https://github.com/patrickiben/joyce-g2-a300) (Zenodo [10.5281/zenodo.25029990](https://doi.org/10.5281/zenodo.25029990)).

## Summary of Certified Results & Conditional Scope

We analyze four-dimensional $\mathcal{N} = 1$ M-theory on Joyce's Eguchi-Hanson resolution $M_7$ of $T^7/(\mathbb{Z}/2)^3$ at $a = 1/250$. Integral topology depends solely on $M_7$; metric-dependent results are conditional on the companion existence theorem at $a = 1/250$ (itself conditional on four archived certificates and two regularity premises; Zenodo `10.5281/zenodo.24940466`), giving a torsion-free $G_2$-structure $\widetilde{\phi} = \phi_a + d\eta$ with metric $g_1$ and full holonomy $G_2$.

- **Exact Integral Topology & Cohomology Rings:** Exact integer Smith normal form across `18,304` cells, a `13,744`-cell diagonal, and an acyclic-carrier self-intersection bridge determine the integral and mod-2 cohomology rings and all Steenrod squares on $H^*(M_7, \mathbb{F}_2)$, proving $w(TM_7) = 1$ and $\lambda_{\mathrm{tor}} = p_{1,\mathrm{tor}} = 0$ (closing Witten's half-integral $G_4$ shift across $H^4(M_7, \mathbb{Z})$).
- **Involution Isometry & Generalized Symmetries:** Torus negation $\sigma_0(x) = -x$ is an isometry of $g_1$ with $L(\sigma_0) = \chi(\mathrm{Fix}(\sigma_0)) = 48$, fixing all torsion and yielding $\bar{\nu}(M_7, g_1) = 0$ and $\nu(M_7, \widetilde{\phi}) \equiv 24 \pmod{48}$. Determines dual $[12,5]/[12,7]$ gauge codes, non-split enhancement $G_{\mathrm{UV}}(a \to 0)$, the degree-5 $(-1)$-form/3-form SymTFT, the `4,096`-coset dyon table, and 3D $k_{\mathrm{CS}} = 1/2$ M5-walls.
- **Kaluza-Klein Spectrum & Swampland Enclosures:** The four lightest positive scalar Laplacian eigenvalues on $(M_7, g_1)$ form an isolated spin-2 KK cluster in $[39.029584, 39.652417]$ below $\lambda_5 \ge 77.999236$. Certifies $g_{a\gamma\gamma}^{\mathrm{eff}} M_P \in [1.411586, 1.416721]$, bolt Weak Gravity ratios, a `72`-vertex bulk-cone Distance Conjecture polytope ($\lambda_{\mathrm{KK}} \ge 1/\sqrt{2}$), and 14 effective-theory and quantum-gravity scales at $\xi = a L / \ell_p = 1$.
- **Moduli Obstructions & Cosmic-String Audit:** Establishes four (partly conditional) moduli-stabilization obstructions, reconstructs all `217` symmetry-fixed associative components from $\Gamma$, audits `23,436` pairwise intersections and `19,096` M2-M5 pairs, checks exact anomaly inflow across `54` cosmic-string species, and reports prior-sensitive NANOGrav 15-year pulsar-timing fits in a strictly quarantined Tier 2 module.

## Quick Start: Replay Tier 1 Exact-Arithmetic Verification

### Prerequisites
- Python 3.9+ (standard library only for Tier 1; zero `pip` packages, zero floats, zero CAS libraries).
- Optional Tier 2 observational PTA/CMB audit (`public_kit/tier2_pta/`): requires `numpy`, `scipy`, and the two public Zenodo archives documented in [`public_kit/README.md`](public_kit/README.md).

### Run Tier 1 + Manuscript Cross-Check

```bash
cd public_kit
G2_PAPER2_TEX=../manuscript/paper2_v6.tex bash replay_all.sh
```

The script verifies `public_kit/SHA256SUMS.txt` (`26/26` pinned kit files), AST-audits every Tier 1 Python script (`0` bare `assert`s, `0` float literals, `0` `float()` calls, `0` banned imports), runs all exact-$\mathbb{Q}$ / $\mathbb{Z}$ / $\mathbb{F}_2$ verifiers (normal and `-OO` modes), cross-checks claims against `manuscript/paper2_v6.tex`, and leaves the repository untouched.

## Repository Layout

- `manuscript/`: Compiled 26-page preprint (`paper2_v6.pdf`), LaTeX source (`paper2_v6.tex`), bibliography (`references.bib`), and `.bbl` (`paper2_v6.bbl`).
- `public_kit/`: Complete 27-file verification kit (byte-identical to Zenodo DOI `10.5281/zenodo.24955849`): `exact_rational/` (pure stdlib Tier 1 verifiers), `inputs/` (witness certificates), `tier2_pta/` (quarantined optional PTA/CMB audit), `replay_all.sh`, `REFERENCE_VERIFICATION.txt`, `SHA256SUMS.txt`, `README.md`, and `LICENSE`.
- `SHA256SUMS.txt`: Top-level cryptographic SHA-256 manifest covering every tracked file in this repository (`shasum -a 256 -c SHA256SUMS.txt`).
- `LICENSE`: MIT License for the verification software (`manuscript/` is Copyright 2026 Patrick Iben, licensed under CC BY 4.0).
