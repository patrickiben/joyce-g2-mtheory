"""Master standalone Tier 1 exact-rational runner for Paper 2 v6.

Executes all six section verifiers (Sections 2-7), Paper 1 corollary
re-verification (including imported AXION43 background factor B_bg),
18 fail-loud negative controls, and live manuscript-claim cross-checking
against the computed exact-rational intervals (zero floats, zero bare asserts,
zero external packages).
"""
import argparse
import pathlib

import core_math as cm
import verify_manuscript_claims as vmc
import verify_sec2_topology as sec2
import verify_sec3_gauge_symtft as sec3
import verify_sec4_kk_spectrum as sec4
import verify_sec5_eft_swampland as sec5
import verify_sec6_stabilization as sec6
import verify_sec7_strings as sec7


def run_all_sections():
    p1 = cm.load_p1_inputs()
    cor = cm.verify_paper1_corollaries(p1)
    print("PAPER2_V6_TIER1_EXACT_RATIONAL_SUITE")
    print(f"EDITION={p1['provenance']['frozen_edition_sha256']}")
    print(f"PAPER1_ZENODO_DOI={p1['provenance']['paper1_zenodo_doi']}")
    print(
        f"PAPER1_COROLLARIES=PASS (k_g={cm.floor_dec(cor['k_g'],12)} < k_0={cm.floor_dec(cor['k_0'],12)}; "
        f"A_pt={cm.ceil_dec(cor['A_pt_strict'],16)} <= {cm.floor_dec(cor['A_cap'],14)}; "
        f"Vol_g1={cm.fmt_iv(cor['V1_iv'],14)}; B_bg={cm.floor_dec(cor['B_bg'],9)})"
    )
    print("")
    r2 = sec2.run_verify()
    print("")
    r3 = sec3.run_verify(shared=r2["shared"])
    print("")
    r4 = sec4.run_verify(p1=p1)
    print("")
    r5 = sec5.run_verify(p1=p1)
    print("")
    r6 = sec6.run_verify(p1=p1)
    print("")
    r7 = sec7.run_verify(p1=p1)
    print("")
    print("ALL_TIER1_SECTIONS_PASSED=TRUE")
    return {"p1": p1, "cor": cor, "r2": r2, "r3": r3, "r4": r4, "r5": r5, "r6": r6, "r7": r7}


def main():
    ap = argparse.ArgumentParser(description="Run Paper 2 v6 Tier 1 exact-rational verification suite.")
    ap.add_argument("--manuscript", default=None, help="Optional path to paper2_v6.tex for live claim cross-checking.")
    args = ap.parse_args()

    live = run_all_sections()
    print("")
    vmc.run_negative_controls(live=live)

    tex = None
    if args.manuscript:
        tex = pathlib.Path(args.manuscript)
        cm.require(tex.is_file(), f"specified manuscript not found: {tex}")
    else:
        cand = cm.KIT_DIR.parent / "manuscript" / "paper2_v6.tex"
        if cand.is_file():
            tex = cand

    if tex is not None:
        vmc.verify_manuscript_tex(tex, live=live)
    else:
        print("MANUSCRIPT_CLAIMS=SKIPPED (standalone kit run without --manuscript paper2_v6.tex)")


if __name__ == "__main__":
    main()
