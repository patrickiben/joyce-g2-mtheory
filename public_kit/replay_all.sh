#!/usr/bin/env bash
set -euo pipefail

# Standalone one-command clean-room verification for Paper 2 v6:
# "Exact topology, generalized symmetries, Kaluza--Klein spectrum, and
#  Swampland structure of M-theory on a Joyce G_2-manifold at a = 1/250"
#
# Tier 1 runs purely in the Python 3 standard library using exact integers and
# fractions.Fraction (zero IEEE-754 floats, zero bare asserts, zero external
# packages) and leaves this directory completely unmodified.
#
# Optional environment variables:
#   G2_PAPER2_TEX     Path to paper2_v6.tex for live manuscript-claim cross-checking
#                     (auto-detected if ../manuscript/paper2_v6.tex exists).
#   G2_PTA_INPUTS_DIR Path to external public NANOGrav 15-year Zenodo input directory
#                     (ceffyl v2.0.0 DOI 10.5281/zenodo.21844115 and new-physics
#                     g_star.dat DOI 10.5281/zenodo.8084351) for optional Tier 2
#                     observational replay.

KIT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "G2_1AB3381D_PAPER2_V6_PUBLIC_VERIFICATION_KIT_RECEIPT"
echo "EDITION=1ab3381dbdc97d169370dc5b55f08487c6f6b60a7564a50d4cbbb1c24aa4a047"
echo "PAPER1_ZENODO_DOI=10.5281/zenodo.24940466"

echo ""
echo "=== [1/4] SHA-256 MANIFEST AND PINNED FILE-SET INTEGRITY ==="
PYTHONDONTWRITEBYTECODE=1 python3 -B -c '
import hashlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
manifest = root / "SHA256SUMS.txt"
lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
PINNED = {
    "LICENSE",
    "README.md",
    "REFERENCE_VERIFICATION.txt",
    "exact_rational/census_lib.py",
    "exact_rational/core_math.py",
    "exact_rational/cw_complex.py",
    "exact_rational/dyon_lib.py",
    "exact_rational/run_all_tier1.py",
    "exact_rational/verify_manuscript_claims.py",
    "exact_rational/verify_sec2_topology.py",
    "exact_rational/verify_sec3_gauge_symtft.py",
    "exact_rational/verify_sec4_kk_spectrum.py",
    "exact_rational/verify_sec5_eft_swampland.py",
    "exact_rational/verify_sec6_stabilization.py",
    "exact_rational/verify_sec7_strings.py",
    "inputs/certificates/AXION43.json",
    "inputs/certificates/fixed_loci.json",
    "inputs/certificates/symtft_certs.json",
    "inputs/certificates/torsion_linking_certs.json",
    "inputs/certificates/witten_dyon_certs.json",
    "inputs/paper1_frozen_inputs.json",
    "replay_all.sh",
    "tier2_pta/bpo2017_Pn_rad_from_1709.02693_eps.npz",
    "tier2_pta/pta_likelihood.py",
    "tier2_pta/run_pta_audit.py",
    "tier2_pta/vos_spectrum.py",
}
if len(lines) != len(PINNED) or len({ln.split(None, 1)[1] for ln in lines}) != len(PINNED):
    raise RuntimeError(f"SHA256SUMS.txt must list {len(PINNED)} distinct files; found {len(lines)} lines")
listed = {ln.split(None, 1)[1] for ln in lines}
if listed != PINNED:
    raise RuntimeError(f"SHA256SUMS.txt mismatch: missing={sorted(PINNED - listed)}, extra={sorted(listed - PINNED)}")
for ln in lines:
    expected, rel = ln.split(None, 1)
    p = root / rel
    if not p.is_file():
        raise RuntimeError(f"Missing manifest file: {rel}")
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch for {rel}: {actual} != {expected}")
print(f"SHA256_MANIFEST=PASS ({len(lines)}/{len(lines)} tracked files verified against pinned list)")
' "$KIT_DIR"

echo ""
echo "=== [2/4] TIER 1 AST PURITY, EXACT-JSON, AND PATH-HYGIENE AUDIT ==="
PYTHONDONTWRITEBYTECODE=1 python3 -B -c '
import ast, json, pathlib, re, sys
root = pathlib.Path(sys.argv[1])
FORBIDDEN_IMPORTS = {"numpy", "scipy", "sympy", "mpmath", "decimal", "torch", "jax"}

py_files = sorted((root / "exact_rational").glob("*.py"))
if len(py_files) != 12:
    raise RuntimeError(f"Expected 12 Tier 1 scripts, found {len(py_files)}")
for path in py_files:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    floats = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, float)]
    fcalls = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "float"]
    bad_imp = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            bad_imp.extend(a.name for a in n.names if a.name.split(".")[0] in FORBIDDEN_IMPORTS)
        elif isinstance(n, ast.ImportFrom) and n.module:
            if n.module.split(".")[0] in FORBIDDEN_IMPORTS:
                bad_imp.append(n.module)
    if asserts or floats or fcalls or bad_imp:
        raise RuntimeError(f"Tier 1 AST purity failed on {path.name}: asserts={asserts} floats={floats} fcalls={fcalls} bad_imp={bad_imp}")

t2_files = sorted((root / "tier2_pta").glob("*.py"))
for path in t2_files:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    if asserts:
        raise RuntimeError(f"Tier 2 bare assert found in {path.name}: {asserts}")

def _reject_float(tok):
    raise RuntimeError(f"Forbidden JSON float token: {tok}")

json_files = sorted((root / "inputs").rglob("*.json"))
if len(json_files) != 6:
    raise RuntimeError(f"Expected 6 Tier 1 JSON files, found {len(json_files)}")
for path in json_files:
    json.loads(path.read_text(encoding="utf-8"), parse_float=_reject_float)

path_re = re.compile(r"/Users/[A-Za-z0-9_.-]+/|/Volumes/[A-Za-z0-9_ .-]+/")
for p in sorted(root.rglob("*")):
    if not p.is_file() or p.suffix == ".npz" or p.name in ("SHA256SUMS.txt", "replay_all.sh", "verify_manuscript_claims.py"):
        continue
    txt = p.read_text(encoding="utf-8")
    if path_re.search(txt):
        raise RuntimeError(f"Local machine path detected in {p.relative_to(root)}")

print(f"TIER1_AST_PURITY=PASS ({len(py_files)}/12 exact_rational scripts: 0 asserts, 0 float literals, 0 float() calls, 0 third-party math imports)")
print(f"TIER1_JSON_PURITY=PASS ({len(json_files)}/6 JSON inputs: 0 float tokens; {len(t2_files)}/3 Tier 2 scripts: 0 bare asserts; 0 local paths)")
' "$KIT_DIR"

echo ""
echo "=== [3/4] TIER 1 PURE EXACT-RATIONAL SUITE (SECTIONS 1-7), 18 NEGATIVE CONTROLS & LIVE MANUSCRIPT AUDIT ==="
if [ -n "${G2_PAPER2_TEX:-}" ]; then
  PYTHONDONTWRITEBYTECODE=1 python3 -B -W error "$KIT_DIR/exact_rational/run_all_tier1.py" --manuscript "$G2_PAPER2_TEX"
else
  PYTHONDONTWRITEBYTECODE=1 python3 -B -W error "$KIT_DIR/exact_rational/run_all_tier1.py"
fi

echo ""
echo "=== [4/4] OPTIONAL TIER 2 OBSERVATIONAL PTA AUDIT (IEEE-754) ==="
if [ -n "${G2_PTA_INPUTS_DIR:-}" ]; then
  PYTHONDONTWRITEBYTECODE=1 python3 -B "$KIT_DIR/tier2_pta/run_pta_audit.py" --inputs-dir "$G2_PTA_INPUTS_DIR"
else
  echo "TIER2_PTA_AUDIT=SKIPPED (set G2_PTA_INPUTS_DIR to external public NANOGrav 15-yr ceffyl v2.0.0 inputs to replay Tier 2)"
fi

echo ""
echo "ALL_PAPER2_V6_TIER1_CHECKS_PASSED=TRUE"
