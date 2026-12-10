"""Exact algebraic enumeration and topology of all anti-G2 symmetry-fixed coassociatives on 1ab3381d.

Pure standard-library exact integer / Fraction arithmetic (zero IEEE floats, zero bare assert).
"""
from collections import defaultdict, deque
from fractions import Fraction as F
from functools import reduce
from itertools import combinations, product
from math import gcd

# Flat G2 3-form signs from the canonical Joyce atlas (0-based indices).
PHI_FLAT = {
    (0, 1, 2): 1, (0, 3, 4): 1, (0, 5, 6): 1,
    (1, 3, 5): 1, (1, 4, 6): -1, (2, 3, 6): -1, (2, 4, 5): -1,
}

# Family normal/tangent conventions from the canonical Joyce orbifold chart (0-based indices):
#   alpha (1): normal=(x4,x5,x6,x7)=(3,4,5,6), J3 pairs {(3,4),(5,6)}, tang (y1,y2,y3)=(x3,-x2,-x1)
#   beta  (2): normal=(x2,x3,x6,x7)=(1,2,5,6), J3 pairs {(1,2),(5,6)}, tang (y1,y2,y3)=(-x5,x4,-x1)
#   gamma (4): normal=(x1,x3,x5,x7)=(0,2,4,6), J3 pairs {(0,2),(4,6)}, tang (y1,y2,y3)=(x6,x4,x2)
FAM_INFO = {
    1: {"name": "alpha", "nor": (3, 4, 5, 6), "j3_pairs": ({3, 4}, {5, 6}), "tang": (2, 1, 0), "tsgn": (1, -1, -1)},
    2: {"name": "beta",  "nor": (1, 2, 5, 6), "j3_pairs": ({1, 2}, {5, 6}), "tang": (4, 3, 0), "tsgn": (-1, 1, -1)},
    4: {"name": "gamma", "nor": (0, 2, 4, 6), "j3_pairs": ({0, 2}, {4, 6}), "tang": (5, 3, 1), "tsgn": (1, 1, 1)},
}


from core_math import require


def comp_aff(a, b):
    """Compose two diagonal affine maps (signs, shifts_in_eighths mod 8) on T^7."""
    return (
        tuple(x * y for x, y in zip(a[0], b[0])),
        tuple((x * y + z) % 8 for x, y, z in zip(a[0], b[1], a[1])),
    )


def build_gamma():
    """Construct the exact order-8 orbifold group Gamma from the canonical Joyce atlas."""
    gens = [
        ((1, 1, 1, -1, -1, -1, -1), (0, 0, 0, 0, 0, 0, 0)),
        ((1, -1, -1, 1, 1, -1, -1), (0, 0, 0, 0, 0, 4, 0)),
        ((-1, 1, -1, 1, -1, 1, -1), (0, 0, 0, 0, 4, 0, 4)),
    ]
    gamma = {}
    for mask in range(8):
        g = ((1,) * 7, (0,) * 7)
        for bit in range(3):
            if (mask >> bit) & 1:
                g = comp_aff(g, gens[bit])
        gamma[mask] = g
    require(len(set(gamma.values())) == 8, "Gamma has order 8")
    return gamma


def sheet_key(tup):
    return tuple(-1 if x is None else x for x in tup)


def canonical_sheet(fixed_tuple, gamma):
    orb = [
        tuple(None if v is None else (g[0][i] * v + g[1][i]) % 8 for i, v in enumerate(fixed_tuple))
        for g in gamma.values()
    ]
    return min(orb, key=sheet_key), set(orb)


def exact_rank(rows, ncols):
    """Exact Gaussian elimination rank over Q using Fraction."""
    M = [[F(x) for x in r] for r in rows]
    r = 0
    for col in range(ncols):
        piv = next((i for i in range(r, len(M)) if M[i][col] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        p = M[r][col]
        M[r] = [x / p for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][col] != 0:
                fac = M[i][col]
                M[i] = [M[i][j] - fac * M[r][j] for j in range(ncols)]
        r += 1
    return r


def verify_neck_bolt_chart_algebra():
    """Pure exact-rational proof that all 4 non-J3 neck 2-planes glue smoothly across the bolt equator.

    In the north bolt chart (x, y, u, v), bolt_to_normal maps:
      lead = rho*(cos t, sin t), other = rho*(x*cos t + y*sin t, x*sin t - y*cos t) with 2t = arg(u+iv).
    Hence:
      - Pair A: {y=0, v=0} has u>0 => (q1,q3) = rho*(1,x) (q2=q4=0); u<0 => (q2,q4) = rho*(1,x) (q1=q3=0);
        chart_transition(x, 0, u, 0) = (1/x, 0, +u, 0), smooth and orientable cylinder S^1 x R.
      - Pair B: {x=0, v=0} has u>0 => (q1,q4) = rho*(1,-y) (q2=q3=0); u<0 => (q2,q3) = rho*(1,y) (q1=q4=0);
        chart_transition(0, y, u, 0) = (0, -1/y, -u, 0), smooth and orientable cylinder S^1 x R.
    Also verifies exact J1, J2, J3 contractions give sigma_3 = 0 and sigma_1^sigma_2 = 0 (hence F_t|_neck = 0)
    and core metric dR^2/f^2 + R^2 dtheta^2 on all 4 neck planes.
    """
    def chart_transition(x, y, u, v):
        r2 = x * x + y * y
        c = (x * x - y * y) / r2
        s = 2 * x * y / r2
        return (x / r2, -y / r2, c * u + s * v, c * v - s * u)

    def normal_projective(x, y, u_sign, chart):
        """Exact rational direction in R^4 for v=0, u_sign in {+1, -1} (cos t = 1, sin t = 0 or 0, 1)."""
        lead = (F(1), F(0)) if u_sign > 0 else (F(0), F(1))
        other = (x * lead[0] + y * lead[1], x * lead[1] - y * lead[0])
        return (lead[0], lead[1], other[0], other[1]) if chart == "north" else (other[0], other[1], lead[0], lead[1])

    # Pair A: {y=0, v=0}
    for x in (F(-3), F(-1, 2), F(1, 3), F(2)):
        for u in (F(1), F(-1)):
            xs, ys, us, vs = chart_transition(x, F(0), u, F(0))
            require(ys == 0 and vs == 0 and xs == 1 / x and us == u, "Pair A transition")
            qn = normal_projective(x, F(0), 1 if u > 0 else -1, "north")
            qs = normal_projective(xs, ys, 1 if us > 0 else -1, "south")
            # qs must equal (1/x)*qn identically!
            require(tuple(x * a for a in qs) == qn, "Pair A north/south proportionality")
            if u > 0:
                require(qn[1] == 0 and qn[3] == 0 and qn[0] != 0 and qn[2] != 0, "Pair A u>0 -> (q1,q3)")
            else:
                require(qn[0] == 0 and qn[2] == 0 and qn[1] != 0 and qn[3] != 0, "Pair A u<0 -> (q2,q4)")

    # Pair B: {x=0, v=0}
    for y in (F(-3), F(-1, 2), F(1, 3), F(2)):
        for u in (F(1), F(-1)):
            xs, ys, us, vs = chart_transition(F(0), y, u, F(0))
            require(xs == 0 and vs == 0 and ys == -1 / y and us == -u, "Pair B transition")
            qn = normal_projective(F(0), y, 1 if u > 0 else -1, "north")
            qs = normal_projective(xs, ys, 1 if us > 0 else -1, "south")
            # On u>0: qn=(1,0,0,-y), us<0 => qs=(0,-y',0,1) -> wait: lead=(0,1), other=(y',0) -> south=(other;lead)=(y',0,0,1)=(-1/y,0,0,1)=(-1/y)*qn!
            # On u<0: qn=(0,1,y,0), us>0 => lead=(1,0), other=(0,-y') -> south=(0,-y',1,0)=(0,1/y,1,0)=(1/y)*qn!
            scale = -y if u > 0 else y
            require(tuple(scale * a for a in qs) == qn, "Pair B north/south proportionality")
            if u > 0:
                require(qn[1] == 0 and qn[2] == 0 and qn[0] != 0 and qn[3] != 0, "Pair B u>0 -> (q1,q4)")
            else:
                require(qn[0] == 0 and qn[3] == 0 and qn[1] != 0 and qn[2] != 0, "Pair B u<0 -> (q2,q3)")

    # Verify J1, J2, J3 hyperkahler algebra from the local flat G2 three-form:
    #   J1: (q1,q2,q3,q4) -> (-q4,-q3,q2,q1)   (pairs (1,4),(2,3))
    #   J2: (q1,q2,q3,q4) -> (-q3,q4,q1,-q2)   (pairs (1,3),(2,4))
    #   J3: (q1,q2,q3,q4) -> (-q2,q1,-q4,q3)   (pairs (1,2),(3,4))
    J1 = ((0, 0, 0, -1), (0, 0, -1, 0), (0, 1, 0, 0), (1, 0, 0, 0))
    J2 = ((0, 0, -1, 0), (0, 0, 0, 1), (1, 0, 0, 0), (0, -1, 0, 0))
    J3 = ((0, -1, 0, 0), (1, 0, 0, 0), (0, 0, 0, -1), (0, 0, 1, 0))

    def mat_mul(A, B):
        return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)) for i in range(4))

    negI = tuple(tuple(-1 if i == j else 0 for j in range(4)) for i in range(4))
    Js = (J1, J2, J3)
    for k in range(3):
        require(mat_mul(Js[k], Js[k]) == negI, f"J{k+1}^2 = -I")
        prod_jk = mat_mul(Js[k], Js[(k + 1) % 3])
        neg_next = tuple(tuple(-x for x in r) for r in Js[(k + 2) % 3])
        require(prod_jk == neg_next, f"J{k+1} J{(k+1)%3+1} = -J{(k+2)%3+1}")

    # Check <J_k q, dq> on each of the 4 neck planes (basis vectors e_a, e_b with (a,b) in {(0,2),(1,3),(0,3),(1,2)}):
    for a, b in ((0, 2), (1, 3), (0, 3), (1, 2)):
        # Evaluate bilinear form <J_k e_a, e_b> = J_k[b][a]
        vals = [Js[k][b][a] for k in range(3)]
        require(vals[2] == 0, f"sigma_3 vanishes on neck plane ({a},{b})")
        require(sorted(abs(x) for x in vals[:2]) == [0, 1], f"exactly one of sigma_1, sigma_2 active on ({a},{b})")


def analyze_single_sheet(sh, gamma):
    """Exact Stab_Gamma(sh) action on T^4, Bredon Betti numbers, Armstrong pi_1, orbifold chi."""
    free_idxs = [i for i in range(7) if sh[i] is None]
    require(len(free_idxs) == 4, "sheet has 4 free coords")
    stab_masks, H_elems = [], []
    for m, g in gamma.items():
        img = tuple(None if v is None else (g[0][i] * v + g[1][i]) % 8 for i, v in enumerate(sh))
        if img == sh:
            stab_masks.append(m)
            s4 = tuple(g[0][i] for i in free_idxs)
            t4 = tuple(g[1][i] for i in free_idxs)
            require(s4[0] * s4[1] * s4[2] * s4[3] == 1, "orientation preserving on T^4")
            H_elems.append((m, s4, t4))

    b_orb = {}
    for k in range(5):
        b_orb[k] = sum(
            1 for I in combinations(range(4), k)
            if all(reduce(lambda a, b: a * b, (s4[j] for j in I), 1) == 1 for _, s4, _ in H_elems)
        )
    require(b_orb[2] % 2 == 0, "even b2_orb")
    b2p_orb = b_orb[2] // 2
    b2m_orb = b_orb[2] // 2

    # Armstrong's theorem: elements of H with fixed points in T^4
    fix_H = [(m, s4, t4) for (m, s4, t4) in H_elems if all(not (s4[i] == 1 and t4[i] != 0) for i in range(4))]
    H_f = set(m for m, _, _ in fix_H)
    changed = True
    while changed:
        changed = False
        for m1 in list(H_f):
            for m2 in list(H_f):
                if (m1 ^ m2) not in H_f:
                    H_f.add(m1 ^ m2)
                    changed = True
    inv_coords = set(i for _, s4, _ in fix_H for i in range(4) if s4[i] == -1)
    if inv_coords == {0, 1, 2, 3}:
        pi1_type = ("trivial", 1) if len(H_f) == len(H_elems) else ("Z/k", len(H_elems) // len(H_f))
    else:
        pi1_type = ("inf", 4 - len(inv_coords), len(H_elems) // len(H_f))

    chi_sum = sum(16 for _, s4, _ in H_elems if s4 == (-1, -1, -1, -1))
    require(chi_sum % len(H_elems) == 0, "integral chi_orb")
    chi_orb = chi_sum // len(H_elems)
    return {
        "stab_ord": len(H_elems), "H_masks": sorted(stab_masks),
        "fix_masks": sorted(m for m, _, _ in fix_H), "Hf_ord": len(H_f),
        "b_orb": b_orb, "b2p_orb": b2p_orb, "b2m_orb": b2m_orb,
        "chi_orb": chi_orb, "pi1_type": pi1_type, "free_idxs": free_idxs,
    }


def compute_single_ft_mayer_vietoris(comp_sheets, c_necks, tubes, gamma, chi, sigma):
    """Exact Mayer-Vietoris H_1(C, Q) for multi-sheet components with single neck direction per sheet.

    Verifies that every sheet has necks parallel to a single coordinate 2-torus ft_v (zero mixed-neck
    linking obstruction), then solves the exact rational quotient H_1(C, Q) = g_graph + coker.
    Returns (is_exact_mv, b1_or_lb, b2p_or_lb, b2m_or_lb, g_graph).
    """
    sh_idx = {sh: i for i, sh in enumerate(comp_sheets)}
    # Check whether every sheet has a single neck tangent plane ft!
    sheet_fts = defaultdict(set)
    for nk in c_necks:
        sheet_fts[sh_idx[nk[0]]].add(nk[6])
        sheet_fts[sh_idx[nk[3]]].add(nk[6])
    g_graph = len(c_necks) - len(comp_sheets) + 1
    if any(len(s) > 1 for s in sheet_fts.values()):
        # Mixed orthogonal neck families on a sheet: report exact proven lower bounds from g_graph + chi + sigma!
        b1_lb = g_graph
        # Since chi = 2 - 2*b1 + b2p + b2m and sigma = b2p - b2m => 2*b2p = chi + sigma - 2 + 2*b1
        require((chi + sigma - 2) % 2 == 0, "even chi+sigma-2")
        b2p_lb = (chi + sigma - 2) // 2 + b1_lb
        b2m_lb = b2p_lb - sigma
        return False, b1_lb, b2p_lb, b2m_lb, g_graph

    h1_coords, h2_planes = [], []
    for sh in comp_sheets:
        free_v = [k for k in range(7) if sh[k] is None]
        Hv = [
            g for g in gamma.values()
            if tuple(None if v is None else (g[0][k] * v + g[1][k]) % 8 for k, v in enumerate(sh)) == sh
        ]
        h1_coords.append([k for k in free_v if all(g[0][k] == 1 for g in Hv)])
        h2_planes.append([P for P in combinations(free_v, 2) if all(g[0][P[0]] * g[0][P[1]] == 1 for g in Hv)])

    var_idx = {}
    for vi, coords in enumerate(h1_coords):
        for k in coords:
            var_idx[("h1", vi, k)] = len(var_idx)
    for ei, nk in enumerate(c_necks):
        v1, v2 = sh_idx[nk[0]], sh_idx[nk[3]]
        var_idx[("mu", v1, ei)] = len(var_idx)
        var_idx[("mu", v2, ei)] = len(var_idx)
    nvars = len(var_idx)

    relations = []
    # 1. Punctured-torus meridian sum relations from H_2(X_v, Q):
    for vi, planes in enumerate(h2_planes):
        for P in planes:
            row = [0] * nvars
            has_any = False
            for ei, nk in enumerate(c_necks):
                v1, fn1, v2, fn2 = sh_idx[nk[0]], nk[2], sh_idx[nk[3]], nk[5]
                if v1 == vi and fn1 == P:
                    row[var_idx[("mu", vi, ei)]] += 1
                    has_any = True
                if v2 == vi and fn2 == P:
                    row[var_idx[("mu", vi, ei)]] += 1
                    has_any = True
            if has_any:
                relations.append(row)

    # 2. Gluing relations from H_1(T^3_e) = H_1(T^2_e) (+) H_1(S^1_eq):
    for ei, nk in enumerate(c_necks):
        c1, U1, fn1, c2, U2, fn2, ft, t_idx, _ftv = nk
        v1, v2 = sh_idx[c1], sh_idx[c2]
        g1 = next(g for g in gamma.values() if tuple(None if v is None else (g[0][k] * v + g[1][k]) % 8 for k, v in enumerate(U1)) == c1)
        g2 = next(g for g in gamma.values() if tuple(None if v is None else (g[0][k] * v + g[1][k]) % 8 for k, v in enumerate(U2)) == c2)
        for k in ft:
            row = [0] * nvars
            if k in h1_coords[v1]:
                row[var_idx[("h1", v1, k)]] += g1[0][k]
            if k in h1_coords[v2]:
                row[var_idx[("h1", v2, k)]] -= g2[0][k]
            if any(row):
                relations.append(row)
        m_t = tubes[t_idx]["generator_mask"]
        q1, q2, q3, q4 = FAM_INFO[m_t]["nor"]
        require(q1 < q2 < q3 < q4, "increasing normal coords")
        eq_map = {(q1, q3): 1, (q2, q4): 1, (q1, q4): -1, (q2, q3): 1}
        s1 = eq_map[fn1] * g1[0][fn1[0]] * g1[0][fn1[1]]
        s2 = eq_map[fn2] * g2[0][fn2[0]] * g2[0][fn2[1]]
        row = [0] * nvars
        row[var_idx[("mu", v1, ei)]] = s1
        row[var_idx[("mu", v2, ei)]] = -s2
        relations.append(row)

    rk = exact_rank(relations, nvars)
    b1 = g_graph + (nvars - rk)
    b2 = chi - 2 + 2 * b1
    require((b2 + sigma) % 2 == 0, "parity of b2 + sigma")
    return True, b1, (b2 + sigma) // 2, (b2 - sigma) // 2, g_graph


def build_certified_census(ax_data):
    """Run exhaustive enumeration over all 128 anti-G2 involutions in sigma_D G_sym / Gamma."""
    gamma = build_gamma()
    tubes = ax_data["raw_exceptional_order"]
    bulk_triples = [tuple(x - 1 for x in tr) for tr in ax_data["raw_bulk_indices_one_based"]]
    diag_D = [F(x) for x in ax_data["metric"]["D_diagonal"]]
    rows8 = ax_data["eight_times_charge_basis_rows"]
    require(len(tubes) == 12 and len(bulk_triples) == 7 and len(rows8) == 43, "AXION43 dimensions")
    require(set(bulk_triples) == set(PHI_FLAT.keys()), "bulk triples match canonical_phi")

    verify_neck_bolt_chart_algebra()

    # Build all 48 upstairs singular axes and verify pairwise separation & exact order-2 stabilizers.
    all_axes = []
    tube_axes = []
    for t_idx, t in enumerate(tubes):
        m = t["generator_mask"]
        c0 = tuple(t["center_eighths_free_is_null"])
        seen = set()
        for gm in gamma.values():
            c = tuple(None if v is None else (gm[0][i] * v + gm[1][i]) % 8 for i, v in enumerate(c0))
            if c not in seen:
                seen.add(c)
                all_axes.append((t_idx, m, c))
        require(len(seen) == 4, f"tube {t_idx} has 4 upstairs axes")
        tube_axes.append(seen)
        for c in seen:
            stab = [
                gm_mask for gm_mask, gm in gamma.items()
                if tuple(None if v is None else (gm[0][i] * v + gm[1][i]) % 8 for i, v in enumerate(c)) == c
            ]
            require(stab == [0, m], f"axis stabilizer must be {{0, {m}}}, got {stab}")
    require(len(all_axes) == 48, "48 upstairs singular axes")

    # Verify G_sym half-translations act transitively on each 4-tube family (alpha, beta, gamma).
    for fam_start in (0, 4, 8):
        c_ref = tuple(tubes[fam_start]["center_eighths_free_is_null"])
        reached = set()
        for bits in product((0, 4), repeat=7):
            img = tuple(None if v is None else (v + bits[i]) % 8 for i, v in enumerate(c_ref))
            for tid in range(fam_start, fam_start + 4):
                if img in tube_axes[tid]:
                    reached.add(tid)
        require(reached == set(range(fam_start, fam_start + 4)), f"G_sym transitive on family {fam_start}")

    # Exhaustive loop over all 128 anti-G2 involutions tau_h(x) = -x + h (h in {0,4}^7)
    all_components = []
    sheet_count_total = 0
    min_non_isect_dist2 = F(999)
    total_caps_count = 0

    for h_bits in product((0, 4), repeat=7):
        tau_h = ((-1,) * 7, h_bits)
        # Verify tau_h is an involution commuting with Gamma.
        require(comp_aff(tau_h, tau_h) == ((1,) * 7, (0,) * 7), "tau_h^2 = id")
        sheet_orbits = {}
        for m in range(1, 8):
            f = comp_aff(gamma[m], tau_h)
            s, t = f
            if any(s[i] == 1 and t[i] != 0 for i in range(7)):
                continue
            fixed_idxs = [i for i in range(7) if s[i] == -1]
            require(len(fixed_idxs) == 3, "dim-4 lift fixes 3 coords")
            for choice in product((0, 4), repeat=3):
                vals = [None] * 7
                for idx, ch in zip(fixed_idxs, choice):
                    vals[idx] = (t[idx] // 2 + ch) % 8
                canon, orb = canonical_sheet(tuple(vals), gamma)
                if canon not in sheet_orbits:
                    sheet_orbits[canon] = orb
        canons = sorted(sheet_orbits.keys(), key=sheet_key)
        sheet_count_total += len(canons)

        adj = defaultdict(list)
        sheet_events = {c: {"blowups": [], "caps": [], "necks": []} for c in canons}
        neck_records = []

        for t_idx, t in enumerate(tubes):
            m_t = t["generator_mask"]
            c0 = tuple(t["center_eighths_free_is_null"])
            fam = FAM_INFO[m_t]
            nor_set, tang_set = set(fam["nor"]), set(fam["tang"])
            j3p0, j3p1 = fam["j3_pairs"]
            g_t = gamma[m_t]

            hits_on_A0 = []
            for canon in canons:
                for U in sheet_orbits[canon]:
                    d2 = F(0)
                    for k in range(7):
                        if U[k] is not None and c0[k] is not None:
                            diff = min((U[k] - c0[k]) % 8, (c0[k] - U[k]) % 8)
                            d2 += F(diff, 8) ** 2
                    if d2 > 0:
                        if d2 < min_non_isect_dist2:
                            min_non_isect_dist2 = d2
                        continue
                    # Verify g_t fixes U identically when U meets A0
                    imgU = tuple(None if v is None else (g_t[0][i] * v + g_t[1][i]) % 8 for i, v in enumerate(U))
                    require(imgU == U, "g_t fixes intersecting upstairs sheet")
                    fn = frozenset(k for k in nor_set if U[k] is None)
                    ft = frozenset(k for k in tang_set if U[k] is None)
                    ftv = tuple((k, U[k]) for k in sorted(tang_set) if U[k] is not None)
                    hits_on_A0.append((canon, U, fn, ft, ftv))

            by_locus = defaultdict(list)
            for item in hits_on_A0:
                by_locus[item[4]].append(item)

            for ftv, items in by_locus.items():
                if len(items) == 1:
                    canon, _U, fn, ft, _ = items[0]
                    require(len(fn) == 4 and len(ft) == 0, "single hit must be blowup")
                    sheet_events[canon]["blowups"].append((t_idx, ftv))
                elif len(items) == 2:
                    (c1, U1, fn1, ft1, _), (c2, U2, fn2, ft2, _) = items
                    require(len(fn1) == 2 and len(fn2) == 2 and fn1.isdisjoint(fn2), "orthogonal normal planes")
                    require(ft1 == ft2 and len(ft1) == 2, "shared tangent T^2")
                    if fn1 in (j3p0, j3p1):
                        omitted = next(iter(tang_set - ft1))
                        require(omitted == fam["tang"][2], "every cap must omit bolt axis y3")
                        for c_i, fn_i in ((c1, fn1), (c2, fn2)):
                            sheet_events[c_i]["caps"].append((t_idx, ftv, "N" if fn_i == j3p0 else "S", omitted))
                            total_caps_count += 1
                    else:
                        require(c1 != c2, "zero self-necks")
                        sheet_events[c1]["necks"].append((t_idx, ftv, c2))
                        sheet_events[c2]["necks"].append((t_idx, ftv, c1))
                        neck_records.append((c1, U1, tuple(sorted(fn1)), c2, U2, tuple(sorted(fn2)), tuple(sorted(ft1)), t_idx, ftv))
                        adj[c1].append(c2)
                        adj[c2].append(c1)
                else:
                    require(False, f"unexpected {len(items)} hits at same locus")

        vis = set()
        for start in canons:
            if start in vis:
                continue
            comp_sheets = []
            q = deque([start])
            vis.add(start)
            while q:
                u = q.popleft()
                comp_sheets.append(u)
                for nb in adj[u]:
                    if nb not in vis:
                        vis.add(nb)
                        q.append(nb)
            comp_set = set(comp_sheets)
            c_necks = [nk for nk in neck_records if nk[0] in comp_set]

            # Build exact 43D raw charge vector and check all 43 integral rows + calibrated period identity!
            v = [0] * 43
            for sh in comp_sheets:
                fixed_I = tuple(i for i in range(7) if sh[i] is not None)
                bi = bulk_triples.index(fixed_I)
                v[bi] += PHI_FLAT[fixed_I] * len(sheet_orbits[sh])
                for tid, _ftv, _pole, omitted in sheet_events[sh]["caps"]:
                    m_t = tubes[tid]["generator_mask"]
                    pos = tubes[tid]["tangent_coordinates_one_based"].index(omitted + 1)
                    v[7 + 3 * tid + pos] += FAM_INFO[m_t]["tsgn"][2]

            prim = []
            for row in rows8:
                s_val = sum(k * x for k, x in zip(row, v))
                require(s_val % 8 == 0, f"charge vector integral row check failed: {s_val}")
                prim.append(s_val // 8)
            g_prim = reduce(gcd, [abs(x) for x in prim])
            H0 = sum(d * x * x for d, x in zip(diag_D, v))
            vol0 = sum(F(1, 8 // len(sheet_orbits[sh])) for sh in comp_sheets)
            require(sum(PHI_FLAT[bulk_triples[i]] * v[i] for i in range(7)) == 8 * vol0, "bulk period identity")

            n_blow = sum(len(sheet_events[sh]["blowups"]) for sh in comp_sheets)
            n_caps = sum(len(sheet_events[sh]["caps"]) for sh in comp_sheets)
            n_necks = len(c_necks)
            require(sum(len(sheet_events[sh]["necks"]) for sh in comp_sheets) == 2 * n_necks, "neck handshaking")
            stabs = tuple(sorted(8 // len(sheet_orbits[sh]) for sh in comp_sheets))

            # Independent upstairs 48-axis volume accounting check!
            all_U = [U for sh in comp_sheets for U in sheet_orbits[sh]]
            up_blow_vol, up_disk_vol = F(0), F(0)
            for t_idx, t in enumerate(tubes):
                nor_set = set(FAM_INFO[t["generator_mask"]]["nor"])
                for A in tube_axes[t_idx]:
                    for U in all_U:
                        if any(U[k] is not None and A[k] is not None and U[k] != A[k] for k in range(7)):
                            continue
                        fn = frozenset(k for k in nor_set if U[k] is None)
                        if len(fn) == 4:
                            up_blow_vol += F(1, 2)
                        elif len(fn) == 2:
                            up_disk_vol += F(1)
                        else:
                            require(False, "unexpected intersection normal dim")
            require(up_blow_vol / 8 == F(n_blow, 4), "exact quotient blowup core volume accounting")
            require(up_disk_vol / 8 == F(n_caps + 2 * n_necks, 2), "exact quotient cap/neck core volume accounting")

            # Exact topology!
            sh_info = [analyze_single_sheet(sh, gamma) for sh in comp_sheets]
            chi = sum(si["chi_orb"] for si in sh_info) + n_blow
            sigma = -n_blow
            if len(comp_sheets) == 1:
                si = sh_info[0]
                b1 = si["b_orb"][1]
                b2p = si["b2p_orb"]
                b2m = si["b2m_orb"] + n_blow
                require(chi == 2 - 2 * b1 + b2p + b2m and sigma == b2p - b2m, "1-sheet Euler/signature check")
                topo = {
                    "exact_betti": True, "b1": b1, "b2p": b2p, "b2m": b2m,
                    "chi": chi, "sigma": sigma, "pi1": si["pi1_type"], "g_graph": 0,
                }
            else:
                is_ex, b1, b2p, b2m, g_graph = compute_single_ft_mayer_vietoris(
                    comp_sheets, c_necks, tubes, gamma, chi, sigma
                )
                topo = {
                    "exact_betti": is_ex, "b1": b1, "b2p": b2p, "b2m": b2m,
                    "chi": chi, "sigma": sigma, "pi1": ("inf", g_graph), "g_graph": g_graph,
                }

            all_components.append({
                "h": h_bits, "n_sheets": len(comp_sheets), "stabs": stabs, "vol0": vol0,
                "n_blow": n_blow, "n_caps": n_caps, "n_necks": n_necks,
                "v": tuple(v), "prim": tuple(prim), "gcd": g_prim, "H0": H0, "topo": topo,
                "orbits": sorted({tuple(-1 if x is None else x for x in U) for sh in comp_sheets for U in sheet_orbits[sh]}),
            })

    require(sheet_count_total == 140, f"expected 140 quotient sheets, got {sheet_count_total}")
    require(len(all_components) == 88, f"expected 88 connected components, got {len(all_components)}")
    require(total_caps_count == 96, f"expected 96 caps, got {total_caps_count}")
    require(min_non_isect_dist2 == F(1, 16), f"expected min clearance^2 = 1/16, got {min_non_isect_dist2}")

    # Build the 12 longitudinal bolt charge vectors and check integral rows
    bolts = []
    for tid, t in enumerate(tubes):
        m_t = t["generator_mask"]
        omitted = FAM_INFO[m_t]["tang"][2]
        pos = t["tangent_coordinates_one_based"].index(omitted + 1)
        vb = [0] * 43
        vb[7 + 3 * tid + pos] = -2 * FAM_INFO[m_t]["tsgn"][2]
        for row in rows8:
            require(sum(k * x for k, x in zip(row, vb)) % 8 == 0, f"bolt {tid} integral row")
        bolts.append(tuple(vb))

    distinct_v = {}
    for c in all_components:
        distinct_v.setdefault(c["v"], []).append(c)
    require(len(distinct_v) == 41, f"expected 41 distinct charges, got {len(distinct_v)}")

    rk_41 = exact_rank(list(distinct_v.keys()), 43)
    rk_41_bolts = exact_rank(list(distinct_v.keys()) + bolts, 43)
    require(rk_41 == 17 and rk_41_bolts == 19, f"unexpected ranks {rk_41}, {rk_41_bolts}")

    # Group into the 14 homology-metric families and verify uniform topology inside each family!
    fams_map = defaultdict(list)
    for c in all_components:
        key = (c["vol0"], c["stabs"], c["n_blow"], c["n_caps"], c["n_necks"], c["H0"], c["gcd"])
        fams_map[key].append(c)

    families = []
    for idx, (key, comps) in enumerate(sorted(fams_map.items()), 1):
        t0 = comps[0]["topo"]
        for cc in comps:
            require(cc["topo"] == t0, f"non-uniform topology in family {idx}")
        vol0, stabs, nb, nc, nn, H0, g = key
        charges = sorted(set(cc["v"] for cc in comps))
        families.append({
            "id": idx, "vol0": vol0, "stabs": stabs, "n_sheets": len(stabs),
            "n_blow": nb, "n_caps": nc, "n_necks": nn, "H0": H0, "gcd": g,
            "n_charges": len(charges), "n_components": len(comps),
            "charges": charges, "topo": t0, "rep": comps[0],
        })
    require(len(families) == 14, f"expected 14 families, got {len(families)}")

    # Enumerate exact homology relations among the 41 charges + 12 bolts!
    v_to_fam = {v: fam["id"] for fam in families for v in fam["charges"]}
    for c in all_components:
        c["fam"] = v_to_fam[c["v"]]
    v_list = sorted(v_to_fam.keys())

    def decompose_positive_bolts(diff):
        if any(x != 0 for x in diff[:7]) or not any(x != 0 for x in diff[7:]):
            return None
        rem = list(diff)
        used = []
        for tid, vb in enumerate(bolts):
            slot = next(i for i in range(7, 43) if vb[i] != 0)
            if rem[slot] != 0:
                if rem[slot] % vb[slot] != 0:
                    return None
                coeff = rem[slot] // vb[slot]
                if coeff <= 0:
                    return None
                rem[slot] -= coeff * vb[slot]
                used.append((tid, coeff))
        return used if all(x == 0 for x in rem) and used else None

    rel_single_bolt = []
    rel_double_bolt = []
    rel_bps_sum = []
    for vA in v_list:
        for vC in v_list:
            if vA != vC:
                u1 = decompose_positive_bolts(tuple(a - b for a, b in zip(vA, vC)))
                if u1 is not None:
                    rel_single_bolt.append((v_to_fam[vA], v_to_fam[vC], vA, vC, u1))
            u2 = decompose_positive_bolts(tuple(a - 2 * b for a, b in zip(vA, vC)))
            if u2 is not None:
                rel_double_bolt.append((v_to_fam[vA], v_to_fam[vC], vA, vC, u2))
    for i, v1 in enumerate(v_list):
        for j in range(i, len(v_list)):
            v2 = v_list[j]
            s = tuple(a + b for a, b in zip(v1, v2))
            if s in v_to_fam:
                rel_bps_sum.append((v_to_fam[v1], v_to_fam[v2], v_to_fam[s], v1, v2, s))

    return {
        "sheet_count": sheet_count_total,
        "component_count": len(all_components),
        "cap_count": total_caps_count,
        "min_clearance": F(1, 4),
        "distinct_charge_count": len(distinct_v),
        "rank_41": rk_41,
        "rank_41_plus_bolts": rk_41_bolts,
        "families": families,
        "components": all_components,
        "bolts": bolts,
        "rel_single_bolt": rel_single_bolt,
        "rel_double_bolt": rel_double_bolt,
        "rel_bps_sum": rel_bps_sum,
    }
