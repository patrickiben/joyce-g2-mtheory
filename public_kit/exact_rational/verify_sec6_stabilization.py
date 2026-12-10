"""Standalone Tier 1 exact-rational verifier for Paper 2 v6 Section 6:
Four-channel moduli-stabilization obstructions:
  (1) Single-M2 Cl(7) chirality, exact 217-component symmetry-fixed associative
      breakdown (82 T^3 + 28 T^3/Z_2 + 76 cap-only [8 rigid + 68 mobile] + 31 neck)
      plus 12 uncertified g_0 bolt product candidates Sigma_t, and Row 32 benchmark;
  (2) No-0D-Pairwise theorem (0/23,436 g_1 sym-fixed + 0/66 g_1 inter-tube +
      0/2,604 unperturbed-g_0 mixed pairs) and minimum 0D N=1 triple (46, 77, 140);
  (3) Pure-1 G_4 flux floor q^T D^{-1} q >= 24,601,600 (and unglued flat+EH Bulk D
      proxy ratio 31,250/pi - 2);
  (4) Threefold SU(2)^12 enhancement-wall obstruction (12/12 unquotiented T^3_t
      with b_0 = 0, exact 3x7 rank-3 / 4D kernel [3D flat + 1D x_7 runaway],
      hypothetical pure-SYM confinement ceiling at fixed L/l_p = 250*xi, and
      exact flat-exterior separation 1/2 between tubes 0 and 1).

Pure standard library (zero floats, zero bare asserts, zero external paths).
"""
from collections import Counter, defaultdict, deque
from fractions import Fraction as F
from itertools import combinations, product

import census_lib as cen
import core_math as cm
import dyon_lib as dm
from core_math import require

PHI_CANON_1B = {
    (1, 2, 3): 1, (1, 4, 5): 1, (1, 6, 7): 1,
    (2, 4, 6): 1, (2, 5, 7): -1, (3, 4, 7): -1, (3, 5, 6): -1,
}


def inter_t7(p1, p2):
    out = []
    for a, b in zip(p1, p2):
        if a == -1:
            out.append(b)
        elif b == -1:
            out.append(a)
        elif a == b:
            out.append(a)
        else:
            return None
    out = tuple(out)
    return (out.count(-1), out)


def reconstruct_217_sym_fixed_associatives(group, axes, ax43, loci_components):
    """Independently reconstruct all 217 symmetry-fixed associative components directly from Gamma.

    Enumerates all 128 half-translation involutions h in {0,4}^7 and all 7 nontrivial elements of
    Gamma, excludes the 48 upstairs singular axes (the 12 bolt loci Sigma_t), classifies every
    singular-locus hit into disjoint J_3-caps (normal 2-planes nn[:2], nn[2:]) vs. equator necks
    (non-J_3 normal 2-planes), computes exact calibrated periods [v_0, c_{pi a^2}] and raw 43D
    charges, and proves an exact 217/217 bijection with fixed_loci.json.
    """
    bulk_triples = [tuple(x - 1 for x in tr) for tr in ax43["raw_bulk_indices_one_based"]]
    phi_sign = [1, 1, 1, 1, -1, -1, -1]
    tubes_raw = ax43["raw_exceptional_order"]
    sing_set = {cm.image(ax, g) for _, ax, _, _ in axes for g in group}
    require(len(sing_set) == 48, f"expected 48 lifted singular axes, got {len(sing_set)}")

    recon_map = {}
    n_nonempty_h = 0
    n_sheets_total = 0
    topo_counts = Counter()
    recon_cap_only = []
    for bits in range(128):
        h = tuple(4 if ((bits >> j) & 1) else 0 for j in range(7))
        sheets = {}
        for m in range(1, 8):
            s, d = group[m]
            if any(s[i] == 1 and (d[i] + h[i]) % 8 != 0 for i in range(7)):
                continue
            fix_i = [i for i in range(7) if s[i] == -1]
            require(len(fix_i) == 4, "associative involution fixes 4 coordinates")
            for ch in product((0, 4), repeat=4):
                u = [-1] * 7
                for idx, c in zip(fix_i, ch):
                    u[idx] = (((d[idx] + h[idx]) % 8) // 2 + c) % 8
                ut = tuple(u)
                if ut in sing_set:
                    continue
                orb = {cm.image(ut, g) for g in group}
                can = min(orb)
                if can not in sheets:
                    sheets[can] = orb
        if not sheets:
            continue
        n_nonempty_h += 1
        canons = sorted(sheets.keys())
        n_sheets_total += len(canons)
        adj = defaultdict(list)
        sh_caps = defaultdict(list)
        necks = []
        for ti, (_m_t, ax0, nn, tt) in enumerate(axes):
            j3 = (frozenset(nn[:2]), frozenset(nn[2:]))
            by_loc = defaultdict(list)
            for can in canons:
                for U in sheets[can]:
                    if any(U[k] != -1 and U[k] != ax0[k] for k in nn):
                        continue
                    fn = frozenset(k for k in nn if U[k] == -1)
                    require(len(fn) == 2, f"associative singular hit normal dim {len(fn)} != 2")
                    ft_vals = tuple(U[k] for k in tt)
                    by_loc[ft_vals].append((can, fn))
            for ft_vals, items in by_loc.items():
                require(len(items) == 2, f"expected 2 associative sheets at singular locus, got {len(items)}")
                (c1, fn1), (c2, fn2) = items
                require(fn1.isdisjoint(fn2), "associative singular pair must have disjoint normal 2-planes")
                if fn1 in j3:
                    ft_free = tt[ft_vals.index(-1)]
                    sh_caps[c1].append((ti, ft_vals, c1, ft_free))
                    sh_caps[c2].append((ti, ft_vals, c2, ft_free))
                else:
                    require(c1 != c2, "unexpected self-neck on associative sheet")
                    necks.append((ti, ft_vals, frozenset((c1, c2))))
                    adj[c1].append(c2)
                    adj[c2].append(c1)

        vis = set()
        for st in canons:
            if st in vis:
                continue
            comp = []
            q = deque([st])
            vis.add(st)
            while q:
                u = q.popleft()
                comp.append(u)
                for nb in adj[u]:
                    if nb not in vis:
                        vis.add(nb)
                        q.append(nb)
            cset = set(comp)
            c_necks = [nk for nk in necks if nk[2].issubset(cset)]
            c_caps = [cp for sh in comp for cp in sh_caps[sh]]
            v0 = sum(F(len(sheets[sh]), 8) for sh in comp)
            # Equator necks have F_t|_{neck} = 0 (sigma_3 = 0), so only J_3-caps shift the calibrated period.
            c_pi = -F(len(c_caps), 2)
            q_raw = defaultdict(F)
            for sh in comp:
                free3 = tuple(i for i in range(7) if sh[i] == -1)
                bi = bulk_triples.index(free3)
                q_raw[bi] += phi_sign[bi] * F(len(sheets[sh]), 8)
            for ti, _, _, ft_free in c_caps:
                pos = tubes_raw[ti]["tangent_coordinates_one_based"].index(ft_free + 1)
                q_raw[7 + 3 * ti + pos] += F(1, 2) if ti < 8 else F(-1, 2)
            q_nz = tuple(sorted((k, v) for k, v in q_raw.items() if v != 0))

            # Directly compute topology and b_1 >= 1 from scratch without reading fixed_loci.json metadata:
            if c_necks:
                g_graph = len(c_necks) - len(comp) + 1
                require(g_graph >= 1, f"neck component must have graph Betti >= 1, got {g_graph}")
                b1_kind = ("neck", g_graph)
                topo_counts["neck"] += 1
            elif c_caps:
                require(len(comp) == 1 and len(c_caps) == 4, "cap-only component has 1 sheet and 4 caps")
                sh = comp[0]
                free3 = [i for i in range(7) if sh[i] == -1]
                stab = [g for g in group if cm.image(sh, g) == sh]
                b1_orb = sum(1 for i in free3 if all(g[0][i] == 1 for g in stab))
                require(b1_orb == 1, f"cap-only S^1 x CP^1 must have b1=1, got {b1_orb}")
                b1_kind = ("cap", 1)
                topo_counts["cap"] += 1
                recon_cap_only.append((sh, stab, c_caps))
            else:
                require(len(comp) == 1, "flat component has 1 sheet")
                sh = comp[0]
                free3 = [i for i in range(7) if sh[i] == -1]
                stab = [g for g in group if cm.image(sh, g) == sh]
                for s_, d_ in stab:
                    if s_ == (1,) * 7 and d_ == (0,) * 7:
                        continue
                    require(any(s_[i] == 1 and d_[i] != 0 for i in free3), "flat quotient must act freely on T^3")
                b1_ex = sum(1 for i in free3 if all(g[0][i] == 1 for g in stab))
                require(b1_ex in (1, 3), f"flat quotient b1 must be 1 or 3, got {b1_ex}")
                b1_kind = ("T3" if b1_ex == 3 else "T3_Z2", b1_ex)
                topo_counts[b1_kind[0]] += 1

            cap_set = frozenset((ti, ft_vals, sh) for ti, ft_vals, sh, _ in c_caps)
            neck_set = frozenset(c_necks)
            recon_map[(bits, frozenset(comp))] = (v0, c_pi, q_nz, cap_set, neck_set, b1_kind)

    require(n_nonempty_h == 68 and n_sheets_total == 402, f"expected 68 nonempty h / 402 sheets, got {n_nonempty_h}/{n_sheets_total}")
    require(
        (topo_counts["T3"], topo_counts["T3_Z2"], topo_counts["cap"], topo_counts["neck"]) == (82, 28, 76, 31),
        f"from-scratch 217 breakdown: {topo_counts}",
    )
    require(len(recon_map) == 217 and len(loci_components) == 217, f"expected 217 reconstructed components, got {len(recon_map)}")
    seen_keys = set()
    for idx, c in enumerate(loci_components):
        bits = c["half_translation_bits_x1_to_x7_low_to_high"]
        sh_list = [
            min(cm.image(tuple(sh["representative_eighths_free_is_minus_one"]), g) for g in group)
            for sh in c["sheets"]
        ]
        key = (bits, frozenset(sh_list))
        require(key in recon_map and key not in seen_keys, f"fixed_loci component {idx} missing or duplicated in reconstruction")
        seen_keys.add(key)
        v0, c_pi, q_nz, cap_set, neck_set, b1_kind = recon_map[key]
        json_caps = frozenset((ti, tuple(off), sh_list[si]) for ti, off, si, _ in c["caps_tube_tangentoffset_sheet_exceptional_period"])
        json_necks = frozenset((ti, tuple(off), frozenset((sh_list[sA], sh_list[sB]))) for ti, off, sA, sB in c["necks_tube_tangentoffset_sheetA_sheetB"])
        require(
            (v0, c_pi, q_nz, cap_set, neck_set) == (
                F(c["period_constant_plus_pi_a2"][0]),
                F(c["period_constant_plus_pi_a2"][1]),
                tuple(sorted((int(k), cm.q_from(v)) for k, v in c["raw_charge_nonzero_zero_based"].items())),
                json_caps,
                json_necks,
            ),
            f"from-scratch mismatch on component {idx}",
        )
        if b1_kind[0] in ("T3", "T3_Z2", "cap"):
            require(c["b1_exact"] == b1_kind[1], f"b1_exact mismatch on component {idx}")
        else:
            b1_ref = c["b1_exact"] if c["b1_exact"] is not None else c["b1_lower_bound"]
            require(b1_kind[1] >= 1 and b1_ref >= b1_kind[1], f"neck b1 lower bound mismatch on component {idx}")
    require(len(seen_keys) == 217, "exact 217/217 bijection with fixed_loci.json")
    return recon_cap_only


def run_verify(p1=None):
    if p1 is None:
        p1 = cm.load_p1_inputs()
    cor = cm.verify_paper1_corollaries(p1)
    group = cm.group_from_inputs(p1)
    axes = cm.singular_orbits(group)
    ax43 = cm.load_cert("AXION43.json")
    loci = cm.load_cert("fixed_loci.json")
    comps_m2 = loci["components"]
    require(len(comps_m2) == 217, f"expected 217 sym-fixed associatives, got {len(comps_m2)}")
    recon_cap_only = reconstruct_217_sym_fixed_associatives(group, axes, ax43, comps_m2)

    a, b = cor["a"], cor["b"]
    r_val, A_cap, k0 = cor["r"], cor["A_cap"], cor["k_0"]
    pi_iv = cor["pi_iv"]
    pi2 = cm.iv_mul(pi_iv, pi_iv)
    pi3 = cm.iv_mul(pi2, pi_iv)
    V_iv = cor["V1_iv"]
    h_loew = cor["B_A"]  # 1.002779784 from A_cap = 0.00117001427520

    # Exact tube confinement check for any connected g_1-calibrated representative Sigma in [Sigma_t]:
    # 1) Distinct lifts of the same tube are separated by >= 1/2 (so {R_t < 2/25} embeds as EH x T^3).
    # 2) Any two of the 48 lifted singular axes are separated by >= 1/4 (so for R_t(p) = 2/25,
    #    the flat ball B_{3/100}(p) embeds isometrically into the exterior {R >= b = 1/20}).
    # 3) Almgren's sharp 3D Euclidean isoperimetric inequality + Stokes' theorem for closed phi_tilde
    #    forces Vol_{g_1}(Sigma cap B_{3/100}(p)) >= (4*pi/3) M_3^{-5} (3/100)^3 = (9/4) M_3^{-5} pi*a^2 > pi*a^2.
    min_same_d2 = 999
    min_any_d2 = 999
    all_sing_48 = []
    for ti, (_m_t, axis, nn, _tt) in enumerate(axes):
        lifts = sorted({cm.image(axis, g) for g in group})
        require(len(lifts) == 4, f"tube {ti} must have 4 upstairs lifts")
        for i in range(4):
            for j in range(i + 1, 4):
                d2 = sum(min((lifts[i][k] - lifts[j][k]) % 8, (lifts[j][k] - lifts[i][k]) % 8) ** 2 for k in nn)
                if d2 < min_same_d2:
                    min_same_d2 = d2
        for lf in lifts:
            all_sing_48.append((ti, nn, lf))
    for i in range(len(all_sing_48)):
        for j in range(i + 1, len(all_sing_48)):
            _, nni, si = all_sing_48[i]
            _, nnj, sj = all_sing_48[j]
            d2 = sum(min((si[k] - sj[k]) % 8, (sj[k] - si[k]) % 8) ** 2 for k in (set(nni) & set(nnj)))
            if d2 < min_any_d2:
                min_any_d2 = d2
    require(F(min_same_d2, 64) == F(1, 4), f"same-tube lift sep^2 = {F(min_same_d2, 64)} != 1/4 (dist 1/2)")
    require(F(min_any_d2, 64) == F(1, 16), f"distinct-axis sep^2 = {F(min_any_d2, 64)} != 1/16 (dist 1/4)")
    s_r_hi = r_val + r_val * r_val / (2 * (1 - r_val))
    M3_hi = (k0 ** 3) * cm.exp_bounds(s_r_hi)[1]
    confinement_ratio_lo = (F(4, 3) * (F(3, 100) ** 3) / (a * a)) / (M3_hi ** 5)
    require(confinement_ratio_lo > F(223, 100), f"Almgren tube confinement ratio {cm.floor_dec(confinement_ratio_lo, 6)} <= 2.23")

    # -------------------------------------------------------------------------
    # 1. Exact 8x8 integer Cl(7) chirality & 217-component breakdown + Row 32
    # -------------------------------------------------------------------------
    mult = {}
    for (i, j, k), c in PHI_CANON_1B.items():
        for x, y, z, s in ((i, j, k, c), (j, k, i, c), (k, i, j, c), (j, i, k, -c), (k, j, i, -c), (i, k, j, -c)):
            mult[(x, y)] = (z, s)

    def mm(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(8)) for j in range(8)] for i in range(8)]

    G = {}
    for u in range(1, 8):
        M = [[0] * 8 for _ in range(8)]
        M[u][0], M[0][u] = 1, -1
        for v in range(1, 8):
            if v != u:
                d, s = mult[(u, v)]
                M[d][v] = s
        G[u] = M
    I8 = [[int(i == j) for j in range(8)] for i in range(8)]
    for u in range(1, 8):
        for v in range(1, 8):
            ab, ba = mm(G[u], G[v]), mm(G[v], G[u])
            anti = [[ab[i][j] + ba[i][j] for j in range(8)] for i in range(8)]
            exp = [[-2 if (u == v and i == j) else 0 for j in range(8)] for i in range(8)]
            require(anti == exp, f"Cl(7) ({u},{v})")
    GP = mm(mm(G[1], G[6]), G[7])
    require(mm(GP, GP) == I8, "Gamma_P^2 = I_8")
    for k in range(8):
        eig = -1 if k in (0, 1, 6, 7) else 1
        require(all(GP[i][k] == (eig if i == k else 0) for i in range(8)), f"Gamma_P eig at {k}")

    # Full 217-component classification, sheet involution invariance, primitive charges, and b_1 >= 1 on ALL 217
    P_cols = ax43["primitive_angular_shift_basis_as_columns"]
    n_t3 = n_t3z2 = n_cap = n_neck = 0
    cap_only_comps = []
    for idx_c, c in enumerate(comps_m2):
        bits = c["half_translation_bits_x1_to_x7_low_to_high"]
        h_tr = tuple(4 if ((bits >> j) & 1) else 0 for j in range(7))
        for sh in c["sheets"]:
            rep = tuple(sh["representative_eighths_free_is_minus_one"])
            sv, dv = group[sh["mask"]]
            for i_ax in range(7):
                if rep[i_ax] == -1:
                    require(sv[i_ax] == 1 and (dv[i_ax] + h_tr[i_ax]) % 8 == 0, f"comp {idx_c} free coord not fixed")
                else:
                    require(sv[i_ax] == -1 and (2 * rep[i_ax]) % 8 == (dv[i_ax] + h_tr[i_ax]) % 8, f"comp {idx_c} fixed coord not fixed")
        raw_ch = {int(k): cm.q_from(v) for k, v in c["raw_charge_nonzero_zero_based"].items()}
        prim_calc = [sum(raw_ch[k] * F(P_cols[j][k]) for k in raw_ch) for j in range(43)]
        require(all(x.denominator == 1 for x in prim_calc) and [int(x) for x in prim_calc] == c["primitive_angular_basis_integer_charge"], f"comp {idx_c} primitive charge mismatch")
        b1_lb = c["b1_exact"] if c["b1_exact"] is not None else c["b1_lower_bound"]
        require(b1_lb >= 1, "every sym-fixed associative must have b_1 >= 1")
        has_cap = bool(c["caps_tube_tangentoffset_sheet_exceptional_period"])
        has_neck = bool(c["necks_tube_tangentoffset_sheetA_sheetB"])
        if has_neck:
            n_neck += 1
        elif has_cap:
            n_cap += 1
            cap_only_comps.append(c)
        elif c["b1_exact"] == 3:
            n_t3 += 1
        else:
            require(c["b1_exact"] == 1, "flat quotient must have b_1=1")
            n_t3z2 += 1
    require((n_t3, n_t3z2, n_cap, n_neck) == (82, 28, 76, 31), f"217 breakdown: {(n_t3, n_t3z2, n_cap, n_neck)}")

    # Classify 76 cap-only normal bundles directly from reconstructed caps: 8 rigid O(-1)+O(-1) + 68 mobile O(-2)+O(0)
    # Branched cover pi: T^2 -> CP^1 twists each negated normal line L_j by pi^* L_j = O(-D_j) => deg(L_j) = -k_j/2.
    phi_0b = [tuple(x - 1 for x in tr) for tr in PHI_CANON_1B]
    nb_counts = Counter()
    for sh, stab, caps in recon_cap_only:
        free = [i for i in range(7) if sh[i] == -1]
        nor = [i for i in range(7) if sh[i] != -1]
        y = next(i for i in free if all(g[0][i] == 1 for g in stab))
        nor_lines = [tuple(k for k in tr if k != y) for tr in phi_0b if y in tr and set(k for k in tr if k != y).issubset(nor)]
        require(len(nor_lines) == 2, "two holomorphic normal line bundles")
        degs = []
        for p in nor_lines:
            deg2 = sum(-1 for ti, _, _, _ in caps if group[axes[ti][0]][0][p[0]] == -1)
            require(deg2 % 2 == 0, "even deg2")
            degs.append(deg2 // 2)
        require(sum(degs) == -2, "adjunction")
        nb_counts[tuple(sorted(degs))] += 1
    require(nb_counts == {(-1, -1): 8, (-2, 0): 68}, f"normal bundles: {nb_counts}")

    # Row 32 (index 76) exact action S/xi^3 & wall time at xi=1 with bolt B_4
    # Action S(P) = T_2 * L^3 * Vol_{g_1}(P) = Vol_{g_1}(P) / (4*pi^2*a^3) * xi^3
    # Row 32 is calibrated by phi_1 => Vol_{g_1}(P_*) = [phi_a](P_*) = 1/4 - 2*pi*a^2 (EXACT topological period!)
    vol_r32 = cm.iv_sub((F(1, 4), F(1, 4)), cm.iv_mul((2 * a * a, 2 * a * a), pi_iv))
    S_r32 = cm.iv_div(vol_r32, cm.iv_mul((4 * (a ** 3), 4 * (a ** 3)), pi2))
    require(cm.fmt_iv(S_r32, 6) == "[98906.679664, 98906.679665]", f"S(Row32)/xi^3: {cm.fmt_iv(S_r32, 6)}")

    # Bolt period Pi_4(B_t)
    s_A_hi = A_cap + A_cap * A_cap / (2 * (1 - A_cap))
    exp_Cs_hi = cm.exp_bounds(cm.sqrt_bounds(10)[1] * s_A_hi / 3)[1]
    bolt_dev = exp_Cs_hi - 1
    Pi_B_iv = (pi_iv[0] * a * a * (1 - bolt_dev), pi_iv[1] * a * a * (1 + bolt_dev))
    require(cm.fmt_sci_iv(Pi_B_iv, 10) == "[5.0203415273, 5.0327549642]e-05", f"Pi_4(B_t): {cm.fmt_sci_iv(Pi_B_iv, 10)}")

    # Exact Row 32 <-> B_4 wall-time enclosure at xi=1 (|N_DW|=2, q^T D^{-1} q = 7/2 for Row 32)
    # t_wall = [pi * Pi_4(B_t) * sqrt(2 * H^{-1}(q,q) / V) / (8 * |N_DW|)] * exp(S/2) * t_{P,red}
    t_pred_iv = cor["t_P_red_s_iv"]
    D_diag = [F(1, 8)] * 7 + [F(1, 2)] * 36
    q_r32_Dinv = sum((cm.q_from(v) ** 2) / D_diag[int(k)] for k, v in comps_m2[76]["raw_charge_nonzero_zero_based"].items())
    require(q_r32_Dinv == F(7, 2), f"Row 32 q^T D^-1 q = {q_r32_Dinv} != 7/2")
    Hinv_r32 = (q_r32_Dinv / h_loew, q_r32_Dinv * h_loew)
    pref_r32 = cm.iv_mul(
        cm.iv_div(cm.iv_mul(cm.iv_mul(pi_iv, Pi_B_iv), cm.iv_sqrt(cm.iv_div((2 * Hinv_r32[0], 2 * Hinv_r32[1]), V_iv))), (F(16), F(16))),
        t_pred_iv,
    )
    ln10 = cm.ln_bounds(10)
    log10_t_r32 = cm.iv_add(cm.iv_log10(pref_r32), cm.iv_div((S_r32[0] / 2, S_r32[1] / 2), ln10))
    require(cm.fmt_iv(log10_t_r32, 2) == "[21430.61, 21430.62]", f"Row32 log10(t/s): {cm.fmt_iv(log10_t_r32, 2)}")

    # -------------------------------------------------------------------------
    # 2. No-0D-Pairwise Theorem (21/21 N=2, 28/35 N=1; 0/23,436 sym-fixed + bolts)
    # -------------------------------------------------------------------------
    fano_tris = sorted(PHI_CANON_1B.keys())
    cal_eigs = []
    for i, j, k in fano_tris:
        sgn = PHI_CANON_1B[(i, j, k)]
        M = mm(mm(G[i], G[j]), G[k])
        diag = tuple(sgn * M[r][r] for r in range(8))
        require(diag[0] == -1 and all(M[r][c] == 0 for r in range(8) for c in range(8) if r != c), "simultaneously diagonal")
        cal_eigs.append(diag)
    pair_dims = [sum(1 for r in range(8) if cal_eigs[a_][r] == -1 and cal_eigs[b_][r] == -1) for a_, b_ in combinations(range(7), 2)]
    trip_dims = [sum(1 for r in range(8) if cal_eigs[a_][r] == -1 and cal_eigs[b_][r] == -1 and cal_eigs[c_][r] == -1) for a_, b_, c_ in combinations(range(7), 3)]
    require(len(pair_dims) == 21 and all(d == 2 for d in pair_dims), "21/21 pairs N=2")
    require(Counter(trip_dims) == {1: 28, 2: 7}, f"35 triples SUSY: {Counter(trip_dims)}")

    # Build orbits of all 217 symmetry-fixed associative components and all 48 lifted singular planes
    all_sing = []
    for ti, (mask, axis, nn, tt) in enumerate(axes):
        seen_s = set()
        for g in group:
            spl = cm.image(axis, g)
            if spl not in seen_s:
                seen_s.add(spl)
                all_sing.append((ti, mask, nn, tt, spl))
    require(len(all_sing) == 48, "48 singular axes")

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

    m2_orbits = []
    for c in comps_m2:
        orb = set()
        for sh in c["sheets"]:
            rep = tuple(sh["representative_eighths_free_is_minus_one"])
            for g in group:
                orb.add(cm.image(rep, g))
        m2_orbits.append(sorted(orb))

    aa_counts = Counter()
    for i in range(len(comps_m2)):
        oi = m2_orbits[i]
        for j in range(i + 1, len(comps_m2)):
            oj = m2_orbits[j]
            b1d = bsame = bdiff = False
            for p1 in oi:
                for p2 in oj:
                    it = inter_t7(p1, p2)
                    if it is None:
                        continue
                    d, pl = it
                    require(d == 1, f"associative pair ({i},{j}) dim {d} != 1")
                    st = sing_containing(pl)
                    if st is not None:
                        l1, l2 = eh_locus(p1, st[2]), eh_locus(p2, st[2])
                        if l1 == l2:
                            bsame = True
                        else:
                            bdiff = True
                    else:
                        b1d = True
            aa_counts[(b1d, bsame, bdiff)] += 1
    require(aa_counts == {(False, False, False): 18656, (False, False, True): 128, (True, False, False): 4652}, f"aa_counts: {aa_counts}")
    # Verify cap/neck alignment rule against unperturbed g_0 bolt loci Sigma_t (384 caps || y3, 384 necks _|_ y3)
    sphere_y3 = {1: 0, 2: 0, 4: 1}  # y_3 coordinate per family mask
    cap_par = neck_trans = 0
    for c in comps_m2:
        for ti, offset, _, _ in c["caps_tube_tangentoffset_sheet_exceptional_period"]:
            m, _, _, tt = axes[ti]
            require(tt[offset.index(-1)] == sphere_y3[m], "cap not parallel to y3")
            cap_par += 1
        for ti, offset, _, _ in c["necks_tube_tangentoffset_sheetA_sheetB"]:
            m, _, _, tt = axes[ti]
            require(tt[offset.index(-1)] != sphere_y3[m], "neck not transverse to y3")
            neck_trans += 1
    require(cap_par == 384 and neck_trans == 384, "384 caps + 384 necks")

    # Exhaustive search over ALL bulk-0D triples among the 217 components proving global minimum 3/2 - 6*pi*a^2
    pair_lines = {}
    for i in range(217):
        for j in range(i + 1, 217):
            lines_ij = set()
            for p1_ in m2_orbits[i]:
                for p2_ in m2_orbits[j]:
                    it = inter_t7(p1_, p2_)
                    if it is not None and it[0] == 1 and sing_containing(it[1]) is None:
                        lines_ij.add(it[1])
            if lines_ij:
                pair_lines[(i, j)] = list(lines_ij)
    adj_0d = {i: set() for i in range(217)}
    for i, j in pair_lines:
        adj_0d[i].add(j)
        adj_0d[j].add(i)
    pi_lo_ref = pi_iv[0]
    best_vol_lo = None
    best_triples = []
    n_0d_triples = 0
    for (i, j), lines_ij in pair_lines.items():
        for k in sorted(adj_0d[i] & adj_0d[j]):
            if k <= j:
                continue
            hit = False
            for ln in lines_ij:
                for p3 in m2_orbits[k]:
                    it = inter_t7(ln, p3)
                    if it is not None and it[0] == 0 and sing_containing(it[1]) is None:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                n_0d_triples += 1
                v0 = sum(F(comps_m2[idx]["period_constant_plus_pi_a2"][0]) for idx in (i, j, k))
                cp = sum(F(comps_m2[idx]["period_constant_plus_pi_a2"][1]) for idx in (i, j, k))
                v_lo = v0 + cp * pi_lo_ref * a * a
                if best_vol_lo is None or v_lo < best_vol_lo:
                    best_vol_lo = v_lo
                    best_triples = [(i, j, k, v0, cp)]
                elif v_lo == best_vol_lo:
                    best_triples.append((i, j, k, v0, cp))
    require(n_0d_triples == 20159 and len(best_triples) == 8, f"0D triples count={n_0d_triples}, min_tied={len(best_triples)}")
    require((46, 77, 140, F(3, 2), F(-6)) in best_triples, "triple (46, 77, 140) not in exhaustive minimum set")

    ti0, ti1, ti2 = 46, 77, 140
    v0_tri, c_tri = F(3, 2), F(-6)
    q_tri = {}
    for idx in (ti0, ti1, ti2):
        for k_, v_ in comps_m2[idx]["raw_charge_nonzero_zero_based"].items():
            q_tri[int(k_)] = q_tri.get(int(k_), F(0)) + cm.q_from(v_)
    q_tri_Dinv = sum(v * v / D_diag[k] for k, v in q_tri.items())
    require(q_tri_Dinv == F(24), f"triple (46,77,140) q^T D^-1 q = {q_tri_Dinv} != 24")
    vol_triple = cm.iv_add((v0_tri, v0_tri), cm.iv_mul((c_tri * a * a, c_tri * a * a), pi_iv))
    S_triple = cm.iv_div(vol_triple, cm.iv_mul((4 * (a ** 3), 4 * (a ** 3)), pi2))
    require(cm.fmt_iv(S_triple, 6) == "[593559.444197, 593559.444198]", f"S_triple: {cm.fmt_iv(S_triple, 6)}")
    Hinv_tri_lo = q_tri_Dinv / h_loew
    pref_tri_lo = cm.iv_div(cm.iv_mul(cm.iv_mul(pi_iv, Pi_B_iv), cm.iv_sqrt(cm.iv_div((2 * Hinv_tri_lo, 2 * Hinv_tri_lo), V_iv))), (F(64), F(64)))[0] * t_pred_iv[0]
    lb_triple = cm.iv_add(cm.log10_bounds(pref_tri_lo), cm.iv_div((S_triple[0] / 2, S_triple[0] / 2), ln10))[0]
    require(cm.floor_dec(lb_triple, 2) == "128842.91", f"triple wall lb: {cm.floor_dec(lb_triple, 2)}")

    # -------------------------------------------------------------------------
    # 3. Pure-1 G_4 flux floor q^T D^{-1} q >= 24,601,600 (+ unglued flat+EH proxy)
    # -------------------------------------------------------------------------
    # Bulk D (Fam 6, vol0 = 1/2, 4 caps, 0 blowups) exact calibrated period Pi_4(D) on g_1:
    # Each cap contributes pi*(b^2 - a^2)/2 inside the core (4 caps -> 2*pi*(b^2 - a^2));
    # the exterior complement has flat 4-volume 1/2 - 2*pi*b^2 transferred by k_0^(+-4) * exp(+- sqrt(10)/3 * s_A).
    k0_m4, k0_p4 = F(1) / (k0 ** 4), k0 ** 4
    core_D_g0 = cm.iv_mul((2 * (b * b - a * a), 2 * (b * b - a * a)), pi_iv)
    ext_D_flat = cm.iv_sub((F(1, 2), F(1, 2)), cm.iv_mul((2 * b * b, 2 * b * b), pi_iv))
    Pi_D_iv = cm.iv_add(
        (core_D_g0[0] / exp_Cs_hi, core_D_g0[1] * exp_Cs_hi),
        (ext_D_flat[0] * k0_m4 / exp_Cs_hi, ext_D_flat[1] * k0_p4 * exp_Cs_hi),
    )
    ratio_DB = cm.iv_div(Pi_D_iv, Pi_B_iv)
    require(ratio_DB[0] > F(9919, 1) and ratio_DB[0] > F(991960, 100) and ratio_DB[1] < F(997084, 100), f"Pi_D/Pi_B: {cm.fmt_iv(ratio_DB, 2)}")
    min_q_vD = int(ratio_DB[0]) + 1
    require(min_q_vD == 9920, f"min |q.v_D| = {min_q_vD}")
    # v_D has bulk coeff -4 (on D_0 = 1/8) and 4 cap coeffs +-1 (on D_exc = 1/2): v_D^T D v_D = 16/8 + 4/2 = 4
    vD_D_vD = F(16, 8) + F(4, 2)
    require(vD_D_vD == F(4), "v_D^T D v_D == 4")
    q_Dinv_q_floor = F(min_q_vD * min_q_vD, 4)
    require(q_Dinv_q_floor == F(24601600), "q^T D^{-1} q >= 24,601,600")
    # Unglued flat+EH Bulk D proxy ratio is (1/2 - 2*pi*a^2)/(pi*a^2) = 31,250/pi - 2.
    require(F(1, 2) / (a * a) == F(31250), "1/(2 a^2) = 31,250 -> proxy ratio 31,250/pi - 2")
    proxy_unglued_iv = cm.iv_sub(cm.iv_div((F(1), F(1)), cm.iv_mul((2 * a * a, 2 * a * a), pi_iv)), (F(2), F(2)))

    # -------------------------------------------------------------------------
    # 4. Threefold SU(2)^12 enhancement-wall obstruction & exact tube separation
    # -------------------------------------------------------------------------
    for _, _, _, tang in axes:
        require(len(tang) == 3, "tangent T^3")
    active_3 = [(0, 1, 2), (0, 3, 4), (1, 3, 5)]
    M_inc = [[1 if j in tr else 0 for j in range(7)] for tr in active_3]
    ker4 = [[1, 0, -1, 0, -1, 0, 0], [0, 1, -1, 0, 0, -1, 0], [0, 0, 0, 1, -1, -1, 0], [0, 0, 0, 0, 0, 0, 1]]
    for v in ker4:
        require(all(sum(M_inc[r][j] * v[j] for j in range(7)) == 0 for r in range(3)), "4D kernel")
    vp3 = [[1, 0, -1, 0, -1, 0, 1], [0, 1, -1, 0, 0, -1, 1], [0, 0, 0, 1, -1, -1, 1]]
    require(all(sum(v) == 0 and all(sum(M_inc[r][j] * v[j] for j in range(7)) == 0 for r in range(3)) for v in vp3), "3D vp flat")
    require(sum(ker4[3]) == 1, "4th kernel vector x_7 varies volume (V_F runaway)")

    # Confinement ceiling at fixed L/l_p = 250*xi (taking a_t -> 0): ln(M_KK / Lambda_GC) = 2*pi / (b_0 * alpha_SU2) with b_0 = 6
    alpha_inv = cm.iv_div((F(1), F(1)), cm.iv_mul((8 * (a ** 3), 8 * (a ** 3)), pi3))
    ln_ratio = cm.iv_mul(cm.iv_div(pi_iv, (F(3), F(3))), alpha_inv)
    log10_ratio = cm.iv_div(ln_ratio, ln10)
    require(cm.fmt_iv(ln_ratio, 3) == "[65964.312, 65964.313]", f"ln(M_KK/Lam_GC): {cm.fmt_iv(ln_ratio, 3)}")
    require(cm.fmt_iv(log10_ratio, 4) == "[28647.9368, 28647.9369]", f"log10(M_KK/Lam_GC): {cm.fmt_iv(log10_ratio, 4)}")
    # Compute exact Euclidean separation between tube-0 and tube-1 orbits in T^7 (sep = 1/2)
    t0_lifts = {tuple((sv[i] * axes[0][1][i] + dv[i]) % 8 if i in axes[0][2] else -1 for i in range(7)) for sv, dv in group}
    t1_lifts = {tuple((sv[i] * axes[1][1][i] + dv[i]) % 8 if i in axes[1][2] else -1 for i in range(7)) for sv, dv in group}
    min_d2_01 = min(
        sum(min((p0[i] - p1_[i]) % 8, (p1_[i] - p0[i]) % 8) ** 2 for i in axes[0][2])
        for p0 in t0_lifts for p1_ in t1_lifts
    )
    require(F(min_d2_01, 64) == F(1, 4), f"tube-0 to tube-1 sep^2 = {F(min_d2_01, 64)} != 1/4 (sep = 1/2)")

    print("SEC6_STABILIZATION_VERIFIER=PASS")
    print(f"  SINGLE_M2: Cl7_chirality=PASS 217_sym_fixed=(reconstructed_from_Gamma=217/217; 82 T3 + 28 T3/Z2 + 76 cap[8 rigid + 68 mobile] + 31 neck) + 12 g0_bolts(R<2/25_ratio>{cm.floor_dec(confinement_ratio_lo,2)})")
    print(f"  ROW32: S/xi^3={cm.fmt_iv(S_r32,6)} log10(t_wall/s)={cm.fmt_iv(log10_t_r32,2)} (at xi=1, B_4, M_P^4)")
    print(f"  NO_0D_PAIRWISE: 21/21_N2 28/35_N1 0/23436_g1_sym_pairs(128_NS_sep) 384_caps||y3 384_necks_|_y3")
    print(f"  MIN_0D_TRIPLE_(46,77,140): exhaustive_20159_triples(8_tied_min) S/xi^3={cm.fmt_iv(S_triple,6)} log10(t_wall/s)>={cm.floor_dec(lb_triple,2)}")
    print(f"  PURE1_G4_FLOOR: Pi_D/Pi_B={cm.fmt_iv(ratio_DB,2)} |q.v_D|>={min_q_vD} q^T D^-1 q>={int(q_Dinv_q_floor)} (unglued proxy 31250/pi - 2)")
    print(f"  SU2_12_WALL: 12/12_T3(b0=0) 4D_kernel(3D_flat+1D_x7_runaway) log10(M_KK/Lam_GC)={cm.fmt_iv(log10_ratio,4)}*xi^3 tube01_sep=1/2")
    return {
        "Pi_B_iv": Pi_B_iv, "Pi_D_iv": Pi_D_iv, "S_r32": S_r32, "log10_t_r32": log10_t_r32,
        "S_triple": S_triple, "lb_triple": lb_triple, "ratio_DB": ratio_DB,
        "min_q_vD": min_q_vD, "q_Dinv_q_floor": int(q_Dinv_q_floor), "log10_gc": log10_ratio,
        "proxy_unglued_iv": proxy_unglued_iv,
    }


if __name__ == "__main__":
    run_verify()
