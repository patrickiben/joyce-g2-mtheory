"""Standalone Tier 1 exact-rational verifier for Paper 2 v6 Section 2:
Complete integral homology via exact integer Smith normal form across all
18,304 CW cells, mod-2 Betti ranks, 13,744-cell global diagonal, torsion
linking, Steenrod squares on H*(M_7, F_2), lambda(M_7) divisibility, and exact
rational sigma_0 cohomology parity (Lefschetz L(sigma_0) = chi(Fix(sigma_0)) = 48).

Pure standard library (zero floats, zero bare asserts, zero external paths).
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import reduce
import heapq
from itertools import product
from math import gcd

import census_lib as cl
import core_math as cm
import cw_complex as cwd
from core_math import require


def exact_int_snf_invariants(D_mat, nrows):
    """Exact integer Smith normal form rank and non-unit torsion invariants of sparse D_mat.

    Eliminates +-1 pivots via a minimum-degree priority queue (unimodular row/column
    operations preserving Smith normal form identically) and runs exact integer SNF
    on the remaining dense core. Pure Python int arithmetic; zero floats.
    """
    rows = {r: dict(D_mat[r]) for r in range(nrows) if D_mat[r]}
    col_to_rows = defaultdict(set)
    for r, rd in rows.items():
        for c in rd:
            col_to_rows[c].add(r)
    heap = [(len(rd), r) for r, rd in rows.items()]
    heapq.heapify(heap)
    unit_pivots = 0
    while heap:
        _, pr = heapq.heappop(heap)
        prow = rows.get(pr)
        if not prow:
            continue
        best_c, best_v, best_deg = None, 0, 10 ** 18
        for c, v in prow.items():
            if v == 1 or v == -1:
                deg = len(col_to_rows[c])
                if deg < best_deg:
                    best_deg, best_c, best_v = deg, c, v
                    if deg == 1:
                        break
        if best_c is None:
            continue
        rows.pop(pr)
        for c in prow:
            col_to_rows[c].discard(pr)
        for r in list(col_to_rows[best_c]):
            rd = rows[r]
            fac = rd[best_c] * best_v
            for c, val in prow.items():
                nv = rd.get(c, 0) - fac * val
                if nv == 0:
                    if c in rd:
                        del rd[c]
                        col_to_rows[c].discard(r)
                else:
                    if c not in rd:
                        col_to_rows[c].add(r)
                    rd[c] = nv
            if not rd:
                del rows[r]
            else:
                heapq.heappush(heap, (len(rd), r))
        unit_pivots += 1

    rem_r = sorted(rows.keys())
    rem_c = sorted({c for rd in rows.values() for c in rd})
    m, n = len(rem_r), len(rem_c)
    c_idx = {c: j for j, c in enumerate(rem_c)}
    M = [[0] * n for _ in range(m)]
    for i, r in enumerate(rem_r):
        for c, v in rows[r].items():
            M[i][c_idx[c]] = v

    diag = [1] * unit_pivots
    k = 0
    while k < m and k < n:
        best_e = None
        for i in range(k, m):
            for j in range(k, n):
                v = abs(M[i][j])
                if v and (best_e is None or v < best_e[0]):
                    best_e = (v, i, j)
        if best_e is None:
            break
        _, bi, bj = best_e
        M[k], M[bi] = M[bi], M[k]
        for i in range(m):
            M[i][k], M[i][bj] = M[i][bj], M[i][k]
        if M[k][k] < 0:
            M[k] = [-x for x in M[k]]
        changed = True
        while changed:
            changed = False
            piv = M[k][k]
            for i in range(k + 1, m):
                if M[i][k] != 0:
                    q = M[i][k] // piv
                    for j in range(k, n):
                        M[i][j] -= q * M[k][j]
                    if M[i][k] != 0:
                        M[k], M[i] = M[i], M[k]
                        if M[k][k] < 0:
                            M[k] = [-x for x in M[k]]
                        changed = True
                        break
            if changed:
                continue
            piv = M[k][k]
            for j in range(k + 1, n):
                if M[k][j] != 0:
                    q = M[k][j] // piv
                    for i in range(k, m):
                        M[i][j] -= q * M[i][k]
                    if M[k][j] != 0:
                        for i in range(m):
                            M[i][k], M[i][j] = M[i][j], M[i][k]
                        if M[k][k] < 0:
                            M[k] = [-x for x in M[k]]
                        changed = True
                        break
            if changed:
                continue
            piv = M[k][k]
            for i in range(k + 1, m):
                for j in range(k + 1, n):
                    if M[i][j] % piv != 0:
                        for jj in range(k, n):
                            M[k][jj] += M[i][jj]
                        changed = True
                        break
                if changed:
                    break
        diag.append(M[k][k])
        k += 1
    return len(diag), sorted(d for d in diag if d > 1)


def build_local_S2(d0_idx, cells, axes, idx_map, D, canonical_ord):
    _, _, ti, vals = cells[2][d0_idx]
    _, axis, normal, tangent = axes[ti]
    pos = dict(zip(tangent, vals))
    rp3_2 = sorted({
        idx_map[2][(
            "ord",
            canonical_ord(tuple(
                ({**pos, **{ax: (axis[ax] + tv * cwd.W0[ax]) % 8 for ax, tv in zip(normal, t)}})[k] % 8
                for k in cwd.ALL
            ))[0][0],
        )]
        for t in product((-1, 0, 1), repeat=4) if sum(1 for tv in t if tv == 0) == 2
    })
    sig2 = cwd.solve_int_hnf([D[2][x] for x in rp3_2], {e: 2 * v for e, v in D[2][d0_idx].items()})
    s2 = {d0_idx: 2}
    for r_, v in sig2.items():
        s2[rp3_2[r_]] = -v
    return s2


def build_shared_cw_data(p1=None):
    if p1 is None:
        p1 = cm.load_p1_inputs()
    group = cm.group_from_inputs(p1)
    axes = cm.singular_orbits(group)
    triples = cm.bulk_triples(group)
    sing_axis_set = list({
        (frozenset(normal), tuple((s[i] * axis[i] + d[i]) % 8 for i in cwd.ALL))
        for _, axis, normal, _ in axes for s, d in group
    })
    ord_cells, cells, idx_map, D, canonical_ord = cwd.build_cw_0_to_5(group, axes, sing_axis_set)
    n0, n1, n2, n3, n4, n5 = (len(cells[k]) for k in range(6))
    require([n0, n1, n2, n3, n4, n5] == [128, 896, 2848, 4960, 5040, 3088], "CW cell counts k=0..5")
    Delta, n_delta_ver = cwd.build_global_diagonal(ord_cells, cells, idx_map, D, axes, canonical_ord)
    require(n_delta_ver == n1 + n2 + n3 + n4 == 13744, "13,744-cell diagonal count")
    Delta4_22 = [[(a_, b_, coeff) for (p, a_, q, b_), coeff in Delta[4][i].items() if p == 2] for i in range(n4)]

    E_cocycles = [{i: 1 for i, c in enumerate(cells[2]) if c[0] == "disk" and c[2] == ti} for ti in range(12)]
    Omega = [None] * 12
    for a_ in (1, 3, 7, 9, 11):
        Omega[a_] = dict(E_cocycles[a_])
    for slot, tup in cwd.H2_HALVING_MAP.items():
        rhs = Counter()
        for a_ in tup:
            for c2, v in E_cocycles[a_].items():
                rhs[c2] += v
        w = cwd.solve_f2_linear(D[2], rhs, n1)
        require(w is not None, f"halving {slot}")
        Omega[slot] = {
            c2: (rhs.get(c2, 0) - sum(v * w[e] for e, v in D[2][c2].items())) // 2
            for c2 in range(n2)
            if (rhs.get(c2, 0) - sum(v * w[e] for e, v in D[2][c2].items())) != 0
        }

    S2_local = [
        build_local_S2(
            next(i for i, c in enumerate(cells[2]) if c[0] == "disk" and c[2] == ti),
            cells, axes, idx_map, D, canonical_ord,
        )
        for ti in range(12)
    ]

    # Construct alpha_13^(5,6) and alpha_13^(4,6) in H^2(M_7, F_2)
    b2_cols = [0] * n1
    for c2, row in enumerate(D[2]):
        for e, v in row.items():
            if v & 1:
                b2_cols[e] |= 1 << c2
    b2_pivs = cwd.f2_basis(b2_cols)
    d3_pivs = {}
    for row in D[3]:
        m = cwd.dict_to_mask(row)
        while m:
            lb = m.bit_length() - 1
            if lb in d3_pivs:
                m ^= d3_pivs[lb]
            else:
                d3_pivs[lb] = m
                break
    for lb in sorted(d3_pivs.keys()):
        pm = d3_pivs[lb]
        for lb2 in list(d3_pivs.keys()):
            if lb2 != lb and ((d3_pivs[lb2] >> lb) & 1):
                d3_pivs[lb2] ^= pm
    z2_basis = []
    for fc in range(n2):
        if fc in d3_pivs:
            continue
        z = 1 << fc
        for lb, pm in d3_pivs.items():
            if (pm >> fc) & 1:
                z |= 1 << lb
        z2_basis.append(z)
    h2_pivs = dict(b2_pivs)
    for A in range(12):
        x = cwd.dict_to_mask(Omega[A])
        while x:
            lb = x.bit_length() - 1
            if lb in h2_pivs:
                x ^= h2_pivs[lb]
            else:
                h2_pivs[lb] = x
                break
    alpha13_raw = next(cwd.mask_to_dict(z) for z in z2_basis if cwd.reduce_f2_canonical(z, h2_pivs) != 0)
    om_bolts = [[sum(v * Omega[A].get(c2, 0) for c2, v in S2_local[a_].items()) % 2 for a_ in range(12)] for A in range(12)]
    raw_a13_bolts = [sum(v * alpha13_raw.get(c2, 0) for c2, v in S2_local[a_].items()) % 2 for a_ in range(12)]
    target_56 = [1 if i in (5, 6) else 0 for i in range(12)]
    nz_slots = (0, 2, 4, 5, 6, 8, 10)
    shift_56_matches = [
        [A for b_, A in zip(bits, nz_slots) if b_]
        for bits in product((0, 1), repeat=len(nz_slots))
        if [raw_a13_bolts[j] ^ (sum(om_bolts[A][j] for b_, A in zip(bits, nz_slots) if b_) & 1) for j in range(12)] == target_56
    ]
    require(len(shift_56_matches) == 1, f"expected unique shift_56, found {len(shift_56_matches)}")
    shift_56 = shift_56_matches[0]
    alpha13_56 = Counter(alpha13_raw)
    for A in shift_56:
        for c2, v in Omega[A].items():
            if v & 1:
                alpha13_56[c2] ^= 1
    alpha13_56 = {c2: 1 for c2, v in alpha13_56.items() if v & 1}

    alpha13_46 = Counter(alpha13_56)
    for c2, v in Omega[4].items():
        if v & 1:
            alpha13_46[c2] ^= 1
    alpha13_46 = {c2: 1 for c2, v in alpha13_46.items() if v & 1}

    c_N_Z2 = cwd.build_mt_cw((0, 1, 3), 5, group[3], {2: 2, 4: 1, 5: 1, 6: 1}, canonical_ord, idx_map)
    c_P1 = cwd.build_mt_cw((0, 1), 6, group[6], {2: 2, 3: 2, 4: 1, 5: 1, 6: 1}, canonical_ord, idx_map)
    c_P2 = cwd.build_mt_cw((2, 3), 5, group[3], {0: 2, 1: 2, 4: 1, 5: 1, 6: 1}, canonical_ord, idx_map)

    return {
        "p1": p1, "group": group, "axes": axes, "triples": triples, "sing_axis_set": sing_axis_set,
        "ord_cells": ord_cells, "cells": cells, "idx_map": idx_map, "D": D,
        "canonical_ord": canonical_ord, "Delta": Delta, "Delta4_22": Delta4_22,
        "n_delta_ver": n_delta_ver, "Omega": Omega, "S2_local": S2_local,
        "alpha13_56": alpha13_56, "alpha13_46": alpha13_46,
        "c_N_Z2": c_N_Z2, "c_P1": c_P1, "c_P2": c_P2,
    }


def run_verify(shared=None):
    if shared is None:
        shared = build_shared_cw_data()
    p1 = shared["p1"]
    group, axes, triples, sing_axis_set = shared["group"], shared["axes"], shared["triples"], shared["sing_axis_set"]
    cells, idx_map, D = shared["cells"], shared["idx_map"], shared["D"]
    canonical_ord, Delta4_22 = shared["canonical_ord"], shared["Delta4_22"]
    Omega, S2_local = shared["Omega"], shared["S2_local"]
    alpha13_56, alpha13_46 = shared["alpha13_56"], shared["alpha13_46"]
    c_N_Z2, c_P1, c_P2 = shared["c_N_Z2"], shared["c_P1"], shared["c_P2"]
    cell_counts = [len(cells[k]) for k in range(8)]
    require(cell_counts == [128, 896, 2848, 4960, 5040, 3088, 1136, 208], f"CW cell counts: {cell_counts}")
    require(sum(cell_counts) == 18304, "total CW cells != 18,304")
    require(sum(((-1) ** k) * cell_counts[k] for k in range(8)) == 0, "Euler characteristic chi(M_7) != 0")
    n0, n1, n2, n3, n4, n5, n6, n7 = cell_counts

    # 1. Verify exact integral homology H_k(M_7, Z) via Smith normal form AND F_2 Betti ranks across ALL degrees k=0..7
    snf_rk = {0: 0, 8: 0}
    snf_tor = {8: []}
    for k in range(1, 8):
        snf_rk[k], snf_tor[k] = exact_int_snf_invariants(D[k], cell_counts[k])
    b_z = [cell_counts[k] - snf_rk[k] - snf_rk[k + 1] for k in range(8)]
    tor_z = [snf_tor[k + 1] for k in range(8)]
    require(b_z == [1, 0, 12, 43, 43, 12, 0, 1], f"Integral Betti k=0..7 mismatch: {b_z}")
    require(tor_z == [[], [], [2], [2, 2], [2], [], [], []], f"Integral torsion k=0..7 mismatch: {tor_z}")

    r_f2 = {0: 0, 8: 0}
    for k in range(1, 8):
        r_f2[k] = len(cwd.f2_basis([cwd.dict_to_mask(row) for row in D[k]]))
    b_f2 = [cell_counts[k] - r_f2[k] - r_f2[k + 1] for k in range(8)]
    require(b_f2 == [1, 0, 13, 46, 46, 13, 0, 1], f"F_2 Betti k=0..7 mismatch: {b_f2}")

    # 2. Verify torsion certificates, exact smooth-probe bilinear linking form, and G_sym triviality
    tlk_cert = cm.load_cert("torsion_linking_certs.json")
    sym_cert = cm.load_cert("symtft_certs.json")
    tau2_short = {int(c): int(v) for c, v in tlk_cert["tau2_short"]}
    W3 = {int(c): int(v) for c, v in tlk_cert["W3"]}
    W4a_1 = {int(c): int(v) for c, v in tlk_cert["W4a_1"]}
    W4b_1 = {int(c): int(v) for c, v in tlk_cert["W4b_1"]}
    W4a = {int(k): int(v) for k, v in sym_cert["W4a_W0"]}
    W4b = {int(k): int(v) for k, v in sym_cert["W4b_W0"]}

    def chain_bdy(ch, k, D_mat=D):
        bd = Counter()
        for ci, v in ch.items():
            for c_lo, vl in D_mat[k][ci].items():
                bd[c_lo] += v * vl
        return {kk: vv for kk, vv in bd.items() if vv}

    require(chain_bdy(tau2_short, 2) == {}, "tau2_short not closed")
    require(chain_bdy(c_P1, 3) == {} and chain_bdy(c_P2, 3) == {}, "P1/P2 not closed")
    require(chain_bdy(c_N_Z2, 4) == {}, "N_Z2 not closed")
    require(chain_bdy(W3, 3) == {k: 2 * v for k, v in tau2_short.items()}, "d3(W3) != 2*tau2")
    require(chain_bdy(W4a, 4) == {k: 2 * v for k, v in c_P1.items()}, "d4(W4a) != 2*P1")
    require(chain_bdy(W4b, 4) == {k: 2 * v for k, v in c_P2.items()}, "d4(W4b) != 2*P2")
    require(sum(v * alpha13_46.get(c2, 0) for c2, v in tau2_short.items()) % 2 == 1, "<a13, tau2> != 1")
    bolts_46 = [a_ for a_ in range(12) if sum(v * alpha13_46.get(c2, 0) for c2, v in S2_local[a_].items()) % 2]
    require(bolts_46 == [4, 6], f"alpha13^(4,6) bolt support: {bolts_46}")

    # Exact mod-2 smooth-probe transverse linking on W0 (lk(tau2, N_Z2) = 1/2)
    # and on isotopic narrower-tube W1 = (2,2,1,2,1,1,1) (lk(P_i, P_j) = [[0, 1/2], [1/2, 0]])
    def exact_transverse_mod2(smooth_pl, free_S, W_chain, kW, cells_w, W):
        orb_S = {tuple(-1 if smooth_pl[i] == -1 else (sv[i] * smooth_pl[i] + dv[i]) % 8 for i in range(7)) for sv, dv in group}
        require(len(orb_S) == 4, "expected 4 Gamma lifts for smooth probe")
        for pl in orb_S:
            for normal, ax_img in sing_axis_set:
                outside = any(pl[i] != -1 and min((pl[i] - ax_img[i]) % 8, (ax_img[i] - pl[i]) % 8) > W[i] for i in normal)
                require(outside, "smooth probe touched/entered closed tube box")
        comp_f = tuple(i for i in range(7) if i not in free_S)
        total = 0
        for cj, vb in W_chain.items():
            if (vb & 1) == 0 or cells_w[kW][cj][0] != "ord":
                continue
            ptB = cells_w[kW][cj][1]
            if tuple(i for i in range(7) if ptB[i] % (2 * W[i]) == 0) != comp_f:
                continue
            for pl in orb_S:
                ok = True
                for i in comp_f:
                    diff = min((pl[i] - ptB[i]) % 8, (ptB[i] - pl[i]) % 8)
                    require(diff != W[i], "smooth probe hit CW cell boundary")
                    if diff > W[i]:
                        ok = False
                        break
                if ok:
                    total += 1
        return total % 2

    lk_ab = exact_transverse_mod2((-1, -1, 0, -1, 0, -1, 2), (0, 1, 3, 5), W3, 3, cells, cwd.W0)
    require(lk_ab == 1, f"lk(tau2, N_Z2) != 1/2: got {lk_ab}/2")

    W1 = (2, 2, 1, 2, 1, 1, 1)
    _, cells1, idx1, D1, can1 = cwd.build_cw_0_to_5(group, axes, sing_axis_set, W=W1, max_k=4)
    c1_P1 = cwd.build_mt_cw((0, 1), 6, group[6], {2: 3, 3: 2, 4: 1, 5: 1, 6: 1}, can1, idx1, W=W1)
    c1_P2 = cwd.build_mt_cw((2, 3), 5, group[3], {0: 2, 1: 2, 4: 1, 5: 1, 6: 1}, can1, idx1, W=W1)
    require(chain_bdy(W4a_1, 4, D1) == {k: 2 * v for k, v in c1_P1.items()}, "W1: d4(W4a_1) != 2*P1")
    require(chain_bdy(W4b_1, 4, D1) == {k: 2 * v for k, v in c1_P2.items()}, "W1: d4(W4b_1) != 2*P2")
    lk_11 = exact_transverse_mod2((-1, -1, 2, 0, 2, 2, -1), (0, 1, 6), W4a_1, 4, cells1, W1)
    lk_12 = exact_transverse_mod2((-1, -1, 2, 0, 2, 2, -1), (0, 1, 6), W4b_1, 4, cells1, W1)
    lk_21 = exact_transverse_mod2((0, 0, -1, -1, 0, -1, 2), (2, 3, 5), W4a_1, 4, cells1, W1)
    lk_22 = exact_transverse_mod2((0, 0, -1, -1, 0, -1, 2), (2, 3, 5), W4b_1, 4, cells1, W1)
    require((lk_11, lk_12, lk_21, lk_22) == (0, 1, 1, 0), f"lk(P_i, P_j) != [[0,1/2],[1/2,0]]: {(lk_11, lk_12, lk_21, lk_22)}")

    # Verify CW homology non-triviality and triviality of ALL 7 half-translation generators of G_sym/Gamma on all 4 torsion generators
    b_im = {k: cwd.f2_basis([cwd.dict_to_mask(row) for row in D[k + 1]]) for k in (2, 3, 4)}
    require(cwd.reduce_f2_canonical(cwd.dict_to_mask(tau2_short), b_im[2]) != 0, "tau2 trivial mod 2")
    m_p1, m_p2 = cwd.dict_to_mask(c_P1), cwd.dict_to_mask(c_P2)
    require(cwd.reduce_f2_canonical(m_p1, b_im[3]) != 0, "P1 trivial")
    require(cwd.reduce_f2_canonical(m_p2, b_im[3]) != 0, "P2 trivial")
    require(cwd.reduce_f2_canonical(m_p1 ^ m_p2, b_im[3]) != 0, "P1+P2 trivial")
    require(cwd.reduce_f2_canonical(cwd.dict_to_mask(c_N_Z2), b_im[4]) != 0, "N_Z2 trivial")
    for j in range(7):
        for lbl, ch, k in (("tau2", tau2_short, 2), ("P1", c_P1, 3), ("P2", c_P2, 3), ("N_Z2", c_N_Z2, 4)):
            img = {}
            for ci, val in ch.items():
                cell = cells[k][ci]
                require(cell[0] == "ord", f"expected ord cell in {lbl}")
                shifted = tuple((v + (4 if idx_ == j else 0)) % 8 for idx_, v in enumerate(cell[1]))
                (key, ori), _ = canonical_ord(shifted)
                idx_ = idx_map[k][("ord", key)]
                img[idx_] = img.get(idx_, 0) + val * ori
            img_nz = {kk: vv for kk, vv in img.items() if vv}
            require(cwd.reduce_f2_canonical(cwd.dict_to_mask(ch) ^ cwd.dict_to_mask(img_nz), b_im[k]) == 0, f"T_{j} changed {lbl}")

    # 3. Cup-product ring H^2 x H^2 -> H^4 and canonical alpha_13^(4,6) identities
    def cup_22(cA, cB):
        out = {}
        for idx4 in range(n4):
            s = 0
            for a_, b_, coeff in Delta4_22[idx4]:
                va = cA.get(a_, 0)
                if va:
                    vb = cB.get(b_, 0)
                    if vb:
                        s += coeff * va * vb
            if s:
                out[idx4] = s
        return out

    def cup_22_f2(cA, cB):
        out = {}
        for idx4 in range(n4):
            s = 0
            for a_, b_, coeff in Delta4_22[idx4]:
                if (coeff & 1) and (cA.get(a_, 0) & 1) and (cB.get(b_, 0) & 1):
                    s ^= 1
            if s:
                out[idx4] = 1
        return out

    b4_cols = [0] * n3
    for c4, row in enumerate(D[4]):
        for c3, v in row.items():
            if v & 1:
                b4_cols[c3] |= 1 << c4
    b4_pivs = cwd.f2_basis(b4_cols)

    def red4(d):
        return cwd.reduce_f2_canonical(cwd.dict_to_mask(d), b4_pivs)

    r_fa = red4(cup_22(Omega[0], Omega[0]))
    r_fb = red4(cup_22(Omega[4], Omega[5]))
    r_fg = red4(cup_22(Omega[5], Omega[8]))
    c_t1_raw = cup_22(Omega[0], Omega[5])
    c_t2_raw = cup_22(Omega[4], Omega[8])
    # Non-tautological identification of t_1 = PD(P_1) and t_2 = PD(P_2) via linking pairings on (W4a, W4b):
    # <PD(P_i), W_{4j}> = 2*lk(P_i, P_j) mod 2 -> t_1 pairs as (0, 1), t_2 pairs as (1, 0)!
    t1_on_W = (sum(v * c_t1_raw.get(c4, 0) for c4, v in W4a.items()) % 2, sum(v * c_t1_raw.get(c4, 0) for c4, v in W4b.items()) % 2)
    t2_on_W = (sum(v * c_t2_raw.get(c4, 0) for c4, v in W4a.items()) % 2, sum(v * c_t2_raw.get(c4, 0) for c4, v in W4b.items()) % 2)
    require(t1_on_W == (0, 1) and t2_on_W == (1, 0), f"t1/t2 linking pairing mismatch: {t1_on_W}, {t2_on_W}")
    r_t1 = red4(c_t1_raw)
    r_t2 = red4(c_t2_raw)
    r_u1 = red4(cup_22_f2(alpha13_56, Omega[0]))
    r_u2 = red4(cup_22_f2(alpha13_56, Omega[4]))

    # Check exact splitting-independent F_2 identities of alpha_13^(4,6)
    require(red4(cup_22_f2(alpha13_46, alpha13_46)) == 0, "(alpha_13^(4,6))^2 != 0")
    exp_a46 = {0: r_u1, 1: 0, 2: r_u1, 3: 0, 4: r_u2, 5: 0, 6: r_u2, 7: 0, 8: r_fg, 9: 0, 10: r_fg, 11: 0}
    for A in range(12):
        cc = cup_22_f2(alpha13_46, Omega[A])
        require(red4(cc) == exp_a46[A], f"alpha_13^(4,6) cup Om_{A}")
        require(sum(v * cc.get(c4, 0) for c4, v in W4a.items()) % 2 == 0, f"W4a on {A}")
        require(sum(v * cc.get(c4, 0) for c4, v in W4b.items()) % 2 == 0, f"W4b on {A}")
        require(sum(v * cc.get(c4, 0) for c4, v in c_N_Z2.items()) % 2 == 0, f"N_Z2 on {A}")

    # Check all 78 unordered pairs of Omega_0..11 directly in integral cohomology H^4(M_7, Z)
    # via an exact integer row-echelon (Hermite) basis of im_Z(delta_3) = row-span_Z(D[4]^T).
    rows_d3, cols_d3 = {}, {}
    for c4, row_c3 in enumerate(D[4]):
        for c3, v in row_c3.items():
            if v:
                rows_d3.setdefault(c3, {})[c4] = v
                cols_d3.setdefault(c4, set()).add(c3)
    unit_elim_d3 = []
    heap_d3 = [(len(rd), r) for r, rd in rows_d3.items() if any(v == 1 or v == -1 for v in rd.values())]
    heapq.heapify(heap_d3)
    while heap_d3:
        sz, r = heapq.heappop(heap_d3)
        if r not in rows_d3:
            continue
        rd = rows_d3[r]
        if len(rd) != sz:
            if any(v == 1 or v == -1 for v in rd.values()):
                heapq.heappush(heap_d3, (len(rd), r))
            continue
        best_c, best_deg = None, 10 ** 9
        for c, v in rd.items():
            if v == 1 or v == -1:
                deg = len(cols_d3[c])
                if deg < best_deg:
                    best_deg, best_c = deg, c
                    if deg == 1:
                        break
        if best_c is None:
            continue
        piv_v = rd[best_c]
        rd_copy = dict(rd)
        unit_elim_d3.append((best_c, piv_v, rd_copy))
        del rows_d3[r]
        for c in rd_copy:
            cols_d3[c].discard(r)
        for r2 in list(cols_d3[best_c]):
            rd2 = rows_d3[r2]
            fac = rd2[best_c] * piv_v
            for c, v in rd_copy.items():
                nv = rd2.get(c, 0) - fac * v
                if nv == 0:
                    if c in rd2:
                        del rd2[c]
                        cols_d3[c].discard(r2)
                else:
                    if c not in rd2:
                        cols_d3[c].add(r2)
                    rd2[c] = nv
            if not rd2:
                del rows_d3[r2]
            elif any(v == 1 or v == -1 for v in rd2.values()):
                heapq.heappush(heap_d3, (len(rd2), r2))

    hnf_d3 = {}
    for rd in rows_d3.values():
        v = {c: val for c, val in rd.items() if val}
        while v:
            c = min(v)
            if v[c] < 0:
                v = {k: -val for k, val in v.items()}
            if c not in hnf_d3:
                hnf_d3[c] = v
                break
            p = hnf_d3[c]
            while c in v:
                if v[c] < p[c]:
                    p, v = v, p
                    hnf_d3[c] = p
                q = v[c] // p[c]
                for k, pv in p.items():
                    nv = v.get(k, 0) - q * pv
                    if nv == 0:
                        v.pop(k, None)
                    else:
                        v[k] = nv
                if c in v and v[c] < 0:
                    v = {k: -val for k, val in v.items()}
    require(len(hnf_d3) == 2 and all(reduce(gcd, row.values()) == 2 for row in hnf_d3.values()), "im_Z(delta_3) HNF torsion core")

    def reduce_mod_im_delta3_Z(cochain):
        v = {c: val for c, val in cochain.items() if val}
        for piv_c, piv_v, rd in unit_elim_d3:
            vc = v.get(piv_c, 0)
            if vc:
                fac = vc * piv_v
                for c, rv in rd.items():
                    nv = v.get(c, 0) - fac * rv
                    if nv == 0:
                        v.pop(c, None)
                    else:
                        v[c] = nv
        return v

    def is_in_im_delta3_Z(cochain):
        v = reduce_mod_im_delta3_Z(cochain)
        while v:
            c = min(v)
            if c not in hnf_d3:
                return False
            p = hnf_d3[c]
            if v[c] % p[c] != 0:
                return False
            q = v[c] // p[c]
            for k, pv in p.items():
                nv = v.get(k, 0) - q * pv
                if nv == 0:
                    v.pop(k, None)
                else:
                    v[k] = nv
        return True

    def lin_comb_cochains(terms):
        out = Counter()
        for coeff, d in terms:
            if coeff:
                for k, val in d.items():
                    out[k] += coeff * val
        return {k: val for k, val in out.items() if val}

    c_fa = cup_22(Omega[0], Omega[0])
    c_fb = cup_22(Omega[4], Omega[5])
    c_fg = cup_22(Omega[5], Omega[8])
    # Prove directly over Z that t_1, t_2, t_1+t_2 are distinct nonzero 2-torsion classes in H^4(M_7, Z),
    # and that {f_alpha, f_beta, f_gamma} are Q-linearly independent modulo im_Q(delta_3).
    require(not is_in_im_delta3_Z(c_t1_raw) and is_in_im_delta3_Z(lin_comb_cochains([(2, c_t1_raw)])), "t_1 exact Z order 2")
    require(not is_in_im_delta3_Z(c_t2_raw) and is_in_im_delta3_Z(lin_comb_cochains([(2, c_t2_raw)])), "t_2 exact Z order 2")
    require(not is_in_im_delta3_Z(lin_comb_cochains([(1, c_t1_raw), (1, c_t2_raw)])), "t_1 != t_2 in H^4(M_7, Z)")
    q_pivs = {}
    for base_c in (hnf_d3[min(hnf_d3)], hnf_d3[max(hnf_d3)], reduce_mod_im_delta3_Z(c_fa), reduce_mod_im_delta3_Z(c_fb), reduce_mod_im_delta3_Z(c_fg)):
        vec = {k: F(val) for k, val in base_c.items() if val}
        while vec:
            lead = min(vec)
            if lead in q_pivs:
                fac = vec[lead]
                for k, pv in q_pivs[lead].items():
                    nv = vec.get(k, F(0)) - fac * pv
                    if nv == 0:
                        vec.pop(k, None)
                    else:
                        vec[k] = nv
            else:
                inv = F(1) / vec[lead]
                q_pivs[lead] = {k: val * inv for k, val in vec.items()}
                break
    require(len(q_pivs) == 5, f"expected Q-rank 3 for <fa,fb,fg> mod im_Q(delta_3), got {len(q_pivs) - 2}")

    cups_om = {(A, B): cup_22(Omega[A], Omega[B]) for A in range(12) for B in range(A, 12)}
    r_om = [[red4(cups_om[(min(A, B), max(A, B))]) for B in range(12)] for A in range(12)]
    C_mat = [
        [F(1) if (A in cwd.H2_HALVING_MAP and a_ in cwd.H2_HALVING_MAP[A]) else (F(2) if A not in cwd.H2_HALVING_MAP and A == a_ else F(0)) for a_ in range(12)]
        for A in range(12)
    ]
    c_free = [[(0, 0, 0) for _ in range(12)] for _ in range(12)]
    n_free, n_tor, n_zero = 0, 0, 0
    tor_pairs_t1, tor_pairs_t2 = [], []
    for A in range(12):
        for B in range(A, 12):
            ca = sum(C_mat[A][a_] * C_mat[B][a_] for a_ in range(0, 4)) / 2
            cb = sum(C_mat[A][a_] * C_mat[B][a_] for a_ in range(4, 8))
            cg = sum(C_mat[A][a_] * C_mat[B][a_] for a_ in range(8, 12))
            require(ca.denominator == 1 and cb.denominator == 1 and cg.denominator == 1, "c_free int")
            ica, icb, icg = int(ca), int(cb), int(cg)
            c_free[A][B] = c_free[B][A] = (ica, icb, icg)
            c_ab = cups_om[(A, B)]
            if ica or icb or icg:
                n_free += 1
                diff_z = lin_comb_cochains([(1, c_ab), (-ica, c_fa), (-icb, c_fb), (-icg, c_fg)])
                require(is_in_im_delta3_Z(diff_z), f"free pair ({A},{B}) differs from exact Z class in H^4(M_7, Z)")
            elif is_in_im_delta3_Z(c_ab):
                n_zero += 1
            elif is_in_im_delta3_Z(lin_comb_cochains([(1, c_ab), (-1, c_t1_raw)])):
                n_tor += 1
                tor_pairs_t1.append((A, B))
            elif is_in_im_delta3_Z(lin_comb_cochains([(1, c_ab), (-1, c_t2_raw)])):
                n_tor += 1
                tor_pairs_t2.append((A, B))
            else:
                require(False, f"pair ({A},{B}) does not match any predicted H^4(M_7, Z) class")
    require((n_free, n_zero, n_tor) == (24, 48, 6), f"78-pair partition: {(n_free, n_zero, n_tor)}")
    require(tor_pairs_t1 == [(0, 5), (2, 5)], f"t1 pairs: {tor_pairs_t1}")
    require(tor_pairs_t2 == [(4, 8), (4, 10), (6, 8), (6, 10)], f"t2 pairs: {tor_pairs_t2}")

    # Splitting-relative 256/4,096 count for lifts annihilating W4a, W4b (and spanning disjoint from Tor H^4)
    om_wa = [[sum(v * cups_om[(min(A, B), max(A, B))].get(c4, 0) for c4, v in W4a.items()) % 2 for B in range(12)] for A in range(12)]
    om_wb = [[sum(v * cups_om[(min(A, B), max(A, B))].get(c4, 0) for c4, v in W4b.items()) % 2 for B in range(12)] for A in range(12)]
    cups_a56 = [cup_22_f2(alpha13_56, Omega[A]) for A in range(12)]
    a56_wa = [sum(v * cups_a56[A].get(c4, 0) for c4, v in W4a.items()) % 2 for A in range(12)]
    a56_wb = [sum(v * cups_a56[A].get(c4, 0) for c4, v in W4b.items()) % 2 for A in range(12)]
    n_tf_lifts = 0
    for bits in product((0, 1), repeat=12):
        if (bits[0] ^ bits[2]) != 0:
            continue
        if all(
            (a56_wa[B] ^ (sum(om_wa[A][B] for A in range(12) if bits[A]) & 1)) == 0
            and (a56_wb[B] ^ (sum(om_wb[A][B] for A in range(12) if bits[A]) & 1)) == 0
            for B in range(12)
        ):
            n_tf_lifts += 1
    require(n_tf_lifts == 256, f"splitting-relative torsion-free lifts: {n_tf_lifts}")

    # 4. Complete Steenrod algebra A_2, Wu/SW, lambda(M_7), and H^2 x H^3 -> H^5
    for A in range(12):
        require(r_om[A][A] == (r_fa if A in (0, 2) else 0), f"Sq^2(Om_{A})")
    ax43 = cm.load_cert("AXION43.json")
    b4_8 = ax43["eight_times_complementary_period_basis_rows"]
    P_cols = ax43["primitive_angular_shift_basis_as_columns"]

    q_fa = [F(-8) if j == 0 else F(0) for j in range(43)]
    q_fb = [F(-4) if j == 1 else F(0) for j in range(43)]
    q_fg = [F(-4) if j == 3 else F(0) for j in range(43)]
    q_u1_ex = [F(2) if j in (19, 25) else F(0) for j in range(43)]
    q_u2_ex = [F(2) if j in (7, 13) else F(0) for j in range(43)]
    q_lam = [6 * q_fa[j] + 12 * q_fb[j] + 12 * q_fg[j] for j in range(43)]
    require(q_lam == [F(-48) if j in (0, 1, 3) else F(0) for j in range(43)], "q_lam")

    def ax_pair(q):
        vals = [sum(F(P_cols[k][j]) * q[j] / (8 if j < 7 else 2) for j in range(43)) for k in range(43)]
        require(all(x.denominator == 1 for x in vals), "non-integral axion pairing")
        return [int(x) for x in vals]

    def b4_pair(q):
        vals = [sum(q[j] * F(b4_8[r_][j], 8) for j in range(43)) for r_ in range(43)]
        require(all(x.denominator == 1 for x in vals), "non-integral b4 pairing")
        return [int(x) for x in vals]

    pa, pb, pg = ax_pair(q_fa), ax_pair(q_fb), ax_pair(q_fg)
    pu1_ex, pu2_ex = ax_pair(q_u1_ex), ax_pair(q_u2_ex)
    plam, b4_lam = ax_pair(q_lam), b4_pair(q_lam)
    require(reduce(gcd, [abs(v) for v in b4_lam]) == 6 and reduce(gcd, [abs(v) for v in plam]) == 6, "div(lambda)=6")
    sq2_h3_odd_P = [k for k in range(43) if pa[k] & 1]
    require(sq2_h3_odd_P == [31, 34, 37, 40], f"Sq^2(H^3) odd P_cols: {sq2_h3_odd_P}")
    require(sum(v * cups_om[(0, 0)].get(c4, 0) for c4, v in c_N_Z2.items()) == 0, "<f_alpha, N_Z2> != 0")

    n_h2h3_free = sum(
        1 for A in range(12) for k in range(43)
        if any(c_free[A][B][0] * pa[k] + c_free[A][B][1] * pb[k] + c_free[A][B][2] * pg[k] for B in range(12))
    )
    require(n_h2h3_free == 65, f"expected 65/516 nonzero free H^2 x H^3 pairs, got {n_h2h3_free}")
    for A, k1, k2 in ((0, 31, 34), (2, 37, 40), (4, 10, 35), (6, 16, 41)):
        require(pa[k1] == pa[k2] and pb[k1] == pb[k2] and pg[k1] == pg[k2], "photophobic witness")
        par = (pu1_ex[k1] - pu1_ex[k2]) & 1 if A in (0, 2) else (pu2_ex[k1] - pu2_ex[k2]) & 1
        require(par == 1, "Tor H^5 surjectivity")

    # 5. Exact sigma_0(x) = -x action on all 12 tubes, H^k/Tor, Lefschetz L(sigma_0) = 48 = chi(Fix(sigma_0)), and 4/4 torsion
    def comp_aff(a_, b_):
        sa, da = a_
        sb, db = b_
        return (tuple(sa[i] * sb[i] for i in range(7)), tuple((sa[i] * db[i] + da[i]) % 8 for i in range(7)))

    G_field = {(s, tuple((d[i] + h[i]) % 8 for i in range(7))) for s, d in group for h in product((0, 4), repeat=7)}
    require(len(G_field) == 1024, "|G_sym| = 1024")
    sing_axes = {
        (frozenset(normal), tuple(None if i not in normal else (s[i] * axis[i] + d[i]) % 8 for i in range(7)))
        for _, axis, normal, _ in axes for s, d in group
    }
    tube_orbits = [
        {
            (frozenset(normal), tuple(None if i not in normal else (s[i] * axis[i] + d[i]) % 8 for i in range(7)))
            for s, d in group
        }
        for _, axis, normal, _ in axes
    ]
    tube_fixing = []
    for d in product((0, 4), repeat=7):
        sig = ((-1,) * 7, d)
        require(comp_aff(sig, sig) == ((1,) * 7, (0,) * 7), "involution")
        require(all(comp_aff(sig, g) == comp_aff(g, sig) for g in G_field), "commutes with G_sym")
        imgs = {(nor, tuple(None if v is None else (-v + d[i]) % 8 for i, v in enumerate(ax))) for nor, ax in sing_axes}
        require(imgs == sing_axes, "preserves 48 singular axes")
        perm = [
            next(tj for tj in range(12) if (ax0[0], tuple(None if v is None else (-v + d[i]) % 8 for i, v in enumerate(ax0[1]))) in tube_orbits[tj])
            for ax0 in (next(iter(orb)) for orb in tube_orbits)
        ]
        if perm == list(range(12)):
            tube_fixing.append(d)
    require(len(tube_fixing) == 4 and (0, 0, 0, 0, 0, 0, 0) in tube_fixing, "4 tube-fixing involutions")

    # Compute exact sigma_0* eigenvalues on H^2/Tor and H^3/Tor via stabilizing deck element g in Gamma
    h2_eigs = []
    h3_eigs = [-1] * len(triples)  # all 7 bulk 3-forms dx^{ijk} have (-1)^3 = -1
    for tid, (mask, axis, normal, tangent) in enumerate(axes):
        img = tuple(-1 if x == -1 else (-x) % 8 for x in axis)
        matches = [
            (gi, g) for gi, g in enumerate(group)
            if tuple(-1 if x == -1 else (g[0][i] * x + g[1][i]) % 8 for i, x in enumerate(img)) == axis
        ]
        require(len(matches) == 2, f"tube {tid} deck matches")
        _, g = matches[0]
        eff_signs = tuple(-g[0][i] for i in range(7))
        n0_, n1_, n2_, n3_ = normal
        p01 = eff_signs[n0_] * eff_signs[n1_]
        require(p01 == eff_signs[n2_] * eff_signs[n3_], f"tube {tid} bolt orientation")
        h2_eigs.append(p01)
        for tc in tangent:
            h3_eigs.append(p01 * eff_signs[tc])
    require(Counter(h2_eigs) == {1: 12}, f"H^2/Tor sigma_0* eigs: {Counter(h2_eigs)}")
    require(Counter(h3_eigs) == {-1: 27, 1: 16}, f"H^3/Tor sigma_0* eigs: {Counter(h3_eigs)}")
    tr_h2, tr_h3 = sum(h2_eigs), sum(h3_eigs)
    tr_h4, tr_h5 = -tr_h3, -tr_h2  # orientation-reversing Poincare duality
    lefschetz = 1 + tr_h2 - tr_h3 + tr_h4 - tr_h5 - (-1)
    require(tr_h3 == -11 and tr_h4 == 11 and lefschetz == 48, f"Lefschetz mismatch: {lefschetz}")

    # Directly verify the fixed-set side chi(Fix(sigma_0)) = 48 from the h=0 coassociative census:
    # 8 Family-1 components (T^4/H, chi = 6 each) + 4 Family-6 components (2 T^4/<beta> + 2 T^4/<gamma>, chi = 0 each).
    census_s0 = cl.build_certified_census(ax43)
    gamma_cl = cl.build_gamma()
    fix_s0 = [c for c in census_s0["components"] if c["h"] == (0,) * 7]
    fix_s0_fams = Counter(c["fam"] for c in fix_s0)
    chi_fix_s0 = sum(c["topo"]["chi"] for c in fix_s0)
    chi0_stabs = Counter(
        tuple(cl.analyze_single_sheet(tuple(None if x == -1 else x for x in c["orbits"][0]), gamma_cl)["H_masks"])
        for c in fix_s0 if c["topo"]["chi"] == 0
    )
    require(len(fix_s0) == 12 and fix_s0_fams == {1: 8, 6: 4}, f"Fix(sigma_0) components: {fix_s0_fams}")
    require(chi0_stabs == {(0, 2): 2, (0, 4): 2}, f"Fix(sigma_0) chi=0 stabilizers: {chi0_stabs}")
    require(chi_fix_s0 == lefschetz == 48, f"chi(Fix(sigma_0))={chi_fix_s0} != L(sigma_0)={lefschetz}")

    # Verify sigma_0 fixes all 4/4 CW torsion generators mod 2
    def sigma0_ord_chain(ch, k):
        out = {}
        for ci, val in ch.items():
            cell = cells[k][ci]
            require(cell[0] == "ord", "expected ord cell")
            (key, ori), _ = canonical_ord(tuple((-v) % 8 for v in cell[1]))
            idx = idx_map[k][("ord", key)]
            out[idx] = out.get(idx, 0) + val * ori * ((-1) ** k)
        return {k_: v_ for k_, v_ in out.items() if v_}

    for lbl, ch, k in (("tau2", tau2_short, 2), ("P_1", c_P1, 3), ("P_2", c_P2, 3), ("N_Z2", c_N_Z2, 4)):
        img = sigma0_ord_chain(ch, k)
        require(chain_bdy(img, k) == {}, f"sigma_0({lbl}) not closed")
        require(cwd.reduce_f2_canonical(cwd.dict_to_mask(ch) ^ cwd.dict_to_mask(img), b_im[k]) == 0, f"sigma_0 {lbl}")

    # Characteristic polynomial coefficient check (e - 3 L_2 + 48 Ahat_2 == 0 and HP^2 normalization);
    # nu_bar(M_7, g_1) = 0 and nu(M_7) = 24 mod 48 are proved analytically in Section 2 from the sigma_0 isometry.
    require(F(1, 2) - 3 * F(7, 45) + 48 * F(-4, 5760) == 0, "Spin(7) p2 coeff")
    require(F(-1, 8) - 3 * F(-1, 45) + 48 * F(7, 5760) == 0, "Spin(7) p1^2 coeff")
    require(F(7 * 7 - 2 * 2, 45) == 1 and F(7 * 4 - 4 * 7, 5760) == 0, "HP^2 check")
    cor = cm.verify_paper1_corollaries(p1)

    print("SEC2_TOPOLOGY_VERIFIER=PASS")
    print(f"  CW_CELLS_K0_TO_K7={cell_counts} TOTAL=18304 CHI=0 DELTA_VERIFIED=13744/13744")
    print(f"  INTEGRAL_SNF_K0_TO_K7: b_Z={b_z} tor_Z={tor_z}")
    print(f"  BETTI_F2_K0_TO_K7={b_f2} LINKING=(lk(tau2,N_Z2)=1/2, lk(P_i,P_j)=[[0,1/2],[1/2,0]]) G_SYM_ON_TOR=TRIVIAL(7/7)")
    print(f"  H2xH2_78_PAIRS_EXACT_Z: 24_in_Z<fa,fb,fg> 48_zero 6_pure_torsion (im_delta3_Z=78/78; t1:{tor_pairs_t1}, t2:{tor_pairs_t2})")
    print(f"  ALPHA13_46: canonical_identities=PASS splitting_relative_tf_lifts={n_tf_lifts}/4096")
    print(f"  STEENROD_A2: Sq2_H2_rank=1 Sq2_H3_odd_P={sq2_h3_odd_P} H2xH3_free={n_h2h3_free}/516 div(lam)=6")
    print(f"  SIGMA0_COHOMOLOGY_OVER_Q: H2=+I_12 H3=(+1)^16+(-1)^27(tr={tr_h3}) H4=(+1)^27+(-1)^16(tr={tr_h4}) H5=-I_12 L(sigma0)={lefschetz}")
    print(f"  SIGMA0_TORSION=4/4_FIXED TUBE_FIXING=4/128 CHI_FIX_SIGMA0={chi_fix_s0}(8xFam1+2xbeta+2xgamma)")
    return {
        "shared": shared, "cor": cor, "c_free": c_free, "pa": pa, "pb": pb, "pg": pg,
        "plam": plam, "pu1_ex": pu1_ex, "pu2_ex": pu2_ex,
        "b_z": b_z, "tor_z": tor_z,
        "h2_eigs": h2_eigs, "h3_eigs": h3_eigs, "lefschetz": lefschetz, "chi_fix_s0": chi_fix_s0,
        "t1_on_W": t1_on_W, "t2_on_W": t2_on_W, "W4a": W4a, "W4b": W4b,
        "c_t1_raw": c_t1_raw, "c_t2_raw": c_t2_raw,
    }


if __name__ == "__main__":
    run_verify()
