"""Exact-integer CW-complex builder (k=0..5), sparse Bezout/HNF & F_2 solvers,
mapping-torus cycle builder, and exact global integral cellular diagonal Delta
on the Joyce G2 resolution M_7 (zero IEEE floats, zero bare assert).
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache, reduce
from itertools import combinations, product
from math import gcd, prod

from core_math import require

W0 = (2, 2, 2, 2, 1, 1, 1)
ALL = tuple(range(7))
C_EL_GENS = ((0, 1), (2, 3), (4, 5, 6, 7), (4, 5, 8, 9), (4, 5, 10, 11))
H2_HALVING_MAP = {
    0: (0, 1),
    2: (2, 3),
    4: (4, 5),
    5: (5, 7, 9, 11),
    6: (6, 7),
    8: (8, 9),
    10: (10, 11),
}
TARGET_CDD = -2


def signed_order(inds):
    return (-1) ** sum(i > j for i, j in combinations(inds, 2))


def bezout(a, b):
    x0, x1, y0, y1 = 1, 0, 0, 1
    while b:
        q, r = divmod(a, b)
        a, b = b, r
        x0, x1 = x1, x0 - q * x1
        y0, y1 = y1, y0 - q * y1
    return a, x0, y0


def solve_int_hnf(rows, target):
    """Exact sparse Bezout HNF integer solver for sum_r x_r * rows[r] == target."""
    col_id = {}

    def map_d(d):
        return {col_id.setdefault(k, len(col_id)): v for k, v in d.items() if v}

    basis = {}
    for r, row in enumerate(rows):
        bd = map_d(row)
        vec = {r: 1}
        while bd:
            c = min(bd)
            if c not in basis:
                if bd[c] < 0:
                    bd = {k: -v for k, v in bd.items()}
                    vec = {k: -v for k, v in vec.items()}
                basis[c] = (bd, vec)
                break
            old, ov = basis[c]
            u, v = old[c], bd[c]
            if v % u == 0:
                q = v // u
                for k, val in old.items():
                    nv = bd.get(k, 0) - q * val
                    if nv:
                        bd[k] = nv
                    else:
                        bd.pop(k, None)
                for k, val in ov.items():
                    nv = vec.get(k, 0) - q * val
                    if nv:
                        vec[k] = nv
                    else:
                        vec.pop(k, None)
            else:
                g, m, n = bezout(u, v)
                ks = old.keys() | bd.keys()
                a = {k: z for k in ks if (z := m * old.get(k, 0) + n * bd.get(k, 0))}
                b = {k: z for k in ks if (z := (u // g) * bd.get(k, 0) - (v // g) * old.get(k, 0))}
                vk = ov.keys() | vec.keys()
                va = {k: z for k in vk if (z := m * ov.get(k, 0) + n * vec.get(k, 0))}
                vb = {k: z for k in vk if (z := (u // g) * vec.get(k, 0) - (v // g) * ov.get(k, 0))}
                basis[c] = (a, va)
                bd, vec = b, vb
    tgt = map_d(target)
    sol_vec = {}
    while tgt:
        c = min(tgt)
        require(c in basis and tgt[c] % basis[c][0][c] == 0, f"unsolvable integer target at col {c}")
        old, ov = basis[c]
        q = tgt[c] // old[c]
        for k, val in old.items():
            nv = tgt.get(k, 0) - q * val
            if nv:
                tgt[k] = nv
            else:
                tgt.pop(k, None)
        for k, val in ov.items():
            nv = sol_vec.get(k, 0) + q * val
            if nv:
                sol_vec[k] = nv
            else:
                sol_vec.pop(k, None)
    return sol_vec


def solve_bounding_z_sparse(rows_d_hi, target_dict):
    """Sparse exact integer solver for --regenerate (unit elimination + HNF fallback)."""
    row_dict = {r: dict(d) for r, d in enumerate(rows_d_hi) if d}
    row_dict[-1] = {c: v for c, v in target_dict.items() if v}
    col_rows = {}
    for r, d in row_dict.items():
        for c in d:
            col_rows.setdefault(c, set()).add(r)
    ops = []
    while True:
        picked = None
        for r in list(row_dict.keys()):
            if r == -1:
                continue
            d = row_dict.get(r)
            if d and len(d) == 1:
                c, v = next(iter(d.items()))
                if v in (1, -1):
                    picked = (r, c, v)
                    break
        if picked is None:
            for c, rset in list(col_rows.items()):
                real_r = [r for r in rset if r != -1]
                if len(real_r) == 1:
                    r = real_r[0]
                    v = row_dict[r][c]
                    if v in (1, -1):
                        picked = (r, c, v)
                        break
        if picked is None:
            cand = sorted([r for r in row_dict if r != -1], key=lambda r: len(row_dict[r]))[:80]
            bc = 10 ** 18
            for r in cand:
                d = row_dict[r]
                rl = len(d)
                for c, v in d.items():
                    if v in (1, -1):
                        cost = (rl - 1) * (len(col_rows[c]) - 1)
                        if cost < bc:
                            bc = cost
                            picked = (r, c, v)
                            if cost <= 2:
                                break
                if bc <= 2:
                    break
            if picked is None:
                for r, d in row_dict.items():
                    if r == -1:
                        continue
                    for c, v in d.items():
                        if v in (1, -1):
                            picked = (r, c, v)
                            break
                    if picked is not None:
                        break
        if picked is None:
            break
        pr, pc, pv = picked
        prow = row_dict.pop(pr)
        for c in prow:
            col_rows[c].discard(pr)
        for tr in list(col_rows.pop(pc, ())):
            trow = row_dict[tr]
            factor = trow.pop(pc) * pv
            ops.append((tr, pr, factor))
            for c, val in prow.items():
                if c == pc:
                    continue
                nv = trow.get(c, 0) - factor * val
                if nv:
                    trow[c] = nv
                    col_rows.setdefault(c, set()).add(tr)
                else:
                    trow.pop(c, None)
                    col_rows[c].discard(tr)
    if row_dict[-1]:
        rem_rows = [r for r in row_dict if r != -1 and row_dict[r]]
        sol_rem = solve_int_hnf([row_dict[r] for r in rem_rows], row_dict[-1])
        sol = Counter({-1: 1})
        for idx_r, v in sol_rem.items():
            sol[rem_rows[idx_r]] -= v
    else:
        sol = Counter({-1: 1})
    for tr, pr, factor in reversed(ops):
        c = sol.get(tr, 0)
        if c:
            sol[pr] -= c * factor
    sol.pop(-1, None)
    return {r: -v for r, v in sol.items() if v}


def f2_basis(vecs):
    pivs = {}
    for v in vecs:
        x = v
        while x:
            lb = x.bit_length() - 1
            if lb in pivs:
                x ^= pivs[lb]
            else:
                pivs[lb] = x
                break
    return pivs


def reduce_f2_canonical(mask, pivs):
    x = mask
    res = 0
    while x:
        lb = x.bit_length() - 1
        if lb in pivs:
            x ^= pivs[lb]
        else:
            res |= 1 << lb
            x ^= 1 << lb
    return res


def solve_f2_linear(rows_list, rhs_dict, n_vars):
    pivs = {}
    for r, row in enumerate(rows_list):
        mask = 0
        for c, v in row.items():
            if v & 1:
                mask |= 1 << c
        bit = rhs_dict.get(r, 0) & 1
        while mask:
            lb = mask.bit_length() - 1
            if lb in pivs:
                pm, pb = pivs[lb]
                mask ^= pm
                bit ^= pb
            else:
                pivs[lb] = (mask, bit)
                break
        else:
            if bit:
                return None
    w = [0] * n_vars
    for lb in sorted(pivs.keys()):
        pm, pb = pivs[lb]
        rem = pm ^ (1 << lb)
        val = pb
        while rem:
            b = rem & -rem
            val ^= w[b.bit_length() - 1]
            rem ^= b
        w[lb] = val
    return w


def dict_to_mask(d):
    m = 0
    for k, v in d.items():
        if v & 1:
            m |= 1 << k
    return m


def mask_to_dict(m):
    d = {}
    while m:
        b = m & -m
        d[b.bit_length() - 1] = 1
        m ^= b
    return d


def build_cw_0_to_5(group, axes, sing_axis_set, W=W0, max_k=7):
    @lru_cache(None)
    def canonical_ord(cell):
        free = tuple(i for i in ALL if cell[i] % (2 * W[i]) == 0)
        orbit = [(tuple((s[i] * cell[i] + d[i]) % 8 for i in ALL), prod(s[i] for i in free)) for s, d in group]
        return min(orbit), len({p for p, _ in orbit})

    def is_inside(cell):
        free = {i for i in ALL if cell[i] % (2 * W[i]) == 0}
        return any(all(i in free and cell[i] == ax_img[i] for i in normal) for normal, ax_img in sing_axis_set)

    ord_cells = {k: [] for k in range(max_k + 1)}
    for cell in product(*(range(0, 8, w) for w in W)):
        k = sum(1 for i in ALL if cell[i] % (2 * W[i]) == 0)
        if k > max_k or is_inside(cell):
            continue
        (key, _), sz = canonical_ord(cell)
        require(sz == 8, "exterior cell not free under Gamma")
        if cell == key:
            ord_cells[k].append(cell)

    rel_cells = {k: [] for k in range(max_k + 1)}
    for ti, (_, axis, normal, tangent) in enumerate(axes):
        for j in range(4):
            for dirs in combinations(tangent, j):
                coords = [range(0, 8, 2 * W[i]) if i in dirs else range(W[i], 8, 2 * W[i]) for i in tangent]
                for vals in product(*coords):
                    if 2 + j <= max_k:
                        rel_cells[2 + j].append(("disk", j, ti, vals))
                    if 4 + j <= max_k:
                        rel_cells[4 + j].append(("rel4", j, ti, vals))

    cells = {k: [("ord", c) for c in ord_cells[k]] + rel_cells[k] for k in range(max_k + 1)}
    idx_map = {k: {c: i for i, c in enumerate(cells[k])} for k in range(max_k + 1)}

    def ord_bdy(cell, k):
        free = tuple(i for i in ALL if cell[i] % (2 * W[i]) == 0)
        b = Counter()
        for j, i in enumerate(free):
            for sgn in (-1, 1):
                face = list(cell)
                face[i] = (face[i] + sgn * W[i]) % 8
                (key, ori), _ = canonical_ord(tuple(face))
                b[idx_map[k - 1][("ord", key)]] += ori * sgn * ((-1) ** j)
        return {c: v for c, v in b.items() if v}

    D = {}
    for k in range(1, max_k + 1):
        rows = [ord_bdy(c, k) for c in ord_cells[k]]
        for rc in rel_cells[k]:
            kind, j, ti, vals = rc
            _, axis, normal, tangent = axes[ti]
            pos = dict(zip(tangent, vals))
            dirs = tuple(t for t in tangent if pos[t] % (2 * W[t]) == 0)
            b = Counter()
            for j_idx, i in enumerate(dirs):
                for sgn in (-1, 1):
                    face = dict(pos)
                    face[i] = (face[i] + sgn * W[i]) % 8
                    b[idx_map[k - 1][(kind, j - 1, ti, tuple(face[t] for t in tangent))]] += sgn * ((-1) ** j_idx)
            if kind == "disk":
                corner = {i: axis[i] - W[i] for i in normal}
                for i in normal:
                    edge = {**pos, **corner}
                    edge[i] += W[i]
                    (key, ori), _ = canonical_ord(tuple(edge[m] % 8 for m in ALL))
                    b[idx_map[k - 1][("ord", key)]] += ((-1) ** j) * ori * signed_order(dirs + (i,))
                    corner[i] += 2 * W[i]
            else:
                center = {**pos, **{i: axis[i] for i in normal}}
                dbl = Counter()
                for n_idx, i in enumerate(normal):
                    other_n = tuple(x for x in normal if x != i)
                    for sgn in (-1, 1):
                        face = dict(center)
                        face[i] += sgn * W[i]
                        (key, ori), _ = canonical_ord(tuple(face[m] % 8 for m in ALL))
                        dbl[idx_map[k - 1][("ord", key)]] += ori * sgn * ((-1) ** n_idx) * signed_order(dirs + other_n)
                require(all(v % 2 == 0 for v in dbl.values()), "rel4 boundary not even")
                for c, v in dbl.items():
                    if v:
                        b[c] += ((-1) ** j) * (v // 2)
            rows.append({c: v for c, v in b.items() if v})
        D[k] = rows

    for k in range(2, max_k + 1):
        for r, row in enumerate(D[k]):
            acc = Counter()
            for c, v in row.items():
                for c2, v2 in D[k - 1][c].items():
                    acc[c2] += v * v2
            require(not any(acc.values()), f"d^2 != 0 at k={k}, r={r}")
    return ord_cells, cells, idx_map, D, canonical_ord


def build_global_diagonal(ord_cells, cells, idx_map, D, axes, canonical_ord):
    """Construct exact global integral cellular diagonal Delta on ALL cells k=0..4,
    verifying d_tensor(Delta(c)) == Delta(d(c)) identically over Z on every cell."""
    # Verify regularity (zero vertex collisions across all ord k-cubes k=1..5)
    for k in range(1, 6):
        for cell in ord_cells[k]:
            free = [i for i in ALL if cell[i] % (2 * W0[i]) == 0]
            verts = set()
            for signs in product((-1, 1), repeat=k):
                v = list(cell)
                for i, sg in zip(free, signs):
                    v[i] = (v[i] + sg * W0[i]) % 8
                (vk, _), _ = canonical_ord(tuple(v))
                verts.add(vk)
            require(len(verts) == 2 ** k, f"non-regular exterior cube at k={k}")

    def tensor_bdy(chain):
        out = Counter()
        for (p, a, q, b), coeff in chain.items():
            if p > 0:
                for a2, va in D[p][a].items():
                    out[(p - 1, a2, q, b)] += coeff * va
            if q > 0:
                sgn = (-1) ** p
                for b2, vb in D[q][b].items():
                    out[(p, a, q - 1, b2)] += coeff * sgn * vb
        return {k_: v for k_, v in out.items() if v}

    def apply_delta_chain(k, chain_dict, Delta):
        out = Counter()
        for idx, coeff in chain_dict.items():
            for term, tc in Delta[k][idx].items():
                out[term] += coeff * tc
        return {k_: v for k_, v in out.items() if v}

    def apply_H(v0_idx, s_fn, chain):
        out = Counter()
        for (p, a, q, b), coeff in chain.items():
            for a2, va in s_fn(p, a).items():
                out[(p + 1, a2, q, b)] += coeff * va
            if p == 0:
                for b2, vb in s_fn(q, b).items():
                    out[(0, v0_idx, q + 1, b2)] += coeff * vb
        return {k_: v for k_, v in out.items() if v}

    def make_cube_homotopy(cell):
        free = tuple(i for i in ALL if cell[i] % (2 * W0[i]) == 0)
        k = len(free)
        local_to_q, q_to_local = {}, {}
        for t in product((-1, 0, 1), repeat=k):
            pt = list(cell)
            for ax, tv in zip(free, t):
                pt[ax] = (pt[ax] + tv * W0[ax]) % 8
            deg = sum(1 for tv in t if tv == 0)
            (key, ori), _ = canonical_ord(tuple(pt))
            qidx = idx_map[deg][("ord", key)]
            local_to_q[t] = (deg, qidx, ori)
            q_to_local[(deg, qidx)] = (t, ori)
        _, v0_idx, _ = local_to_q[(-1,) * k]

        def s_q(deg, qidx):
            t, ori = q_to_local[(deg, qidx)]
            out = Counter()
            for r in range(k):
                if t[r] == 0:
                    break
                if t[r] == 1:
                    nt = (-1,) * r + (0,) + t[r + 1:]
                    _, nidx, nori = local_to_q[nt]
                    out[nidx] += ori * nori
            return {idx: v for idx, v in out.items() if v}

        return v0_idx, s_q

    def make_disk_homotopy(j, ti, vals):
        _, axis, normal, tangent = axes[ti]
        pos = dict(zip(tangent, vals))
        dirs = tuple(t for t in tangent if pos[t] % (2 * W0[t]) == 0)
        corner = {i: axis[i] - W0[i] for i in normal}
        f_verts, f_edges = [], []
        for i in normal:
            f_verts.append(dict(corner))
            edge = dict(corner)
            edge[i] += W0[i]
            f_edges.append((i, edge))
            corner[i] += 2 * W0[i]
        local_to_q, q_to_local = {}, {}
        for t_tan in product((-1, 0, 1), repeat=j):
            t_pos = dict(pos)
            for ax, tv in zip(dirs, t_tan):
                t_pos[ax] = (t_pos[ax] + tv * W0[ax]) % 8
            t_dirs = tuple(ax for ax, tv in zip(dirs, t_tan) if tv == 0)
            td = len(t_dirs)
            t_vals = tuple(t_pos[ax] for ax in tangent)
            for m, fv in enumerate(f_verts):
                pt = {**t_pos, **fv}
                (key, ori), _ = canonical_ord(tuple(pt[a] % 8 for a in ALL))
                qidx = idx_map[td][("ord", key)]
                local_to_q[(t_tan, "v", m)] = (td, qidx, ori)
                q_to_local[(td, qidx)] = ((t_tan, "v", m), ori)
            for m, (ax_n, fe) in enumerate(f_edges):
                pt = {**t_pos, **fe}
                (key, ori), _ = canonical_ord(tuple(pt[a] % 8 for a in ALL))
                qidx = idx_map[td + 1][("ord", key)]
                emb_sgn = ori * signed_order(t_dirs + (ax_n,))
                local_to_q[(t_tan, "e", m)] = (td + 1, qidx, emb_sgn)
                q_to_local[(td + 1, qidx)] = ((t_tan, "e", m), emb_sgn)
            qidx = idx_map[td + 2][("disk", td, ti, t_vals)]
            local_to_q[(t_tan, "d", 0)] = (td + 2, qidx, 1)
            q_to_local[(td + 2, qidx)] = ((t_tan, "d", 0), 1)
        _, v0_idx, _ = local_to_q[((-1,) * j, "v", 0)]

        def s_D2(fk, fm):
            if fk == "v":
                return [("e", r) for r in range(fm)]
            if fk == "e" and fm == 3:
                return [("d", 0)]
            return []

        def s_q(deg, qidx):
            (t_tan, fk, fm), emb_sgn = q_to_local[(deg, qidx)]
            out = Counter()
            has_free = False
            for r in range(j):
                if t_tan[r] == 0:
                    has_free = True
                    break
                if t_tan[r] == 1:
                    nt = (-1,) * r + (0,) + t_tan[r + 1:]
                    _, nidx, n_emb = local_to_q[(nt, fk, fm)]
                    out[nidx] += emb_sgn * n_emb
            if not has_free:
                for nfk, nfm in s_D2(fk, fm):
                    _, nidx, n_emb = local_to_q[((-1,) * j, nfk, nfm)]
                    out[nidx] += emb_sgn * n_emb
            return {idx: v for idx, v in out.items() if v}

        return v0_idx, s_q

    Delta = {k: {} for k in range(5)}
    for i in range(len(ord_cells[0])):
        Delta[0][i] = {(0, i, 0, i): 1}

    verified_cells = 0
    for k in range(1, 5):
        for i, cell in enumerate(ord_cells[k]):
            v0_idx, s_fn = make_cube_homotopy(cell)
            d_delta = apply_delta_chain(k - 1, D[k][i], Delta)
            dc = apply_H(v0_idx, s_fn, d_delta)
            require(tensor_bdy(dc) == d_delta, f"Delta chain-map failure on ord k={k}, i={i}")
            Delta[k][i] = dc
            verified_cells += 1

    for k in (2, 3, 4):
        for idx, c in enumerate(cells[k]):
            if c[0] != "disk":
                continue
            _, j, ti, vals = c
            v0_idx, s_fn = make_disk_homotopy(j, ti, vals)
            d_delta = apply_delta_chain(k - 1, D[k][idx], Delta)
            dc = apply_H(v0_idx, s_fn, d_delta)
            require(tensor_bdy(dc) == d_delta, f"Delta chain-map failure on disk k={k}, c={c}")
            Delta[k][idx] = dc
            verified_cells += 1

    raw_cdd_mod4 = set()
    for idx, c in enumerate(cells[4]):
        if c[0] != "rel4":
            continue
        _, j, ti, vals = c
        require(j == 0, "expected rel4_0 in degree 4")
        _, axis, normal, tangent = axes[ti]
        pos = dict(zip(tangent, vals))
        f_cells = {0: set(), 1: set(), 2: set(), 3: set(), 4: {idx}}
        d0_idx = idx_map[2][("disk", 0, ti, vals)]
        f_cells[2].add(d0_idx)
        for t in product((-1, 0, 1), repeat=4):
            if all(tv == 0 for tv in t):
                continue
            pt = dict(pos)
            for ax, tv in zip(normal, t):
                pt[ax] = (axis[ax] + tv * W0[ax]) % 8
            deg = sum(1 for tv in t if tv == 0)
            (key, _), _ = canonical_ord(tuple(pt[a] % 8 for a in ALL))
            f_cells[deg].add(idx_map[deg][("ord", key)])
        f_list = {d: sorted(f_cells[d]) for d in range(5)}
        require([len(f_list[d]) for d in range(5)] == [8, 16, 13, 4, 1], "unexpected EH fiber cell counts")
        rp3_2 = [x for x in f_list[2] if x != d0_idx]
        sig2 = solve_int_hnf([D[2][x] for x in rp3_2], {e: 2 * v for e, v in D[2][d0_idx].items()})
        S2_cyc = {d0_idx: 2}
        for r, v in sig2.items():
            S2_cyc[rp3_2[r]] = -v
        basis4 = [(p, a, 4 - p, b) for p in range(5) for a in f_list[p] for b in f_list[4 - p]]
        d_delta = apply_delta_chain(3, D[4][idx], Delta)
        sol = solve_int_hnf([tensor_bdy({term: 1}) for term in basis4], d_delta)
        dc = {basis4[r]: v for r, v in sol.items()}
        cdd = dc.get((2, d0_idx, 2, d0_idx), 0)
        raw_cdd_mod4.add(cdd % 4)
        require((cdd - TARGET_CDD) % 4 == 0, f"cdd={cdd} not == {TARGET_CDD} mod 4")
        shift = (TARGET_CDD - cdd) // 4
        if shift != 0:
            dc_c = Counter(dc)
            for a, va in S2_cyc.items():
                for b, vb in S2_cyc.items():
                    dc_c[(2, a, 2, b)] += shift * va * vb
            dc = {k_: v for k_, v in dc_c.items() if v}
        require(dc.get((2, d0_idx, 2, d0_idx), 0) == TARGET_CDD, "cdd shift mismatch")
        require(tensor_bdy(dc) == d_delta, f"Delta chain-map failure on rel4_0 {c}")
        Delta[4][idx] = dc
        verified_cells += 1

    require(raw_cdd_mod4 == {2}, f"unexpected raw_cdd_mod4 {raw_cdd_mod4}")
    return Delta, verified_cells


def build_mt_cw(fiber_ax, base_ax, g, fg, can_fn, idx_m, W=W0):
    s, d = g
    k = len(fiber_ax) + 1
    chain = Counter()
    b0 = fg[base_ax]
    n_steps = 4 // (2 * W[base_ax])
    for step in range(n_steps):
        b_mid = (b0 + (2 * step + 1) * W[base_ax]) % 8
        for f_vals in product(*(range(0, 8, 2 * W[i]) for i in fiber_ax)):
            pt = [0] * 7
            for i, v in zip(fiber_ax, f_vals):
                pt[i] = v
            for i, v in fg.items():
                pt[i] = v
            pt[base_ax] = b_mid
            (key, ori), _ = can_fn(tuple(pt))
            chain[idx_m[k][("ord", key)]] += ori * signed_order(fiber_ax + (base_ax,))
    other_fix = [i for i in ALL if i not in fiber_ax and i != base_ax]
    cur = dict(fg)
    cur[base_ax] = (b0 + 4) % 8
    tgt = {i: (s[i] * fg[i] + d[i]) % 8 for i in other_fix}
    for ax in other_fix:
        cval, tval = cur[ax], tgt[ax]
        if cval == tval:
            continue
        step_sz = 2 * W[ax]
        dp, dn = (tval - cval) % 8, (cval - tval) % 8
        sgn = 1 if dp <= dn else -1
        dist = dp if sgn == 1 else dn
        for st in range(dist // step_sz):
            mid = (cval + sgn * (2 * st + 1) * W[ax]) % 8
            for f_vals in product(*(range(0, 8, 2 * W[i]) for i in fiber_ax)):
                pt = [0] * 7
                for i, v in zip(fiber_ax, f_vals):
                    pt[i] = v
                for i, v in cur.items():
                    pt[i] = v
                pt[ax] = mid
                (key, ori), _ = can_fn(tuple(pt))
                chain[idx_m[k][("ord", key)]] += sgn * ori * signed_order(fiber_ax + (ax,))
        cur[ax] = tval
    return {c: v for c, v in chain.items() if v}


