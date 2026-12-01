"""選んだ面から帯を見つけ、平面に写して core.tidy に渡す"""
from types import SimpleNamespace
import json
import zlib
import bmesh
import numpy as np
from mathutils import Vector
from . import core

MARK, ORG, OUT, BAND, SRC = "obi_mark", "obi_orig", "obi_out", "obi_band", "obi_src"


def islands(bm):
    left, out = {f for f in bm.faces if f.select and not f.hide}, []
    while left:
        st = [min(left, key=lambda f: f.index)]
        left.remove(st[0])
        isl = []
        while st:
            f = st.pop()
            isl.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g in left:
                        left.remove(g)
                        st.append(g)
        out.append(isl)
    return out


def trace(faces, move_outside):
    S = set(faces)
    outside = any(f not in S for q in faces for v in q.verts for f in v.link_faces)
    if len(faces) < 2:
        raise core.ObiError("面が 2 枚以上つながった帯を選んでください")
    if not move_outside and outside:
        raise core.ObiError("選んでいない面がつながっています（厚みのある形は、厚みを付ける前にかけてください）")
    shared = {f: [e for e in f.edges if sum(g in S for g in e.link_faces) > 1] for f in faces}
    if any(len(e.link_faces) > 2 and sum(g in S for g in e.link_faces) > 2 for f in faces for e in f.edges):
        raise core.ObiError("3 枚以上の面が同じ辺につながっています")
    if any(len(s) > 2 for s in shared.values()):
        raise core.ObiError("帯が枝分かれしています")
    ends = [f for f in faces if len(shared[f]) == 1]
    if len(ends) != 2:
        raise core.ObiError("閉じた輪は扱えません")
    for f in faces:
        if len(shared[f]) == 2:
            a, b = shared[f]
            if len(f.verts) != 4:
                raise core.ObiError("帯の途中に四角形でない面があります")
            if set(a.verts) & set(b.verts):
                raise core.ObiError("帯が直角に折れて並んでいます（向かい合う辺でつないでください）")
    ends.sort(key=lambda f: (len(f.verts) != 4, f.index))     # 多角形の先端を終わりに
    f0, f1 = ends
    order, e, f = [], None, f0
    while True:
        order.append(f)
        nx = [x for x in shared[f] if x is not e]
        if not nx:
            break
        e = nx[0]
        f = next(g for g in e.link_faces if g in S and g is not f)
    rungs = [next(x for x in shared[a] if x in shared[b]) for a, b in zip(order, order[1:])]

    def opposite(f, e):
        return next(x for x in f.edges if not set(x.verts) & set(e.verts))
    if len(f0.verts) == 4:
        rungs.insert(0, opposite(f0, rungs[0]))
    if len(f1.verts) == 4:
        rungs.append(opposite(f1, rungs[-1]))
    L, R = [rungs[0].verts[0]], [rungs[0].verts[1]]
    for e in rungs[1:]:
        a, b = e.verts
        side = {x for q in a.link_edges for x in q.verts}
        if L[-1] in side and R[-1] not in {x for q in a.link_edges for x in q.verts}:
            L.append(a), R.append(b)
        elif R[-1] in side:
            L.append(b), R.append(a)
        else:
            raise core.ObiError("左右の輪郭をたどれません")
    if len(set(L + R)) != 2 * len(rungs):
        raise core.ObiError("同じ点を 2 回通る帯です")

    def tip(f, l, r):
        if len(f.verts) == 4:
            return []
        vs = list(f.verts)
        i = vs.index(l)
        vs = vs[i:] + vs[:i]
        return list(reversed(vs[vs.index(r) + 1:])) if vs[1] is r else vs[1:vs.index(r)]
    return SimpleNamespace(L=L, R=R, tip=tip(f1, L[-1], R[-1]), head=tip(f0, L[0], R[0]), outside=outside)


def _edge(a, b):
    return next(e for e in a.link_edges if e.other_vert(a) is b)


def _span_face(b, i):
    vs = {b.L[i], b.R[i], b.L[i + 1], b.R[i + 1]}
    return next(f for f in b.L[i].link_faces if set(f.verts) == vs)


def _layers(bm):
    """番号で選んだ層のうち、値を比べたり混ぜたりするもの"""
    lo, e, f = bm.loops.layers, bm.edges.layers, bm.faces.layers
    return SimpleNamespace(
        loop=[x for k in (lo.uv, lo.color, lo.float_color, lo.float, lo.float_vector) for x in k.values()],
        edge=[x for k in (e.int, e.float, e.bool, e.float_vector, e.color, e.float_color, e.string) for x in k.values()],
        face=[x for k in (f.int, f.float, f.bool, f.float_vector, f.color, f.float_color, f.string) for x in k.values()])


def _same(a, b):
    if hasattr(a, "uv"):
        a, b = a.uv, b.uv
    if hasattr(a, "__len__") and not isinstance(a, (str, bytes)):
        return max((abs(x - y) for x, y in zip(a, b)), default=0) < 1e-5
    return abs(a - b) < 1e-5 if isinstance(a, float) else a == b


def _ekey(e, la):
    return (e.seam, e.smooth) + tuple(_freeze(e[x]) for x in la.edge)


def _freeze(v):
    return tuple(round(x, 5) for x in v) if hasattr(v, "__len__") and not isinstance(v, (str, bytes)) else (
        round(v, 5) if isinstance(v, float) else v)


def boundaries(bm, b):
    """消してはいけない分割線：材質・陰影・属性・辺の印・UV が、その線を境に変わる所"""
    la, n, out = _layers(bm), len(b.L), []
    F = [_span_face(b, i) for i in range(n - 1)]
    for i in range(1, n - 1):
        f, g = F[i - 1], F[i]
        e = _edge(b.L[i], b.R[i])
        differ = (f.material_index != g.material_index or f.smooth != g.smooth
                  or any(not _same(f[x], g[x]) for x in la.face) or e.seam or not e.smooth)
        differ = differ or any(_truthy(e[x]) for x in la.edge)
        for s in (b.L, b.R):
            differ = differ or _ekey(_edge(s[i - 1], s[i]), la) != _ekey(_edge(s[i], s[i + 1]), la)
            lf = next(l for l in s[i].link_loops if l.face is f)
            lg = next(l for l in s[i].link_loops if l.face is g)
            differ = differ or any(not _same(lf[x], lg[x]) for x in la.loop)
        if differ:
            out.append(i)
    tp = [b.L[-1], *b.tip, b.R[-1]] if b.tip else []
    K = [_ekey(_edge(x, y), la) for x, y in zip(tp, tp[1:])]
    return out, [i for i in range(len(b.tip)) if K[i] != K[i + 1]]


def _truthy(v):
    return any(v) if hasattr(v, "__len__") else bool(v)


def orient(bm, ob, b):
    """点の数が変わると、たどる向き（左右・始めと終わり）が前と変わる。記録と同じ向きにそろえる"""
    li = bm.verts.layers.int.get(BAND)
    rec = json.loads(ob.data.get(SRC, "{}")).get(str(b.L[0][li])) if li else None
    if not rec:
        return
    P, n, nt = np.array(rec["P"]), rec["n"], rec["nt"]
    ends = [P[0], P[n - 1], P[n + nt], P[-1]]
    size = np.ptp(P, axis=0).max() or 1

    def fits():
        return all(np.linalg.norm(np.array(v.co) - q) < 1e-5 * size
                   for v, q in zip((b.L[0], b.L[-1], b.R[-1], b.R[0]), ends))
    for swap in (0, 1):
        for rev in (0, 1):
            if fits():
                return
            if b.tip or b.head:
                break
            b.L.reverse(), b.R.reverse()
        b.L, b.R = b.R, b.L
        b.tip.reverse(), b.head.reverse()


def recall(bm, ob, b, bd):
    """前に整えた帯で、その後さわられていなければ、整える前の形を返す"""
    vs = b.L + b.tip + b.R[::-1]
    li, lu, lm = bm.verts.layers.int.get(BAND), bm.verts.layers.float_vector.get(OUT), bm.verts.layers.int.get(MARK)
    if not li or not lu:
        return None
    key = {v[li] for v in vs}
    rec = json.loads(ob.data.get(SRC, "{}")).get(str(vs[0][li]))
    size = max((x.co - vs[0].co).length for x in vs) or 1
    if len(key) != 1 or not rec or any((v[lu] - v.co).length > 1e-6 * size for v in vs):
        return None
    P, n, nt = np.array(rec["P"]), rec["n"], rec["nt"]
    mk = np.array(rec["marks"])
    keep = dict(zip(rec["kr"], rec["kn"]))
    tkeep = dict(zip(rec["tr"], rec["tn"]))
    if rec["count"] != [len(b.L), len(b.tip)]:
        return None
    # 印：整えた時の点に付けた印と同じなら、元の点の印を使う
    want = np.zeros(len(vs), int)
    N2, t2 = len(b.L), len(b.tip)
    for i, j in keep.items():
        want[j], want[-1 - j] = mk[i], mk[len(mk) - 1 - i]
    for i, j in tkeep.items():
        want[N2 + j] = mk[n + i]
    if any((v[lm] if lm else 0) != w for v, w in zip(vs, want)):
        return None
    if np.linalg.norm(np.array(vs[0].co) - P[0]) > 1e-5 * size:
        return None
    inv, tinv = {j: i for i, j in keep.items()}, {j: i for i, j in tkeep.items()}
    if any(j not in inv for j in bd[0]) or any(j not in tinv for j in bd[1]):
        return None
    return P, n, nt, mk, [inv[j] for j in bd[0]], [tinv[j] for j in bd[1]]


def solve(bm, ob, b, p):
    """計算だけ。メッシュは変えない。新しい位置（ローカル座標）を返す"""
    vs = b.L + b.tip + b.R[::-1]
    size = max((x.co - vs[0].co).length for x in vs) or 1
    orient(bm, ob, b)
    vs = b.L + b.tip + b.R[::-1]
    bd = boundaries(bm, b)
    old = recall(bm, ob, b, bd) if p.from_orig else None
    if old:
        loc, n, nt, marks, anc, tanc = old
        marks = marks.copy()
    else:
        n, nt = len(b.L), len(b.tip)
        lm = bm.verts.layers.int.get(MARK)
        marks = np.array([v[lm] if lm else 0 for v in vs])
        loc = np.array([tuple(v.co) for v in vs], float)
        if p.from_orig:                     # 1.0 で整えた帯
            V = bm.verts.layers.float_vector
            lo, lu = V.get(ORG), V.get(OUT)
            li = bm.verts.layers.int.get(BAND)
            if lo and lu:
                loc = np.array([tuple(v[lo]) if v[lu].length_squared + v[lo].length_squared > 0 and not (li and v[li])
                                and (v[lu] - v.co).length < 1e-6 * size else tuple(v.co) for v in vs], float)
        anc, tanc = bd
    src, user = loc.copy(), marks.copy()
    M = np.array(ob.matrix_world.to_3x3(), float)
    if abs(np.linalg.det(M)) < 1e-12 * np.abs(M).max() ** 3:
        raise core.ObiError("オブジェクトのスケールに 0 があります")
    X = loc @ M.T
    c = X.mean(0)
    _, sv, Vt = np.linalg.svd(X - c, full_matrices=False)
    ax, ay = Vt[0], Vt[1]
    az = np.cross(ax, ay)
    Y, Z = np.c_[(X - c) @ ax, (X - c) @ ay], (X - c) @ az
    wid = np.linalg.norm(Y[:n] - Y[n + nt:][::-1], axis=1).mean()
    if np.abs(Z).max() > .25 * wid:
        raise core.ObiError("帯が平面から大きく反っています（幅の 25% まで）")
    seam, slide = [], set()                 # ミラーの継ぎ目の点は、継ぎ目から離さない
    for m in ob.modifiers:
        if m.type == 'MIRROR' and m.mirror_object is None:
            for k in range(3):
                if m.use_axis[k]:
                    on = np.abs(loc[:, k]) < max(m.merge_threshold, 1e-6)
                    seam.append((k, on))
                    marks[on & (marks == 0)] = 3
                    for i in range(1, len(on) - 1):      # 継ぎ目に沿って続く点は、継ぎ目の上を滑ってよい
                        if on[i - 1:i + 2].all() and user[i] == 0:
                            slide.add(i)
    mode = p.density
    if b.outside and (mode != 'KEEP' or len(b.L) != n or len(b.tip) != nt):
        raise core.ObiError("つながった面があるので、点の数は変えられません（分割を「元のまま」にしてください）")
    # 辺の印が変わる先端の点は、印と同じように残す
    for i in tanc:
        if marks[n + i] in (0, 2):
            marks[n + i] = 3 if marks[n + i] == 0 else 1
    r = core.tidy(Y[:n], Y[n + nt:][::-1], Y[n:n + nt], p.tol / 100, np.degrees(p.angle), p.keep_corners,
                  marks, p.min_gap / 100, skip_even=p.skip_even, mode=mode, gap=p.gap / 100,
                  max_len=p.max_len, anchors=anc, slide=slide)
    N2, t2 = len(r.L), len(r.tip)
    sL, sR = core.arclen(Y[:n]), core.arclen(Y[n + nt:][::-1])
    zl, zr = np.interp(r.sL, sL, Z[:n]), np.interp(r.sR, sR, Z[n + nt:][::-1])
    zt = np.interp(r.sT, core.arclen(Y[n - 1:n + nt + 1]), Z[n - 1:n + nt + 1]) if nt else np.zeros(0)
    z = np.r_[zl, zt, zr[::-1]]
    inv = np.linalg.inv(M)

    def to3(q, z=0.):
        q = np.asarray(q)
        return c + q[:, :1] * ax + q[:, 1:] * ay + np.broadcast_to(z, len(q))[:, None] * az
    new = to3(np.r_[r.L, r.tip, r.R[::-1]], z) @ inv.T
    for k in range(3):                      # もともと平らな軸は、丸めの誤差も残さない
        if np.ptp(loc[:, k]) == 0:
            new[:, k] = loc[0, k]
    full = [(i, j, r.pinned[i]) for i, j in r.keep.items()]
    full += [(n + nt + n - 1 - i, N2 + t2 + N2 - 1 - j, r.pinned[n + nt + n - 1 - i]) for i, j in r.keep.items()]
    full += [(n + i, N2 + j, r.pinned[n + i]) for i, j in r.tkeep.items()]
    for k, on in seam:                      # 新しい点の前後が両方とも継ぎ目の上なら、継ぎ目に乗せる
        for a, bb, s, S, o in ((0, n, r.sL, sL, 0), (n + nt, n + nt + n, r.sR, sR, 1)):
            f = on[a:bb] if not o else on[a:bb][::-1]
            t = np.clip(np.searchsorted(S, s, side='right') - 1, 0, n - 2)
            hit = f[t] & f[t + 1]
            row = np.arange(N2) if not o else N2 + t2 + N2 - 1 - np.arange(N2)
            new[row[hit], k] = 0
    for i, j, pin in full:
        if pin:
            new[j] = loc[i]
    rungs = to3(np.stack([r.L, r.R], 1).reshape(-1, 2), np.stack([zl, zr], 1).ravel()).reshape(-1, 2, 3)
    T = np.array(ob.matrix_world.translation)
    mk2 = np.zeros(len(new), int)
    for i, j, _ in full:
        mk2[j] = user[i]
    rec = dict(P=src.tolist(), n=n, nt=nt, marks=user.tolist(), count=[N2, t2],
               kr=list(map(int, r.keep)), kn=list(map(int, r.keep.values())),
               tr=list(map(int, r.tkeep)), tn=list(map(int, r.tkeep.values())))
    return SimpleNamespace(verts=[v.index for v in vs], nL=len(b.L), nT=len(b.tip), new=new, r=r, rec=rec, marks=mk2,
                           bd=bd, bd_new=([r.keep[i] for i in anc], [r.tkeep[i] for i in tanc]),
                           curves=[to3(q) + T for q in r.curves], n0=n, head=bool(b.head),
                           outline=to3(np.r_[r.L, r.tip, r.R[::-1]], z) + T,
                           center=to3(r.center) + T, rungs=rungs + T, pts=nt and t2,
                           corners=(to3(Y[r.corner], Z[r.corner]) + T) if r.corner.any() else np.zeros((0, 3)))


def solve_all(bm, ob, p):
    """(できた帯, 断った理由)"""
    ok, ng = [], []
    bm.verts.index_update()
    bm.faces.index_update()
    if bm.verts.layers.shape:
        return ok, ["シェイプキーのあるメッシュは扱えません"]
    for isl in islands(bm):
        try:
            ok.append(solve(bm, ob, trace(isl, p.move_outside), p))
        except core.ObiError as e:
            ng.append(str(e))
        except (np.linalg.LinAlgError, FloatingPointError):
            ng.append("計算がまとまりませんでした（離れの上限を変えてみてください）")
    if not ok and not ng:
        ng.append("帯の面を選んでください")
    return ok, ng


# ---------------- 点の数を変える -----------------

def _param(Q, A):
    """折れ線 A（今の点）の上での、点 Q の位置（小数の番号）。端は端に合わせる"""
    q = core.project(Q, A)[2]
    return np.maximum.accumulate(q)


def _val(x):
    return np.array(x.uv if hasattr(x, "uv") else x, float)


def _put(l, la, v):
    if hasattr(l[la], "uv"):
        l[la].uv = v
    elif np.ndim(v) == 0:
        l[la] = float(v)
    else:
        l[la] = tuple(v)


def _locate(q, cuts_new, cuts_old, j):
    """新しい区間 j の点 q が、元の何番の区間に乗るか。境目の線はまたがないので、区間の中では値がつながる"""
    k = int(np.searchsorted(cuts_new, j, side='right') - 1)
    return int(np.clip(np.floor(q), cuts_old[k], cuts_old[k + 1] - 1))


def rebuild(bm, vs, s):
    """面と点を s.new の数に合わせ、UV・頂点グループなどを元の帯から引き継ぐ。新しい頂点の並びを返す"""
    nL, nT = s.nL, s.nT
    b = SimpleNamespace(L=vs[:nL], tip=vs[nL:nL + nT], R=vs[nL + nT:][::-1])
    N2, t2 = s.rec["count"]
    la, dl = _layers(bm), bm.verts.layers.deform.active
    VL = bm.verts.layers
    vlay = [x for k in (VL.float, VL.float_vector, VL.color, VL.float_color) for x in k.values()
            if x.name not in (ORG, OUT)]
    loc = [np.array([tuple(v.co) for v in x], float) for x in (b.L, b.R)]
    newL, newR = s.new[:N2], s.new[N2 + t2:][::-1]
    cut_o, cut_n = [0, *s.bd[0], nL - 1], [0, *s.bd_new[0], N2 - 1]
    Q = []
    for A, B in zip(loc, (newL, newR)):     # 境目の線は、境目の線に移る
        q = np.empty(N2)
        for (o0, o1), (k0, k1) in zip(zip(cut_o, cut_o[1:]), zip(cut_n, cut_n[1:])):
            q[k0:k1 + 1] = o0 + _param(B[k0:k1 + 1], A[o0:o1 + 1])
            q[k0], q[k1] = o0, o1
        Q.append(q)
    # 元の値
    lv = {}
    for si, side in enumerate((b.L, b.R)):
        for i in range(nL - 1):
            f = _span_face(b, i)
            ls = [next(l for l in side[k].link_loops if l.face is f) for k in (i, i + 1)]
            lv[si, i] = [[_val(l[x]) for l in ls] for x in la.loop]
    vv = [[[_val(v[x]) for v in side] for x in vlay] for side in (b.L, b.R)]
    vg = [[dict(v[dl].items()) if dl else {} for v in side] for side in (b.L, b.R)]
    # 先端
    tp_new = None
    if nT:
        tp = [b.L[-1], *b.tip, b.R[-1]]
        tf = next(f for f in b.tip[0].link_faces if set(tp) <= set(f.verts))
        At = np.array([tuple(v.co) for v in tp], float)
        tl = [[_val(next(l for l in v.link_loops if l.face is tf)[x]) for v in tp] for x in la.loop]
        tvv, tvg = [[_val(v[x]) for v in tp] for x in vlay], [dict(v[dl].items()) if dl else {} for v in tp]
        to, tn = [0, *(i + 1 for i in s.bd[1]), nT + 1], [0, *(i + 1 for i in s.bd_new[1]), t2 + 1]
        B = np.r_[newL[-1:], s.new[N2:N2 + t2], newR[-1:]]
        tq = np.empty(t2 + 2)
        for (o0, o1), (k0, k1) in zip(zip(to, to[1:]), zip(tn, tn[1:])):
            tq[k0:k1 + 1] = o0 + _param(B[k0:k1 + 1], At[o0:o1 + 1])
            tq[k0], tq[k1] = o0, o1
    # 面の数を合わせる（境目と境目の間ごと。後ろからやると番号がずれない）
    for k in range(len(cut_o) - 2, -1, -1):
        o0, have, want = cut_o[k], cut_o[k + 1] - cut_o[k], cut_n[k + 1] - cut_n[k]
        while have < want:
            f = _span_face(b, o0)
            _, vl = bmesh.utils.edge_split(_edge(b.L[o0], b.L[o0 + 1]), b.L[o0], .5)
            _, vr = bmesh.utils.edge_split(_edge(b.R[o0], b.R[o0 + 1]), b.R[o0], .5)
            bmesh.utils.face_split(f, vl, vr)
            b.L.insert(o0 + 1, vl)
            b.R.insert(o0 + 1, vr)
            have += 1
        while have > want:
            e = _edge(b.L[o0 + 1], b.R[o0 + 1])
            bmesh.ops.dissolve_edges(bm, edges=[e], use_verts=False, use_face_split=False)
            for side in (b.L, b.R):
                v = side.pop(o0 + 1)
                bmesh.ops.dissolve_verts(bm, verts=[v])
            have -= 1
    if nT:
        for k in range(len(to) - 2, -1, -1):
            o0, have, want = to[k], to[k + 1] - to[k], tn[k + 1] - tn[k]
            while have < want:
                _, v = bmesh.utils.edge_split(_edge(tp[o0], tp[o0 + 1]), tp[o0], .5)
                tp.insert(o0 + 1, v)
                have += 1
            while have > want:
                bmesh.ops.dissolve_verts(bm, verts=[tp.pop(o0 + 1)])
                have -= 1
        tp_new = tp[1:-1]
    # 値を配る
    for j in range(N2 - 1):
        f = _span_face(b, j)
        for si, side in enumerate((b.L, b.R)):
            for k in (0, 1):
                i = _locate(Q[si][j + k], cut_n, cut_o, j)
                l = next(l for l in side[j + k].link_loops if l.face is f)
                for x, (va, vb) in zip(la.loop, lv[si, i]):
                    t = Q[si][j + k] - i
                    _put(l, x, va * (1 - t) + vb * t)

    def weights(v, q, g, vals):
        i = int(min(q, len(g) - 2))
        t = q - i
        for x, A in zip(vlay, vals):
            m = A[i] * (1 - t) + A[i + 1] * t
            v[x] = float(m) if np.ndim(m) == 0 else tuple(m)
        if dl:
            d = v[dl]
            d.clear()
            for key in set(g[i]) | set(g[i + 1]):
                d[key] = g[i].get(key, 0) * (1 - t) + g[i + 1].get(key, 0) * t

    for si, side in enumerate((b.L, b.R)):
        for j in range(N2):
            weights(side[j], Q[si][j], vg[si], vv[si])
    if nT:
        tf = next(f for f in tp_new[0].link_faces if set(tp) <= set(f.verts))
        for j in range(t2 + 2):
            l = next(l for l in tp[j].link_loops if l.face is tf)
            i = int(min(tq[j], nT))
            t = tq[j] - i
            for x, A in zip(la.loop, tl):
                _put(l, x, A[i] * (1 - t) + A[i + 1] * t)
            if 0 < j < t2 + 1:
                weights(tp[j], tq[j], tvg, tvv)
    return b.L + (tp_new or []) + b.R[::-1]


def apply(bm, ob, res):
    V = bm.verts.layers
    for k, name in ((V.float_vector, OUT), (V.int, BAND)) + (
            ((V.int, MARK),) if any(s.marks.any() for s in res) else ()):
        if not k.get(name):
            k.new(name)
    bm.verts.ensure_lookup_table()          # 層を足すと前の頂点の参照は切れるので、番号で引き直す
    lists = [[bm.verts[i] for i in s.verts] for s in res]
    store = json.loads(ob.data.get(SRC, "{}"))
    for s, vs in zip(res, lists):
        if s.r.mode != 'KEEP' or s.rec["count"] != [s.nL, s.nT]:
            vs = rebuild(bm, vs, s)
        txt = json.dumps(s.rec)
        key = zlib.crc32(txt.encode()) & 0x7fffffff or 1
        store[str(key)] = s.rec
        lu, li, lm = V.float_vector.get(OUT), V.int.get(BAND), V.int.get(MARK)
        for v, q, m in zip(vs, s.new, s.marks):
            v.co = Vector(q)
            v[lu], v[li] = v.co, key
            if lm:
                v[lm] = int(m)
        for f in {f for v in vs for f in v.link_faces if set(f.verts) <= set(vs)}:
            f.select_set(True)
    ob.data[SRC] = json.dumps(store)
