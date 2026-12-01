"""帯の形を整える計算（numpy だけ。bpy は使わない）。

入力は平面の 2 次元の点。左右の輪郭 L, R（同じ数、L[i]-R[i] が分割線）と、先端の多角形の点 tip
（L の最後から R の最後へ向かう順）。輪郭は「曲率の変わり方が最小」の線に当てはめ、分割線は
帯の中心の線に直角な向きへ、輪郭の上を滑らせてそろえる。
"""
from types import SimpleNamespace
import numpy as np


class ObiError(Exception):
    pass


MAX_POINTS = 1000        # 片側の点の数の上限。計算が壊れたときに、メモリを使い切る前に止める


def check_count(m):
    if not np.isfinite(m).all() or m.sum() > MAX_POINTS:
        raise ObiError(f"分割が {MAX_POINTS} を超えます（隙間か区間の長さの上限を大きくしてください）")


def arclen(P):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def project(pts, C):
    """点から折れ線 C への (距離, 足, 小数の番号)"""
    A, d = C[:-1], np.diff(C, axis=0)
    t = np.clip(((pts[:, None] - A) * d).sum(2) / ((d ** 2).sum(1) + 1e-30), 0, 1)
    Q = A + t[..., None] * d
    D = np.linalg.norm(pts[:, None] - Q, axis=2)
    j, i = D.argmin(1), np.arange(len(pts))
    return D[i, j], Q[i, j], j + t[i, j]


def at(C, s, q):
    return np.c_[np.interp(q, s, C[:, 0]), np.interp(q, s, C[:, 1])]


def turn_angles(P):
    d = np.diff(P, axis=0)
    t = np.arctan2(d[:, 1], d[:, 0])
    a = np.abs((np.diff(t) + np.pi) % (2 * np.pi) - np.pi)
    return np.r_[0, np.degrees(a), 0]


def _spline(P, w, tol, n):
    """出だしの線：離れ ≦ tol の、三階差分で罰した線"""
    s = arclen(P)
    x = s / s[-1] * n
    i = np.clip(x.astype(int), 0, n - 1)
    B, r, t = np.zeros((len(P), n + 1)), np.arange(len(P)), x - i
    B[r, i] = 1 - t
    B[r, i + 1] += t
    W = 1 / w ** 2
    W[[0, -1]] *= 1e6
    h = s[-1] / n
    D = np.diff(np.eye(n + 1), 3, axis=0) / h ** 3
    ww = np.interp(np.arange(n - 2) + 1.5, x, w) ** 3 * h
    BB, DD, BP = B.T @ (W[:, None] * B), D.T @ (ww[:, None] * D), B.T @ (W[:, None] * P)

    def run(m):
        A = BB + 10.0 ** m * DD
        return np.linalg.solve(A + np.eye(n + 1) * 1e-13 * np.trace(A) / (n + 1), BP)
    lo, hi = -8.0, 2.0
    for _ in range(9):
        m = (lo + hi) / 2
        if (project(P, run(m))[0] / w).max() > tol:
            hi = m
        else:
            lo = m
    return run(lo)


def _piece(P, w, tol, pins):
    """角と角の間の 1 本。曲率を折れ線で持ち、曲率の変わり方を罰して当てはめる。円弧と直線は罰が 0。"""
    if len(P) == 2:
        return P[0] + np.linspace(0, 1, 5)[:, None] * (P[1] - P[0])
    n, K = max(240, 12 * len(P)), min(max(3 * len(P), 12), 80)
    C0 = _spline(P, w, .15 * tol, n)
    S0 = arclen(C0)
    C0 = at(C0, S0, np.linspace(0, S0[-1], n + 1))
    d = np.diff(C0, axis=0)
    th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    f, kn = (np.arange(n) + .5) / n, np.linspace(0, 1, K)
    hat = np.array([np.interp(f, kn, e) for e in np.eye(K)]).T
    cum = np.vstack([np.zeros(K), np.cumsum(hat, axis=0) / n])
    cum = (cum[1:] + cum[:-1]) / 2
    q = np.r_[C0[0], th[0], S0[-1], np.interp(kn, f[1:] - .5 / n, np.diff(th) * n)]
    ww = np.interp((kn[1:] + kn[:-1]) / 2, arclen(P) / arclen(P)[-1], w)
    G = np.diff(np.eye(K), axis=0) * (ww ** 1.5 * S0[-1] ** -1.5 * (K - 1) ** .5)[:, None]
    wt = 1 / w
    wt[list(pins)] *= 30

    def curve(q):
        t = q[2] + cum @ q[4:]
        return np.r_[[q[:2]], q[:2] + np.cumsum(np.c_[np.cos(t), np.sin(t)], axis=0) * q[3] / n], t

    def res(q):
        C, t = curve(q)
        _, Q, j = project(P, C)
        return C, t, Q, j

    def val(q, lam):
        C, t, Q, j = res(q)
        e = ((np.linalg.norm(P - Q, axis=1) * wt)[1:-1] ** 2).sum()
        return e + 900 * (((C[[0, -1]] - P[[0, -1]]) / w[[0, -1], None]) ** 2).sum() + lam * ((G @ q[4:]) ** 2).sum()

    def opt(q, lam, it=80):
        mu, v = 1e-4, val(q, lam)
        for _ in range(it):
            C, t, Q, j = res(q)
            T = np.c_[np.cos(t), np.sin(t)]
            N = np.c_[-T[:, 1], T[:, 0]]
            X = np.zeros((2, n + 1, K + 4))
            X[0, :, 0] = X[1, :, 1] = 1
            rel = C - C[0]
            X[0, :, 2], X[1, :, 2] = -rel[:, 1], rel[:, 0]
            X[:, :, 3] = rel.T / q[3]
            for c in (0, 1):
                X[c, 1:, 4:] = np.cumsum(N[:, c, None] * cum, axis=0) * q[3] / n
            i = np.clip(j.astype(int), 0, n - 1)
            u = (j - i)[:, None]
            nn = N[i]
            J = sum((nn[:, c, None] * ((1 - u) * X[c, i] + u * X[c, i + 1]) for c in (0, 1)), 0.)
            r = ((P - Q) * nn).sum(1) * wt
            rows, rhs = [(J * wt[:, None])[1:-1], np.pad(G, ((0, 0), (4, 0))) * lam ** .5], [r[1:-1], -(G @ q[4:]) * lam ** .5]
            for e, k in ((0, 0), (-1, n)):
                for c in (0, 1):
                    rows.append(X[c, k][None] * 30 / w[e])
                    rhs.append([(P[e, c] - C[k, c]) * 30 / w[e]])
            A, b = np.vstack(rows), np.concatenate(rhs)
            H, g = A.T @ A, A.T @ b
            for _ in range(8):
                q2 = q + np.linalg.solve(H + np.diag(mu * np.diag(H) + 1e-9), g)
                v2 = val(q2, lam)
                if np.isfinite(v2) and v2 < v and q2[3] > 0:
                    break
                mu *= 8
            else:
                break
            dv, q, v, mu = v - v2, q2, v2, max(mu / 10, 1e-12)
            if dv < 1e-7 * max(v, 1e-10):
                break
        return q

    def snap(q):                      # 残った端のずれを、回転・拡大・移動だけで合わせる（円弧は円弧のまま）
        z = curve(q)[0] @ [1, 1j]
        e = P[[0, -1]] @ [1, 1j]
        if abs(z[-1] - z[0]) < 1e-3 * S0[-1]:
            return curve(q)[0]
        z = e[0] + (z - z[0]) * (e[1] - e[0]) / (z[-1] - z[0])
        return np.c_[z.real, z.imag]

    def err(q):
        return (project(P, snap(q))[0] / w).max()
    best, lo, hi = None, None, None
    for m in np.arange(-7, 4.1, 1):
        q = opt(q, 10.0 ** m)
        if err(q) > tol:
            hi = m
            if best is not None:
                break
        else:
            best, lo = q, m
    if best is None:
        return C0
    if hi is not None and hi > lo:
        for _ in range(6):
            m = (lo + hi) / 2
            q = opt(best, 10.0 ** m)
            if err(q) > tol:
                hi = m
            else:
                best, lo = q, m
    C = snap(best)
    C[0], C[-1] = P[0], P[-1]
    return C


def fit_curve(P, w, tol, pins=(), corners=()):
    """離れ/幅 ≦ tol の中で、曲率の変わり方が最も小さい線。角で切って 1 本ずつ当てはめる"""
    cut = [0, *sorted(c for c in corners if 0 < c < len(P) - 1), len(P) - 1]
    out = [P[:1]]
    for a, b in zip(cut, cut[1:]):
        pp = [k - a for k in pins if a < k < b]
        out.append(_piece(P[a:b + 1], w[a:b + 1], tol, pp)[1:])
    return np.vstack(out)


def _lm(f, p, it=60):
    if not len(p):
        return p
    r = f(p)
    c, mu = r @ r, 1e-2
    for _ in range(it):
        H = np.empty((len(r), len(p)))
        for j in range(len(p)):
            q = p.copy()
            q[j] += 1e-5
            H[:, j] = (f(q) - r) / 1e-5
        A, g, ok = H.T @ H, H.T @ r, False
        for _ in range(12):
            q = p - np.linalg.solve(A + mu * np.diag(np.diag(A) + 1e-9), g)
            rq = f(q)
            cq = rq @ rq
            if np.isfinite(cq) and cq < c:
                ok = True
                break
            mu *= 4
        if not ok:
            break
        dc = c - cq
        p, r, c, mu = q, rq, cq, max(mu / 5, 1e-9)
        if dc < 1e-9 * max(c, 1e-9):
            break
    return p


def _tangent(C, m):
    _, _, j = project(m, C)
    d = np.gradient(C, axis=0)
    t = np.c_[np.interp(j, np.arange(len(C)), d[:, 0]), np.interp(j, np.arange(len(C)), d[:, 1])]
    return t / np.linalg.norm(t, axis=1)[:, None]


def rung_angles(a, b, C):
    """分割線が、中心の線の直角から何度ずれているか"""
    c = b - a
    t = _tangent(C, (a + b) / 2)
    return np.degrees(np.arcsin(np.clip(np.abs((t * c).sum(1)) / np.linalg.norm(c, axis=1), 0, 1)))


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def crossings(segs):
    """端を共有しない線分どうしが交わる組の数"""
    A, B = segs[:, 0], segs[:, 1]
    d = B - A
    p = _cross(d[:, None], A[None] - A[:, None])
    q = _cross(d[:, None], B[None] - A[:, None])
    e = 1e-9 * np.abs(d).max() ** 2
    s = (p * q < 0) & (np.abs(p) > e) & (np.abs(q) > e)
    return int(np.triu(s & s.T, 1).sum())


def flips(a, b):
    """四角形の 4 つの隅のうち、帯の向きと逆に曲がる隅がある面の数"""
    q = np.stack([a[:-1], b[:-1], b[1:], a[1:]], 1)
    e = np.roll(q, -1, 1) - q
    c = _cross(e, np.roll(e, -1, 1))
    sgn = np.sign(np.median(np.sign(c.sum(1))) or 1)
    return int(((c * sgn) <= 0).any(1).sum())


def band_segments(a, b, tip):
    o = np.r_[a, tip, b[::-1]]
    return np.r_[np.stack([o[:-1], o[1:]], 1), np.stack([a, b], 1)]


def _bend(C, skip):
    """線の上の曲がり具合（角の所は隣の値で埋める）"""
    d = np.diff(C, axis=0)
    l = np.linalg.norm(d, axis=1)
    t = np.arctan2(d[:, 1], d[:, 0])
    k = np.abs((np.diff(t) + np.pi) % (2 * np.pi) - np.pi) / ((l[1:] + l[:-1]) / 2)
    k = np.r_[k[0], k, k[-1]]
    i = np.arange(len(k))
    bad = np.zeros(len(k), bool)
    for c in skip:
        bad |= np.abs(i - c) <= 2
    return np.interp(i, i[~bad], k[~bad]) if bad.any() and not bad.all() else k


def _need(s, inv, hmax, grade=.6):
    """1 区間の長さ h（曲がりから）を、上限と、隣どうしの差の上限で均した 1/h"""
    if not np.isfinite(inv).all() or not np.isfinite(s).all():
        raise ObiError("曲がり具合を計算できませんでした（重なった点がないか見てください）")
    h = np.clip(1 / np.maximum(inv, 1e-9), hmax * 1e-3, hmax)
    ds = np.diff(s)
    for i in range(1, len(h)):
        h[i] = min(h[i], h[i - 1] + grade * ds[i - 1])
    for i in range(len(h) - 2, -1, -1):
        h[i] = min(h[i], h[i + 1] + grade * ds[i])
    return 1 / h


def _sag(C, s, u):
    """点 u で折れ線にしたときの、曲線との隙間（区間ごと）"""
    q = np.linspace(0, 1, 13)[1:-1]
    X = at(C, s, (u[:-1, None] + q * np.diff(u)[:, None]).ravel()).reshape(len(u) - 1, len(q), 2)
    A = at(C, s, u)
    d = np.diff(A, axis=0)
    l = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    return np.abs(_cross(d[:, None] / l[:, None, None], X - A[:-1, None])).max(1)


def _share(I, total):
    m = np.ones(len(I), int)
    while m.sum() < total:
        m[np.argmax(I / m)] += 1
    return m


def _quantile(x, I, m):
    """累積 I を m 等分する x"""
    return np.interp(np.linspace(I[0], I[-1], m + 1), I, x)


def redivide(cl, cr, ce, sl, sr, u, v, kl, kr, w0, anchors, count, gap, max_len, min_gap):
    """曲がりに合わせて分割線を置き直す。anchors の線は残す。count=None なら数も決める"""
    N = len(u)
    # 番号ごとに等分する。別々に作って混ぜると、差 1e-15 の点が残って傾きが爆発する
    q = np.r_[(np.arange(N - 1)[:, None] + np.arange(48) / 48).ravel(), N - 1]
    ix = np.arange(N)
    U, V, W = np.interp(q, ix, u), np.interp(q, ix, v), np.interp(q, ix, w0)
    s = arclen((at(cl, sl, U) + at(cr, sr, V)) / 2)
    ds = np.maximum(np.gradient(s, q), 1e-9)
    inv = np.maximum(np.sqrt(np.interp(U, sl, kl) / (8 * gap * W)) * np.gradient(U, q),
                     np.sqrt(np.interp(V, sr, kr) / (8 * gap * W)) * np.gradient(V, q)) / ds
    d = _need(s, inv, max_len * W)
    cum = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2 * np.diff(s))]
    A = sorted({0, N - 1, *anchors})
    cut = np.searchsorted(q, A)
    I = np.diff(cum[cut])
    boost = np.ones(len(I))
    for _ in range(14):
        if count is None:
            m = np.maximum(1, np.ceil(I * boost - 1e-3))
            check_count(m)
            m = m.astype(int)
            if m.sum() < 2:
                m[0] = 2
        else:
            m = _share(I, max(count - 1, len(I)))
        qq, pin = [np.zeros(1)], [0]
        for k in range(len(I)):
            a, b = cut[k], cut[k + 1] + 1
            qq.append(_quantile(q[a:b], cum[a:b], m[k])[1:])
            pin.append(pin[-1] + m[k])
        qq = np.concatenate(qq)
        u2, v2 = np.interp(qq, ix, u), np.interp(qq, ix, v)
        u2[pin], v2[pin] = u[A], v[A]
        u2, v2 = _square(cl, cr, ce, sl, sr, u2, v2, pin, min_gap)
        w = np.interp((qq[1:] + qq[:-1]) / 2, ix, w0)
        e = np.maximum(_sag(cl, sl, u2), _sag(cr, sr, v2)) / w
        over = np.array([e[pin[k]:pin[k + 1]].max() > gap * 1.001 for k in range(len(I))])
        if count is not None or not over.any():
            break
        boost[over] = np.maximum(boost[over] * 1.06, (m[over] + .5) / np.maximum(I[over], 1e-9))
    return u2, v2, dict(zip(A, pin)), float(e.max())


def _square(cl, cr, ce, sl, sr, u0, v0, pin, min_gap):
    """左右の点を逆向きに滑らせて、中心の線に直角にする（線ごとに別々に解く）"""
    free = np.ones(len(u0), bool)
    free[pin] = False
    lim = .45 * np.minimum(np.r_[np.diff(u0), 1e9], np.r_[1e9, np.diff(u0)]) / 1
    W = np.linalg.norm(at(cl, sl, u0) - at(cr, sr, v0), axis=1)

    def ang(x):
        a, b = at(cl, sl, u0 + x), at(cr, sr, v0 - x)
        c = b - a
        return (_tangent(ce, (a + b) / 2) * c).sum(1) / (np.linalg.norm(c, axis=1) + 1e-12)
    x = np.zeros(len(u0))
    h = 1e-4 * W
    for _ in range(25):
        f = ang(x)
        g = (ang(x + h) - f) / h
        st = np.where(np.abs(g) > 1e-6, -f / np.where(g == 0, 1, g), 0)
        x = np.where(free, x + np.clip(st, -.2 * W, .2 * W), 0)
        x = np.clip(x, -W, W)
    gu, gv = np.diff(u0), np.diff(v0)
    for _ in range(60):
        bad = (np.diff(u0 + x) < min_gap * gu) | (np.diff(v0 - x) < min_gap * gv)
        if not bad.any():
            break
        t = np.r_[bad, False] | np.r_[False, bad]
        x[t] *= .85
    else:
        x[:] = 0
    return u0 + x, v0 - x


def tidy(L, R, tip=None, tol=0.03, corner_deg=30.0, keep_corners=True,
         marks=None, min_gap=0.35, center_tol=0.05, skip_even=False,
         mode='KEEP', gap=0.015, max_len=3.0, anchors=(), slide=()):
    """marks: L, tip, R の逆順 と並べた印（0 なし / 1 角 / 2 角にしない / 3 動かさない）"""
    """mode: KEEP 元の分割のまま / REDIST 数はそのまま配り直す / ADAPT 曲がりに合わせて増減
    gap: 曲線と直線の辺との隙間の上限（幅に対して）。anchors: 必ず残す分割線の番号。
    slide: 固定の印があっても、分割線としては動かしてよい点（P の番号）"""
    L, R = np.asarray(L, float), np.asarray(R, float)
    tip = np.zeros((0, 2)) if tip is None else np.asarray(tip, float).reshape(-1, 2)
    N, nt = len(L), len(tip)
    if N < 3:
        raise ObiError("分割線が 3 本以上いります")
    org = (L.mean(0) + R.mean(0)) / 2
    unit = np.linalg.norm(L - R, axis=1).mean()
    if unit <= 0:
        raise ObiError("幅が 0 の帯です")
    L, R, tip = (L - org) / unit, (R - org) / unit, (tip - org) / unit
    w0 = np.maximum(np.linalg.norm(L - R, axis=1), 0.05)
    check_count(np.array([N, nt]))
    P = np.r_[L, tip, R[::-1]]
    if (np.linalg.norm(np.diff(P, axis=0), axis=1) < 1e-7).any():
        raise ObiError("重なっている点があります（距離でマージしてください）")
    w = np.r_[w0, np.full(nt, w0[-1]), w0[::-1]]
    marks = np.zeros(len(P), int) if marks is None else np.asarray(marks, int)
    ta = turn_angles(P)
    if not nt:
        ta[[N - 1, N]] = 0
    if skip_even:                                # 隣と同じくらいの折れは、粗い曲線とみなす
        nb = np.maximum(np.r_[0, ta[:-1]], np.r_[ta[1:], 0])
        ta = np.where((ta < 60) & (ta < 1.5 * nb), 0, ta)
    corner = (((ta >= corner_deg - .01) & keep_corners) | (marks == 1)) & (marks != 2)
    corner[[0, -1]] = False
    if not nt:
        corner[[N - 1, N]] = False
    pinned = corner | (marks == 3)
    pinned[[0, N - 1, N + nt, -1]] = True        # 両端の分割線
    if nt:
        C = fit_curve(P, w, tol, np.where(pinned)[0], np.where(corner)[0])
        j = project(P[[N - 1, N + nt]], C)[2]
        jl, jr = int(round(j[0])), int(round(j[1]))
        cl, cr = np.r_[C[:jl], [P[N - 1]]], np.r_[[P[N + nt]], C[jr + 1:]][::-1]
        tip_c = C[jl:jr + 1]
    else:
        def one(sl):
            return fit_curve(P[sl], w[sl], tol, np.where(pinned[sl])[0], np.where(corner[sl])[0])
        cl, cr = one(slice(0, N)), one(slice(N, 2 * N))[::-1]
        tip_c = np.zeros((0, 2))
    ce = fit_curve((L + R) / 2, w0, center_tol)
    sl, sr = arclen(cl), arclen(cr)

    def param(X, c, s):
        u = np.interp(project(X, c)[2], np.arange(len(c)), s)
        u[0], u[-1] = 0, s[-1]
        return u
    u0, v0 = param(L, cl, sl), param(R, cr, sr)
    if (np.diff(u0) <= 0).any() or (np.diff(v0) <= 0).any():
        raise ObiError("輪郭が折り返していて、点の順を決められません（離れの上限を小さくしてください）")
    pl, pr = pinned[:N], pinned[N + nt:][::-1]
    fu, fv = ~pl, ~pr
    nu = int(fu.sum())
    gu, gv = np.diff(u0), np.diff(v0)

    def un(p):
        u, v = u0.copy(), v0.copy()
        u[fu] += p[:nu]
        v[fv] += p[nu:]
        return u, v

    def f(p):
        u, v = un(p)
        a, b = at(cl, sl, u), at(cr, sr, v)
        c = b - a
        ang = (_tangent(ce, (a + b) / 2) * c).sum(1) / (np.linalg.norm(c, axis=1) + 1e-12)
        return np.r_[ang[1:-1], .02 * (u - u0) / w0, .02 * (v - v0) / w0,
                     3 * np.maximum(0, min_gap - np.diff(u) / gu),
                     3 * np.maximum(0, min_gap - np.diff(v) / gv)]
    p = _lm(f, np.zeros(nu + int(fv.sum())))
    shrink = 1.0
    f0, x0 = flips(L, R), crossings(band_segments(L, R, tip))

    if nt:
        nj = project(tip, tip_c)[1]
        tn0 = np.where(pinned[N:N + nt][:, None], tip, nj)
    else:
        tn0 = tip
    for shrink in (1, .75, .5, .25, .1, 0):      # 裏返り・交差が増えるなら、滑らせる量を戻す
        u, v = un(p * shrink)
        a, b = at(cl, sl, u), at(cr, sr, v)
        a[pl], b[pr] = L[pl], R[pr]
        fl, cx = flips(a, b), crossings(band_segments(a, b, tn0))
        if fl <= f0 and cx <= x0:
            break
    else:
        raise ObiError("整えると面が裏返るか交わります（離れの上限を小さくしてください）")
    ub, vb, ang_w = u, v, w0
    tn, tS0 = tn0, arclen(np.r_[L[-1:], tip, R[-1:]])
    tS = tS0[1:-1]
    keep, tkeep = {i: i for i in range(N)}, {i: i for i in range(nt)}

    def skips(X, c):
        return project(X, c)[2].round() if len(X) else ()
    cL, cR = corner[:N], corner[N + nt:][::-1]
    kl, kr = _bend(cl, skips(L[cL], cl)), _bend(cr, skips(R[cR], cr))
    wm = (w0[1:] + w0[:-1]) / 2
    sag = float((np.maximum(_sag(cl, sl, u), _sag(cr, sr, v)) / wm).max())
    if nt:
        st = arclen(tip_c)
        ut = np.r_[0, np.interp(project(tip, tip_c)[2], np.arange(len(tip_c)), st), st[-1]]
        sag = max(sag, float(_sag(tip_c, st, ut).max() / w0[-1]))
    if mode != 'KEEP':
        sl_ok = np.isin(np.arange(len(P)), list(slide))
        pa = pinned & ~sl_ok
        A = {int(i) for i in np.where(pa[:N] | pa[N + nt:][::-1])[0]} | {int(i) for i in anchors}
        u, v, keep, sag = redivide(cl, cr, ce, sl, sr, u, v, kl, kr, w0, A,
                                   N if mode == 'REDIST' else None, gap, max_len, min_gap)
        a, b = at(cl, sl, u), at(cr, sr, v)
        for i, j in keep.items():
            if pl[i]:
                a[j] = L[i]
            if pr[i]:
                b[j] = R[i]
        if nt:
            kt = _bend(tip_c, skips(tip[corner[N:N + nt]], tip_c))
            d = _need(st, np.sqrt(kt / (8 * gap * w0[-1])), np.full(len(st), max_len * w0[-1]))
            cum = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2 * np.diff(st))]
            TA = [0, *(int(i) + 1 for i in np.where(pa[N:N + nt])[0]), nt + 1]
            at_ = np.interp(ut[TA], st, cum)
            I = np.diff(at_)
            boost = np.ones(len(I))
            for _ in range(14):
                m = np.maximum(1, np.ceil(I * boost - 1e-3))
                check_count(m)
                m = _share(I, nt + 1) if mode == 'REDIST' else m.astype(int)
                if m.sum() < 2:
                    m[0] = 2
                elif m.sum() == 3:             # 四角形になると、先端でなく帯の続きと見分けられない
                    m[np.argmax(I)] += 1
                x = np.concatenate([[0]] + [np.interp(np.linspace(at_[k], at_[k + 1], m[k] + 1), cum, st)[1:]
                                            for k in range(len(I))])
                pin = np.r_[0, np.cumsum(m)]
                x[pin] = ut[TA]
                e = _sag(tip_c, st, x) / w0[-1]
                over = np.array([e[pin[k]:pin[k + 1]].max() > gap * 1.001 for k in range(len(I))])
                if mode == 'REDIST' or not over.any():
                    break
                boost[over] = np.maximum(boost[over] * 1.06, (m[over] + .5) / np.maximum(I[over], 1e-9))
            sag = max(sag, float(e.max()))
            tn = at(tip_c, st, x)[1:-1]
            tkeep = {i - 1: int(j) - 1 for i, j in zip(TA[1:-1], pin[1:-1])}
            for i, j in tkeep.items():
                tn[j] = tip[i]
            tS = np.interp(x[1:-1], ut, tS0)
        fl, cx = flips(a, b), crossings(band_segments(a, b, tn))
        if fl > f0 or cx > x0:
            raise ObiError("分割を置き直すと面が裏返るか交わります（分割を「元のまま」にしてください）")
        ang_w = np.interp(u, ub, w0)
    dl, dr = project(L, cl)[0], project(R, cr)[0]
    dt = project(tip, tip_c)[0] if nt else np.zeros(0)
    dist = np.r_[dl, dt, dr[::-1]]
    ang0, ang = rung_angles(L, R, ce), rung_angles(a, b, ce)

    def back(X):
        return X * unit + org
    curves = [back(np.r_[cl, tip_c[1:-1], cr[::-1]])] if nt else [back(cl), back(cr)]
    # 高さを移すための、新しい点の「元の輪郭の弧長」
    Su, Sv = arclen(L), arclen(R)
    return SimpleNamespace(
        L=back(a), R=back(b), tip=back(tn), curves=curves, center=back(ce), corner=corner,
        sL=np.interp(u, u0, Su) * unit, sR=np.interp(v, v0, Sv) * unit, sT=tS * unit,
        keep=keep, tkeep=tkeep, mode=mode, sag=sag, gap_ok=bool(sag <= gap * 1.01), pinned=pinned, width=ang_w * unit,
        dev=float(dist.max() * unit), dev_ratio=float((dist / w).max()),
        ang_before=ang0, ang=ang, over5=int((ang[1:-1] > 5).sum()),
        max_before=float(ang0[1:-1].max()), max_after=float(ang[1:-1].max()),
        flips=fl, crossings=cx, shrink=shrink, tol_ok=bool((dist / w).max() <= tol * 1.01))
