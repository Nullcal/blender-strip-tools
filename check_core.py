"""計算だけの確かめ（Blender 付属の python で走らせる）。形ごとの数値を出し、図の元を --out に書く。"""
import sys, json, time, pathlib
import numpy as np
H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H / "addon"))
import core


def from_center(C, w, skew=None):
    d = np.gradient(C, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]
    n = np.c_[-d[:, 1], d[:, 0]]; k = np.zeros(len(C)) if skew is None else skew
    t = d * (w / 2 * np.tan(np.radians(k)))[:, None]; h = n * (w / 2)[:, None]
    return C + h + t, C - h - t


def shapes():
    u = np.linspace(0, 1, 13); th = np.radians(150) * u; sk = 18 * np.sin(np.arange(13) * 2.3); sk[[0, -1]] = 0
    one = np.ones(13); rng = np.random.default_rng(1)
    arc = np.c_[10 * np.cos(th), 10 * np.sin(th)]; s = np.c_[u * 20, 4 * np.sin(u * 2 * np.pi)]
    # 円弧は、点を同心円の上に置いたまま分割線だけ斜めにする
    ph = np.radians(sk * .25)
    L, R = np.c_[9 * np.cos(th + ph), 9 * np.sin(th + ph)], np.c_[11 * np.cos(th - ph), 11 * np.sin(th - ph)]
    yield "円弧", L, R, None
    yield "S字", *from_center(s, 1.6 * one, sk), None
    L, R = from_center(s, 1.6 * one, sk); yield "S字（点に乱れ）", L + rng.normal(0, .02, L.shape), R + rng.normal(0, .02, R.shape), None
    yield "先細り", *from_center(s, 2.2 - 1.9 * u, sk), None
    yield "くびれ", *from_center(np.c_[u * 20, u * 0], 3 - 2 * np.exp(-((u - .5) / .15) ** 2), sk * .6), None
    L, R = from_center(arc, 2 - u, sk); a, b = L[-1], R[-1]; c, r = (a + b) / 2, (a - b) / 2
    q = np.array([-r[1], r[0]]); q = q if q @ (arc[-1] - arc[-2]) > 0 else -q
    g = np.radians(np.arange(30, 180, 30)); yield "先端の多角形", L, R, np.array([c + r * np.cos(x) + q * np.sin(x) for x in g])
    yield "先端が三角", L, R, np.array([c + q * 1.2])
    d = json.load(open(H / "check_band.json")); yield "折れと巻き", *[np.array(d[k], float) for k in "LR"], np.array(d["tip"], float)[::-1]


if __name__ == "__main__":
    out = {}
    for nm, L, R, tip in shapes():
        t = time.time(); r = core.tidy(L, R, tip); t = time.time() - t
        r2 = core.tidy(r.L, r.R, r.tip)
        wd = np.linalg.norm(L - R, axis=1).mean(); ch = max(np.abs(r2.L - r.L).max(), np.abs(r2.R - r.R).max()) / wd * 100
        m = max(np.linalg.norm(r.L - L, axis=1).max(), np.linalg.norm(r.R - R, axis=1).max()) / wd * 100
        x = f"角度 {r.max_before:.1f}→{r.max_after:.2f}° 5°超 {r.over5} 離れ {r.dev_ratio*100:.2f}% 動き {m:.0f}% 角 {int(r.corner.sum())} 裏 {r.flips} 交 {r.crossings} 戻し {r.shrink} 2回目の変化 {ch:.1f}% {t:.1f}s"
        if nm == "円弧": x += f" 半径の誤差 {max(abs(np.linalg.norm(r.L,axis=1)-9).max(),abs(np.linalg.norm(r.R,axis=1)-11).max())/wd*100:.2f}%"
        print(nm, x)
        e = core.tidy(L, R, tip, skip_even=True); print("    まわりと同じ曲がりは角にしない：角", int(e.corner.sum()), f"角度 {e.max_after:.2f}° 離れ {e.dev_ratio*100:.2f}% 裏 {e.flips} 交 {e.crossings}")
        out[nm] = dict(old=[X.tolist() for X in (L, R, tip if tip is not None else np.zeros((0, 2)))], new=[X.tolist() for X in (r.L, r.R, r.tip)], curves=[c.tolist() for c in r.curves], center=r.center.tolist(), before=r.max_before, after=r.max_after, dev=r.dev_ratio * 100, ch=ch, corner=r.corner.tolist())
    # 乱れた点・極端な設定で、数が暴れないこと
    rng, worst, no, cnt = np.random.default_rng(3), 0, {}, 0
    for nm, L, R, tip in shapes():
        wd = np.linalg.norm(L - R, axis=1).mean(); r = core.tidy(L, R, tip, mode="ADAPT")
        for k in range(24):
            a, b = r.L + rng.normal(0, .03 * wd, r.L.shape), r.R + rng.normal(0, .03 * wd, r.R.shape)
            if k < 12:
                a, b = r.L.copy(), r.R.copy(); (a if k % 2 else b)[(k * 7) % len(a), k % 2] += .1 * wd
            try: worst = max(worst, len(core.tidy(a, b, r.tip, mode="ADAPT").L) / len(r.L))
            except core.ObiError as e: no[str(e)] = no.get(str(e), 0) + 1
            cnt += 1
        for g in (.02, .002, 1e-6, 1e-12, 10):
            for ml in (1e-3, 3, 1000):
                try: assert len(core.tidy(L, R, tip, mode="ADAPT", gap=g, max_len=ml).L) <= core.MAX_POINTS + 1
                except core.ObiError as e: no[str(e)] = no.get(str(e), 0) + 1
                cnt += 1
    print("暴れの確かめ", cnt, "通り  乱した後の本数の増え 最大", round(worst, 2), "倍  断った理由", no)
    if len(sys.argv) > 1: json.dump(out, open(sys.argv[1], "w"))
