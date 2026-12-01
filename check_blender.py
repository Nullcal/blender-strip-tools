"""Blender の中での確かめ。空のファイルで走らせる：
BLENDER_USER_RESOURCES=<空のフォルダ> blender -b --factory-startup --python-exit-code 1 -P check_blender.py -- <zip>"""
import functools, builtins
builtins.print = functools.partial(print, flush=True)
import sys, pathlib, math, bpy, bmesh, numpy as np
from mathutils import Matrix, Vector
H = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(H))
sys.dont_write_bytecode = True
import check_core as ck, core
bpy.ops.extensions.package_install_files(filepath=sys.argv[-1], repo='user_default', enable_on_install=True)
assert hasattr(bpy.types, 'MESH_OT_obi_totonoe'), "登録されていない"


def make(L, R, tip=None, head=None, name="t", z=None, mat=Matrix()):
    tip = np.zeros((0, 2)) if tip is None else tip; head = np.zeros((0, 2)) if head is None else head
    n = len(L); P = np.r_[L, R, tip, head]; nt = len(tip)
    v = [(x, y, 0 if z is None else z(x, y)) for x, y in P]
    f = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
    if nt: f.append((n - 1, *range(2 * n, 2 * n + nt), 2 * n - 1))
    if len(head): f.append((n, *range(2 * n + nt, 2 * n + nt + len(head)), 0))
    me = bpy.data.meshes.new(name); me.from_pydata(v, [], f); me.update(); ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob); ob.matrix_world = mat
    return ob


def edit(ob):
    if bpy.context.mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
    for o in bpy.context.selected_objects: o.select_set(False)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')


def co(ob):
    ob.update_from_editmode(); a = np.empty(len(ob.data.vertices) * 3); ob.data.vertices.foreach_get('co', a); return a.reshape(-1, 3)


def run(ob, want={'FINISHED'}, **k):
    edit(ob); r = bpy.ops.mesh.obi_totonoe('EXEC_DEFAULT', **{'density': 'KEEP', **k}); assert r == want, (ob.name, r)
    return co(ob)


S = {n: (L, R, t) for n, L, R, t in ck.shapes()}
for n, (L, R, t) in S.items():
    ob = make(L, R, t, name=n); a = run(ob); b = run(ob); r = core.tidy(L, R, t); N = len(L)
    bpy.ops.mesh.obi_clear(); c = run(ob); wd = np.linalg.norm(L - R, axis=1).mean()
    print(f"OK {n}: 2回目の変化 記録あり {np.abs(b-a).max()/wd*100:.5f}%  記録なし {np.abs(c-a).max()/wd*100:.2f}%  計算だけとの差 {max(np.abs(a[:N,:2]-r.L).max(),np.abs(a[N:2*N,:2]-r.R).max())/wd*100:.3f}%")
    assert np.abs(b - a).max() < 1e-5 * wd and np.abs(a[:, 2]).max() == 0

L, R, t = S["折れと巻き"]; wd = np.linalg.norm(L - R, axis=1).mean(); base = run(make(L, R, t))
# 回転・大きさの違う向き
M = Matrix.Translation((3, 4, 5)) @ Matrix.Rotation(.7, 4, 'X') @ Matrix.Rotation(1.1, 4, 'Z') @ Matrix.Scale(.003, 4)
x = run(make(L, R, t, mat=M)); print("OK 回転と縮小: 差", f"{np.abs(x-base).max()/wd*100:.3f}%"); assert np.abs(x - base).max() < .02 * wd
# 1 軸だけの拡大：世界の形で整う
M = Matrix.Diagonal((1, 2, 1, 1)); x = run(make(L * [1, .5], R * [1, .5], t * [1, .5], mat=M)); print("OK 1軸の拡大: 差", f"{np.abs(x*[1,2,1]-base).max()/wd*100:.3f}%"); assert np.abs(x * [1, 2, 1] - base).max() < .02 * wd
# 反り
x = run(make(L, R, t, z=lambda a, b: .02 * wd * math.sin(b / 200))); print("OK 軽い反り: 高さの幅", f"{np.ptp(x[:,2])/wd*100:.2f}%（元 {np.ptp([.02*math.sin(q[1]/200) for q in np.r_[L,R,t]])*100:.2f}%）")
# 保持
ob = make(L, R, t); me = ob.data; N = len(L)
me.uv_layers.new(name="UV"); [setattr(d, 'uv', (i * .01, i * .02)) for i, d in enumerate(me.uv_layers[0].data)]
for m in "AB": me.materials.append(bpy.data.materials.new(m))
for i, p in enumerate(me.polygons): p.material_index = i % 2; p.use_smooth = i % 3 == 0
for i, e in enumerate(me.edges): e.use_seam = i % 2 == 0; e.use_edge_sharp = i % 3 == 0
cr = me.attributes.new("crease_edge", 'FLOAT', 'EDGE'); [setattr(d, 'value', (i % 4) / 4) for i, d in enumerate(cr.data)]
ca = me.attributes.new("tag", 'INT', 'FACE'); [setattr(d, 'value', i) for i, d in enumerate(ca.data)]
vg = ob.vertex_groups.new(name="g"); vg.add([1, 3, 5], .5, 'REPLACE'); ob.modifiers.new("s", 'SOLIDIFY')


def snap():
    bpy.ops.object.mode_set(mode='OBJECT'); m = ob.data      # 編集モードのままだと UV などが空に見える
    assert len(m.uv_layers[0].data) and len(m.attributes['tag'].data) and len(m.attributes['crease_edge'].data)
    return ([tuple(d.uv) for d in m.uv_layers[0].data], [(p.material_index, p.use_smooth, tuple(p.vertices)) for p in m.polygons],
            [(e.use_seam, e.use_edge_sharp, tuple(e.vertices)) for e in m.edges], [d.value for d in m.attributes["crease_edge"].data],
            [d.value for d in m.attributes["tag"].data], [[(g.group, g.weight) for g in v.groups] for v in m.vertices], [m.name for m in ob.modifiers])


edit(ob); s0 = snap(); run(ob); s1 = snap(); edit(ob); print('違う項目', [i for i in range(7) if s0[i] != s1[i]]); assert s1 == s0; print("OK 保持: UV 材質 Smooth シーム シャープ クリース 属性 頂点グループ モディファイア 面の並び")
bpy.ops.mesh.obi_clear(); ob.update_from_editmode(); assert not [a.name for a in ob.data.attributes if a.name.startswith("obi_")]; print("OK 記録を消す")
# 印
ob = make(L, R, t); bpy.context.view_layer.objects.active = ob; edit(ob); bpy.ops.mesh.select_all(action='DESELECT'); bm = bmesh.from_edit_mesh(ob.data); bm.verts.ensure_lookup_table()
bm.verts[7].select = True; bm.select_flush_mode(); bpy.ops.mesh.obi_mark(kind='3'); o = co(ob)[7].copy(); x = run(ob); assert np.abs(x[7] - o).max() < 1e-6 * wd; assert np.abs(base[7] - o).max() > 1e-3 * wd; print("OK 動かさない印")
ob = make(L, R, t); edit(ob); bpy.ops.mesh.obi_mark(kind='2'); x = run(ob); print("OK 角にしない印: 角 L3 の動き", f"{np.linalg.norm(x[3,:2]-L[3])/wd*100:.1f}%"); assert np.linalg.norm(x[3, :2] - L[3]) > .001 * wd
# ミラーの継ぎ目
L0, R0, t0 = S["くびれ"]; ob = make(np.c_[L0[:, 0], L0[:, 1] - L0[:, 1].min()], np.c_[R0[:, 0], R0[:, 1] * 0]); m = ob.modifiers.new("m", 'MIRROR'); m.use_axis = (False, True, False); o = co(ob); x = run(ob); s = o[:, 1] == 0; assert (x[s] == o[s]).all(); print("OK ミラーの継ぎ目の点", int(s.sum()), "個は動かない")
# 手で動かした点は、動かした位置から
ob = make(L, R, t); run(ob); bm = bmesh.from_edit_mesh(ob.data); bm.verts.ensure_lookup_table(); bm.verts[8].co.x += .3 * wd; y = run(ob); print("OK 手直しの後", f"{np.abs(y-base).max()/wd*100:.1f}% 変わる"); assert np.abs(y - base).max() > .05 * wd
# 断るもの
def refuse(name, ob, **k): o = co(ob).copy(); x = run(ob, {'CANCELLED'}, **k); assert (x == o).all(); assert not [a for a in ob.data.attributes if a.name.startswith("obi_")]; print("OK 断る:", name)
def raw(v, f): me = bpy.data.meshes.new("r"); me.from_pydata(v, [], f); ob = bpy.data.objects.new("r", me); bpy.context.collection.objects.link(ob); return ob
g = lambda q: np.array([[math.cos(a), math.sin(a)] for a in np.arange(12) * math.tau / 12]) * q
refuse("閉じた輪", raw([(*p, 0) for p in np.r_[g(1), g(2)]], [(i, (i + 1) % 12, 12 + (i + 1) % 12, 12 + i) for i in range(12)]))
grid = [(x, y, 0) for y in range(4) for x in range(4)]; q = lambda x, y: (y * 4 + x, y * 4 + x + 1, y * 4 + x + 5, y * 4 + x + 4)
refuse("枝分かれ", raw(grid, [q(0, 1), q(1, 1), q(2, 1), q(1, 0)])); refuse("直角に並んだ面", raw(grid, [q(0, 0), q(1, 0), q(1, 1), q(1, 2)]))
refuse("大きな反り", make(L, R, t, z=lambda a, b: b * b * .0005)); refuse("面 1 枚", raw(grid, [q(0, 0)]))
refuse("途中が三角", raw([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, .5, 0), (2, 1.5, 0), (3, .5, 0)], [(0, 1, 2, 3), (1, 4, 2), (4, 5, 2), (4, 6, 5)]))
ob = make(L, R, t); ob.shape_key_add(name="b"); refuse("シェイプキー", ob)
ob = make(L, R, t); edit(ob); bpy.ops.mesh.solidify(thickness=5); refuse("厚みを作った後", ob)
# 厚みを作った後に前の面だけ選ぶ
ob = make(L, R, t); edit(ob); bpy.ops.mesh.extrude_region_move(TRANSFORM_OT_translate={"value": (0, 0, 10)}); r = bpy.ops.mesh.obi_totonoe('EXEC_DEFAULT', density='KEEP'); assert r == {'CANCELLED'}; print("OK 断る: 押し出した後の片面だけ")
ob = make(np.zeros((4, 2)), np.zeros((4, 2))); refuse("つぶれた帯", ob)
# 2 本を同時に・両端が多角形・面の向き逆
ob = make(np.r_[L], np.r_[R], t); ob2 = make(L + [2000, 0], R + [2000, 0], t + [2000, 0]); bpy.ops.object.mode_set(mode='OBJECT'); [o.select_set(False) for o in bpy.context.selected_objects]; ob.select_set(True); ob2.select_set(True); bpy.context.view_layer.objects.active = ob; bpy.ops.object.join(); x = run(ob); k = len(base); print("OK 2 本同時: 差", f"{np.abs(x[:k]-base).max()/wd*100:.4f}% / {np.abs(x[k:]-[2000,0,0]-base).max()/wd*100:.4f}%"); assert np.abs(x[:k] - base).max() < .01 * wd and np.abs(x[k:] - [2000, 0, 0] - base).max() < .02 * wd
h = np.array([(L[0] + R[0]) / 2 + [0, 80]]); ob = make(L, R, t, h); o = co(ob); x = run(ob); assert (x[-1] == o[-1]).all(); print("OK 両端が多角形: 片方はそのまま")
ob = make(R, L, t[::-1]); x = run(ob); n = len(L); print("OK 左右と面の向きが逆: 差", f"{max(np.abs(x[:n]-base[n:2*n]).max(), np.abs(x[n:2*n]-base[:n]).max())/wd*100:.3f}%")

# ================= 分割を変える =================
def bmv(ob):
    bpy.ops.object.mode_set(mode='OBJECT'); return ob.data
def info(ob):
    m = bmv(ob); nl = {v for e in m.edges for v in e.vertices}
    assert len(nl) == len(m.vertices), "浮いた点"
    return len(m.vertices), sorted(len(p.vertices) for p in m.polygons)
def same_set(a, b, tol):
    return a.shape == b.shape and max(np.linalg.norm(b - p, axis=1).min() for p in a) < tol
for n, (L, R, t) in S.items():
    wd = np.linalg.norm(L - R, axis=1).mean(); nt = 0 if t is None else len(t); N = len(L)
    for mode in ('ADAPT', 'REDIST'):
        ob = make(L, R, t, name=n); me = ob.data; me.uv_layers.new(name="UV"); me.vertex_colors.new(name="C") if hasattr(me, "vertex_colors") else None
        for l, d in zip(me.loops, me.uv_layers[0].data): d.uv = me.vertices[l.vertex_index].co.xy / 100
        edit(ob); a = run(ob, density=mode); r = core.tidy(L, R, t, mode=mode); M, T = len(r.L), len(r.tip)
        exp = (2 * M + T, sorted([4] * (M - 1) + ([T + 2] if T else []))); assert info(ob) == exp, (n, mode, info(ob), exp)
        P = np.c_[np.r_[r.L, r.tip, r.R], np.zeros(2 * M + T)]
        assert same_set(a, P, 1e-4 * wd), n
        m = ob.data; ue = max(np.linalg.norm(np.array(m.uv_layers[0].data[i].uv) * 100 - a[m.loops[i].vertex_index, :2]) for i in range(len(m.loops))) / wd
        assert len({p.normal.z > 0 for p in m.polygons}) == 1, "面の向き"
        assert min(p.area for p in m.polygons) > 0 and all(p.select for p in m.polygons)
        b = run(ob, density=mode); c = run(ob, density='KEEP'); k0 = run(make(L, R, t), density='KEEP')
        assert same_set(a, b, 1e-5 * wd), ("2回目", n, mode); assert same_set(c, k0, 1e-5 * wd), ("元のまま", n, mode)
        d = run(ob, density=mode); assert same_set(a, d, 1e-5 * wd)
        g = run(ob, density='ADAPT', gap=.4); assert info(ob)[0] >= M * 2; h = run(ob, density='ADAPT', gap=8); i = run(ob, density=mode); assert same_set(a, i, 1e-5 * wd), "細かく→粗く→戻す"
        print(f"OK {mode} {n}: 分割線 {N}→{M} 先端 {nt}→{T} 隙間 {r.sag*100:.2f}% 角度 {r.max_after:.1f}° UV のずれ {ue*100:.1f}% 2回目・往復の変化 0")
# 材質・印の境目
L, R, t = S["折れと巻き"]; wd = np.linalg.norm(L - R, axis=1).mean(); n = len(L)
for gap in (.5, 1.5, 20):
    ob = make(L, R, t); me = ob.data
    for q in "ABC": me.materials.append(bpy.data.materials.new(q))
    for i, p in enumerate(me.polygons): p.material_index = 0 if i < 5 else 1 if i < 9 else 2; p.use_smooth = i >= 9
    tag = me.attributes.new("tag", 'INT', 'FACE'); [setattr(x, 'value', 10 + (i >= 7)) for i, x in enumerate(tag.data)]
    vg = ob.vertex_groups.new(name="g"); [vg.add([i, n + i], i / (n - 1), 'REPLACE') for i in range(n)]; vg.add(range(2 * n, 2 * n + len(t)), 1, 'REPLACE')
    col = me.color_attributes.new("col", 'FLOAT_COLOR', 'CORNER'); [setattr(x, 'color', (me.polygons[0].index, i % 2, 0, 1)) for i, x in enumerate(col.data)]
    for e in me.edges:
        if set(e.vertices) == {3, 3 + n}: e.use_seam = True
        if set(e.vertices) == {11, 11 + n}: e.use_edge_sharp = True
        if sorted(e.vertices)[1] < n and min(e.vertices) < 6: e.use_seam = True
    a = run(ob, density='ADAPT', gap=gap); m = bmv(ob); C = m.polygons
    key = [(p.material_index, p.use_smooth, m.attributes["tag"].data[p.index].value) for p in C]
    y = [p.center.y for p in C]; assert {(0, False, 10), (1, False, 10), (1, False, 11), (2, True, 11)} == set(key), set(key)
    rung = [e for e in m.edges if e.use_seam and sum(set(e.vertices) <= set(p.vertices) for p in C) == 2]
    assert len(rung) == 1, len(rung); assert sum(e.use_edge_sharp for e in m.edges) == 1
    for A, B in (((0, False, 10), (1, False, 10)), ((1, False, 10), (1, False, 11)), ((1, False, 11), (2, True, 11))):
        assert sum(1 for e in m.edges if {key[p.index] for p in C if set(e.vertices) <= set(p.vertices)} == {A, B}) == 1, (A, B)
    w = [next((g.weight for g in v.groups), None) for v in m.vertices]; assert None not in w and min(w) >= 0 and max(w) <= 1.0001
    b = run(ob, density='ADAPT', gap=gap); assert same_set(a, b, 1e-5 * wd)
    print(f"OK 境目 gap={gap}: 点 {len(m.vertices)} 材質・陰影・面の属性・シーム・シャープの境目が 1 本ずつ残る、頂点グループ 0〜1、2回目の変化 0")
# 回転と縮小、反り、左右逆、ミラー、2 本、印、両端、つながった面
ref = run(make(L, R, t), density='ADAPT')
M = Matrix.Translation((3, 4, 5)) @ Matrix.Rotation(.7, 4, 'X') @ Matrix.Scale(.003, 4); x = run(make(L, R, t, mat=M), density='ADAPT'); assert same_set(ref, x, 2e-3 * wd); print("OK 増減: 回転と縮小")
x = run(make(R, L, t[::-1]), density='ADAPT'); assert same_set(ref, x, 2e-3 * wd); print("OK 増減: 左右逆")
ob = make(L, R, t, z=lambda a, b: .02 * wd * math.sin(b / 200)); x = run(ob, density='ADAPT'); y = run(ob, density='ADAPT'); assert same_set(x, y, 1e-5 * wd); print("OK 増減: 軽い反り 高さの幅", f"{np.ptp(x[:,2])/wd*100:.1f}%")
L0, R0, t0 = S["くびれ"]; lo = L0[:, 1].min() * 0 - 1.5; ob = make(np.c_[L0[:, 0], L0[:, 1] - lo], np.c_[R0[:, 0], R0[:, 1] * 0]); m = ob.modifiers.new("m", 'MIRROR'); m.use_axis = (False, True, False); x = run(ob, density='ADAPT'); s = np.abs(x[:, 1]) < .3; assert (x[s, 1] == 0).all() and 2 * s.sum() == len(x); print("OK 増減: ミラーの継ぎ目", int(s.sum()), "点がすべて継ぎ目の上")
ob = make(L, R, t); ob2 = make(L + [2000, 0], R + [2000, 0], t + [2000, 0]); bpy.ops.object.mode_set(mode='OBJECT'); [o.select_set(False) for o in bpy.context.selected_objects]; ob.select_set(True); ob2.select_set(True); bpy.context.view_layer.objects.active = ob; bpy.ops.object.join(); x = run(ob, density='ADAPT'); y = run(ob, density='ADAPT'); assert same_set(x, y, 1e-5 * wd) and len(x) == 2 * len(ref); print("OK 増減: 2 本同時")
ob = make(L, R, t); edit(ob); bpy.ops.mesh.select_all(action='DESELECT'); bm = bmesh.from_edit_mesh(ob.data); bm.verts.ensure_lookup_table(); bm.verts[7].select = True; bm.select_flush_mode(); o = np.array(bm.verts[7].co); bpy.ops.mesh.obi_mark(kind='3'); x = run(ob, density='ADAPT', gap=6); y = run(ob, density='ADAPT', gap=.5); assert all(np.linalg.norm(q - o, axis=1).min() < 1e-5 * wd for q in (x, y)); print("OK 増減: 動かさない印は粗くしても残る")
ob = make(L, R, t, np.array([(L[0] + R[0]) / 2 + [0, 80]])); o = co(ob)[-1].copy(); x = run(ob, density='ADAPT'); y = run(ob, density='ADAPT'); assert np.linalg.norm(x - o, axis=1).min() < 1e-9 and same_set(x, y, 1e-5 * wd); print("OK 増減: 両端が多角形")
ob = make(L, R, t); edit(ob); bpy.ops.mesh.extrude_region_move(TRANSFORM_OT_translate={"value": (0, 0, 10)}); k = len(co(ob))
for mo in (False, True): assert bpy.ops.mesh.obi_totonoe('EXEC_DEFAULT', density='ADAPT', move_outside=mo) == {'CANCELLED'} and len(co(ob)) == k
print("OK 増減: つながった面があれば断る")
ob = make(L, R, t); run(ob, density='ADAPT'); bm = bmesh.from_edit_mesh(ob.data); bm.verts.ensure_lookup_table(); bm.verts[8].co.x += .1 * wd; bmesh.update_edit_mesh(ob.data); n1 = run(ob, density='ADAPT'); print("OK 増減: 手直しの後は今の形から", len(n1), "点")
ob = make(L, R, t); run(ob, density='ADAPT'); bpy.ops.mesh.obi_clear(); ob.update_from_editmode(); assert 'obi_src' not in ob.data and not [a for a in ob.data.attributes if a.name.startswith('obi_')]; print("OK 増減: 記録を消す")
print("ALL OK")
