"""帯の形を整える（編集モード > 右クリック / N パネル「帯」）"""
from types import SimpleNamespace
import math
import bmesh
import bpy
import gpu
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty
from gpu_extras.batch import batch_for_shader
from . import band


NAMES = {'ADAPT': "増減", 'REDIST': "配り直す", 'KEEP': "元のまま"}


def edit_bm(context):
    ob = context.edit_object
    return ob, bmesh.from_edit_mesh(ob.data)


def needs_mesh(context):
    return context.mode == 'EDIT_MESH' and context.edit_object is not None


def summary(res):
    r = [s.r for s in res]
    t = (f"直角からのずれ {max(x.max_before for x in r):.1f}→{max(x.max_after for x in r):.1f}°"
         f"（5°超 {sum(x.over5 for x in r)} 本）  離れ 最大 幅の {max(x.dev_ratio for x in r) * 100:.1f}%"
         f"  角 {sum(int(x.corner.sum()) for x in r)}  裏返り {sum(x.flips for x in r)}  交差 {sum(x.crossings for x in r)}")
    t += (f"  分割線 {sum(s.n0 for s in res)}→{sum(len(x.L) for x in r)}  隙間 最大 幅の {max(x.sag for x in r) * 100:.1f}%")
    if any(s.head for s in res):
        t += "  片方の先端の多角形はそのまま"
    if not all(x.tol_ok for x in r):
        t += "  ※離れが上限を超えた所があります"
    return t


class MESH_OT_obi_totonoe(bpy.types.Operator):
    """選んだ帯の分割線を中心の線に直角にそろえ、輪郭をなめらかな曲線に乗せる"""
    bl_idname = "mesh.obi_totonoe"
    bl_label = "帯の形を整える"
    bl_options = {'REGISTER', 'UNDO'}

    tol: FloatProperty(name="離れの上限（幅の%）", default=3, min=.01, max=30, soft_max=10, precision=2)
    keep_corners: BoolProperty(name="角を残す", default=True)
    angle: FloatProperty(name="角とみなす折れ", default=math.radians(30), min=math.radians(1), max=math.pi, subtype='ANGLE')
    skip_even: BoolProperty(name="まわりと同じ曲がりは角にしない", default=False,
                            description="粗い曲線が角だらけになるときに入れる。60°未満で、隣の折れの 1.5 倍に満たない所を角から外す")
    min_gap: FloatProperty(name="分割線の間隔の下限（元の%）", default=35, min=5, max=100)
    from_orig: BoolProperty(name="2 回目は、整える前の形から計算", default=True)
    density: EnumProperty(name="分割", default='ADAPT', items=[
        ('ADAPT', "曲がりに合わせて増減", "曲がりの強い所は細かく、まっすぐな所は粗く。数も変える"),
        ('REDIST', "数はそのまま配り直す", "点の数を変えずに、曲がりの強い所へ寄せる"),
        ('KEEP', "元のまま", "元の分割の数と順のまま")])
    gap: FloatProperty(name="曲線との隙間（幅の%）", default=1.5, min=.05, max=50, soft_max=10, precision=2,
                       description="直線の辺が曲線から離れてよい上限。小さいほど分割が増える")
    max_len: FloatProperty(name="1 区間の長さの上限（幅の倍）", default=3, min=.1, max=1000, soft_max=20, precision=1)
    move_outside: BoolProperty(name="つながった面があっても動かす", default=False)

    @classmethod
    def poll(cls, context):
        return needs_mesh(context)

    def params(self):
        return SimpleNamespace(**{k: getattr(self, k) for k in (
            'tol', 'keep_corners', 'angle', 'skip_even', 'min_gap', 'from_orig', 'move_outside', 'density', 'gap', 'max_len')})

    def draw(self, context):
        c = self.layout.column()
        c.prop(self, "tol")
        c.prop(self, "keep_corners")
        s = c.column()
        s.active = self.keep_corners
        s.prop(self, "angle")
        s.prop(self, "skip_even")
        c.prop(self, "density")
        s = c.column()
        s.active = self.density != 'KEEP'
        if self.density != 'REDIST':
            s.prop(self, "gap")
        s.prop(self, "max_len")
        c.prop(self, "min_gap")
        c.prop(self, "from_orig")
        c.prop(self, "move_outside")

    def execute(self, context):
        ob, bm = edit_bm(context)
        res, ng = band.solve_all(bm, ob, self.params())
        for t in ng:
            self.report({'WARNING'}, t)
        if not res:
            return {'CANCELLED'}
        band.apply(bm, ob, res)
        bm.normal_update()
        bmesh.update_edit_mesh(ob.data, loop_triangles=True, destructive=True)
        self.report({'INFO'}, summary(res))
        return {'FINISHED'}

    # --- 予告線 ---
    def compute(self, context):
        ob, bm = edit_bm(context)
        res, ng = band.solve_all(bm, ob, self.params())
        self._res, self._ng = res, ng
        self._shapes = []
        for s in res:
            self._shapes += [('LINE_STRIP', c, (.1, .85, 1, 1), 2.5) for c in s.curves]
            self._shapes.append(('LINE_STRIP', s.outline, (1, 1, 1, .8), 1.2))
            self._shapes.append(('LINE_STRIP', s.center, (1, .6, .1, 1), 1.5))
            bad = s.r.ang > 5
            bad[[0, -1]] = False
            for sel, col in ((~bad, (1, 1, 1, 1)), (bad, (1, .25, .4, 1))):
                if sel.any():
                    self._shapes.append(('LINES', s.rungs[sel].reshape(-1, 3), col, 2))
            if len(s.corners):
                self._shapes.append(('POINTS', s.corners, (1, .6, .1, 1), 9))
        t = summary(res) if res else "整えられません：" + " / ".join(sorted(set(ng)))
        if res and ng:
            t += f"  （断った帯 {len(ng)}：{ng[0]}）"
        context.area.header_text_set(t)
        context.workspace.status_text_set(
            f"上限 {self.tol:.2f}% [ ]   隙間 {self.gap:.2f}% , .   分割 {NAMES[self.density]} D   角 {'残す' if self.keep_corners else '丸める'} C"
            "   Enter/左クリック：決定   Esc/右クリック：やめる")
        context.area.tag_redraw()

    @staticmethod
    def draw_cb(op, region_view):
        if bpy.context.region_data != region_view:
            return
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('NONE')
        vp = gpu.state.viewport_get()
        for kind, pts, col, w in op._shapes:
            pos = [tuple(p) for p in np.asarray(pts, np.float32)]
            if kind == 'POINTS':
                sh = gpu.shader.from_builtin('POINT_UNIFORM_COLOR')
                gpu.state.point_size_set(w)
            else:
                sh = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
            b = batch_for_shader(sh, kind, {"pos": pos})
            sh.bind()
            if kind != 'POINTS':
                sh.uniform_float("viewportSize", vp[2:])
                sh.uniform_float("lineWidth", w)
            sh.uniform_float("color", col)
            b.draw(sh)
        gpu.state.blend_set('NONE')

    def invoke(self, context, event):
        if context.area is None or context.area.type != 'VIEW_3D' or context.region_data is None:
            return self.execute(context)
        self.compute(context)
        if not self._res:
            context.area.header_text_set(None)
            context.workspace.status_text_set(None)
            self.report({'WARNING'}, " / ".join(sorted(set(self._ng))))
            return {'CANCELLED'}
        self._area = context.area
        self._handle = bpy.types.SpaceView3D.draw_handler_add(
            self.draw_cb, (self, context.region_data), 'WINDOW', 'POST_VIEW')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def finish(self):
        if getattr(self, "_handle", None):
            bpy.types.SpaceView3D.draw_handler_remove(self._handle, 'WINDOW')
            self._handle = None
        self._area.header_text_set(None)
        bpy.context.workspace.status_text_set(None)
        self._area.tag_redraw()
        self._res = self._shapes = None

    def cancel(self, context):
        self.finish()

    def modal(self, context, event):
        if not needs_mesh(context):
            self.finish()
            return {'CANCELLED'}
        if event.value == 'PRESS':
            if event.type in {'ESC', 'RIGHTMOUSE'}:
                self.finish()
                return {'CANCELLED'}
            if event.type in {'RET', 'NUMPAD_ENTER', 'LEFTMOUSE'}:
                self.finish()
                return self.execute(context)
            if event.type in {'LEFT_BRACKET', 'RIGHT_BRACKET'}:
                self.tol = min(30, max(.01, self.tol * (1.25 if event.type == 'RIGHT_BRACKET' else .8)))
                self.compute(context)
                return {'RUNNING_MODAL'}
            if event.type in {'COMMA', 'PERIOD'}:
                self.gap = min(50, max(.05, self.gap * (1.25 if event.type == 'PERIOD' else .8)))
                self.compute(context)
                return {'RUNNING_MODAL'}
            if event.type == 'D':
                k = list(NAMES)
                self.density = k[(k.index(self.density) + 1) % 3]
                self.compute(context)
                return {'RUNNING_MODAL'}
            if event.type == 'C':
                self.keep_corners = not self.keep_corners
                self.compute(context)
                return {'RUNNING_MODAL'}
        if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM',
                          'MOUSEROTATE', 'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'} or event.type.startswith('NUMPAD_'):
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}


class MESH_OT_obi_mark(bpy.types.Operator):
    """選んだ点に、整えるときの印を付ける"""
    bl_idname = "mesh.obi_mark"
    bl_label = "帯の点の印"
    bl_options = {'REGISTER', 'UNDO'}
    kind: EnumProperty(name="印", items=[('1', "角にする", "折れていなくても角として残す"),
                                       ('2', "角にしない", "折れていても丸める"),
                                       ('3', "動かさない", "位置を固定する"), ('0', "印を消す", "")])

    @classmethod
    def poll(cls, context):
        return needs_mesh(context)

    def execute(self, context):
        ob, bm = edit_bm(context)
        lay = bm.verts.layers.int.get(band.MARK) or bm.verts.layers.int.new(band.MARK)
        n = 0
        for v in bm.verts:
            if v.select and not v.hide:
                v[lay] = int(self.kind)
                n += 1
        bmesh.update_edit_mesh(ob.data, loop_triangles=False, destructive=False)
        self.report({'INFO'}, f"{n} 点")
        return {'FINISHED'}


class MESH_OT_obi_clear(bpy.types.Operator):
    """このアドオンがメッシュに残した情報（印と、整える前の位置）を消す。形は変わらない"""
    bl_idname = "mesh.obi_clear"
    bl_label = "帯の記録を消す"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return needs_mesh(context)

    def execute(self, context):
        ob, bm = edit_bm(context)
        L = bm.verts.layers
        for k, name in ((L.int, band.MARK), (L.float_vector, band.ORG), (L.float_vector, band.OUT), (L.int, band.BAND)):
            if k.get(name):
                k.remove(k[name])
        if band.SRC in ob.data:
            del ob.data[band.SRC]
        bmesh.update_edit_mesh(ob.data, loop_triangles=False, destructive=False)
        return {'FINISHED'}


def buttons(lay):
    lay.operator_context = 'INVOKE_REGION_WIN'
    lay.operator("mesh.obi_totonoe", text="帯の形を整える")


class VIEW3D_PT_obi(bpy.types.Panel):
    bl_label = "帯の形を整える"
    bl_space_type, bl_region_type, bl_category, bl_context = 'VIEW_3D', 'UI', "帯", 'mesh_edit'

    def draw(self, context):
        c = self.layout.column()
        buttons(c)
        c.separator()
        c.label(text="選んだ点の印")
        for k, t in (('1', "角にする"), ('2', "角にしない"), ('3', "動かさない"), ('0', "印を消す")):
            c.operator("mesh.obi_mark", text=t).kind = k
        c.separator()
        c.operator("mesh.obi_clear", text="記録を消す")


def menu(self, context):
    if context.tool_settings.mesh_select_mode[2]:
        self.layout.separator()
        buttons(self.layout)


classes = (MESH_OT_obi_totonoe, MESH_OT_obi_mark, MESH_OT_obi_clear, VIEW3D_PT_obi)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.VIEW3D_MT_edit_mesh_context_menu.append(menu)


def unregister():
    bpy.types.VIEW3D_MT_edit_mesh_context_menu.remove(menu)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
