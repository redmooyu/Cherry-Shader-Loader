# SPDX-License-Identifier: GPL-3.0-or-later
"""Cherry-Shader-Loader sidebar and operators for Blender 5.3."""
from contextlib import contextmanager
from pathlib import Path
import traceback

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper

from .compact import build
from .transfer import (MARK, transfer_record, VERSION, clean_material_suffix, preflight, source_path, source_mesh_names,
                       target_model, transfer)

# Last explicit check only. Never keep RNA pointers across undo or file loads.
_last = {}


def reset_check(self=None, context=None):
    _last.clear()


def source_changed(self, context):
    self.csl_source_object = ""
    reset_check()


def check_key(ctx, obj, path):
    mesh = obj.data
    stat = path.stat()
    return (ctx.scene.session_uid, ctx.view_layer.name, obj.session_uid, mesh.session_uid,
            str(path), stat.st_mtime_ns, stat.st_size, len(mesh.vertices), len(mesh.polygons),
            tuple(m.name for m in obj.material_slots), tuple(m.name for m in obj.modifiers),
            tuple((a.name, a.type) for a in ctx.view_layer.aovs),
            bool(getattr(ctx.window_manager, 'csl_render_force', False)))


@contextmanager
def busy(ctx):
    ctx.window.cursor_modal_set('WAIT')
    try:
        yield
    finally:
        ctx.window.cursor_modal_restore()


def fail(operator, context, exc):
    if not isinstance(exc, ValueError):
        traceback.print_exc()
    message = str(exc) or "操作失败，请检查文件和模型"
    operator.report({'ERROR'}, message)
    reset_check()
    try:
        obj, _ = target_model(context)
        key = check_key(context, obj, source_path(context.window_manager.csl_render_source))
        _last.update(key=key, error=message)
    except (ValueError, OSError, RuntimeError):
        pass
    return {'CANCELLED'}


class CSL_OT_source(bpy.types.Operator, ImportHelper):
    bl_idname = "csl.choose_source"
    bl_label = "选择渲染来源"
    bl_description = "选择本地精简预设或 Blender 成品文件"
    filter_glob: StringProperty(default="*.aha;*.blend", options={'HIDDEN'})

    @classmethod
    def description(cls, context, properties):
        return context.window_manager.csl_render_source or cls.bl_description

    def invoke(self, context, event):
        wm = context.window_manager
        self.filepath = bpy.path.abspath(wm.csl_render_source) if wm.csl_render_source else ""
        self.filter_glob = "*.blend" if wm.csl_page == 'BUILD' else "*.aha;*.blend"
        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        context.window_manager.csl_render_source = self.filepath
        return {'FINISHED'}


_mesh_items = []  # Blender enum strings must live as long as the search popup.


class CSL_OT_source_mesh(bpy.types.Operator):
    bl_idname = "csl.choose_source_mesh"
    bl_label = "选择来源网格"
    bl_property = "mesh"

    def items(self, context):
        return _mesh_items

    mesh: EnumProperty(items=items)

    def invoke(self, context, event):
        try:
            path = source_path(context.window_manager.csl_render_source)
            with busy(context):
                names = source_mesh_names(path)
            if not names:
                raise ValueError("来源中没有可用的绑定网格")
            _mesh_items[:] = [(str(i), name, "") for i, name in enumerate(names)]
            context.window_manager.invoke_search_popup(self)
            return {'RUNNING_MODAL'}
        except Exception as exc:
            return fail(self, context, exc)

    def execute(self, context):
        context.window_manager.csl_source_object = _mesh_items[int(self.mesh)][1]
        return {'FINISHED'}


class CSL_OT_check(bpy.types.Operator):
    bl_idname = "csl.check_source"
    bl_label = "检查匹配"
    bl_description = "临时读取来源，核对网格、材质槽、贴图文件和 AOV，不修改目标。移植时也会执行校验"

    def execute(self, context):
        try:
            obj, _ = target_model(context)
            filepath = context.window_manager.csl_render_source
            with busy(context):
                result = preflight(context, filepath, context.window_manager.csl_render_force)
            reset_check()
            _last.update(key=check_key(context, obj, source_path(filepath)), result=result)
        except Exception as exc:
            return fail(self, context, exc)
        return {'FINISHED'}


class CSL_OT_transfer(bpy.types.Operator):
    bl_idname = "csl.transfer_render"
    bl_label = "移植渲染"
    bl_description = "校验后移植到当前角色，同步场景光照、世界、色彩和合成。保留相机及画幅，可按 Ctrl Z 撤销"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        wm = context.window_manager
        try:
            with busy(context):
                changed = transfer(context, wm.csl_render_source, wm.csl_render_pack,
                                   force=wm.csl_render_force, clean_suffix=wm.csl_render_clean_suffix)
        except Exception as exc:
            return fail(self, context, exc)
        reset_check()
        record = transfer_record(target_model(context)[0])
        skipped = record.get("skipped_meshes")
        if skipped:
            self.report({'WARNING'}, "已匹配 %d 个网格，缺少并跳过：%s" % (record["mesh_count"], skipped))
        else:
            self.report({'INFO'}, "渲染移植完成，工程尚未保存" if changed else "该角色已移植，未重复添加")
        return {'FINISHED'}


class CSL_OT_clean_suffix(bpy.types.Operator):
    bl_idname = "csl.clean_material_suffix"
    bl_label = "清理材质 .001 后缀"
    bl_description = "去除当前角色材质槽中的 .001 等编号后缀；同名旧材质改名为「.旧」保留，不删除任何材质，可按 Ctrl Z 撤销"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        try:
            obj, _ = target_model(context)
            result = clean_material_suffix(obj)
        except Exception as exc:
            return fail(self, context, exc)
        if result["renamed"]:
            text = f"已清理 {result['renamed']} 个材质后缀"
            if result["renamed_old"]:
                text += f"（{result['renamed_old']} 个同名旧材质改名为 .旧）"
            if result["skipped"]:
                text += f"；跳过 {len(result['skipped'])} 个编号冲突：{', '.join(result['skipped'][:3])}"
            self.report({'INFO'}, text)
        elif result["skipped"]:
            self.report({'WARNING'}, "没有可直接清理的编号后缀，编号冲突跳过：" + ", ".join(result["skipped"][:5]))
        else:
            self.report({'INFO'}, "当前角色材质没有 .001 类编号后缀，无需清理")
        return {'FINISHED'}


class CSL_OT_compact(bpy.types.Operator, ExportHelper):
    bl_idname = "csl.export_compact"
    bl_label = "另存精简预设"
    bl_description = "读取指定的 .blend 文件，另存新的 .aha 预设，自动内嵌贴图"
    filename_ext = ".aha"
    filter_glob: StringProperty(default="*.aha", options={'HIDDEN'})

    def invoke(self, context, event):
        source = Path(bpy.path.abspath(context.window_manager.csl_render_source))
        self.filepath = str(source.with_suffix(self.filename_ext))
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        wm = context.window_manager
        try:
            with busy(context):
                result = build(wm.csl_render_source, self.filepath, wm.csl_source_object, wm.csl_include_rig)
        except Exception as exc:
            if not isinstance(exc, ValueError):
                traceback.print_exc()
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        wm.csl_render_source = str(result)
        wm.csl_page = 'APPLY'
        self.report({'INFO'}, f"已切换到 {result.name}（{result.stat().st_size / 1e6:.2f} MB）")
        return {'FINISHED'}


def line(layout, title, value, icon='NONE'):
    row = layout.row(align=True)
    row.label(text=title, icon=icon)
    side = row.row(align=True)
    side.alignment = 'RIGHT'
    side.label(text=str(value), translate=False)


def message(layout, text, error=False, icon='INFO'):
    col = layout.column(align=True)
    col.alert = error
    col.label_multiline(text=text, icon='ERROR' if error else icon, translate=False)


def source_card(layout, wm, build_page):
    box = layout.box()
    raw = wm.csl_render_source
    path, problem, size = None, "", ""
    if raw:
        try:
            file = source_path(raw)
            if build_page and file.suffix.lower() != '.blend':
                raise ValueError("转换需要 .blend 来源，请重新选择")
            size = f"{file.stat().st_size / 1e6:.2f} MB"
            path = file
        except (OSError, RuntimeError, ValueError) as exc:
            problem = str(exc)
    compact = bool(path and path.suffix.lower() != '.blend')
    title = "来源工程" if build_page else "渲染来源"
    line(box, title, size, 'PACKAGE' if compact else 'FILE_BLEND' if path else 'FILE_FOLDER')
    row = box.row(align=True)
    row.scale_y = 1.25
    label = Path(raw).name if raw else ("选择 .blend 文件" if build_page else "选择预设或工程")
    row.operator("csl.choose_source", text=label, icon='FILE_FOLDER', translate=False)
    if raw:
        row.prop(wm, "csl_show_path", text="", icon='TRIA_DOWN' if wm.csl_show_path else 'TRIA_RIGHT', toggle=True)
        if wm.csl_show_path:
            box.prop(wm, "csl_render_source", text="")
    if problem:
        message(box, problem, True)
    elif path:
        if compact:
            box.label(text="精简预设  ·  内嵌贴图", icon='IMAGE_DATA')
        else:
            row = box.row(align=True)
            row.prop(wm, "csl_source_object", text="来源网格")
            row.operator("csl.choose_source_mesh", text="", icon="VIEWZOOM")
            box.label(text="留空自动匹配，多网格可点放大镜选择")
            if not build_page:
                box.prop(wm, "csl_render_pack")
    else:
        box.label(text="支持 .blend" if build_page else "支持 .aha 和 .blend")
    return path


def target_card(layout, context):
    box = layout.box()
    try:
        obj, rig = target_model(context)
    except ValueError as exc:
        box.label(text="目标角色", icon='OUTLINER_OB_MESH')
        message(box, str(exc))
        return None
    line(box, "目标角色", "已移植" if transfer_record(obj) is not None else "通过骨架" if context.active_object == rig else "网格",
         'OUTLINER_OB_MESH')
    box.label_multiline(text=obj.name, translate=False)
    stats = box.row(align=True)
    for title, value in (("顶点", len(obj.data.vertices)), ("面", len(obj.data.polygons)),
                         ("材质槽", len(obj.material_slots))):
        cell = stats.column(align=True)
        cell.alignment = 'CENTER'
        cell.label(text=f"{value:,}")
        caption = cell.row()
        caption.active = False
        caption.label(text=title)
    return obj


def summary(box, data):
    if data.get("mesh_count"):
        line(box, "匹配网格", data["matched_meshes"])
        if data.get("skipped_meshes"):
            message(box, "缺少并跳过：" + data["skipped_meshes"], True)
    if data.get("source_mesh"):
        line(box, "来源网格", data["source_mesh"])
    if "from_slots" in data:
        first, last = data['from_slots'], data['to_slots']
        line(box, "材质槽", str(last) if first == last else f"{first} → {last}", 'MATERIAL')
        line(box, "新增修改器", data['modifiers'], 'MODIFIER')
        if data.get('fur_layers'):
            line(box, "毛领", f"{data['fur_layers']} 层", 'MOD_PARTICLES')
        line(box, "新增灯光", data['lights'], 'LIGHT')
        line(box, "合成效果", data['effects'], 'NODETREE')
        if data['aovs']:
            line(box, "AOV", data['aovs'])
    if data.get('force'):
        label = {'exact_order': '面序+UV 精确对应', 'pos_uv_kdtree': '3D+UV 面心匹配', 'uv_kdtree': 'UV 面心匹配', 'face_index': '面序号对应', 'keep_target': '保留目标面索引'}.get(
            data.get('face_map_method'), str(data.get('face_map_method', '')))
        line(box, "强行套用分区", label, 'ERROR')


def draw_apply(layout, context):
    wm = context.window_manager
    obj = target_card(layout, context)
    data = transfer_record(obj) if obj else None
    if data is not None:
        box = layout.box()
        line(box, "移植记录", data.get("version", ""), 'CHECKMARK')
        box.label_multiline(text=Path(data['source']).name, translate=False)
        summary(box, data)
        if "elapsed" in data:
            line(box, "移植耗时", f"{data['elapsed']:.2f} 秒", 'TIME')
        message(layout, "该网格已有移植记录。更换预设前请先撤销移植或打开原工程。")
        row = layout.row(align=True)
        row.scale_y = 1.2
        row.operator("csl.clean_material_suffix", icon='MATERIAL')
        return
    path = source_card(layout, wm, False)
    ready = bool(obj and path)
    result = None
    if ready and _last:
        try:
            if check_key(context, obj, path) == _last.get('key'):
                result = _last.get('result')
                if result:
                    box = layout.box()
                    line(box, "上次检查通过", result["mode"], 'CHECKMARK')
                    summary(box, result)
                elif 'error' in _last:
                    message(layout.box(), _last['error'], True)
        except OSError:
            ready = False
    effects = context.scene.compositor_effects
    if ready and any(e.enable_for_render or e.enable_for_preview for e in effects):
        if not result or result['effects']:
            message(layout, "导入合成时会停用原有效果，节点保留。")
    force_box = layout.box()
    force_box.prop(wm, "csl_render_force")
    if wm.csl_render_force:
        message(force_box, "强行套用：跳过槽数与拓扑哈希校验，按 UV 面心映射来源材质分区并覆写渲染属性。请在工程副本上测试。", True)
    actions = layout.row(align=True)
    actions.enabled = ready
    actions.scale_y = 1.45
    actions.operator("csl.check_source", icon='VIEWZOOM')
    main = actions.row(align=True)
    main.operator("csl.transfer_render", icon='SHADING_RENDERED', depress=ready)
    if ready and not result:
        tip = layout.row()
        tip.active = False
        tip.label(text="移植时自动检查匹配", icon='INFO')
    clean_box = layout.box()
    clean_box.prop(wm, "csl_render_clean_suffix")
    clean_row = clean_box.row(align=True)
    clean_row.enabled = bool(obj)
    clean_row.operator("csl.clean_material_suffix", icon='MATERIAL')
    header, body = layout.panel("CSL_render_scope", default_closed=True)
    header.label(text="移植范围", icon='PREFERENCES')
    if body:
        message(body, "角色材质、描边与渲染属性", icon='MATERIAL')
        message(body, "场景同步 EEVEE、世界、光照、色彩与合成，保留原有灯光。", icon='WORLD')
        message(body, "保留骨架、动作、表情、相机和画幅。", icon='LOCKED')


def draw_build(layout, wm):
    path = source_card(layout, wm, True)
    box = layout.box()
    box.label(text="通用同拓扑", icon='OUTLINER_OB_MESH')
    box.prop(wm, "csl_include_rig")
    box.label(text="共用灯光与合成，不导出网格几何")
    box.label(text="原生材质与几何节点")
    box = layout.box()
    box.label(text="已适配预设", icon='FILE_BLEND')
    line(box, "达妮卡 13", "完整工程")
    line(box, "安娜斯塔夏 11", "完整工程")
    line(box, "fix46 V6", "点云预设")
    box = layout.box()
    line(box, "精简预设", ".aha", 'PACKAGE')
    box.label(text="保留材质、描边、灯光和合成", icon='CHECKMARK')
    box.label(text="自动内嵌渲染贴图", icon='CHECKMARK')
    box.label(text="不带角色模型或相机", icon='GHOST_DISABLED')
    row = layout.row()
    row.enabled = bool(path)
    row.scale_y = 1.45
    row.operator("csl.export_compact", text="另存为 .aha", icon='EXPORT', depress=bool(path))


class CSL_PT_transfer(bpy.types.Panel):
    bl_idname = "CSL_PT_transfer"
    bl_label = "Cherry-Shader-Loader"
    bl_category = "Cherry Shader"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'

    def draw_header_preset(self, context):
        self.layout.label(text=VERSION)

    def draw(self, context):
        wm = context.window_manager
        tabs = self.layout.row(align=True)
        tabs.scale_y = 1.2
        tabs.prop(wm, "csl_page", expand=True)
        self.layout.separator(factor=0.4)
        if wm.csl_page == 'BUILD':
            draw_build(self.layout, wm)
        else:
            draw_apply(self.layout, context)


CLASSES = (CSL_OT_source, CSL_OT_source_mesh, CSL_OT_check, CSL_OT_transfer, CSL_OT_clean_suffix,
           CSL_OT_compact, CSL_PT_transfer)


def register():
    wm = bpy.types.WindowManager
    wm.csl_show_path = BoolProperty(name="显示完整路径", default=False)
    wm.csl_page = EnumProperty(name="操作", items=[
        ('APPLY', "套用渲染", "将来源渲染移植到活动角色", 'MATERIAL', 0),
        ('BUILD', "预设转换", "将支持的 .blend 文件另存为 .aha", 'PACKAGE', 1)])
    wm.csl_include_rig = BoolProperty(name="打包同一骨架的全部材质网格", default=True)
    wm.csl_source_object = StringProperty(name="来源网格", update=reset_check,
        description="填写来源 .blend 中的网格物体名，不是网格数据名。留空自动匹配")
    wm.csl_render_source = StringProperty(
        name="渲染来源", subtype='FILE_PATH', update=source_changed,
        description="选择可信的 .aha 精简预设或原 .blend 工程")
    wm.csl_render_pack = BoolProperty(
        name="内嵌来源的外部贴图", default=True, description="已有内嵌贴图保持不变，关闭后外部贴图仍依赖原路径")
    wm.csl_render_force = BoolProperty(
        name="强行套用（跳过拓扑严格校验）", default=False, update=reset_check,
        description="跳过材质槽数、面材质分区和顶点坐标哈希校验，按 UV 面心匹配来源面材质分区并覆写材质与渲染属性。仅支持通用同拓扑来源，请在副本上测试")
    wm.csl_render_clean_suffix = BoolProperty(
        name="自动去除新增材质 .001 后缀", default=True,
        description="移植完成后把因同名冲突产生的「xxx.001」改回「xxx」，同名旧材质改名为「xxx.旧」保留（不删除材质）")
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    reset_check()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    wm = bpy.types.WindowManager
    del wm.csl_render_clean_suffix
    del wm.csl_render_force
    del wm.csl_render_pack
    del wm.csl_include_rig
    del wm.csl_source_object
    del wm.csl_render_source
    del wm.csl_show_path
    del wm.csl_page
