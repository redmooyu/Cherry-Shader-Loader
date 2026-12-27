# SPDX-License-Identifier: GPL-3.0-or-later
"""Cherry-Shader-Loader: native render dependencies and lossless binary patches on a zero-vertex mesh."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import bpy
import numpy as np

from . import portable
from .legacy import GROUPS, verify_preset
from .mesh import (BACKUP, DANICA_FACES, DANICA_LOOPS, DANICA_UV, FIELDS, check_slots, read,
                   require, signature, uv)

FORMAT = "csl_schema"
BODY = "danica13"
ANNA = "anastasya11"
ANNA_LOOPS = "954c583030bb2f6b89b56472299a4afd3c07bb85080c8092411bef84b09e96b8"
ANNA_FACES = "401b58e620225a8a04be560d251b5389b0ec910aa699e38b810e5b22a8614068"
ANNA_UV = "a174d3541f3135df3b4da7046a9c04017dfd545d7d1f6a32c76e25343ce64ce3"
PROFILES = {
    BODY: ("达妮卡 13", 23, DANICA_LOOPS, DANICA_FACES, DANICA_UV),
    ANNA: ("安娜斯塔夏 11", 39, ANNA_LOOPS, ANNA_FACES, ANNA_UV),
}
FIX = "fix46"


def profile(mesh):
    if not set(FIELDS).issubset(mesh.attributes.keys()):
        return None
    key = signature(read(mesh.loops, 'vertex_index'))
    return next((kind for kind, (_, slots, loops, _, _) in PROFILES.items()
                 if key == loops and len(mesh.materials) == slots), None)


def _pack_model(src, data):
    mesh = src.data
    kind = profile(mesh)
    if kind is None:
        portable.encode(src, data)
        return
    data['kind'] = kind
    portable.encode_fields(mesh, data, FIELDS)
    label, slots, _, _, original_uv = PROFILES[kind]
    original = uv(mesh, BACKUP if BACKUP in mesh.uv_layers else 'UVMap')
    require(signature(original) == original_uv, "原始 UV 与 " + label + " 不符")
    data['starts'] = signature(read(mesh.polygons, 'loop_start'))
    data['normal'] = signature(read(mesh.corner_normals, 'vector', 3, np.float32))
    for name in ('UV1', 'UV2'):
        data[name] = signature(uv(mesh, name))
    values = uv(mesh, 'UVMap').reshape(-1, 2)
    changed = np.flatnonzero((values != original.reshape(-1, 2)).any(axis=1)).astype(np.int32)
    data['corners'] = changed.tobytes()
    data['uv'] = values[changed].tobytes()
    faces = read(mesh.polygons, 'material_index')
    require(faces.min() >= 0 and faces.max() < slots, "来源面材质索引越界")
    data['indices'] = faces.astype(np.uint8).tobytes()
    for name in FIELDS:
        attr = mesh.attributes[name]
        color = name == FIELDS[0]
        require((attr.domain, attr.data_type) == (('CORNER', 'FLOAT_COLOR') if color else ('FACE', 'FLOAT')),
                "来源属性类型不符 " + name)
        data[name] = read(attr.data, 'color' if color else 'value', 4 if color else 1, np.float32).tobytes()


def _pack_fix(src, data):
    mesh = src.data
    require(len(mesh.vertices) == 46735 and len(mesh.materials) == 46 and 'gra_slot_faces' in mesh,
            "仅支持 fix46 V6 点云")
    attr = mesh.attributes.get('OutlineN')
    require(attr and attr.domain == 'POINT' and attr.data_type == 'FLOAT_VECTOR',
            "来源缺少 V6 顶点描边法线")
    data['gra_slot_faces'] = dict(mesh['gra_slot_faces'])
    data['OutlineN'] = read(attr.data, 'vector', 3, np.float32).tobytes()
    groups = {src.vertex_groups[name].index: name for name in GROUPS}
    weights = {name: np.full(len(mesh.vertices), -1, np.float32) for name in GROUPS}
    for v in mesh.vertices:
        for g in v.groups:
            if g.group in groups:
                weights[groups[g.group]][v.index] = g.weight
    for name, values in weights.items():
        data[name] = values.tobytes()


def _pack_part(src, placeholder):
    legacy = not src.data.polygons
    data = bpy.data.meshes.new("Cherry Render Data")
    data[FORMAT] = 1
    data['csl_counts'] = [len(src.data.vertices), len(src.data.polygons), len(src.data.loops)]
    data['csl_origin'] = src.get('csl_source_name', src.name)
    data['kind'] = FIX if legacy else BODY
    data['position'] = signature(read(src.data.vertices, 'co', 3, np.float32))
    (_pack_fix if legacy else _pack_model)(src, data)
    for material in src.data.materials:
        data.materials.append(material)
    arm = src.parent if legacy else src.find_armature()
    require(arm and arm.type == 'ARMATURE', "来源缺少骨架")
    for m in list(src.modifiers):
        if m.type == 'ARMATURE':
            src.modifiers.remove(m)
        else:
            require(m.type == 'NODES' or (legacy and m.type == 'SOLIDIFY'), "不支持的来源修改器 " + m.name)
    require(not src.constraints, "源角色含额外物体约束")
    src.data = data
    src.parent = placeholder
    src.hide_render = src.hide_viewport = True


def _compact(source, parts, new_ids):
    from .transfer import compositor, remap, scene_settings

    first = parts[0]
    arm = first.find_armature() if first.data.polygons else first.parent
    placeholder = bpy.data.objects.new('Cherry Rig Reference', None)
    scene = bpy.data.scenes.new('Cherry Render')
    scene.collection.objects.link(placeholder)
    scene['csl_parts'] = len(parts)
    for part in parts:
        _pack_part(part, placeholder)
        scene.collection.objects.link(part)
    references = remap(new_ids, {source: scene, arm: placeholder})
    with ExitStack() as undo:
        scene_settings(source, scene, undo, references)
        compositor(source, SimpleNamespace(scene=scene, view_layer=scene.view_layers[0]), undo)
        undo.pop_all()
    return scene


def build(source_path, destination, source_object="", include_rig=True):
    from .transfer import cleanup, load_scene, prepare_assets, render_dependencies

    src_path = Path(bpy.path.abspath(str(source_path))).resolve()
    dst = Path(bpy.path.abspath(str(destination))).resolve()
    require(src_path.is_file() and src_path.suffix.lower() == '.blend', "请选择 .blend 来源")
    require(dst.suffix.lower() == '.aha' and dst.parent.is_dir(), "请选择有效的 .aha 输出路径")
    require(not dst.exists(), "文件已存在，请更换名称，避免覆盖")
    require(not bpy.data.filepath or not src_path.samefile(bpy.data.filepath),
            "请从另一个工程转换已保存的来源文件")
    before = set(bpy.data.user_map())
    try:
        source, selected = load_scene(src_path, source_object, keep_names=include_rig)
        choices = [o for o in source.objects if o.type == 'MESH' and
                   ('gra_slot_faces' in o.data or (o.data.polygons and o.material_slots and o.find_armature()))]
        if selected:
            require(selected in choices, "请选择带材质的绑定网格")
            selected['csl_source_name'] = source_object
            choices = [selected] + [o for o in choices if include_rig and o != selected
                       and selected.data.polygons and o.data.polygons
                       and o.find_armature() == selected.find_armature()]
        require(choices, "未找到带材质的绑定网格")
        if len(choices) > 1:
            require(include_rig and all(o.data.polygons for o in choices)
                    and len({o.find_armature() for o in choices}) == 1,
                    "请在来源网格中选择一个角色")
        require(source.render.engine == 'BLENDER_EEVEE', '需要 EEVEE 来源')
        new_ids = render_dependencies(source, choices[0], before, choices[1:])
        prepare_assets(new_ids, True)
        scene = _compact(source, choices, new_ids)
        with TemporaryDirectory(dir=dst.parent) as tmp:
            staged = Path(tmp) / 'render.aha'
            bpy.data.libraries.write(str(staged), {scene}, compress=True)
            with bpy.data.libraries.load(str(staged)) as (catalog, _):
                require(len(catalog.scenes) == 1 and len(catalog.meshes) == len(choices) and not catalog.cameras
                        and not catalog.armatures and len(catalog.objects) == len(scene.objects),
                        "导出包含额外模型、相机或骨架，已停止")
            require(not dst.exists(), "目标文件已存在")
            staged.rename(dst)
    finally:
        cleanup(before)
    return dst


def verify_compact(src, obj):
    data, mesh = src.data, obj.data
    require(data[FORMAT] == 1 and data.get('kind') in (FIX, portable.GENERIC, *PROFILES), "未知的精简预设版本")
    if data['kind'] == portable.GENERIC:
        return portable.verify(src, obj, True)
    label = "fix46 V6" if data['kind'] == FIX else PROFILES[data['kind']][0]
    require(signature(read(mesh.vertices, 'co', 3, np.float32)) == data['position'],
            f"目标与{label}的顶点坐标或顺序不匹配")
    if data['kind'] == FIX:
        return verify_preset(src, obj, compact=True)
    check_slots(src, obj)
    _, slots, loops, face_hash, uv_hash = PROFILES[data['kind']]
    require(len(mesh.materials) == slots and signature(read(mesh.loops, 'vertex_index')) == loops
            and signature(read(mesh.polygons, 'loop_start')) == data['starts'], "面序不匹配")
    faces = read(mesh.polygons, 'material_index')
    require(signature(faces) == face_hash, "目标面材质分区不符")
    current = uv(mesh, 'UVMap')
    require(signature(current) == uv_hash, "原始 UV 不符")
    if BACKUP in mesh.uv_layers:
        require(np.array_equal(current, uv(mesh, BACKUP)), "原始 UV 备份冲突")
    for name in ('UV1', 'UV2'):
        require(signature(uv(mesh, name)) == data[name], name + " 不符")
    require(signature(read(mesh.corner_normals, 'vector', 3, np.float32)) == data['normal'],
            "面角法线不匹配")
    require(not set(FIELDS).intersection(mesh.attributes.keys()), "目标已有渲染属性")
    return current, faces


def apply_patch_data(data, mesh, original, created):
    indices = np.frombuffer(data['indices'], np.uint8).astype(np.int32)
    require(len(indices) == len(mesh.polygons) and indices.max() < len(mesh.materials), "无效材质索引")
    corners = np.frombuffer(data['corners'], np.int32)
    require(np.all((corners >= 0) & (corners < len(mesh.loops))), "无效 UV 索引")
    result = original.copy().reshape(-1, 2)
    result[corners] = np.frombuffer(data['uv'], np.float32).reshape(len(corners), 2)
    mesh.polygons.foreach_set("material_index", indices)
    mesh.uv_layers['UVMap'].uv.foreach_set('vector', result.ravel())
    mesh.uv_layers.active = mesh.uv_layers['UVMap']
    mesh.uv_layers['UVMap'].active_render = True
    for name in FIELDS:
        color = name == FIELDS[0]
        attr = mesh.attributes.new(name, 'FLOAT_COLOR' if color else 'FLOAT', 'CORNER' if color else 'FACE')
        created.append(attr.name)
        require(attr.name == name, "属性名称冲突 " + name)
        attr.data.foreach_set('color' if color else 'value', np.frombuffer(data[name], np.float32).copy())
