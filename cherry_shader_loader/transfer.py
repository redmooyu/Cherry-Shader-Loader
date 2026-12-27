# SPDX-License-Identifier: GPL-3.0-or-later
"""Append a source scene temporarily. Keep only the dependencies used by the target."""
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import bpy
import numpy as np

from . import portable
from .compact import FORMAT, FIX, PROFILES, profile, verify_compact
from .legacy import apply_preset, verify_preset
from .mesh import FIELDS, counts, read, require, signature, transfer_mesh, verify_mesh

MARK = "csl_transfer_v1"
VERSION = "0.2.0"


def transfer_record(obj):
    """Read existing transfer records without writing to the user's object."""
    if MARK in obj:
        return obj[MARK]
    for key in obj.keys():
        if key.endswith('_transfer_v1'):
            record = obj.get(key)
            if hasattr(record, 'keys') and {'source', 'version', 'engine', 'slots'} <= set(record.keys()):
                return record
    return None


def _normalize_preset(scene):
    """Normalize v1 data on the temporarily appended scene, never the source file."""
    meshes = [o.data for o in scene.objects if o.type == 'MESH' and not o.data.vertices]
    prefixes = set()
    for mesh in meshes:
        if mesh.get('kind') not in (FIX, portable.GENERIC, *PROFILES):
            continue
        digest = mesh.get('position')
        if not isinstance(digest, str) or len(digest) != 64:
            continue
        for key in mesh.keys():
            if key.endswith('_schema') and mesh[key] == 1:
                prefixes.add(key[:-len('_schema')])
    if not prefixes:
        return
    require(len(prefixes) == 1, "预设中存在冲突的格式标记")
    prefix = prefixes.pop()
    if prefix == 'csl':
        return

    def migrate(owner, fields):
        for field in fields:
            old, new = prefix + '_' + field, 'csl_' + field
            if old in owner:
                require(new not in owner, "预设中存在冲突的字段 " + field)
                value = owner[old]
                owner[new] = value.to_list() if hasattr(value, 'to_list') else value
                del owner[old]

    migrate(scene, ('parts',))
    for mesh in meshes:
        migrate(mesh, ('schema', 'counts', 'origin'))
    for obj in scene.objects:
        migrate(obj, ('parent_bone', 'source_name'))


def _free_name(name):
    candidate = name
    index = 1
    while bpy.data.materials.get(candidate) is not None:
        candidate = f"{name}.{index:02d}"
        index += 1
    return candidate


def clean_material_suffix(obj, undo=None):
    """去除目标材质槽里新增材质的 .001 等自动编号后缀。

    不删除任何材质：若基础名已被旧材质占用，先把旧材质改名为「基础名.旧」（不占用原基础名），
    再把「xxx.001」改名为「xxx」。若两个编号后缀材质争同一基础名（如 .001 和 .002），保留后者的编号并记入 skipped。
    返回 dict(renamed, renamed_old, skipped)。
    """
    import re
    pattern = re.compile(r"^(.*)\.(\d{3})$")
    seen = set()
    ordered = []
    for mat in [s.material for s in obj.material_slots if s.material] + list(obj.data.materials):
        if mat is None or mat.name_full in seen:
            continue
        seen.add(mat.name_full)
        ordered.append(mat)
    candidates = []
    for mat in ordered:
        m = pattern.match(mat.name)
        if m and m.group(1):
            candidates.append((int(m.group(2)), m.group(1), mat))
    candidates.sort(key=lambda item: item[0])

    renamed, renamed_old, skipped = 0, 0, []
    for _, base, mat in candidates:
        if mat.name == base:
            continue
        old = bpy.data.materials.get(base)
        if old is not None and old != mat:
            # 若 old 本身也在待清理列表中且还没轮到（少见的多重后缀），跳过避免争抢
            if any(c[2] == old for c in candidates):
                skipped.append(mat.name)
                continue
            old_target = _free_name(base + ".旧")
            if undo is not None:
                undo.callback(setattr, old, "name", old.name)
            old.name = old_target
            renamed_old += 1
            old = None
        if old is None and bpy.data.materials.get(base) is None:
            if undo is not None:
                undo.callback(setattr, mat, "name", mat.name)
            mat.name = base
            renamed += 1
        else:
            skipped.append(mat.name)
    return {"renamed": renamed, "renamed_old": renamed_old, "skipped": skipped}


def target_model(context):
    obj = context.active_object
    require(context.mode == 'OBJECT', "请先切换到物体模式")
    require(obj and obj.select_get(), "请选择角色网格或骨架")
    if obj.type == 'ARMATURE':
        choices = [o for o in context.view_layer.objects if o.type == 'MESH'
                   and o.material_slots and o.find_armature() == obj]
        require(len(choices) == 1, f"此骨架对应 {len(choices)} 个带材质的网格，请直接选中角色网格")
        obj = choices[0]
    require(obj.type == 'MESH' and obj.data.polygons, "当前选择不是角色网格或骨架")
    require(all(x.is_editable and not x.override_library for x in (obj, obj.data, context.scene)),
            "请使用可编辑的本地模型和场景")
    rig = obj.find_armature()
    require(rig, "目标网格没有绑定骨架")
    require(any(m.type == 'ARMATURE' and m.object == rig for m in obj.modifiers),
            "目标缺少对应的骨架修改器")
    return obj, rig


def source_mesh_names(path):
    """Keep original object names even when Blender renames local copies."""
    before = set(bpy.data.user_map())
    try:
        with bpy.data.libraries.load(str(path), link=False) as (catalog, data):
            require(len(catalog.scenes) == 1, "来源需要单场景")
            names = list(catalog.objects)
            data.objects = names.copy()
            data.scenes = catalog.scenes
        scene = data.scenes[0]
        return sorted(name for name, obj in zip(names, data.objects)
                      if obj and obj.type == 'MESH' and obj.name in scene.objects and
                      ('gra_slot_faces' in obj.data or
                       (obj.data.polygons and obj.material_slots and obj.find_armature())))
    finally:
        cleanup(before)


def load_scene(path, source_object=None, keep_names=False):
    with bpy.data.libraries.load(str(path), link=False) as (catalog, data):
        require(len(catalog.scenes) == 1, "请选择只有一个场景的渲染成品工程")
        data.scenes = catalog.scenes
        if source_object:
            require(source_object in catalog.objects, '找不到指定来源物体 ' + source_object)
            data.objects = [source_object]
        if keep_names:
            names = list(catalog.objects)
            data.objects = names.copy()
    scene = data.scenes[0]
    require(scene and len(scene.view_layers) == 1, "来源需要使用单视图层")
    _normalize_preset(scene)
    if source_object is None:
        return scene
    if keep_names:
        originals = dict(zip(names, data.objects))
        for name, item in originals.items():
            if item and item.type == 'MESH' and item.name in scene.objects and not item.library:
                item['csl_source_name'] = name
        selected = originals.get(source_object) if source_object else None
    else:
        selected = data.objects[0] if source_object else None
    if source_object:
        require(selected and selected.type == 'MESH' and selected.name in scene.objects,
                '指定物体不是来源场景中的网格')
    return scene, selected


def _matches(part, target):
    return tuple(part.data.get('csl_counts', ())) == counts(target.data)


def _choose(pairs, label):
    if len(pairs) > 1:
        named = [(p, o) for p, o in pairs if p.data['csl_origin'] == o.name]
        if len(named) == 1:
            return named[0]
        exact = [(p, o) for p, o in pairs if p.data['position'] == signature(
            read(o.data.vertices, 'co', 3, np.float32))]
        if len(exact) == 1:
            return exact[0]
    require(len(pairs) == 1, '多网格匹配不唯一，请核对网格名称和拓扑：' + label)
    return pairs[0]


def load_source(path, obj, force=False, source_object=""):
    scene, selected = load_scene(path, source_object if path.suffix.lower() == '.blend' else "")
    meshes = [o for o in scene.objects if o.type == 'MESH']
    if selected:
        meshes = [selected]
    candidates = [o for o in meshes if FORMAT in o.data]
    compact = bool(candidates)
    require(compact or path.suffix.lower() == '.blend', "文件不含精简预设数据")
    if compact and scene.get('csl_parts', 1) > 1:
        require(len(candidates) == scene['csl_parts'] and len({o.parent for o in candidates}) == 1
                and all(o.data.get(FORMAT) == 1 and not o.data.vertices for o in candidates),
                "多网格预设不完整")
        pairs = [(p, obj) for p in candidates if _matches(p, obj)]
        if not pairs and force:
            pairs = [(p, obj) for p in candidates if p.data['csl_origin'] == obj.name]
        require(pairs, "未找到顶点、面及面角数量相符的预设网格")
        candidates = [_choose(pairs, obj.name)[0]]
    if not compact:
        candidates = [o for o in meshes if o.find_armature() and o.material_slots
                      and counts(o.data) == counts(obj.data)]
        if len(candidates) > 1:
            actual = portable.topology(obj.data)
            matches = []
            for candidate in candidates:
                layout = portable.topology(candidate.data)
                if all(layout[k] == actual[k] for k in ('面角顺序', '面序')):
                    matches.append(candidate)
            if len(matches) == 1:
                candidates = matches
        if not candidates and force:
            candidates = [o for o in meshes if o.data.polygons and o.material_slots and o.find_armature()]
        if not candidates:
            candidates = [o for o in meshes if not o.data.polygons and 'gra_slot_faces' in o.data]
    require(len(candidates) == 1, f"请指定来源网格或检查顶点、面、面角数量 {counts(obj.data)}")
    src = candidates[0]
    legacy = src.data.get('kind') == FIX if compact else not src.data.polygons
    arm = src.parent if legacy or compact else src.find_armature()
    require(arm and (compact or arm.type == 'ARMATURE'), "来源缺少骨架")
    require(scene.render.engine == 'BLENDER_EEVEE', "当前版本支持 EEVEE 成品")
    allowed = {'SOLIDIFY', 'NODES'} if legacy else {'ARMATURE', 'NODES'}
    require(all(m.type in allowed for m in src.modifiers), "来源含未支持的修改器")
    for mod in src.modifiers:
        if mod.type != 'ARMATURE':
            require(mod.name not in obj.modifiers, "目标已有同名修改器 " + mod.name)
        if mod.type == 'NODES':
            require(mod.node_group, "来源缺少几何节点组 " + mod.name)
    if source_object and selected:
        src['csl_source_name'] = source_object
    return scene, src, arm, legacy


def cleanup(before):
    # 只在本次追加的 ID 中做可达性分析。不清理用户场景原有的孤立数据。
    users = bpy.data.user_map()
    unused = set(users).difference(before)
    while True:
        retained = {item for item in unused if users[item] - unused}
        if not retained:
            break
        unused.difference_update(retained)
    if unused:
        bpy.data.batch_remove(ids=list(unused))


def change(undo, item, key, value):
    previous = getattr(item, key)
    if previous != value:
        undo.callback(setattr, item, key, previous)
        setattr(item, key, value)


def inputs(source, dest):
    for port in source.node_group.interface.items_tree:
        if port.item_type != 'SOCKET':
            continue
        section = 'inputs' if port.in_out == 'INPUT' else 'outputs'
        a = getattr(getattr(source.properties, section, None), port.identifier, None)
        if not a:
            continue
        b = getattr(getattr(dest.properties, section), port.identifier)
        for key in ("type", "attribute_name", "value"):
            if hasattr(a, key) and not b.is_property_readonly(key):
                setattr(b, key, getattr(a, key))


def modifiers(src, obj, undo):
    for old in src.modifiers:
        if old.type == 'ARMATURE':
            continue
        new = obj.modifiers.new(old.name, old.type)
        undo.callback(obj.modifiers.remove, new)
        if old.type == 'SOLIDIFY':
            for prop in old.bl_rna.properties:
                if not prop.is_readonly and prop.identifier not in {'name', 'is_active', 'use_pin_to_last'}:
                    setattr(new, prop.identifier, getattr(old, prop.identifier))
        else:
            new.node_group = old.node_group
            inputs(old, new)
        for prop in ("show_viewport", "show_render", "show_in_editmode", "show_on_cage", "show_expanded"):
            setattr(new, prop, getattr(old, prop))
    if not src.animation_data:
        return
    for fc in src.animation_data.drivers:
        if not fc.data_path.startswith('modifiers['):
            continue
        if not obj.animation_data:
            obj.animation_data_create()
            undo.callback(obj.animation_data_clear)
        drivers = obj.animation_data.drivers
        require(not drivers.find(fc.data_path, index=fc.array_index), "修改器已有驱动 " + fc.data_path)
        obj.path_resolve(fc.data_path)
        added = drivers.from_existing(src_driver=fc)
        undo.callback(drivers.remove, added)


def render_dependencies(source, src, before, parts=()):
    """Follow references from the selected mesh and shared render settings only."""
    users = bpy.data.user_map()
    added = set(users) - before
    deps = {}
    for resource in added:
        for owner in users[resource] & added:
            deps.setdefault(owner, set()).add(resource)
    arm = src.find_armature() or src.parent
    stack = [src, *parts, source.world, *(e.node_group for e in source.compositor_effects)]
    stack.extend(o for o in source.objects if o.type == 'LIGHT' or
                 (o.type == 'EMPTY' and o.name.startswith('HeadLightProxy')))
    keep = set()
    while stack:
        block = stack.pop()
        if block not in added or block in keep or block == source or block == arm:
            continue
        keep.add(block)
        stack.extend(deps.get(block, ()))
    return keep


def remap(new_ids, mapping):
    references = set()
    for block in new_ids:
        if not isinstance(block, (bpy.types.NodeTree, bpy.types.Material, bpy.types.World,
                                  bpy.types.Light, bpy.types.Object, bpy.types.Camera)):
            continue
        if isinstance(block, bpy.types.Object):
            if block.type == 'EMPTY' and block.parent in mapping:
                # Blender resets matrix_parent_inverse when changing parent or
                # parent_type. Keep the rest-space offset through both remaps.
                inverse = block.matrix_parent_inverse.copy()
                parent = mapping[block.parent]
                bone = block.get('csl_parent_bone') or (
                    block.parent_bone if block.parent_type == 'BONE' else '')
                if bone and block.instance_type == 'NONE':
                    references.add(block)
                if bone and parent.type == 'EMPTY':
                    block['csl_parent_bone'] = bone
                    block.parent_type = 'OBJECT'
                    block.parent = parent
                    block.matrix_parent_inverse = inverse
                elif bone and parent.type == 'ARMATURE':
                    require(bone in parent.data.bones, '目标缺少参考骨骼 ' + bone)
                    block.parent = parent
                    block.parent_type = 'BONE'
                    block.parent_bone = bone
                    block.matrix_parent_inverse = inverse
                    if 'csl_parent_bone' in block:
                        del block['csl_parent_bone']
            for mod in block.modifiers:
                if mod.type != 'NODES' or not mod.node_group:
                    continue
                for port in mod.node_group.interface.items_tree:
                    if port.item_type == 'SOCKET' and port.in_out == 'INPUT':
                        socket = getattr(mod.properties.inputs, port.identifier, None)
                        value = getattr(socket, 'value', None)
                        if isinstance(value, bpy.types.ID) and value in mapping:
                            socket.value = mapping[value]
        for data in (block, getattr(block, 'node_tree', None)):
            anim = getattr(data, "animation_data", None)
            if anim:
                for fc in anim.drivers:
                    for var in fc.driver.variables:
                        for t in var.targets:
                            if t.id in mapping:
                                t.id = mapping[t.id]
            if isinstance(data, bpy.types.NodeTree):
                for node in data.nodes:
                    for key in ("object", "camera"):
                        if getattr(node, key, None) in mapping:
                            setattr(node, key, mapping[getattr(node, key)])
                    for socket in node.inputs:
                        v = getattr(socket, "default_value", None)
                        if isinstance(v, bpy.types.ID) and v in mapping:
                            socket.default_value = mapping[v]
    return references


def scene_settings(source, scene, undo, references=()):
    for a, b, keys in (
        (source.render, scene.render, ("engine", "use_compositing", "film_transparent",
                                       "use_motion_blur", "use_freestyle")),
        (source.eevee, scene.eevee, ("taa_render_samples", "taa_samples", "use_raytracing", "use_fast_gi")),
        (source.view_settings, scene.view_settings, ("view_transform", "look", "exposure", "gamma",
                                                      "use_curve_mapping")),
        (source, scene, ("world",)),
    ):
        for key in keys:
            if hasattr(a, key):
                change(undo, b, key, getattr(a, key))
    for lamp in source.objects:
        proxy = lamp.type == 'EMPTY' and lamp.name.startswith('HeadLightProxy')
        if lamp in references:
            scene.collection.objects.link(lamp)
            undo.callback(scene.collection.objects.unlink, lamp)
        elif proxy or lamp.type == 'LIGHT':
            require(lamp.parent is None, f"来源灯光或代理有父级：{lamp.name}")
            scene.collection.objects.link(lamp)
            undo.callback(scene.collection.objects.unlink, lamp)


def compositor(source, ctx, undo):
    layer = ctx.view_layer
    change(undo, layer, "use_pass_z", source.view_layers[0].use_pass_z)
    for aov in source.view_layers[0].aovs:
        out = layer.aovs.get(aov.name)
        if out is None:
            out = layer.aovs.add()
            out.name = aov.name
            undo.callback(layer.aovs.remove, out)
            out.type = aov.type
        require(out.type == aov.type and out.is_valid, "AOV 类型或名称冲突 " + aov.name)
    layer.update_render_passes()
    effects = ctx.scene.compositor_effects
    if source.compositor_effects:
        for old in effects:
            change(undo, old, "enable_for_render", False)
            change(undo, old, "enable_for_preview", False)
    for original in source.compositor_effects:
        tree = original.node_group
        require(tree, "来源合成器缺少节点组")
        for node in tree.nodes:
            if node.type == 'R_LAYERS':
                node.scene = ctx.scene
                node.layer = layer.name
        new = effects.new(original.name)
        undo.callback(effects.remove, new)
        new.node_group = tree
        inputs(original, new)
        new.enable_for_render = original.enable_for_render
        new.enable_for_preview = original.enable_for_preview
        tree.update_tag()
    layer.update()


def prepare_assets(new_ids, pack):
    require(not any(x.library for x in new_ids), "来源包含外链库，请先在来源副本中本地化")
    for img in bpy.data.images:
        if img in new_ids and img.source == 'FILE' and not img.packed_file:
            filename = Path(bpy.path.abspath(img.filepath))
            require(filename.is_file(), "贴图缺失 " + str(filename))
            if pack:
                img.pack()
                require(img.packed_file, "贴图打包失败 " + img.name)


def source_path(filepath):
    require(filepath, "请选择来源文件")
    path = Path(bpy.path.abspath(filepath)).resolve()
    require(path.suffix.lower() in {".blend", ".aha"}, "请选择 .aha 或 .blend 文件")
    require(path.is_file(), "找不到来源文件，请重新选择")
    require(not bpy.data.filepath or path != Path(bpy.data.filepath).resolve(), "来源不能是当前打开的工程")
    return path


def _verify_part(src, obj, legacy, force):
    kind = src.data.get('kind') if FORMAT in src.data else FIX if legacy else profile(src.data)
    generic = kind in (None, portable.GENERIC)
    rig = obj.find_armature()
    if not generic:
        require('頭' in rig.data.bones, '此预设需要目标骨架包含「頭」骨骼')
    if force:
        require(generic, "强行套用仅支持「通用同拓扑」来源（.aha 或通用 .blend）")
        baseline = None
    elif FORMAT in src.data:
        baseline = verify_compact(src, obj)
    elif generic:
        baseline = portable.verify(src, obj, False)
    else:
        baseline = verify_preset(src, obj) if legacy else verify_mesh(src, obj)
    if kind in PROFILES:
        extras = src.data if FORMAT in src.data else {}
        if FORMAT not in src.data:
            portable.encode_fields(src.data, extras, FIELDS)
        baseline = baseline, portable.verify_fields(extras, obj)
    return kind, baseline


def inspect_source(ctx, path, obj, before, pack, force=False):
    name = getattr(ctx.window_manager, "csl_source_object", "")
    source, src, arm, legacy = load_source(path, obj, force=force, source_object=name)
    rig = obj.find_armature()
    kind, baseline = _verify_part(src, obj, legacy, force)
    parts = [(src, obj, kind, baseline)]
    skipped = []
    if FORMAT in src.data and source.get('csl_parts', 1) > 1:
        targets = [o for o in ctx.view_layer.objects if o != obj and o.type == 'MESH'
                   and o.find_armature() == rig and o.data.polygons]
        for part in source.objects:
            if part == src or part.type != 'MESH' or FORMAT not in part.data:
                continue
            label = part.data['csl_origin']
            pairs = [(part, o) for o in targets if _matches(part, o)]
            if not pairs:
                require(not any(o.name == label for o in targets), '同名网格拓扑不符：' + label)
                skipped.append(label)
                continue
            _, target = _choose(pairs, label)
            require(all(target != pair[1] for pair in parts), '多个来源对应同一目标：' + label)
            require(transfer_record(target) is None and all(x.is_editable and not x.override_library
                    for x in (target, target.data)), '网格已套用或不可编辑：' + target.name)
            require(any(m.type == 'ARMATURE' and m.object == rig for m in target.modifiers),
                    '缺少骨架修改器：' + target.name)
            for mod in part.modifiers:
                require(mod.type == 'NODES' and mod.node_group and mod.name not in target.modifiers,
                        '修改器缺失或冲突：' + target.name + '/' + mod.name)
            parts.append((part, target, *_verify_part(part, target, False, force)))
    new_ids = render_dependencies(source, src, before, [p[0] for p in parts[1:]])
    require(not any(o in new_ids and o.type == 'MESH' and FORMAT in o.data and
                    all(o != p[0] for p in parts) for o in source.objects),
            '已匹配网格依赖缺失的配件，无法单独套用')
    for block in new_ids:
        if isinstance(block, bpy.types.Object) and block.type == "EMPTY" and block.parent == arm:
            bone = block.get("csl_parent_bone") or (block.parent_bone if block.parent_type == "BONE" else "")
            require(not bone or bone in rig.data.bones, "目标缺少参考骨骼 " + bone)
        for owner in (block, getattr(block, "node_tree", None)):
            anim = getattr(owner, 'animation_data', None)
            if anim:
                for fc in anim.drivers:
                    for var in fc.driver.variables:
                        for target in var.targets:
                            if target.id == arm and target.bone_target:
                                require(target.bone_target in rig.data.bones,
                                        '目标缺少驱动骨骼 ' + target.bone_target)
    prepare_assets(new_ids, pack)
    for aov in source.view_layers[0].aovs:
        existing = ctx.view_layer.aovs.get(aov.name)
        require(not existing or (existing.type == aov.type and existing.is_valid),
                "AOV 类型或名称冲突 " + aov.name)
    for effect in source.compositor_effects:
        require(effect.node_group, "来源合成器缺少节点组")
    return source, arm, parts, new_ids, skipped


def details(source, src, kind, obj, force=False):
    mode = PROFILES[kind][0] if kind in PROFILES else "fix46 V6" if kind == FIX else "通用同拓扑"
    fur = src.modifiers.get("Shell Fur")
    out = {
        "mode": ("强行套用 · " + mode) if force else mode,
        "fur_layers": int(fur.properties.inputs.Socket_1.value)
                      if kind in PROFILES and fur and fur.type == 'NODES' and fur.show_render
                      and hasattr(fur.properties.inputs, "Socket_1") else 0,
        "source_mesh": src.data.get("csl_origin", src.get("csl_source_name", src.name)),
        "from_slots": len(obj.material_slots),
        "to_slots": len(src.material_slots),
        "modifiers": sum(m.type != 'ARMATURE' for m in src.modifiers),
        "lights": sum(o.type == 'LIGHT' for o in source.objects),
        "effects": len(source.compositor_effects),
        "aovs": " / ".join(a.name for a in source.view_layers[0].aovs),
    }
    if force:
        out["force"] = True
    return out


def _summary(parts, skipped):
    return {"mesh_count": len(parts), "skipped_meshes": "、".join(skipped),
            "matched_meshes": "、".join(p[1].name for p in parts)}


def _apply_part(source, scene, path, part, summary, force, clean_suffix, undo):
    src, obj, kind, baseline = part
    legacy = kind == FIX
    old = {"source": str(path), "version": VERSION, "engine": scene.render.engine,
           **details(source, src, kind, obj, force=force),
           "view_transform": scene.view_settings.view_transform,
           "look": scene.view_settings.look, "exposure": scene.view_settings.exposure,
           "gamma": scene.view_settings.gamma, "world": scene.world,
           "slots": {str(i): m for i, m in enumerate(obj.data.materials)}}
    if force and kind in (None, portable.GENERIC):
        old.update(portable.force_apply(src, obj, undo))
    elif legacy:
        apply_preset(src, obj, baseline, undo)
    elif kind in (None, portable.GENERIC):
        portable.apply(src, obj, baseline, undo)
    else:
        mesh_data, (data, pending) = baseline
        transfer_mesh(src, obj, mesh_data, undo)
        if pending:
            mesh = obj.data
            created = []
            undo.callback(portable.restore, mesh, [], created, None, None,
                          mesh.color_attributes.active_color_name, mesh.color_attributes.default_color_name)
            portable.apply_fields(mesh, data, pending, created)
            mesh.update()
    # 毛领用静置位置计算壳层法线，不能只复制修改器。
    if src.add_rest_position_attribute:
        change(undo, obj, "add_rest_position_attribute", True)
    modifiers(src, obj, undo)
    if clean_suffix:
        clean_material_suffix(obj, undo)
    old.update(summary)
    obj[MARK] = {k: v for k, v in old.items() if v is not None}
    undo.callback(obj.__delitem__, MARK)
    obj.update_tag()


def preflight(ctx, filepath, force=False):
    obj, _ = target_model(ctx)
    require(transfer_record(obj) is None, "该网格已有移植记录")
    path = source_path(filepath)
    before = set(bpy.data.user_map())
    try:
        source, _, parts, _, skipped = inspect_source(ctx, path, obj, before, False, force=force)
        src, _, kind, _ = parts[0]
        return {**details(source, src, kind, obj, force=force), **_summary(parts, skipped)}
    finally:
        cleanup(before)


def transfer(ctx, filepath, pack=True, force=False, clean_suffix=True):
    start = perf_counter()
    obj, rig = target_model(ctx)
    scene = ctx.scene
    path = source_path(filepath)
    existing = transfer_record(obj)
    if existing is not None:
        require(existing["source"] == str(path), "已移植其他来源，请撤销后重试")
        return False

    before = set(bpy.data.user_map())
    try:
        with ExitStack() as undo:
            source, arm, parts, new_ids, skipped = inspect_source(ctx, path, obj, before, pack, force=force)
            mapping = {source: scene, arm: rig}
            mapping.update((p[0], p[1]) for p in parts)
            references = remap(new_ids, mapping)
            summary = _summary(parts, skipped)
            for part in parts:
                _apply_part(source, scene, path, part, summary, force, clean_suffix, undo)
            scene_settings(source, scene, undo, references)
            compositor(source, ctx, undo)
            ctx.view_layer.update()
            undo.pop_all()
    finally:
        cleanup(before)
    ctx.view_layer.update()
    obj[MARK]["elapsed"] = round(perf_counter() - start, 3)
    return True
