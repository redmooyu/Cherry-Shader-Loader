# SPDX-License-Identifier: GPL-3.0-or-later
"""Topology-checked mesh attributes for node-based characters, independent of node names."""
import json
import numpy as np

from .mesh import read, require, shared, signature, uv

GENERIC = 'matched_mesh'
# Columns describe the Blender RNA storage for each attribute, not shader-specific names.
TYPES = {
    'FLOAT': ('value', 1, np.float32),
    'INT': ('value', 1, np.int32),
    'BOOLEAN': ('value', 1, np.bool_),
    'FLOAT_VECTOR': ('vector', 3, np.float32),
    'FLOAT2': ('vector', 2, np.float32),
    'FLOAT_COLOR': ('color', 4, np.float32),
    'BYTE_COLOR': ('color_srgb', 4, np.float32),
}
RESERVED = {'position', 'material_index', 'sharp_face', 'sharp_edge', 'custom_normal',
            'uv_seam', 'crease_edge', 'crease_vert', 'bevel_weight_edge', 'bevel_weight_vert'}


def values(attr):
    require(attr.data_type in TYPES, f"渲染属性 {attr.name} 的类型 {attr.data_type} 暂不支持")
    return read(attr.data, *TYPES[attr.data_type])


def attributes(mesh):
    for attr in mesh.attributes:
        if not attr.is_internal and attr.name not in RESERVED and attr.name not in mesh.uv_layers:
            yield attr


def topology(mesh):
    return {
        '顶点坐标': signature(read(mesh.vertices, 'co', 3, np.float32)),
        '面角顺序': signature(read(mesh.loops, 'vertex_index')),
        '面序': signature(read(mesh.polygons, 'loop_start')),
        '面材质分区': signature(read(mesh.polygons, 'material_index')),
        '法线': signature(read(mesh.corner_normals, 'vector', 3, np.float32)),
        **{'UV ' + layer.name: signature(uv(mesh, layer.name)) for layer in mesh.uv_layers},
    }


def face_uv_centroids(mesh, uv_name):
    uvs = read(mesh.uv_layers[uv_name].data, 'uv', 2, np.float32).reshape(-1, 2)
    ls = read(mesh.polygons, 'loop_start')
    lt = read(mesh.polygons, 'loop_total')
    poly_ids = np.repeat(np.arange(len(ls), dtype=np.int32), lt)
    cnt = lt.astype(np.float64)
    su = np.bincount(poly_ids, weights=uvs[:, 0], minlength=len(ls)) / cnt
    sv = np.bincount(poly_ids, weights=uvs[:, 1], minlength=len(ls)) / cnt
    return np.stack([su, sv], axis=1)


def face_position_centroids(mesh):
    co = read(mesh.vertices, 'co', 3, np.float32).reshape(-1, 3)
    vi = read(mesh.loops, 'vertex_index')
    ls = read(mesh.polygons, 'loop_start')
    lt = read(mesh.polygons, 'loop_total')
    loop_co = co[vi].astype(np.float64)
    sums = np.add.reduceat(loop_co, ls, axis=0) if len(ls) else np.zeros((0, 3))
    return (sums / lt[:, None]).astype(np.float32)


def encode(src, data):
    mesh = src.data
    require(mesh.polygons and src.material_slots, "通用移植需要有面和材质的网格")
    require(all(slot.link == 'DATA' and slot.material for slot in src.material_slots),
            "通用移植不支持空材质槽或物体级材质")
    data['layout'] = json.dumps(topology(mesh), ensure_ascii=False)
    data['kind'] = GENERIC
    encode_fields(mesh, data)
    # 供「强行套用」按 UV 面心重映射面材质分区使用（不影响严格模式的校验）
    mi = read(mesh.polygons, 'material_index').astype(np.int32)
    data['mat_indices'] = mi.tolist()
    data['face_centroids'] = face_position_centroids(mesh).ravel().tolist()
    if mesh.uv_layers:
        active = mesh.uv_layers.active
        render = next((u.name for u in mesh.uv_layers if u.active_render), None)
        uv_name = (active.name if active else None) or render or mesh.uv_layers[0].name
        data['active_uv'] = active.name if active else mesh.uv_layers[0].name
        data['render_uv'] = render or mesh.uv_layers[0].name
        data['uv_centroid_layer'] = uv_name
        data['uv_centroids'] = face_uv_centroids(mesh, uv_name).ravel().tolist()


def encode_fields(mesh, data, exclude=()):
    specs = []
    for attr in attributes(mesh):
        if attr.name in exclude:
            continue
        i = len(specs)
        require(attr.domain in {'POINT','FACE','CORNER','EDGE'}, '不支持属性域 ' + attr.domain)
        if attr.domain == 'EDGE':
            data['edges'] = signature(read(mesh.edges, 'vertices', 2))
        specs.append((attr.name, attr.domain, attr.data_type))
        data[f'attr_{i}'] = values(attr).tobytes()
    data['fields'] = json.dumps(specs, ensure_ascii=False)
    if mesh.color_attributes.active_color:
        data['active_color'] = mesh.color_attributes.active_color.name
        data['render_color'] = mesh.color_attributes.default_color_name


def verify(src, obj, packed):
    data = src.data if packed else {}
    if not packed:
        encode(src, data)
    mesh = obj.data
    require(len(src.material_slots) == len(obj.material_slots), '目标材质槽数量不符')
    require(all(slot.link == 'DATA' and slot.material for slot in obj.material_slots),
            "目标有空材质槽或物体级材质")
    actual = topology(mesh)
    for key, digest in json.loads(data['layout']).items():
        require(actual.get(key) == digest, f'{key}不一致，未写入目标')
    return verify_fields(data, obj)


def verify_fields(data, obj):
    mesh = obj.data
    if 'edges' in data:
        require(signature(read(mesh.edges, 'vertices', 2)) == data['edges'], '边顺序不一致')
    domains = {'POINT': len(mesh.vertices), 'FACE': len(mesh.polygons),
               'CORNER': len(mesh.loops), 'EDGE': len(mesh.edges)}
    pending = []
    for i, (name, domain, typ) in enumerate(json.loads(data.get('fields', '[]'))):
        require(typ in TYPES and domain in domains and name not in RESERVED
                and name and not name.startswith('.'), '预设属性无效 ' + name)
        prop, width, dtype = TYPES[typ]
        array = np.frombuffer(data[f'attr_{i}'], dtype=dtype).copy()
        require(len(array) == domains[domain] * width, '属性长度不匹配 ' + name)
        attr = mesh.attributes.get(name)
        if attr:
            require(attr.domain == domain and attr.data_type == typ and np.array_equal(values(attr), array),
                    f"目标已有不同的 {name} 属性，已保留原数据")
        else:
            require(name not in obj.vertex_groups, '属性与目标顶点组同名 ' + name)
            pending.append((name, domain, typ, prop, array))
    return data, pending


def restore(mesh, materials, created, active, render, active_color, default_color):
    for name in reversed(created):
        mesh.attributes.remove(mesh.attributes[name])
    for i, mat in enumerate(materials):
        mesh.materials[i] = mat
    if active:
        mesh.uv_layers.active = mesh.uv_layers[active]
        mesh.uv_layers[render].active_render = True
    if active_color:
        mesh.color_attributes.active_color_name = active_color
        mesh.color_attributes.default_color_name = default_color
    mesh.update()


def apply(src, obj, baseline, undo):
    data, pending = baseline
    mesh = obj.data
    created = []
    if shared(mesh):
        undo.callback(setattr, obj, 'data', mesh)
        mesh = obj.data = mesh.copy()
    else:
        undo.callback(restore, mesh, list(mesh.materials), created,
                      mesh.uv_layers.active.name if mesh.uv_layers else None,
                      next((u.name for u in mesh.uv_layers if u.active_render), None),
                      mesh.color_attributes.active_color_name, mesh.color_attributes.default_color_name)
    for i, mat in enumerate(src.data.materials):
        mesh.materials[i] = mat
    apply_fields(mesh, data, pending, created)
    if 'active_uv' in data:
        mesh.uv_layers.active = mesh.uv_layers[data['active_uv']]
        mesh.uv_layers[data['render_uv']].active_render = True
    mesh.update()


def _source_face_meta(src):
    """返回 (源面材质索引, 源 UV 面心 Nx2, UV 层名, 源 3D 面心 Nx3)。兼容精简 .aha 与普通 .blend 来源。"""
    data = src.data
    if not len(data.polygons):
        mi = np.array(data['mat_indices'], dtype=np.int32) if 'mat_indices' in data and len(data['mat_indices']) else None
        uvc = np.array(data['uv_centroids'], dtype=np.float32).reshape(-1, 2) if 'uv_centroids' in data and len(data['uv_centroids']) else None
        pc = np.array(data['face_centroids'], dtype=np.float32).reshape(-1, 3) if 'face_centroids' in data and len(data['face_centroids']) else None
        return mi, uvc, data.get('uv_centroid_layer', None), pc
    mi = read(data.polygons, 'material_index').astype(np.int32)
    layer = (data.uv_layers.active.name if data.uv_layers.active else
             ('UVMap' if 'UVMap' in data.uv_layers else (data.uv_layers[0].name if data.uv_layers else None)))
    uvc = face_uv_centroids(data, layer) if layer else None
    pc = face_position_centroids(data)
    return mi, uvc, layer, pc


def force_apply(src, obj, undo):
    """强行套用：跳过严格拓扑哈希，按 3D 面心 + UV 面心联合最近邻映射来源面材质分区并覆写材质与渲染属性。"""
    from mathutils import Vector
    from mathutils.kdtree import KDTree

    mesh = obj.data
    data = src.data
    if len(data.polygons):
        # 来源是普通 .blend 的真实网格：现场编码 fields/layout/UV 配置等，
        # 与精简 .aha 中预编码的数据保持同一格式，避免漏写渲染属性与退化为近似面映射。
        encoded = {}
        encode(src, encoded)
        data = encoded
    require(mesh.polygons, "目标网格没有面")
    src_mi, src_uvc, src_uv_name, src_pc = _source_face_meta(src)
    src_mats = list(src.data.materials)
    require(src_mats and all(m is not None for m in src_mats), "预设材质槽为空")
    n_src_faces = len(src_mi) if src_mi is not None else (len(src_pc) if src_pc is not None else (len(src_uvc) if src_uvc is not None else 0))
    n_tgt_faces = len(mesh.polygons)

    face_map = None
    max_uv_err = 0.0
    max_pos_err = 0.0
    has_tgt_uv = bool(mesh.uv_layers) and src_uvc is not None and len(src_uvc) == n_src_faces
    t_uvc = None
    if has_tgt_uv:
        tgt_uv_name = src_uv_name if (src_uv_name and src_uv_name in mesh.uv_layers) else (
            mesh.uv_layers.active.name if mesh.uv_layers.active else mesh.uv_layers[0].name)
        t_uvc = face_uv_centroids(mesh, tgt_uv_name)

    # 快速精确路径：面序(loop_start)与全部来源 UV 哈希均一致时，面与面 1:1 对应，无需最近邻猜测
    layout = json.loads(data.get('layout', '{}')) if 'layout' in data else {}
    exact_order = False
    if layout.get('面序') and n_tgt_faces == n_src_faces:
        exact_order = signature(read(mesh.polygons, 'loop_start')) == layout['面序']
        for key, digest in layout.items():
            if key.startswith('UV ') and exact_order:
                lname = key[3:]
                if lname in mesh.uv_layers:
                    exact_order = signature(uv(mesh, lname)) == digest

    if exact_order:
        face_map = np.arange(n_tgt_faces, dtype=np.int32)
    elif src_pc is not None and len(src_pc) == n_src_faces and n_src_faces > 0:
        t_pc = face_position_centroids(mesh)
        kd = KDTree(n_src_faces)
        for i, (x, y, z) in enumerate(src_pc):
            kd.insert(Vector((float(x), float(y), float(z))), i)
        kd.balance()
        k = min(16, n_src_faces)
        cand_lists = []
        for i, (x, y, z) in enumerate(t_pc):
            cands = kd.find_n(Vector((float(x), float(y), float(z))), k)
            scored = []
            for _, idx, dpos in cands:
                duv = float(np.hypot(float(t_uvc[i][0] - src_uvc[idx][0]), float(t_uvc[i][1] - src_uvc[idx][1]))) if has_tgt_uv else 0.0
                scored.append((dpos + 0.05 * duv, idx, dpos, duv))
            scored.sort(key=lambda t: (round(t[0], 9), t[1]))
            cand_lists.append(scored)
        # 贪心 1:1 分配，避免多个目标面重复映射到同一个重叠源面
        fm = np.empty(n_tgt_faces, dtype=np.int32)
        used = np.zeros(n_src_faces, dtype=np.bool_)
        order = sorted(range(n_tgt_faces), key=lambda i: cand_lists[i][0][0])
        for i in order:
            chosen = next((c for c in cand_lists[i] if not used[c[1]]), cand_lists[i][0])
            used[chosen[1]] = True
            fm[i] = chosen[1]
            max_uv_err = max(max_uv_err, chosen[3])
            max_pos_err = max(max_pos_err, chosen[2])
        face_map = fm
    elif has_tgt_uv and n_src_faces > 0:
        kd = KDTree(n_src_faces)
        for i, (u, v) in enumerate(src_uvc):
            kd.insert(Vector((float(u), float(v), 0.0)), i)
        kd.balance()
        fm = np.empty(n_tgt_faces, dtype=np.int32)
        errs = np.empty(n_tgt_faces, dtype=np.float64)
        for i, (u, v) in enumerate(t_uvc):
            _, idx, dist = kd.find(Vector((float(u), float(v), 0.0)))
            fm[i] = idx
            errs[i] = dist
        face_map = fm
        max_uv_err = float(errs.max())
    elif src_mi is not None and n_tgt_faces == n_src_faces:
        face_map = np.arange(n_tgt_faces, dtype=np.int32)

    # 1) 材质槽数量对齐并全部覆写为预设材质（link 强制 DATA）
    orig_materials = list(mesh.materials)
    orig_links = [s.link for s in obj.material_slots]

    def restore_slots():
        while len(mesh.materials) > len(orig_materials):
            mesh.materials.pop()
        while len(mesh.materials) < len(orig_materials):
            mesh.materials.append(None)
        for i, m in enumerate(orig_materials):
            mesh.materials[i] = m

    undo.callback(restore_slots)
    while len(mesh.materials) < len(src_mats):
        mesh.materials.append(src_mats[0])
    for i, mat in enumerate(src_mats):
        mesh.materials[i] = mat
    while len(mesh.materials) > len(src_mats):
        mesh.materials.pop()
    for i, s in enumerate(obj.material_slots):
        if s.link != 'DATA':
            orig_link = orig_links[i] if i < len(orig_links) else 'DATA'
            undo.callback(setattr, s, 'link', orig_link)
            s.link = 'DATA'

    # 2) 面材质分区：优先按匹配的源面取源 material_index；无源分区数据时保留目标原索引（夹取到合法槽范围）
    orig_mi = read(mesh.polygons, 'material_index').copy()
    undo.callback(lambda m=mesh, arr=orig_mi: m.polygons.foreach_set('material_index', arr))
    if face_map is not None and src_mi is not None:
        new_mi = np.clip(src_mi[face_map], 0, len(src_mats) - 1).astype(np.int32)
        method = ('exact_order' if exact_order else ('pos_uv_kdtree' if src_pc is not None else ('uv_kdtree' if src_uvc is not None else 'face_index')))
    else:
        new_mi = np.clip(orig_mi, 0, len(src_mats) - 1).astype(np.int32)
        method = 'keep_target'
    mesh.polygons.foreach_set('material_index', new_mi)

    # 3) 渲染属性：不存在的直接建，已存在但值不同的强制覆写（与目标同名顶点组冲突时拒绝）
    # 注意：沿用上方 data（普通 .blend 来源时已替换为 encode 结果），不可再赋回 src.data
    specs = json.loads(data.get('fields', '[]'))
    domains = {'POINT': len(mesh.vertices), 'FACE': n_tgt_faces,
               'CORNER': len(mesh.loops), 'EDGE': len(mesh.edges)}
    created = []
    touched = []  # (name, domain, typ, old_array_or_None)
    for i, (name, domain, typ) in enumerate(specs):
        require(typ in TYPES and domain in domains and name not in RESERVED
                and name and not name.startswith('.'), '预设属性无效 ' + name)
        prop, width, dtype = TYPES[typ]
        raw = np.frombuffer(data[f'attr_{i}'], dtype=dtype).copy()
        src_count = len(raw) // width
        target_count = domains[domain]
        if src_count != target_count:
            require(domain == 'FACE' and face_map is not None and src_count == n_src_faces,
                    f"强行套用：属性 {name} 长度与目标不匹配（{src_count} vs {target_count}），仅支持面属性重映射")
            raw = raw.reshape(-1, width)[face_map].ravel()
        require(name not in obj.vertex_groups, '属性与目标顶点组同名 ' + name)
        old = mesh.attributes.get(name)
        if old is not None and (old.domain != domain or old.data_type != typ):
            old_backup = (name, old.domain, old.data_type, values(old).copy())
            mesh.attributes.remove(old)
            undo.callback(lambda n=name, d=old_backup[1], t=old_backup[2], a=old_backup[3]: _restore_attr(mesh, n, d, t, a))
        else:
            old_backup = None
        if old is None:
            attr = mesh.attributes.new(name, typ, domain)
            created.append(attr.name)
            undo.callback(mesh.attributes.remove, attr)
        else:
            old_arr = values(old).copy()
            touched.append((name, domain, typ, old_arr))
            attr = old
        attr.data.foreach_set(prop, raw)

    if 'active_color' in data and data['active_color'] in mesh.color_attributes:
        mesh.color_attributes.active_color_name = data['active_color']
        if 'render_color' in data and data['render_color'] in mesh.color_attributes:
            mesh.color_attributes.default_color_name = data['render_color']
    if 'active_uv' in data and data['active_uv'] in mesh.uv_layers:
        mesh.uv_layers.active = mesh.uv_layers[data['active_uv']]
        if 'render_uv' in data and data['render_uv'] in mesh.uv_layers:
            mesh.uv_layers[data['render_uv']].active_render = True
    mesh.update()
    return {'face_map_method': method, 'max_uv_match_err': round(max_uv_err, 6),
            'max_pos_match_err': round(max_pos_err, 6)}


def _restore_attr(mesh, name, domain, data_type, arr):
    attr = mesh.attributes.get(name) or mesh.attributes.new(name, data_type, domain)
    attr.data.foreach_set(TYPES[data_type][0], arr)


def apply_fields(mesh, data, pending, created):
    for name, domain, typ, field, array in pending:
        attr = mesh.attributes.new(name, typ, domain)
        created.append(attr.name)
        require(attr.name == name, '属性名称冲突 ' + name)
        attr.data.foreach_set(field, array)
    if 'active_color' in data:
        mesh.color_attributes.active_color_name = data['active_color']
        mesh.color_attributes.default_color_name = data['render_color']
