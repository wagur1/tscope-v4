#!/usr/bin/env python3
"""Build T-SCOPE v4 Lu-2024 Draw.io diagrams directly from v3's Page-6 & Preprocessing XML with minimal edits."""

from pathlib import Path
import re
import urllib.parse
import xml.etree.ElementTree as ET
from PIL import Image


def _set_style_kv(style: str, updates: dict[str, str]) -> str:
    parts = [p for p in style.split(";") if p]
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        if "=" in p:
            k, _v = p.split("=", 1)
            if k in updates:
                out.append(f"{k}={updates[k]}")
                seen.add(k)
            else:
                out.append(p)
        else:
            out.append(p)
    for k, v in updates.items():
        if k not in seen:
            out.append(f"{k}={v}")
    return ";".join(out) + ";"


def _find_cell(root: ET.Element, cell_id: str) -> ET.Element:
    for el in root.iter("mxCell"):
        if el.attrib.get("id") == cell_id:
            return el
    raise KeyError(f"mxCell id={cell_id!r} not found")


def _set_geom(cell: ET.Element, **attrs: str) -> None:
    geo = cell.find("mxGeometry")
    if geo is None:
        raise RuntimeError(f"mxGeometry missing on {cell.attrib.get('id')}")
    for k, v in attrs.items():
        geo.set(k, str(v))


def _set_edge_points(cell: ET.Element, pts: list[tuple[float, float]]) -> None:
    geo = cell.find("mxGeometry")
    if geo is None:
        raise RuntimeError(f"mxGeometry missing on {cell.attrib.get('id')}")
    for child in list(geo):
        geo.remove(child)
    ET.SubElement(geo, "mxPoint", {"x": f"{pts[0][0]:.1f}", "y": f"{pts[0][1]:.1f}", "as": "sourcePoint"})
    ET.SubElement(geo, "mxPoint", {"x": f"{pts[-1][0]:.1f}", "y": f"{pts[-1][1]:.1f}", "as": "targetPoint"})
    if len(pts) > 2:
        arr = ET.SubElement(geo, "Array", {"as": "points"})
        for px, py in pts[1:-1]:
            ET.SubElement(arr, "mxPoint", {"x": f"{px:.1f}", "y": f"{py:.1f}"})


def build_v4_pipeline_drawio(v3_png: Path, out_drawio: Path) -> None:
    im = Image.open(v3_png)
    if "mxfile" not in im.info:
        raise RuntimeError(f"No embedded mxfile metadata in {v3_png}")
    raw_xml = urllib.parse.unquote(im.info["mxfile"])
    mx_root = ET.fromstring(raw_xml)
    diagrams = mx_root.findall("diagram")
    if len(diagrams) < 6:
        raise RuntimeError(f"Expected >= 6 diagram pages in {v3_png}, got {len(diagrams)}")

    page6 = diagrams[5]
    assert page6.attrib.get("id") == "hBU6cHgYou0I4_7Of5pa"

    # Build fresh single-page mxfile wrapper around Page-6
    new_root = ET.Element(
        "mxfile",
        {
            "host": "app.diagrams.net",
            "agent": "Antigravity",
            "version": "24.7.17",
            "pages": "1",
        },
    )
    new_root.append(page6)

    root_node = page6.find("mxGraphModel/root")
    assert root_node is not None

    # High-level overall view inside Preprocessing Module (Spatial + Temporal macro-blocks)
    remove_ids = {
        "v_27", "grp_28", "v_29", "v_30", "v_31", "v_32", "e_33",
        "grp_34", "v_35", "v_36", "v_37", "v_38", "e_39",
        "grp_40", "v_41", "v_42", "v_43", "v_44", "v_45", "e_46",
        "grp_47", "v_48", "v_49", "v_50", "v_51", "e_52",
        "grp_53", "v_54", "v_55", "v_56", "v_57", "e_58", "e_59",
        "v_133", "e_134",
        "v_60", "grp_61", "v_62", "v_63", "v_64", "v_65", "e_66", "v_67",
        "grp_68", "v_69", "v_70", "v_71", "v_72", "e_73", "v_74",
        "grp_75", "v_76", "v_77", "v_78", "v_79", "e_80", "v_81",
        "grp_82", "v_83", "v_84", "v_85", "v_86",
        "v_115", "v_119", "v_120", "e_121",
    }
    for el in list(root_node):
        if el.attrib.get("id") in remove_ids:
            root_node.remove(el)

    v12 = _find_cell(page6, "v_12")
    _set_geom(v12, x="184", y="56", width="510", height="308")

    # Input Video: explicit 32-frame GOP and frame routing to Spatial (I_t) & Temporal (I_t, I_{t-1})
    v22 = _find_cell(page6, "v_22")
    v22.set("value", "{<i>I</i><sub>0</sub>, …, <i>I</i><sub><i>t</i>−1</sub>, <i>I</i><sub><i>t</i></sub>, …, <i>I</i><sub><i>T</i>−1</sub>}")
    v22.set("style", _set_style_kv(v22.attrib["style"], {"fontSize": "12"}))
    _set_geom(v22, x="14", y="250", width="144", height="22")

    v23 = _find_cell(page6, "v_23")
    v23.set("value", '<b>Input Video</b><br/><span style="font-size:11.5px;font-weight:normal;">(<i>T</i> = 32 GOP)</span>')
    v23.set("style", _set_style_kv(v23.attrib["style"], {"fontSize": "14.5", "fontStyle": "0"}))
    _set_geom(v23, x="20", y="274", width="132", height="36")

    _set_edge_points(_find_cell(page6, "e_24"), [(148.0, 206.0), (172.0, 206.0)])
    _set_edge_points(_find_cell(page6, "e_25"), [(172.0, 206.0), (172.0, 128.0), (236.0, 128.0)])
    _set_edge_points(_find_cell(page6, "e_26"), [(172.0, 206.0), (172.0, 284.0), (236.0, 284.0)])
    _add_text(root_node, "v_in_spat_v4", "<b><i>I</i><sub><i>t</i></sub></b>", 196, 106, 30, 18, size=13.0, color="#111111")
    _add_text(root_node, "v_in_temp_v4", "<b><i>I</i><sub><i>t</i></sub>, <i>I</i><sub><i>t</i>−1</sub></b>", 186, 262, 48, 18, size=12.5, color="#111111")

    # Two macro-blocks in matching borderless Lu-2024 pastel palette & Times New Roman font
    _add_box(
        root_node,
        "box_spatial_v4",
        '<b style="font-size:15px;color:#111111;">Spatial Module</b>'
        '<div style="margin-top:5px;font-size:12px;color:#222222;line-height:132%;">'
        'Semantic &amp; Motion Encoding<br/>Foreground Refinement &amp; Mask</div>',
        236,
        80,
        230,
        96,
        "#BDD0F0",
        "none",
        sw=0.0,
        rounded=1,
    )
    box_sp = _find_cell(page6, "box_spatial_v4")
    box_sp.set("style", _set_style_kv(box_sp.attrib["style"], {"strokeColor": "none", "arcSize": "14"}))

    _add_box(
        root_node,
        "box_temporal_v4",
        '<b style="font-size:15px;color:#111111;">Temporal Module</b>'
        '<div style="margin-top:5px;font-size:12px;color:#222222;line-height:132%;">'
        'Motion Alignment &amp; Temporal State<br/>Background Stabilization</div>',
        236,
        236,
        230,
        96,
        "#C2DEA8",
        "none",
        sw=0.0,
        rounded=1,
    )
    box_tp = _find_cell(page6, "box_temporal_v4")
    box_tp.set("style", _set_style_kv(box_tp.attrib["style"], {"strokeColor": "none", "arcSize": "14"}))

    # Align explicit alpha-blending elements cleanly to the two macro-blocks
    _set_geom(_find_cell(page6, "v_131"), x="544", y="98", width="24", height="24")
    _set_edge_points(_find_cell(page6, "e_129"), [(466.0, 110.0), (544.0, 110.0)])
    _add_text(
        root_node,
        "v_iobj_v4",
        "<i>I</i><sub>obj,<i>t</i></sub>",
        478,
        91,
        54,
        16,
        size=11.5,
        color="#111111",
    )

    _set_geom(_find_cell(page6, "v_135"), x="522", y="152", width="68", height="42")
    _set_geom(_find_cell(page6, "v_136"), x="592", y="164", width="32", height="18")
    _set_edge_points(_find_cell(page6, "e_132"), [(466.0, 152.0), (494.0, 152.0), (494.0, 173.0), (522.0, 173.0)])
    _set_edge_points(_find_cell(page6, "e_137"), [(556.0, 152.0), (556.0, 122.0)])
    _set_edge_points(_find_cell(page6, "e_138"), [(556.0, 194.0), (556.0, 218.0)])
    _set_geom(_find_cell(page6, "v_139"), x="532", y="218", width="48", height="22")
    _set_edge_points(_find_cell(page6, "e_140"), [(556.0, 240.0), (556.0, 272.0)])
    _set_geom(_find_cell(page6, "v_143"), x="544", y="272", width="24", height="24")
    _set_edge_points(_find_cell(page6, "e_141"), [(466.0, 284.0), (544.0, 284.0)])

    v142 = _find_cell(page6, "v_142")
    v142.set("style", _set_style_kv(v142.attrib["style"], {"fontSize": "11.5"}))
    _set_geom(v142, x="478", y="265", width="54", height="16")

    _set_edge_points(_find_cell(page6, "e_147"), [(568.0, 110.0), (648.0, 110.0), (648.0, 194.0)])
    _set_edge_points(_find_cell(page6, "e_149"), [(655.0, 196.0), (655.0, 100.0), (568.0, 100.0)])
    _set_edge_points(_find_cell(page6, "e_150"), [(568.0, 284.0), (648.0, 284.0), (648.0, 228.0)])
    _set_edge_points(_find_cell(page6, "e_152"), [(655.0, 226.0), (655.0, 294.0), (568.0, 294.0)])

    # Render '+' node on top of edge endpoints so dashes don't overlap its rim
    v146 = _find_cell(page6, "v_146")
    root_node.remove(v146)
    root_node.append(v146)

    # Fix 2: Route green dashed Delta-QP (addroi) from A_t^eff to BOTH Traditional Codec & Proxy Network
    e_dqp = ET.SubElement(
        root_node,
        "mxCell",
        {
            "id": "e_dqp_v4",
            "value": "",
            "style": (
                "rounded=0;html=1;strokeColor=#1F7A4C;strokeWidth=1.6;"
                "endArrow=block;endFill=1;endSize=4.0;jettySize=auto;"
                "dashed=1;dashPattern=4 3;"
            ),
            "edge": "1",
            "parent": "1",
        },
    )
    e_geo = ET.SubElement(e_dqp, "mxGeometry", {"relative": "1", "as": "geometry"})
    ET.SubElement(e_geo, "mxPoint", {"x": "582.0", "y": "152.0", "as": "sourcePoint"})
    ET.SubElement(e_geo, "mxPoint", {"x": "908.0", "y": "75.0", "as": "targetPoint"})
    arr = ET.SubElement(e_geo, "Array", {"as": "points"})
    ET.SubElement(arr, "mxPoint", {"x": "582.0", "y": "64.0"})
    ET.SubElement(arr, "mxPoint", {"x": "908.0", "y": "64.0"})

    e_dqp_proxy = ET.SubElement(
        root_node,
        "mxCell",
        {
            "id": "e_dqp_proxy_v4",
            "value": "",
            "style": (
                "rounded=0;html=1;strokeColor=#1F7A4C;strokeWidth=1.6;"
                "endArrow=block;endFill=1;endSize=4.0;jettySize=auto;"
                "dashed=1;dashPattern=4 3;"
            ),
            "edge": "1",
            "parent": "1",
        },
    )
    ep_geo = ET.SubElement(e_dqp_proxy, "mxGeometry", {"relative": "1", "as": "geometry"})
    ET.SubElement(ep_geo, "mxPoint", {"x": "852.0", "y": "64.0", "as": "sourcePoint"})
    ET.SubElement(ep_geo, "mxPoint", {"x": "880.0", "y": "278.0", "as": "targetPoint"})
    parr = ET.SubElement(ep_geo, "Array", {"as": "points"})
    ET.SubElement(parr, "mxPoint", {"x": "852.0", "y": "278.0"})

    v_dqp = ET.SubElement(
        root_node,
        "mxCell",
        {
            "id": "v_dqp_v4",
            "value": "Halo+QG ΔQP (addroi: x265/x264)",
            "style": (
                "text;html=1;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;"
                "fontFamily=Times New Roman;fontColor=#1F7A4C;fontSize=11.5;fontStyle=3;"
            ),
            "vertex": "1",
            "parent": "1",
        },
    )
    ET.SubElement(v_dqp, "mxGeometry", {"x": "654.0", "y": "41.0", "width": "206.0", "height": "18.0", "as": "geometry"})

    e_leg = ET.SubElement(
        root_node,
        "mxCell",
        {
            "id": "e_127_v4",
            "value": "",
            "style": (
                "rounded=0;html=1;strokeColor=#1F7A4C;strokeWidth=1.6;"
                "endArrow=block;endFill=1;endSize=4.5;jettySize=auto;"
                "dashed=1;dashPattern=4 3;"
            ),
            "edge": "1",
            "parent": "1",
        },
    )
    l_geo = ET.SubElement(e_leg, "mxGeometry", {"relative": "1", "as": "geometry"})
    ET.SubElement(l_geo, "mxPoint", {"x": "1218.0", "y": "404.0", "as": "sourcePoint"})
    ET.SubElement(l_geo, "mxPoint", {"x": "1256.0", "y": "404.0", "as": "targetPoint"})

    v_leg = ET.SubElement(
        root_node,
        "mxCell",
        {
            "id": "v_128_v4",
            "value": "ROI ΔQP (addroi)",
            "style": (
                "text;html=1;strokeColor=none;fillColor=none;align=left;verticalAlign=middle;"
                "fontFamily=Times New Roman;fontColor=#111111;fontSize=14;fontStyle=1;"
            ),
            "vertex": "1",
            "parent": "1",
        },
    )
    ET.SubElement(v_leg, "mxGeometry", {"x": "1262.0", "y": "391.0", "width": "250.0", "height": "24.0", "as": "geometry"})

    # Traditional Codec subtitle
    v98 = _find_cell(page6, "v_98")
    v98.set("value", "non-differentiable (x265/x264; ZS: VP9/AV1)")
    v98.set("style", _set_style_kv(v98.attrib["style"], {"fontSize": "11.5"}))
    _set_geom(v98, x="865", y="168", width="234", height="24")

    # Unified Machine Visual Tasks block (Teacher + Zero-Shot in one clean block)
    _set_geom(_find_cell(page6, "v_18"), x="1214", y="56", width="176", height="244")

    v116 = _find_cell(page6, "v_116")
    v116.set(
        "value",
        '<b style="font-size:12.5px;color:#A3320B;">Faster-RCNN (Teacher)</b>'
        '<div style="border-top:1px dashed #6AA84F;margin:8px 12px 7px 12px;"></div>'
        '<i style="font-size:11.5px;color:#1E4620;"><b>Zero-Shot Tasks</b></i>'
        '<div style="margin-top:4px;font-size:11px;color:#111111;line-height:138%;">'
        'YOLOv8s · RT-DETR<br/>FCOS · RetinaNet<br/>ByteTrack (MOT)<br/>Mask R-CNN · YOLO-seg</div>',
    )
    v116.set(
        "style",
        "rounded=1;arcSize=12;whiteSpace=wrap;html=1;fillColor=#C2DEA8;strokeColor=none;"
        "fontFamily=Times New Roman;align=center;verticalAlign=middle;",
    )
    _set_geom(v116, x="1226", y="72", width="152", height="212")

    _set_edge_points(_find_cell(page6, "e_113"), [(1176.0, 110.0), (1226.0, 110.0)])
    _set_edge_points(_find_cell(page6, "e_114"), [(1226.0, 126.0), (1195.0, 126.0), (1195.0, 313.0), (1176.0, 313.0)])
    _set_edge_points(_find_cell(page6, "e_117"), [(1378.0, 178.0), (1414.0, 178.0)])
    _set_geom(_find_cell(page6, "v_118"), x="1414", y="142", width="114", height="72")

    v122 = _find_cell(page6, "v_122")
    v122.set("value", "Boxes, Track IDs<br/>&amp; Inst. Masks")
    v122.set("style", _set_style_kv(v122.attrib["style"], {"align": "center", "fontSize": "13"}))
    _set_geom(v122, x="1406", y="220", width="130", height="38")

    _add_text(
        root_node,
        "v_tgrad_v4",
        "Teacher<br>grad only",
        1124,
        194,
        68,
        28,
        size=10.5,
        color="#D62728",
        align="right",
        style_flag=2,
    )

    ET.indent(new_root, space="  ")
    out_drawio.write_text(ET.tostring(new_root, encoding="unicode"), encoding="utf-8")
    print(f"Wrote {out_drawio}")


def _add_slab_stack(
    root: ET.Element,
    gid: str,
    x: float,
    y: float,
    h_front: float,
    dx: float,
    dy: float,
    slices: list[tuple[float, str, str, str]],
) -> None:
    total_t = sum(s[0] for s in slices)
    w = total_t + dx
    h = h_front + dy
    grp = ET.SubElement(
        root,
        "mxCell",
        {"id": gid, "value": "", "style": "group;connectable=0;", "vertex": "1", "connectable": "0", "parent": "1"},
    )
    ET.SubElement(
        grp, "mxGeometry", {"x": f"{x:.1f}", "y": f"{y:.1f}", "width": f"{w:.1f}", "height": f"{h:.1f}", "as": "geometry"}
    )

    last_side = slices[-1][3]
    c_side = ET.SubElement(
        root,
        "mxCell",
        {
            "id": f"{gid}_side",
            "value": "",
            "style": (
                f"shape=mxgraph.basic.polygon;polyCoords=[[0,{dy/h:.4f}],[1,0],[1,{h_front/h:.4f}],[0,1]];"
                f"polyline=0;fillColor={last_side};strokeColor=#222222;strokeWidth=1.15;rounded=0;"
            ),
            "vertex": "1",
            "parent": gid,
        },
    )
    ET.SubElement(
        c_side,
        "mxGeometry",
        {"x": f"{total_t:.1f}", "y": "0.0", "width": f"{dx:.1f}", "height": f"{h:.1f}", "as": "geometry"},
    )

    ox = 0.0
    for idx, (t, front_hex, top_hex, _side_hex) in enumerate(slices):
        tw = t + dx
        c_top = ET.SubElement(
            root,
            "mxCell",
            {
                "id": f"{gid}_top{idx}",
                "value": "",
                "style": (
                    f"shape=mxgraph.basic.polygon;polyCoords=[[0,1],[{dx/tw:.4f},0],[1,0],[{t/tw:.4f},1]];"
                    f"polyline=0;fillColor={top_hex};strokeColor=#222222;strokeWidth=1.15;rounded=0;"
                ),
                "vertex": "1",
                "parent": gid,
            },
        )
        ET.SubElement(
            c_top,
            "mxGeometry",
            {"x": f"{ox:.1f}", "y": "0.0", "width": f"{tw:.1f}", "height": f"{dy:.1f}", "as": "geometry"},
        )
        c_front = ET.SubElement(
            root,
            "mxCell",
            {
                "id": f"{gid}_front{idx}",
                "value": "",
                "style": (
                    f"rounded=0;whiteSpace=wrap;html=1;fillColor={front_hex};strokeColor=#222222;"
                    "strokeWidth=1.15;fontFamily=Times New Roman;fontColor=#111111;fontSize=13;fontStyle=1;"
                ),
                "vertex": "1",
                "parent": gid,
            },
        )
        ET.SubElement(
            c_front,
            "mxGeometry",
            {"x": f"{ox:.1f}", "y": f"{dy:.1f}", "width": f"{t:.1f}", "height": f"{h_front:.1f}", "as": "geometry"},
        )
        ox += t


def _add_text(
    root: ET.Element,
    cid: str,
    value: str,
    x: float,
    y: float,
    w: float,
    h: float,
    size: float = 13.5,
    color: str = "#111111",
    align: str = "center",
    style_flag: int = 0,
) -> None:
    st = (
        f"text;html=1;strokeColor=none;fillColor=none;align={align};verticalAlign=middle;"
        f"fontFamily=Times New Roman;fontColor={color};fontSize={size};"
    )
    if style_flag:
        st += f"fontStyle={style_flag};"
    el = ET.SubElement(root, "mxCell", {"id": cid, "value": value, "style": st, "vertex": "1", "parent": "1"})
    ET.SubElement(
        el, "mxGeometry", {"x": f"{x:.1f}", "y": f"{y:.1f}", "width": f"{w:.1f}", "height": f"{h:.1f}", "as": "geometry"}
    )


def _add_box(
    root: ET.Element,
    cid: str,
    value: str,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    stroke: str,
    sw: float = 1.3,
    size: float = 12.0,
    rounded: int = 1,
    dashed: int = 0,
    color: str = "#111111",
) -> None:
    st = (
        f"rounded={rounded};whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth={sw};"
        f"dashed={dashed};fontFamily=Times New Roman;fontColor={color};fontSize={size};align=center;verticalAlign=middle;"
    )
    el = ET.SubElement(root, "mxCell", {"id": cid, "value": value, "style": st, "vertex": "1", "parent": "1"})
    ET.SubElement(
        el, "mxGeometry", {"x": f"{x:.1f}", "y": f"{y:.1f}", "width": f"{w:.1f}", "height": f"{h:.1f}", "as": "geometry"}
    )


def _add_edge(
    root: ET.Element,
    cid: str,
    pts: list[tuple[float, float]],
    stroke: str = "#000000",
    sw: float = 1.7,
    dashed: int = 0,
    end_arrow: str = "block",
    end_size: float = 4.0,
) -> None:
    st = (
        f"rounded=0;html=1;strokeColor={stroke};strokeWidth={sw};dashed={dashed};"
        f"endArrow={end_arrow};endFill=1;endSize={end_size};jettySize=auto;"
    )
    el = ET.SubElement(root, "mxCell", {"id": cid, "value": "", "style": st, "edge": "1", "parent": "1"})
    geo = ET.SubElement(el, "mxGeometry", {"relative": "1", "as": "geometry"})
    ET.SubElement(geo, "mxPoint", {"x": f"{pts[0][0]:.1f}", "y": f"{pts[0][1]:.1f}", "as": "sourcePoint"})
    ET.SubElement(geo, "mxPoint", {"x": f"{pts[-1][0]:.1f}", "y": f"{pts[-1][1]:.1f}", "as": "targetPoint"})
    if len(pts) > 2:
        arr = ET.SubElement(geo, "Array", {"as": "points"})
        for px, py in pts[1:-1]:
            ET.SubElement(arr, "mxPoint", {"x": f"{px:.1f}", "y": f"{py:.1f}"})


def build_v4_preprocessing_drawio(v3_prep_drawio: Path, out_drawio: Path) -> None:
    src_root = ET.parse(v3_prep_drawio).getroot()
    st_v11 = _find_cell(src_root, "v_11").attrib["style"]
    st_v12 = _find_cell(src_root, "v_12").attrib["style"]
    st_v108 = _find_cell(src_root, "v_108").attrib["style"]

    mx = ET.Element("mxfile", {"host": "app.diagrams.net", "agent": "Antigravity", "version": "24.7.17"})
    diag = ET.SubElement(mx, "diagram", {"id": "waguri-lu2024-fig3-v4", "name": "Page-2: Preprocessing Module v4"})
    gm = ET.SubElement(
        diag,
        "mxGraphModel",
        {
            "dx": "1180",
            "dy": "595",
            "grid": "0",
            "gridSize": "10",
            "guides": "1",
            "tooltips": "1",
            "connect": "1",
            "arrows": "1",
            "fold": "1",
            "page": "0",
            "pageScale": "1",
            "pageWidth": "1180",
            "pageHeight": "595",
            "background": "#FFFFFF",
            "math": "0",
            "shadow": "0",
            "adaptiveColors": "none",
        },
    )
    root = ET.SubElement(gm, "root")
    ET.SubElement(root, "mxCell", {"id": "0"})
    ET.SubElement(root, "mxCell", {"id": "1", "parent": "0"})

    bg = ET.SubElement(
        root,
        "mxCell",
        {"id": "p2_backdrop", "value": "", "style": "rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=none;", "vertex": "1", "parent": "1"},
    )
    ET.SubElement(bg, "mxGeometry", {"x": "0.0", "y": "0.0", "width": "1180.0", "height": "595.0", "as": "geometry"})

    AMBER = ("#F5CBA7", "#FAE5D3", "#D9935B")
    BLUE = ("#A2ACE2", "#C5CCF0", "#8694D4")
    GREEN = ("#C5E0B4", "#E2F0D9", "#A9D18E")
    TEAL = ("#8CC7C0", "#B8DFDA", "#6BAFA7")
    YELLOW = ("#F9E79F", "#FCF3CF", "#E6CE72")

    # 1. Inputs & IRLS
    v11 = ET.SubElement(root, "mxCell", {"id": "v_11", "value": "", "style": st_v11, "vertex": "1", "parent": "1"})
    ET.SubElement(v11, "mxGeometry", {"x": "18.0", "y": "172.0", "width": "38.0", "height": "142.0", "as": "geometry"})
    v12 = ET.SubElement(root, "mxCell", {"id": "v_12", "value": "", "style": st_v12, "vertex": "1", "parent": "1"})
    ET.SubElement(v12, "mxGeometry", {"x": "32.0", "y": "178.0", "width": "38.0", "height": "142.0", "as": "geometry"})
    _add_text(root, "lbl_in", "<i><b>I</b></i><sub><i><b>t</b></i></sub> , <i><b>I</b></i><sub><i><b>t</b></i>−1</sub>", 12, 324, 78, 24, size=14.5)

    _add_box(root, "box_irls", "<b>6-DOF IRLS</b><br>Warp + Coring<br>(FP32)", 102, 214, 88, 66, "#F9E79F", "#222222", sw=1.3, size=11.5)
    _add_edge(root, "e_in_irls", [(70, 247), (102, 247)], sw=1.8)
    _add_edge(root, "e_in_top", [(84, 247), (84, 62), (706, 62)], sw=1.8)
    _add_text(root, "lbl_it_top", "<i>I</i><sub><i>t</i></sub> (3)", 108, 40, 54, 20, size=13)
    _add_edge(root, "e_in_res", [(84, 247), (84, 382), (224, 382)], sw=1.8)
    _add_text(root, "lbl_it_res", "<i>I</i><sub><i>t</i></sub> (3, ImageNet norm)", 88, 358, 134, 20, size=12)

    # 2. Top Lane: Background Stabilization + FiLM Conditioner
    _add_box(root, "box_cond", "SeverityConditioner (family, <i>s</i>) → FiLM cond <i>c</i> (64)", 224, 82, 310, 28, "#F8FAFC", "#64748B", sw=1.2, dashed=1, size=12, color="#334155")
    _add_slab_stack(root, "slab_blur", 706, 28, 50, 16, 15, [(7, *YELLOW)])
    _add_text(root, "lbl_blur", "2-Scale Blur (3)", 660, 6, 116, 20, size=13)
    _add_edge(root, "e_blur_ema", [(729, 62), (856, 62)], sw=1.7)
    _add_edge(root, "e_bg_prev", [(788, 44), (856, 44)], stroke="#0F766E", sw=1.6)
    _add_text(root, "lbl_bg_prev", "<i>bg</i><sub><i>t</i>−1</sub><sup>w</sup>", 776, 20, 62, 20, size=13, color="#0F766E")
    _add_slab_stack(root, "slab_ema", 856, 28, 50, 16, 15, [(9, *TEAL)])
    _add_text(root, "lbl_ema", "Locked BG EMA (<i>I</i><sub>bg,<i>t</i></sub>)", 800, 6, 150, 20, size=13)
    _add_edge(root, "e_ema_blend", [(881, 62), (1046, 62), (1046, 206)], sw=1.8)
    _add_text(root, "lbl_ibg", "<i>I</i><sub>bg,<i>t</i></sub>", 954, 40, 44, 20, size=13)

    # 3. Upper-Middle Lane: Stream B Motion-Detail FiLM (H -> H/2 -> H/4)
    _add_edge(root, "e_irls_m1", [(190, 247), (224, 247)], sw=1.8)
    _add_text(root, "lbl_mc6", "[<i>I</i><sub><i>t</i></sub>, Δ<i>I</i><sub>MC</sub>] (6)", 134, 182, 86, 20, size=11.5)
    _add_slab_stack(root, "slab_m1", 224, 178, 86, 24, 22, [(8, *BLUE), (8, *BLUE)])
    _add_text(root, "lbl_m1", "48 (H)", 242, 156, 56, 20, size=13.5)
    _add_edge(root, "e_m1_m2", [(264, 244), (298, 244)], sw=1.7)

    _add_slab_stack(root, "slab_m2", 298, 204, 64, 20, 18, [(9, *BLUE), (9, *BLUE)])
    _add_text(root, "lbl_m2", "48 (H/2)", 316, 180, 66, 20, size=13.5)
    _add_edge(root, "e_m2_m4", [(336, 256), (376, 256)], sw=1.7)

    _add_slab_stack(root, "slab_m4", 376, 226, 46, 16, 14, [(11, *BLUE), (11, *BLUE)])
    _add_text(root, "lbl_m4", "96 (H/4)", 364, 202, 66, 20, size=13.5)
    _add_edge(root, "e_m4_fuse", [(414, 256), (620, 256)], sw=1.7)
    _add_text(root, "lbl_mot_cap", "<i>Motion FiLM Stream (H→H/4)</i>", 436, 234, 166, 20, size=12, color="#334155")

    # 4. Lower-Middle Lane: Stream A Pretrained ResNet-18 (H/2 -> H/4 -> H/8 -> H/16)
    _add_slab_stack(root, "slab_r1", 224, 336, 64, 20, 18, [(9, *AMBER), (9, *AMBER)])
    _add_text(root, "lbl_r1", "64 (H/2)", 212, 314, 62, 20, size=13)
    _add_edge(root, "e_r1_r2", [(262, 386), (298, 386)], sw=1.7)

    _add_slab_stack(root, "slab_r2", 298, 358, 46, 16, 14, [(10, *AMBER), (10, *AMBER)])
    _add_text(root, "lbl_r2", "64→96 (H/4)", 264, 334, 78, 20, size=12)
    _add_edge(root, "e_r2_r3", [(334, 395), (376, 395)], sw=1.7)

    _add_slab_stack(root, "slab_r3", 376, 375, 32, 12, 11, [(13, *AMBER), (13, *AMBER)])
    _add_text(root, "lbl_r3", "128→192<br>(H/8)", 358, 341, 70, 30, size=12)
    _add_edge(root, "e_r3_r4", [(414, 401), (460, 401)], sw=1.7)

    _add_slab_stack(root, "slab_r4", 460, 387, 22, 10, 9, [(16, *AMBER), (16, *AMBER)])
    _add_text(root, "lbl_r4", "256→192<br>(H/16)", 444, 353, 74, 30, size=12)
    _add_text(root, "lbl_r18_sub", "Pretrained ResNet-18 (ImageNet, Freeze BN, Layer4 Pruned)", 256, 420, 336, 18, size=11.5, color="#9A3412", style_flag=2)

    # 5. FPN Fusion & Warped H/4 ConvGRU
    _add_slab_stack(root, "slab_f8", 544, 330, 32, 12, 11, [(11, *GREEN), (11, *BLUE), (11, *BLUE)])
    _add_text(root, "lbl_f8", "192 Fuse (H/8)", 518, 306, 98, 20, size=13)
    _add_edge(root, "e_r4_f8", [(502, 403), (524, 403), (524, 357), (544, 357)], sw=1.7)
    _add_edge(root, "e_r3_f8_skip", [(414, 386), (436, 386), (436, 344), (544, 344)], stroke="#7B88D6", sw=1.7)

    _add_slab_stack(root, "slab_gru", 620, 226, 46, 16, 14, [(10, *GREEN), (12, *BLUE), (14, *TEAL)])
    _add_text(root, "lbl_gru", "192 (H/4)<br>Fuse + ConvGRU", 590, 184, 112, 36, size=12.5)
    _add_edge(root, "e_f8_gru", [(589, 352), (632, 352), (632, 286)], sw=1.7)
    _add_edge(root, "e_r2_gru_skip", [(334, 376), (348, 376), (348, 300), (606, 300), (606, 272), (620, 272)], stroke="#7B88D6", sw=1.7)
    _add_text(root, "lbl_p4", "<i>p</i><sub>4</sub> (96)", 444, 280, 56, 20, size=12, color="#4F5CA8")
    _add_edge(root, "e_h_prev", [(654, 318), (654, 286)], stroke="#0F766E", sw=1.7)
    _add_text(root, "lbl_h_prev", "<i>h</i><sub><i>t</i>−1</sub><sup>w</sup>", 658, 294, 42, 20, size=13, color="#0F766E", align="left")

    # 6. 2-Stage FiLM Decoder (H/4 -> H/2 -> H) & Skip Connections
    _add_edge(root, "e_gru_d2", [(672, 256), (712, 256)], sw=1.7)
    _add_slab_stack(root, "slab_d2", 712, 204, 64, 20, 18, [(9, *GREEN), (10, *BLUE), (10, *BLUE)])
    _add_text(root, "lbl_d2", "96 (H/2)", 726, 180, 62, 20, size=13.5)
    _add_edge(root, "e_d2_d1", [(761, 246), (802, 246)], sw=1.7)

    _add_slab_stack(root, "slab_d1", 802, 178, 86, 24, 22, [(8, *GREEN), (9, *BLUE), (9, *BLUE)])
    _add_text(root, "lbl_d1", "48 (H)", 818, 154, 54, 20, size=13.5)

    _add_edge(root, "e_skip_f1", [(240, 178), (240, 132), (811, 132), (811, 178)], stroke="#7B88D6", sw=1.7)
    _add_text(root, "lbl_skip_f1", "<i>f</i><sub>full</sub> (48)", 490, 112, 68, 20, size=12, color="#4F5CA8")
    _add_edge(root, "e_skip_m2", [(314, 204), (314, 154), (721, 154), (721, 204)], stroke="#7B88D6", sw=1.7)
    _add_text(root, "lbl_skip_m2", "<i>m</i><sub><i>H</i>/2</sub> (48)", 490, 155, 68, 20, size=12, color="#4F5CA8")
    _add_edge(root, "e_skip_c1", [(243, 418), (243, 440), (738, 440), (738, 286)], stroke="#7B88D6", sw=1.7)
    _add_text(root, "lbl_skip_c1", "<i>c</i><sub>1,<i>H</i>/2</sub> (64)", 620, 418, 76, 20, size=12, color="#4F5CA8")

    # 7. Multi-Head Output, Delta-QP (addroi), Explicit Alpha Blend & I_bar_t
    _add_edge(root, "e_d1_bg", [(852, 196), (868, 196), (868, 93)], sw=1.6)
    _add_text(root, "lbl_dbg", "Δ<sub>bg</sub>, gate", 872, 132, 64, 20, size=12, align="left")

    _add_edge(root, "e_d1_obj", [(852, 212), (900, 212)], sw=1.7)
    _add_box(root, "box_obj", "<b>obj_res (3)</b><br><i>I</i><sub>obj</sub> = <i>I</i><sub><i>t</i></sub> + Δ<sub>obj</sub>", 900, 190, 92, 40, "#EEF2FF", "#4F46E5", sw=1.3, size=11.5)

    _add_edge(root, "e_d1_attn", [(852, 266), (900, 266)], sw=1.7)
    _add_box(root, "box_attn", "<b>attn_head (1)</b><br>Smoothstep <i>A</i><sub><i>t</i></sub><sup>eff</sup>", 900, 246, 92, 42, "#ECFDF5", "#059669", sw=1.3, size=11.5)

    _add_edge(root, "e_dqp", [(946, 288), (946, 336)], stroke="#15803D", sw=1.7, dashed=1)
    _add_box(root, "box_dqp", "3×3 Halo + 16×16 QG<br><b>ΔQP (addroi) ∈ [0, +7.14]</b>", 876, 336, 140, 44, "#E6F4EA", "#15803D", sw=1.3, size=11.5, color="#14532D")

    _add_box(root, "box_blend", "<b><i>A</i><sub><i>t</i></sub><sup>eff</sup>·<i>I</i><sub>obj</sub></b><br>+ (1−<i>A</i><sub><i>t</i></sub><sup>eff</sup>)·<i>I</i><sub>bg</sub>", 1012, 206, 70, 56, "#FFF7ED", "#111111", sw=1.6, size=11.5)
    _add_edge(root, "e_obj_blend", [(992, 210), (1012, 222)], sw=1.7)
    _add_edge(root, "e_attn_blend", [(992, 266), (1012, 248)], sw=1.7)
    _add_edge(root, "e_blend_out", [(1082, 234), (1108, 234)], sw=1.8)

    v108 = ET.SubElement(root, "mxCell", {"id": "v_108", "value": "", "style": st_v108, "vertex": "1", "parent": "1"})
    ET.SubElement(v108, "mxGeometry", {"x": "1108.0", "y": "162.0", "width": "38.0", "height": "142.0", "as": "geometry"})
    _add_text(root, "lbl_out", '<span style="text-decoration:overline"><i><b>I</b></i></span><sub><i><b>t</b></i></sub>', 1100, 308, 54, 24, size=15.5)

    # 8. IWA P-Bypass Strip
    _add_box(
        root,
        "box_iwa",
        "<b>T-SCOPE IWA P-Bypass</b> (31/32 P-frames, −96.7% GMACs):  [<i>I</i><sub><i>t</i></sub>, Δ<i>I</i><sub>MC</sub>, <i>A</i><sub><i>t</i>−1</sub><sup>w</sup>] (7)  →  <i>inter_refine</i> H/2 (7→16→4)  →  (<i>A</i><sub><i>t</i></sub><sup>eff</sup>, Δ<sub>obj</sub>) + Reuse Δ<i>Q</i><sub>0</sub>",
        224,
        458,
        746,
        36,
        "#F0FDFA",
        "#0F766E",
        sw=1.5,
        dashed=1,
        size=12,
        color="#134E4A",
    )
    _add_edge(root, "e_iwa_blend", [(970, 476), (1046, 476), (1046, 262)], stroke="#0F766E", sw=1.6, dashed=1)

    # 9. Legend (2 rows x 3 columns)
    _add_slab_stack(root, "leg_amber", 130, 518, 15, 8, 7, [(22, *AMBER)])
    _add_text(root, "leg_amber_t", "Pretrained ResNet-18 (+1×1 Proj)", 168, 518, 250, 22, size=13, align="left")

    _add_slab_stack(root, "leg_blue", 470, 518, 15, 8, 7, [(22, *BLUE)])
    _add_text(root, "leg_blue_t", "FiLMConvBlock (cond <i>c</i>)", 508, 518, 220, 22, size=13, align="left")

    _add_slab_stack(root, "leg_green", 790, 518, 15, 8, 7, [(22, *GREEN)])
    _add_text(root, "leg_green_t", "↑ Bilinear Upsample + Conv", 828, 518, 230, 22, size=13, align="left")

    _add_slab_stack(root, "leg_yellow", 130, 552, 15, 8, 7, [(22, *YELLOW)])
    _add_text(root, "leg_yellow_t", "FP32 6-DOF IRLS / 2-Scale Blur", 168, 552, 250, 22, size=13, align="left")

    _add_slab_stack(root, "leg_teal", 470, 552, 15, 8, 7, [(22, *TEAL)])
    _add_text(root, "leg_teal_t", "Temporal ConvGRU (H/4) / BG EMA", 508, 552, 260, 22, size=13, align="left")

    _add_edge(root, "leg_skip_arr", [(790, 563), (826, 563)], stroke="#7B88D6", sw=1.8)
    _add_text(root, "leg_skip_t", "Copy & Concat Skip", 834, 552, 180, 22, size=13, align="left")

    ET.indent(mx, space="  ")
    out_drawio.write_text(ET.tostring(mx, encoding="unicode"), encoding="utf-8")
    print(f"Wrote {out_drawio}")


if __name__ == "__main__":
    v4_fig_dir = Path(__file__).resolve().parent
    v3_png = v4_fig_dir.parents[2] / "tscope-v3" / "docs" / "figures" / "fig_pipeline_overview_v2.png"
    v3_prep_drawio = v4_fig_dir.parents[2] / "tscope-v3" / "docs" / "figures" / "fig_tscope_preprocessing_lu2024.drawio"
    build_v4_pipeline_drawio(v3_png, v4_fig_dir / "fig_v4_pipeline_overview.drawio")
    build_v4_preprocessing_drawio(v3_prep_drawio, v4_fig_dir / "fig_tscope_preprocessing_lu2024.drawio")
