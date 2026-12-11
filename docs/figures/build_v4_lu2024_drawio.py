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

    # 1. Top-left branch title & pretrained ResNet-18 slab tint + channel labels
    v27 = _find_cell(page6, "v_27")
    v27.set("value", "ResNet-18 FiLM (H/16) + ConvGRU")
    v27.set("style", _set_style_kv(v27.attrib["style"], {"fontSize": "11.5"}))
    _set_geom(v27, x="196", y="62", width="248", height="18")

    # Warm pretrained amber tint on left ResNet-18 slabs (grp_28: v_29/30/31, grp_34: v_35/36/37)
    for side_id, top_id, front_id in [("v_29", "v_30", "v_31"), ("v_35", "v_36", "v_37")]:
        c_side = _find_cell(page6, side_id)
        c_top = _find_cell(page6, top_id)
        c_front = _find_cell(page6, front_id)
        c_side.set("style", _set_style_kv(c_side.attrib["style"], {"fillColor": "#D9935B"}))
        c_top.set("style", _set_style_kv(c_top.attrib["style"], {"fillColor": "#FAE5D3"}))
        c_front.set("style", _set_style_kv(c_front.attrib["style"], {"fillColor": "#F5CBA7"}))

    v32 = _find_cell(page6, "v_32")
    v32.set("value", "64")

    v38 = _find_cell(page6, "v_38")
    v38.set("value", "256")
    _set_geom(v38, x="260", width="28")

    # 2. Add green dashed Delta-QP (addroi) routing + legend entry (matching v3 Page-1 style)
    root_node = page6.find("mxGraphModel/root")
    assert root_node is not None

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
    ET.SubElement(e_geo, "mxPoint", {"x": "694.0", "y": "64.0", "as": "sourcePoint"})
    ET.SubElement(e_geo, "mxPoint", {"x": "908.0", "y": "75.0", "as": "targetPoint"})
    arr = ET.SubElement(e_geo, "Array", {"as": "points"})
    ET.SubElement(arr, "mxPoint", {"x": "908.0", "y": "64.0"})

    v_dqp = ET.SubElement(
        root_node,
        "mxCell",
        {
            "id": "v_dqp_v4",
            "value": "ΔQP (addroi)",
            "style": (
                "text;html=1;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;"
                "fontFamily=Times New Roman;fontColor=#1F7A4C;fontSize=12;fontStyle=3;"
            ),
            "vertex": "1",
            "parent": "1",
        },
    )
    ET.SubElement(v_dqp, "mxGeometry", {"x": "724.0", "y": "43.0", "width": "116.0", "height": "18.0", "as": "geometry"})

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

    # 3. Traditional Codec subtitle
    v98 = _find_cell(page6, "v_98")
    v98.set("value", "non-differentiable (x265/x264 · VP9/AV1)")
    v98.set("style", _set_style_kv(v98.attrib["style"], {"fontSize": "12"}))
    _set_geom(v98, x="865", y="168", width="234", height="24")

    # 4. Machine Visual Tasks card (5 Det + Tracking & InstSeg across 8 benchmarks)
    v116 = _find_cell(page6, "v_116")
    v116.set("value", "Faster-RCNN · YOLOv8s<br>RT-DETR · FCOS<br>RetinaNet")
    v116.set("style", _set_style_kv(v116.attrib["style"], {"fontSize": "12.5"}))

    v119 = _find_cell(page6, "v_119")
    v119.set("value", "Tracking & Seg.")

    v120 = _find_cell(page6, "v_120")
    v120.set("value", "ByteTrack (MOT)<br>Mask R-CNN · YOLO-seg<br>8 Multi-Domain Sets")
    v120.set("style", _set_style_kv(v120.attrib["style"], {"fontSize": "12"}))

    v122 = _find_cell(page6, "v_122")
    v122.set("value", "Track IDs &<br>Inst. Masks")
    _set_geom(v122, x="1418", y="244", width="116", height="38")

    ET.indent(new_root, space="  ")
    out_drawio.write_text(ET.tostring(new_root, encoding="unicode"), encoding="utf-8")
    print(f"Wrote {out_drawio}")


def update_v4_preprocessing_drawio(prep_drawio: Path) -> None:
    tree = ET.parse(prep_drawio)
    root = tree.getroot()

    v35 = _find_cell(root, "v_35")
    v35.set("value", "64/48")
    v35.set("style", _set_style_kv(v35.attrib["style"], {"fontSize": "14"}))
    _set_geom(v35, x="132.0", y="120.0", width="56.0", height="22.0")

    v43 = _find_cell(root, "v_43")
    v43.set("value", "128/96")
    v43.set("style", _set_style_kv(v43.attrib["style"], {"fontSize": "14"}))
    _set_geom(v43, x="196.0", y="178.0", width="64.0", height="22.0")

    v53 = _find_cell(root, "v_53")
    v53.set("value", "256 (H/16)")
    v53.set("style", _set_style_kv(v53.attrib["style"], {"fontSize": "13.5"}))
    _set_geom(v53, x="269.0", y="226.0", width="80.0", height="22.0")

    v63 = _find_cell(root, "v_63")
    v63.set("value", "192 Fuse")
    v63.set("style", _set_style_kv(v63.attrib["style"], {"fontSize": "13.5"}))
    _set_geom(v63, x="368.0", y="252.0", width="72.0", height="22.0")

    v114 = _find_cell(root, "v_114")
    v114.set("value", "↓ ResNet-18 / Stride-2")
    v114.set("style", _set_style_kv(v114.attrib["style"], {"fontSize": "13.5"}))
    _set_geom(v114, x="176.0", y="386.0", width="174.0", height="24.0")

    xml_str = ET.tostring(root, encoding="unicode")
    prep_drawio.write_text(xml_str, encoding="utf-8")
    print(f"Updated {prep_drawio}")


if __name__ == "__main__":
    v4_fig_dir = Path(__file__).resolve().parent
    v3_png = v4_fig_dir.parents[2] / "tscope-v3" / "docs" / "figures" / "fig_pipeline_overview_v2.png"
    build_v4_pipeline_drawio(v3_png, v4_fig_dir / "fig_v4_pipeline_overview.drawio")
    update_v4_preprocessing_drawio(v4_fig_dir / "fig_tscope_preprocessing_lu2024.drawio")
