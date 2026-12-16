"""
Export Danceswap NetworkX graphs (single-style and multi-style fusion) to JSON
with precomputed `nx.spring_layout` 2D coordinates and normalized dancer poses
for the interactive web visualizer.
"""

import json
from pathlib import Path

import networkx as nx

from engine import ConfigDanceModel, DanceGraph, DanceState
from fusion import FusionGraph, FusionState, RoleModel

ROOT = Path(__file__).parent
TEMPLATE_PATH = ROOT / "web" / "visualizer.html"


def _normalize_layout(pos: dict[object, tuple[float, float]]) -> dict[object, tuple[float, float]]:
    if not pos:
        return {}
    xs = [float(p[0]) for p in pos.values()]
    ys = [float(p[1]) for p in pos.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = (max_x - min_x) or 1.0
    span_y = (max_y - min_y) or 1.0
    return {
        node: (
            round(0.08 + 0.84 * (float(p[0]) - min_x) / span_x, 4),
            round(0.08 + 0.84 * (float(p[1]) - min_y) / span_y, 4),
        )
        for node, p in pos.items()
    }


def _single_pose(s: DanceState) -> dict[str, object]:
    d = s.as_dict()
    return {
        "lead_foot": d.get("lead", "left"),
        "follow_foot": d.get("follow", "right"),
        "lane": d.get("lane", "in-line"),
        "facing": d.get("facing", "square"),
        "free_leg": d.get("follow_free_leg", "collected"),
        "leg_space": d.get("leg_space", "clear"),
        "embrace": d.get("embrace", "close"),
        "in_sync": True,
    }


def _single_group(s: DanceState) -> str:
    d = s.as_dict()
    if d.get("follow_free_leg", "collected") != "collected" or d.get("leg_space", "clear") != "clear":
        return "primed"
    if d.get("facing") == "cruzada":
        return "cruzada"
    if d.get("facing") in ("open-v-left", "open-v-right"):
        return "open-v"
    return "parallel" if d.get("lead") != d.get("follow") else "crossed"


def _fusion_pose(s: FusionState) -> dict[str, object]:
    ld, fd = s.lead.as_dict(), s.follow.as_dict()
    return {
        "lead_foot": ld.get("foot", "left"),
        "follow_foot": fd.get("foot", "right"),
        "lane": ld.get("lane", fd.get("lane", "in-line")),
        "facing": fd.get("facing", ld.get("facing", "square")),
        "free_leg": fd.get("free_leg", "collected"),
        "leg_space": "lead-in-path" if ld.get("frame") == "blocked" else "clear",
        "embrace": ld.get("embrace", fd.get("embrace", "close")),
        "in_sync": s.in_sync,
    }


def _fusion_group(s: FusionState) -> str:
    if not s.in_sync:
        return "async"
    ld, fd = s.lead.as_dict(), s.follow.as_dict()
    if fd.get("free_leg", "collected") != "collected" or ld.get("frame") == "blocked":
        return "primed"
    if fd.get("facing") == "cruzada":
        return "cruzada"
    if fd.get("facing") in ("open-v-left", "open-v-right"):
        return "open-v"
    return "parallel" if ld.get("foot") != fd.get("foot") else "crossed"


def _load_move_meta(*paths: Path) -> dict[str, dict[str, object]]:
    meta: dict[str, dict[str, object]] = {}
    for p in paths:
        raw = json.loads(p.read_text(encoding="utf-8"))
        for m in raw.get("moves", []):
            name = m["name"]
            if name not in meta:
                meta[name] = {
                    "description": m.get("description", ""),
                    "aliases": list(m.get("aliases", [])),
                }
    return meta


def export_single_graph(key: str, style_path: Path) -> dict[str, object]:
    model = ConfigDanceModel.from_json(style_path)
    dg = DanceGraph(model)
    pos = _normalize_layout(nx.spring_layout(dg.G.to_undirected(), seed=42, k=1.1, iterations=80))

    node_ids = {s: idx for idx, s in enumerate(dg.states)}
    nodes = []
    for s, idx in node_ids.items():
        d = s.as_dict()
        short = f"{d['lead'][0].upper()}{d['follow'][0].upper()} {d['lane'][:3]} {d['facing'][:4]}"
        if d.get("follow_free_leg", "collected") != "collected":
            short += "*"
        nodes.append({
            "id": idx,
            "label": s.label,
            "short": short,
            "x": pos[s][0],
            "y": pos[s][1],
            "group": _single_group(s),
            "pose": _single_pose(s),
            "state": d,
        })

    edges = []
    move_names: set[str] = set()
    for u, v, edge_key, data in dg.G.edges(keys=True, data=True):
        move_names.add(edge_key)
        edges.append([node_ids[u], node_ids[v], edge_key, data["move"].duration, data["move"].motion])

    stats = dg.stats()
    return {
        "key": key,
        "title": model.name,
        "kind": "single",
        "stats": {
            "states": stats["num_states"],
            "moves": stats["num_moves"],
            "sccs": stats["num_sccs"],
            "diameter": stats.get("diameter", "-"),
            "dead_ends": stats["dead_ends"],
            "embrace_desyncs": 0,
        },
        "moves": sorted(move_names),
        "move_meta": _load_move_meta(style_path),
        "nodes": nodes,
        "edges": edges,
    }


def export_fusion_graph(key: str, lead_path: Path, follow_path: Path) -> dict[str, object]:
    fg = FusionGraph(RoleModel.from_json(lead_path), RoleModel.from_json(follow_path))
    pos = _normalize_layout(nx.spring_layout(fg.G.to_undirected(), seed=42, k=1.2, iterations=80))

    node_ids = {s: idx for idx, s in enumerate(fg.states)}
    nodes = []
    for s, idx in node_ids.items():
        ld, fd = s.lead.as_dict(), s.follow.as_dict()
        short = f"L:{ld['foot'][0].upper()} F:{fd['foot'][0].upper()} {ld['embrace'][0].upper()}"
        if not s.in_sync:
            short += f" [{s.lead_busy}/{s.follow_busy}]"
        elif fd.get("facing", "square") != "square":
            short += f" {fd['facing'][:4]}"
        nodes.append({
            "id": idx,
            "label": s.label,
            "short": short,
            "x": pos[s][0],
            "y": pos[s][1],
            "group": _fusion_group(s),
            "pose": _fusion_pose(s),
            "state": {
                "lead": ld,
                "follow": fd,
                "lead_busy": s.lead_busy,
                "follow_busy": s.follow_busy,
                "in_sync": s.in_sync,
            },
        })

    edges = []
    move_names: set[str] = set()
    for u, v, _key, data in fg.G.edges(keys=True, data=True):
        jm = data["move"]
        if jm.lead_move != "(cont)":
            move_names.add(jm.lead_move)
        if jm.follow_move != "(cont)":
            move_names.add(jm.follow_move)
        edges.append([node_ids[u], node_ids[v], jm.name, jm.ticks, jm.motion])

    stats = fg.stats()
    return {
        "key": key,
        "title": fg.name,
        "kind": "fusion",
        "stats": {
            "states": stats["num_states"],
            "moves": stats["num_moves"],
            "sccs": stats["num_sccs"],
            "diameter": stats.get("diameter", "-"),
            "dead_ends": stats["dead_ends"],
            "embrace_desyncs": stats["embrace_desync_states"],
        },
        "moves": sorted(move_names),
        "move_meta": _load_move_meta(lead_path, follow_path),
        "nodes": nodes,
        "edges": edges,
    }


def _load_validated_sequences(graphs: list[dict[str, object]]) -> list[dict[str, object]]:
    seq_path = ROOT / "styles" / "sequences.json"
    if not seq_path.exists():
        return []
    raw = json.loads(seq_path.read_text(encoding="utf-8"))
    by_key = {g["key"]: g for g in graphs}
    validated: list[dict[str, object]] = []
    for entry in raw.get("sequences", []):
        seq = dict(entry)
        g = by_key.get(seq["graph"])
        if not g:
            raise ValueError(f"Sequence '{seq['id']}' references unknown graph '{seq['graph']}'")
        if seq.get("kind") == "manual":
            start_sub = seq["start"]
            start_node = next((n["id"] for n in g["nodes"] if start_sub in n["label"]), None)
            if start_node is None:
                raise ValueError(f"Sequence '{seq['id']}' start state not found: {start_sub}")
            adj: dict[int, list[tuple[int, str]]] = {n["id"]: [] for n in g["nodes"]}
            for u, v, mv, _t, _mo in g["edges"]:
                adj[u].append((v, mv))
            curr = start_node
            for step in seq["moves"]:
                mv_name = step[0] if isinstance(step, list) else step
                match = next((v for v, mv in adj[curr] if mv == mv_name or mv.startswith(f"L:{mv_name} ")), None)
                if match is None:
                    raise ValueError(f"Sequence '{seq['id']}' invalid move '{mv_name}' from node {curr} ({g['nodes'][curr]['label']})")
                curr = match
            seq["is_loop"] = curr == start_node
            seq["step_count"] = len(seq["moves"])
        else:
            seq["is_loop"] = seq.get("start") == seq.get("end") and seq.get("startIndex") == seq.get("endIndex")
            seq["step_count"] = seq.get("maxSteps", 4)
        validated.append(seq)
    return validated


def build_bundle() -> dict[str, object]:
    graphs = [
        export_single_graph("tango", ROOT / "styles" / "tango.json"),
        export_fusion_graph("uk_tango", ROOT / "roles" / "urbankiz_lead.json", ROOT / "roles" / "tango_follow.json"),
        export_fusion_graph("tango_tango", ROOT / "roles" / "tango_lead.json", ROOT / "roles" / "tango_follow.json"),
        export_fusion_graph("uk_uk", ROOT / "roles" / "urbankiz_lead.json", ROOT / "roles" / "urbankiz_follow.json"),
    ]
    sequences = _load_validated_sequences(graphs)
    return {"graphs": graphs, "sequences": sequences}


def export_html(output_path: Path) -> Path:
    bundle = build_bundle()
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    payload = json.dumps(bundle, separators=(",", ":"))
    html = template.replace("/*__DANCESWAP_DATA__*/{}", payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    bundle = build_bundle()
    payload = json.dumps(bundle, separators=(",", ":"))
    print(f"Exported {len(bundle['graphs'])} graphs + {len(bundle['sequences'])} validated sequences ({len(payload):,} bytes JSON)")
    for g in bundle["graphs"]:
        print(f"  - {g['key']:12s}: {g['stats']['states']} states, {g['stats']['moves']} moves")
