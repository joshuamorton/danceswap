#!/usr/bin/env python3
"""
Style-agnostic CLI playground for Danceswap.

Examples:
  python3 cli.py stats
  python3 cli.py moves
  python3 cli.py centrality --top 8
  printf "back-walk\\nside-left\\noutside-right\\nforward-walk\\ncruzada\\nforward-walk\\nside-right\\ncollect\\n" | python3 cli.py validate - --start "left, right, in-line, square"
  python3 cli.py bridge "left, left, outside-right, square" "left, right, in-line, square" --forbid lead-weight-shift --forbid follow-weight-shift --max 3
  python3 cli.py loops --steps 15000 --min-len 3 --max-len 4
"""

import argparse
import sys
from pathlib import Path

from engine import ConfigDanceModel, DanceGraph, Sequence
from fusion import FusionGraph, RoleModel

DEFAULT_STYLE = Path(__file__).parent / "styles" / "tango.json"


def print_sequence(seq: Sequence) -> None:
    loop_tag = " [LOOP]" if seq.is_loop else ""
    print(f"Sequence ({len(seq.moves)} beats){loop_tag}:")
    print(f"  0. {seq.start.label}")
    for i, mv in enumerate(seq.moves, 1):
        print(f"  {i}. {mv.name:20s} -> {mv.next_state.label}")


def cmd_stats(graph: DanceGraph, _args: argparse.Namespace) -> None:
    s = graph.stats()
    print(f"=== {s['style']} State Graph (NetworkX MultiDiGraph) ===")
    print(f"  Reachable states : {s['num_states']}")
    print(f"  Legal moves      : {s['num_moves']}")
    print(f"  Out-degree       : avg {s['avg_out_degree']} (min {s['min_out_degree']}, max {s['max_out_degree']})")
    print(f"  SCCs             : {s['num_sccs']} (largest = {s['largest_scc']})")
    if "diameter" in s:
        print(f"  Diameter         : {s['diameter']} beats (worst-case bridge between any 2 states)")
    print(f"  Dead ends        : {s['dead_ends']}")
    if s["strongly_connected"]:
        print("  -> Strongly connected! Every valid state can reach every other state.")


def cmd_centrality(graph: DanceGraph, args: argparse.Namespace) -> None:
    dist = graph.state_centrality()
    print("=== State Centrality / Stationary Visit Probability (NetworkX PageRank) ===")
    for state, prob in dist[: args.top]:
        bar = "#" * int(prob * 250)
        print(f"  {state.label:56s}  {prob:6.2%}  {bar}")


def cmd_moves(graph: DanceGraph, _args: argparse.Namespace) -> None:
    print(f"=== {graph.model.name} Atomic Move Glossary ===")
    for spec in graph.model.move_glossary():
        print(f"  {spec.name:20s}  {spec.description}")


def _read_sequence_arg(source: str) -> str:
    if source == "-":
        return sys.stdin.read()
    path = Path(source)
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return source.replace("\\n", "\n")


def cmd_validate(graph: DanceGraph, args: argparse.Namespace) -> None:
    seq_text = _read_sequence_arg(args.sequence)
    if args.start:
        start = graph.model.parse_state(args.start)
        results = graph.validate_sequence(seq_text, start)
    else:
        results = graph.find_matching_sequences(seq_text)

    if not results:
        scope = f"from {args.start}" if args.start else "from ANY state"
        print(f"INVALID: sequence has no valid execution {scope}.")
        sys.exit(1)

    loops = [r for r in results if r.is_loop]
    print(f"VALID: matches {len(results)} starting state(s) ({len(loops)} closed loop(s)).\n")
    to_show = loops if (loops and not args.all) else results
    for seq in to_show[: args.limit]:
        print_sequence(seq)
        print()


def cmd_bridge(graph: DanceGraph, args: argparse.Namespace) -> None:
    start = graph.model.parse_state(args.start)
    end = graph.model.parse_state(args.end)

    sequences = graph.fill_gap(
        start,
        end,
        min_steps=args.min,
        max_steps=args.max,
        max_results=args.k,
        must_include=args.must or (),
        forbid=args.forbid or (),
    )
    if not sequences:
        print(f"No valid bridge found from ({start.label}) -> ({end.label}) in {args.min}..{args.max} steps.")
        return

    print(f"=== Bridging {start.label} ===")
    print(f"===       -> {end.label} ===")
    print(f"Found {len(sequences)} sequence(s):\n")
    for idx, seq in enumerate(sequences, 1):
        if args.verbose:
            print(f"--- Option {idx} ---")
            print_sequence(seq)
            print()
        else:
            print(f"  {idx:2d}. ({len(seq.moves)} beats) " + " -> ".join(seq.move_names))


def cmd_loops(graph: DanceGraph, args: argparse.Namespace) -> None:
    counts = graph.discover_common_loops(
        walk_steps=args.steps,
        min_len=args.min_len,
        max_len=args.max_len,
        seed=args.seed,
    )
    print(f"=== Common Dance Loops (Markov walk: {args.steps} steps, len {args.min_len}..{args.max_len}) ===")
    print(f"Unique canonical loops discovered: {len(counts)}\n")
    print("Top 12 most common loops:")
    for names, cnt in counts.most_common(12):
        print(f"  {cnt:5d}x  " + " -> ".join(names))

    rare = [names for names, c in counts.items() if c == 1 and len(names) >= max(4, args.min_len)]
    if rare:
        print(f"\nSample rare 1-off valid loops ({len(rare)} total):")
        for names in rare[:6]:
            print("  " + " -> ".join(names))


def cmd_fuse(args: argparse.Namespace) -> None:
    lead_model = RoleModel.from_json(args.lead)
    follow_model = RoleModel.from_json(args.follow)
    fg = FusionGraph(lead_model, follow_model)
    s = fg.stats()

    print(f"=== Fusion Graph: {s['style']} ===")
    print(f"  Reachable states : {s['num_states']} ({s['in_sync_states']} in-sync, {s['async_states']} async)")
    print(f"  Embrace desyncs  : {s['embrace_desync_states']}")
    print(f"  Joint moves      : {s['num_moves']} ({s['async_moves']} async/double-time)")
    print(f"  Avg out-degree   : {s['avg_out_degree']}")
    print(f"  SCCs             : {s['num_sccs']} (largest = {s['largest_scc']})")
    if "diameter" in s:
        print(f"  Diameter         : {s['diameter']} transitions")
    print(f"  Dead ends        : {s['dead_ends']}")

    if args.must:
        seed = fg.states[0]
        seqs = fg.fill_gap(
            seed,
            seed,
            min_steps=2,
            max_steps=args.max_steps,
            max_results=args.k,
            must_include=args.must,
        )
        print(f"\nSample loops from seed containing {args.must}:")
        if not seqs:
            print("  (none found within max-steps)")
        for idx, seq in enumerate(seqs, 1):
            print(f"  {idx:2d}. ({seq.total_ticks} ticks) " + "  ->  ".join(seq.move_names))

    if args.loops:
        counts = fg.discover_common_loops(walk_steps=args.walk_steps, min_len=2, max_len=4)
        print(f"\nTop 8 discovered fusion loops ({len(counts)} unique):")
        for names, cnt in counts.most_common(8):
            print(f"  {cnt:4d}x  " + "  ->  ".join(names))


def main() -> None:
    parser = argparse.ArgumentParser(description="Danceswap — config-driven dance state graph")
    parser.add_argument("--style", type=Path, default=DEFAULT_STYLE, help="Path to dance style JSON config")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("stats", help="Show state graph statistics").set_defaults(func=cmd_stats)
    sub.add_parser("moves", help="List all atomic moves").set_defaults(func=cmd_moves)

    p_cent = sub.add_parser("centrality", help="Show PageRank state centrality")
    p_cent.add_argument("--top", type=int, default=12, help="How many top states to show")
    p_cent.set_defaults(func=cmd_centrality)

    p_val = sub.add_parser("validate", help="Validate a newline-delimited move sequence")
    p_val.add_argument("sequence", help="Newline-delimited moves, path to file, or '-' for stdin")
    p_val.add_argument("--start", help="Optional start state, e.g. 'left, right, in-line, square'")
    p_val.add_argument("--all", action="store_true", help="Show non-loop matches even when loops exist")
    p_val.add_argument("--limit", type=int, default=3, help="Max traces to print")
    p_val.set_defaults(func=cmd_validate)

    p_br = sub.add_parser("bridge", help="Fill the gap between two states")
    p_br.add_argument("start", help="Start state, e.g. 'left, left, outside-right, square'")
    p_br.add_argument("end", help="End state, e.g. 'left, right, in-line, square'")
    p_br.add_argument("--min", type=int, default=1, help="Min steps")
    p_br.add_argument("--max", type=int, default=5, help="Max steps")
    p_br.add_argument("--k", type=int, default=8, help="Max results")
    p_br.add_argument("--must", action="append", help="Require move name(s) (repeatable)")
    p_br.add_argument("--forbid", action="append", help="Forbid move name(s) (repeatable)")
    p_br.add_argument("-v", "--verbose", action="store_true", help="Show full step-by-step traces")
    p_br.set_defaults(func=cmd_bridge)

    p_loops = sub.add_parser("loops", help="Discover common & rare dance loops via Markov walk")
    p_loops.add_argument("--steps", type=int, default=25000)
    p_loops.add_argument("--min-len", type=int, default=2)
    p_loops.add_argument("--max-len", type=int, default=6)
    p_loops.add_argument("--seed", type=int, default=42)
    p_loops.set_defaults(func=cmd_loops)

    p_fuse = sub.add_parser("fuse", help="Compose any lead role JSON x follow role JSON")
    p_fuse.add_argument("--lead", type=Path, required=True, help="Lead role JSON path")
    p_fuse.add_argument("--follow", type=Path, required=True, help="Follow role JSON path")
    p_fuse.add_argument("--must", action="append", help="Find seed loops containing these move name(s)")
    p_fuse.add_argument("--max-steps", type=int, default=4, help="Max transitions for --must loop search")
    p_fuse.add_argument("--k", type=int, default=5, help="Max results for --must loop search")
    p_fuse.add_argument("--loops", action="store_true", help="Run random walk to discover common fusion loops")
    p_fuse.add_argument("--walk-steps", type=int, default=12000)

    p_viz = sub.add_parser("export-viz", help="Export interactive web visualizer HTML with all graphs")
    p_viz.add_argument("--out", type=Path, default=Path("danceswap_visualizer.html"), help="Output HTML path")

    args = parser.parse_args()
    if args.cmd == "fuse":
        cmd_fuse(args)
        return
    if args.cmd == "export-viz":
        from viz import export_html
        out = export_html(args.out)
        print(f"Exported interactive visualizer -> {out.resolve()} ({out.stat().st_size:,} bytes)")
        return

    model = ConfigDanceModel.from_json(args.style)
    graph = DanceGraph(model)
    args.func(graph, args)


if __name__ == "__main__":
    main()
