"""
Style-agnostic state-graph engine for "Danceswap", powered by NetworkX.

Every dance style is defined declaratively in JSON (`dimensions`, `seed_states`,
`moves`, and `transitions` with `when` + `set`) and loaded into `ConfigDanceModel`,
which builds an unweighted `nx.MultiDiGraph` inside `DanceGraph`.
"""

import collections
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import networkx as nx


def _allow_all(_state: object) -> bool:
    return True


def parse_sequence_text(text: str) -> list[str]:
    """Parse a newline-delimited move sequence, ignoring blank lines."""
    return [line.strip() for line in text.splitlines() if line.strip()]


@dataclass(frozen=True)
class DanceState:
    """Immutable key-value state snapshot (e.g. lead=left, follow=right, ...)."""
    items: tuple[tuple[str, str], ...]

    def as_dict(self) -> dict[str, str]:
        return dict(self.items)

    def __getitem__(self, key: str) -> str:
        for k, v in self.items:
            if k == key:
                return v
        raise KeyError(key)

    def updated(self, changes: dict[str, str]) -> "DanceState":
        return DanceState(tuple((k, changes.get(k, v)) for k, v in self.items))

    @property
    def label(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in self.items)


@dataclass(frozen=True)
class MoveSpec:
    """Static definition of an atomic move loaded from JSON."""
    name: str
    description: str
    motion: str = "stop"
    duration: int = 2


@dataclass(frozen=True)
class TransitionRule:
    """Declarative rule: when a state matches `when`, `move` applies `set`."""
    move: str
    when: dict[str, tuple[str, ...]]
    changes: dict[str, str]

    def matches(self, state: DanceState) -> bool:
        data = state.as_dict()
        return all(data[dim] in allowed for dim, allowed in self.when.items())


@dataclass(frozen=True)
class Move:
    """A single atomic move edge in the state graph."""
    name: str
    next_state: DanceState
    motion: str = "stop"
    duration: int = 2


@dataclass(frozen=True)
class Sequence:
    """A valid ordered sequence of atomic moves from a start state."""
    start: DanceState
    moves: tuple[Move, ...]

    @property
    def move_names(self) -> tuple[str, ...]:
        return tuple(m.name for m in self.moves)

    def to_text(self) -> str:
        """Serialize as newline-delimited move names."""
        return "\n".join(self.move_names)

    @property
    def end(self) -> DanceState:
        return self.moves[-1].next_state if self.moves else self.start

    @property
    def is_loop(self) -> bool:
        return len(self.moves) > 0 and self.end == self.start

    def states(self) -> list[DanceState]:
        return [self.start] + [m.next_state for m in self.moves]


class ConfigDanceModel:
    """Dance model loaded entirely from a declarative JSON config file."""

    def __init__(
        self,
        name: str,
        dimensions: dict[str, tuple[str, ...]],
        seeds: list[DanceState],
        moves: list[MoveSpec],
        rules: list[TransitionRule],
    ) -> None:
        self.name = name
        self.dimensions = dimensions
        self.dim_order = tuple(dimensions.keys())
        self._seeds = seeds
        self._moves = moves
        self._move_spec = {m.name: m for m in moves}
        self._rules = rules

    @classmethod
    def from_json(cls, path: Path) -> "ConfigDanceModel":
        raw = json.loads(path.read_text(encoding="utf-8"))

        name: str = raw["name"]
        dimensions: dict[str, tuple[str, ...]] = {
            dim: tuple(values) for dim, values in raw["dimensions"].items()
        }
        dim_order = tuple(dimensions.keys())

        moves = [
            MoveSpec(
                name=m["name"],
                description=m["description"],
                motion=m.get("motion", "stop"),
                duration=int(m.get("duration", 2)),
            )
            for m in raw["moves"]
        ]
        known_moves = {m.name for m in moves}
        inherits_map: dict[str, str] = {}
        for m in raw["moves"]:
            if "inherits" in m:
                parent = m["inherits"]
                if parent not in known_moves:
                    raise ValueError(f"Move '{m['name']}' inherits unknown move '{parent}'")
                inherits_map[m["name"]] = parent

        def validate_value(dim: str, val: str, context: str) -> None:
            if dim not in dimensions:
                raise ValueError(f"Unknown dimension '{dim}' in {context}")
            if val not in dimensions[dim]:
                raise ValueError(
                    f"Invalid value '{val}' for dimension '{dim}' in {context}; "
                    f"expected one of {dimensions[dim]}"
                )

        seeds: list[DanceState] = []
        for idx, seed_dict in enumerate(raw["seed_states"]):
            if set(seed_dict.keys()) != set(dim_order):
                raise ValueError(f"seed_states[{idx}] must specify all dimensions {dim_order}")
            for dim, val in seed_dict.items():
                validate_value(dim, val, f"seed_states[{idx}]")
            seeds.append(DanceState(tuple((dim, seed_dict[dim]) for dim in dim_order)))

        rules: list[TransitionRule] = []
        for idx, entry in enumerate(raw["transitions"]):
            move_name = entry["move"]
            if move_name not in known_moves:
                raise ValueError(f"Unknown move '{move_name}' in transitions[{idx}]")

            when: dict[str, tuple[str, ...]] = {}
            for dim, val in entry.get("when", {}).items():
                allowed = tuple(val) if isinstance(val, list) else (val,)
                for v in allowed:
                    validate_value(dim, v, f"transitions[{idx}].when")
                when[dim] = allowed

            changes: dict[str, str] = {}
            for dim, val in entry.get("set", {}).items():
                validate_value(dim, val, f"transitions[{idx}].set")
                changes[dim] = val

            rules.append(TransitionRule(move=move_name, when=when, changes=changes))

        if inherits_map:
            base_rules = list(rules)
            for child_name, parent_name in inherits_map.items():
                for r in base_rules:
                    if r.move == parent_name:
                        rules.append(TransitionRule(move=child_name, when=r.when, changes=r.changes))

        return cls(name=name, dimensions=dimensions, seeds=seeds, moves=moves, rules=rules)

    def seed_states(self) -> list[DanceState]:
        return list(self._seeds)

    def move_glossary(self) -> list[MoveSpec]:
        return list(self._moves)

    def legal_moves(self, state: DanceState) -> list[Move]:
        moves: list[Move] = []
        for rule in self._rules:
            if rule.matches(state):
                spec = self._move_spec[rule.move]
                moves.append(
                    Move(
                        name=rule.move,
                        next_state=state.updated(rule.changes),
                        motion=spec.motion,
                        duration=spec.duration,
                    )
                )
        return moves

    def parse_state(self, text: str) -> DanceState:
        """
        Parse either key=value pairs or positional values matching `dimensions`:
          "lead=left, follow=right, lane=in-line, facing=square"
          "left, right, in-line, square"
        """
        parts = [p.strip().lower() for p in re.split(r"[|,]", text.strip()) if p.strip()]
        if len(parts) != len(self.dim_order):
            expected = ", ".join(f"{d}=<{self.dimensions[d][0]}>" for d in self.dim_order)
            raise ValueError(f"Invalid state '{text}'. Expected {len(self.dim_order)} fields, e.g. '{expected}'.")

        parsed: dict[str, str] = {}
        if all("=" in p for p in parts):
            for p in parts:
                k, v = (x.strip() for x in p.split("=", 1))
                if k not in self.dimensions:
                    raise ValueError(f"Unknown dimension '{k}'. Expected one of {self.dim_order}.")
                parsed[k] = v
        else:
            parsed = dict(zip(self.dim_order, parts))

        for dim in self.dim_order:
            val = parsed[dim]
            if val not in self.dimensions[dim]:
                raise ValueError(f"Invalid value '{val}' for '{dim}'. Expected one of {self.dimensions[dim]}.")

        return DanceState(tuple((dim, parsed[dim]) for dim in self.dim_order))


class DanceGraph:
    """Unweighted NetworkX `MultiDiGraph` built from a `ConfigDanceModel`."""

    def __init__(self, model: ConfigDanceModel) -> None:
        self.model = model
        self.G: nx.MultiDiGraph = nx.MultiDiGraph(style=model.name)
        self._build()

    def _build(self) -> None:
        queue: collections.deque[DanceState] = collections.deque()
        for s in self.model.seed_states():
            if s not in self.G:
                self.G.add_node(s, label=s.label)
                queue.append(s)

        while queue:
            curr = queue.popleft()
            for move in self.model.legal_moves(curr):
                nxt = move.next_state
                if nxt not in self.G:
                    self.G.add_node(nxt, label=nxt.label)
                    queue.append(nxt)
                self.G.add_edge(curr, nxt, key=move.name, move=move)

    @property
    def states(self) -> list[DanceState]:
        return list(self.G.nodes)

    def _edge_move(self, u: DanceState, v: DanceState, key: str) -> Move:
        return self.G.edges[u, v, key]["move"]

    def stats(self) -> dict[str, object]:
        sccs = list(nx.strongly_connected_components(self.G))
        out_degrees = [d for _, d in self.G.out_degree()]
        is_sc = nx.is_strongly_connected(self.G) if len(self.G) > 0 else False
        info: dict[str, object] = {
            "style": self.model.name,
            "num_states": self.G.number_of_nodes(),
            "num_moves": self.G.number_of_edges(),
            "avg_out_degree": round(sum(out_degrees) / len(out_degrees), 2) if out_degrees else 0.0,
            "min_out_degree": min(out_degrees) if out_degrees else 0,
            "max_out_degree": max(out_degrees) if out_degrees else 0,
            "num_sccs": len(sccs),
            "largest_scc": max((len(c) for c in sccs), default=0),
            "strongly_connected": is_sc,
            "dead_ends": sum(1 for d in out_degrees if d == 0),
        }
        if is_sc:
            info["diameter"] = nx.diameter(self.G)
        return info

    def state_centrality(self) -> list[tuple[DanceState, float]]:
        """Stationary visit probability of each state via unweighted NetworkX PageRank."""
        dg = nx.DiGraph()
        for u, v in self.G.edges():
            dg.add_edge(u, v, weight=dg[u][v]["weight"] + 1 if dg.has_edge(u, v) else 1)
        pr = nx.pagerank(dg, weight="weight")
        return sorted(pr.items(), key=lambda kv: kv[1], reverse=True)

    def validate_sequence(self, sequence: str | Iterable[str], start: DanceState) -> list[Sequence]:
        """Validate a newline-delimited (or iterable) move sequence starting from `start`."""
        return self._match_from_starts(sequence, [start])

    def find_matching_sequences(self, sequence: str | Iterable[str]) -> list[Sequence]:
        """Find every state from which a move sequence is valid."""
        return self._match_from_starts(sequence, self.states)

    def _match_from_starts(
        self,
        sequence: str | Iterable[str],
        starts: Iterable[DanceState],
    ) -> list[Sequence]:
        names = parse_sequence_text(sequence) if isinstance(sequence, str) else list(sequence)
        results: list[Sequence] = []

        for s0 in starts:
            if s0 not in self.G:
                continue
            frontier: list[tuple[DanceState, list[Move]]] = [(s0, [])]
            for move_name in names:
                next_frontier: list[tuple[DanceState, list[Move]]] = []
                for curr, path in frontier:
                    for _, nxt, key, data in self.G.out_edges(curr, keys=True, data=True):
                        if key == move_name:
                            next_frontier.append((nxt, path + [data["move"]]))
                frontier = next_frontier
                if not frontier:
                    break
            for _, path in frontier:
                results.append(Sequence(start=s0, moves=tuple(path)))

        return results

    def fill_gap(
        self,
        start: DanceState,
        end: DanceState,
        *,
        min_steps: int = 1,
        max_steps: int = 5,
        max_results: int = 10,
        must_include: Iterable[str] = (),
        forbid: Iterable[str] = (),
        state_filter: Callable[[DanceState], bool] = _allow_all,
    ) -> list[Sequence]:
        """Find valid move sequences bridging `start` -> `end` within [min_steps, max_steps]."""
        if start not in self.G or end not in self.G:
            return []

        required = set(must_include)
        forbidden = set(forbid)

        def keep_node(n: DanceState) -> bool:
            return n == start or n == end or state_filter(n)

        def keep_edge(_u: DanceState, _v: DanceState, key: str) -> bool:
            return key not in forbidden

        sub = nx.subgraph_view(self.G, filter_node=keep_node, filter_edge=keep_edge)

        candidates: list[Sequence] = []
        seen: set[tuple[str, ...]] = set()

        def record_path(edge_list: list[tuple[DanceState, DanceState, str]]) -> None:
            if len(edge_list) < min_steps:
                return
            moves = tuple(self._edge_move(u, v, k) for u, v, k in edge_list)
            names = tuple(m.name for m in moves)
            if required and not required.issubset(names):
                return
            if names not in seen:
                seen.add(names)
                candidates.append(Sequence(start=start, moves=moves))

        for limit in range(min_steps, max_steps + 1):
            if start != end:
                for edge_path in nx.all_simple_edge_paths(sub, start, end, cutoff=limit):
                    if len(edge_path) == limit:
                        record_path(edge_path)
            else:
                for _, nxt, key in sub.out_edges(start, keys=True):
                    if limit == 1 and nxt == start:
                        record_path([(start, nxt, key)])
                    elif limit > 1 and nxt != start:
                        for tail in nx.all_simple_edge_paths(sub, nxt, start, cutoff=limit - 1):
                            if len(tail) == limit - 1:
                                record_path([(start, nxt, key)] + tail)
            if len(candidates) >= max_results * 3:
                break

        candidates.sort(key=lambda s: (len(s.moves), s.move_names))
        return candidates[:max_results]

    @staticmethod
    def _canonical_loop(names: tuple[str, ...]) -> tuple[str, ...]:
        n = len(names)
        doubled = names + names
        return min(doubled[i : i + n] for i in range(n))

    def random_sequence(self, start: DanceState, steps: int = 8, seed: int = 42) -> Sequence:
        rng = random.Random(seed)
        curr = start
        moves: list[Move] = []
        for _ in range(steps):
            out = list(self.G.out_edges(curr, keys=True, data=True))
            if not out:
                break
            _, nxt, _, data = rng.choice(out)
            moves.append(data["move"])
            curr = nxt
        return Sequence(start=start, moves=tuple(moves))

    def discover_common_loops(
        self,
        walk_steps: int = 20000,
        min_len: int = 2,
        max_len: int = 6,
        seed: int = 42,
    ) -> collections.Counter[tuple[str, ...]]:
        """Walk the unweighted state graph uniformly at random and count canonical closed loops."""
        rng = random.Random(seed)
        curr = rng.choice(self.states)
        last_seen: dict[DanceState, int] = {curr: 0}
        history: list[Move] = []
        loops: collections.Counter[tuple[str, ...]] = collections.Counter()

        for step in range(1, walk_steps + 1):
            out = list(self.G.out_edges(curr, keys=True, data=True))
            if not out:
                curr = rng.choice(self.states)
                last_seen = {curr: step}
                history.clear()
                continue
            _, nxt, _, data = rng.choice(out)
            history.append(data["move"])

            if nxt in last_seen:
                loop_len = step - last_seen[nxt]
                if min_len <= loop_len <= max_len:
                    loop_moves = history[-loop_len:]
                    canon = self._canonical_loop(tuple(m.name for m in loop_moves))
                    loops[canon] += 1
            last_seen[nxt] = step
            curr = nxt

        return loops
