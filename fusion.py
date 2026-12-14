"""
Coupled multi-style fusion engine for Danceswap.

Composes any Lead role config (`roles/*_lead.json`) with any Follow role config
(`roles/*_follow.json`) into a synchronized NetworkX `MultiDiGraph`:
  - Each role has its own internal `dimensions` and `transitions`.
  - Each role transition declares a `duration` (in ticks; 2 ticks = 1 beat) and
    a shared physical `interface` (`motion`, `embrace`, `lane`).
  - Both dancers advance on a shared event-driven tick clock (`dt = min(lead_rem, follow_rem)`),
    supporting both synchronized steps and asynchronous double-time / half-time moves.
"""

import collections
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import networkx as nx

from engine import DanceState, MoveSpec

INTERFACE_FIELDS = ("motion", "embrace", "lane")


@dataclass(frozen=True)
class InterfacePattern:
    """Allowed shared-interface values for a role transition."""
    motion: tuple[str, ...]
    embrace: tuple[str, ...]
    lane: tuple[str, ...]

    def matches(self, other: "InterfacePattern") -> bool:
        return (
            bool(set(self.motion) & set(other.motion))
            and bool(set(self.embrace) & set(other.embrace))
            and bool(set(self.lane) & set(other.lane))
        )

    def intersect(self, other: "InterfacePattern") -> "InterfacePattern":
        return InterfacePattern(
            motion=tuple(sorted(set(self.motion) & set(other.motion))),
            embrace=tuple(sorted(set(self.embrace) & set(other.embrace))),
            lane=tuple(sorted(set(self.lane) & set(other.lane))),
        )


EMPTY_INTERFACE = InterfacePattern(motion=(), embrace=(), lane=())


@dataclass(frozen=True)
class RoleTransition:
    """A single-role transition rule with tick duration and shared physical interface."""
    move: str
    duration: int
    interface: InterfacePattern
    when: dict[str, tuple[str, ...]]
    changes: dict[str, str]

    def matches(self, state: DanceState) -> bool:
        data = state.as_dict()
        return all(data[dim] in allowed for dim, allowed in self.when.items())


class RoleModel:
    """Single-role (lead or follow) dance model loaded from JSON."""

    def __init__(
        self,
        name: str,
        role: str,
        dimensions: dict[str, tuple[str, ...]],
        seeds: list[DanceState],
        moves: list[MoveSpec],
        rules: list[RoleTransition],
    ) -> None:
        self.name = name
        self.role = role
        self.dimensions = dimensions
        self.dim_order = tuple(dimensions.keys())
        self._seeds = seeds
        self._moves = moves
        self._rules = rules

    @classmethod
    def from_json(cls, path: Path) -> "RoleModel":
        raw = json.loads(path.read_text(encoding="utf-8"))

        name: str = raw["name"]
        role: str = raw["role"]
        if role not in ("lead", "follow"):
            raise ValueError(f"Role must be 'lead' or 'follow', got '{role}' in {path}")

        dimensions: dict[str, tuple[str, ...]] = {
            dim: tuple(values) for dim, values in raw["dimensions"].items()
        }
        dim_order = tuple(dimensions.keys())
        moves = [MoveSpec(name=m["name"], description=m["description"]) for m in raw["moves"]]
        known_moves = {m.name for m in moves}

        def validate_value(dim: str, val: str, context: str) -> None:
            if dim not in dimensions:
                raise ValueError(f"Unknown dimension '{dim}' in {context}")
            if val not in dimensions[dim]:
                raise ValueError(
                    f"Invalid value '{val}' for '{dim}' in {context}; expected one of {dimensions[dim]}"
                )

        seeds: list[DanceState] = []
        for idx, seed_dict in enumerate(raw["seed_states"]):
            if set(seed_dict.keys()) != set(dim_order):
                raise ValueError(f"seed_states[{idx}] must specify all dimensions {dim_order}")
            for dim, val in seed_dict.items():
                validate_value(dim, val, f"seed_states[{idx}]")
            seeds.append(DanceState(tuple((dim, seed_dict[dim]) for dim in dim_order)))

        def to_tuple(val: str | list[str]) -> tuple[str, ...]:
            return tuple(val) if isinstance(val, list) else (val,)

        rules: list[RoleTransition] = []
        for idx, entry in enumerate(raw["transitions"]):
            move_name = entry["move"]
            if move_name not in known_moves:
                raise ValueError(f"Unknown move '{move_name}' in transitions[{idx}]")

            duration = int(entry.get("duration", 2))
            if duration < 1:
                raise ValueError(f"duration must be >= 1 in transitions[{idx}]")

            iface_raw = entry["interface"]
            for field in INTERFACE_FIELDS:
                if field not in iface_raw:
                    raise ValueError(f"Missing interface.{field} in transitions[{idx}]")
            iface = InterfacePattern(
                motion=to_tuple(iface_raw["motion"]),
                embrace=to_tuple(iface_raw["embrace"]),
                lane=to_tuple(iface_raw["lane"]),
            )

            when: dict[str, tuple[str, ...]] = {}
            for dim, val in entry.get("when", {}).items():
                allowed = to_tuple(val)
                for v in allowed:
                    validate_value(dim, v, f"transitions[{idx}].when")
                when[dim] = allowed

            changes: dict[str, str] = {}
            for dim, val in entry.get("set", {}).items():
                validate_value(dim, val, f"transitions[{idx}].set")
                changes[dim] = val

            rules.append(
                RoleTransition(
                    move=move_name,
                    duration=duration,
                    interface=iface,
                    when=when,
                    changes=changes,
                )
            )

        return cls(name=name, role=role, dimensions=dimensions, seeds=seeds, moves=moves, rules=rules)

    def seed_states(self) -> list[DanceState]:
        return list(self._seeds)

    def move_glossary(self) -> list[MoveSpec]:
        return list(self._moves)

    def legal_transitions(self, state: DanceState) -> list[tuple[RoleTransition, DanceState]]:
        return [
            (rule, state.updated(rule.changes))
            for rule in self._rules
            if rule.matches(state)
        ]


@dataclass(frozen=True)
class FusionState:
    """Joint state of Lead + Follow on the shared event-driven tick clock."""
    lead: DanceState
    follow: DanceState
    lead_busy: int = 0
    follow_busy: int = 0
    lead_target: DanceState = DanceState(())
    follow_target: DanceState = DanceState(())
    lead_iface: InterfacePattern = EMPTY_INTERFACE
    follow_iface: InterfacePattern = EMPTY_INTERFACE

    @property
    def in_sync(self) -> bool:
        return self.lead_busy == 0 and self.follow_busy == 0

    @property
    def label(self) -> str:
        base = f"LEAD({self.lead.label}) | FOLLOW({self.follow.label})"
        if not self.in_sync:
            return f"{base} [busy L:{self.lead_busy} F:{self.follow_busy}]"
        return base


@dataclass(frozen=True)
class JointMove:
    """A synchronized or asynchronous joint move edge in the fusion graph."""
    lead_move: str
    follow_move: str
    ticks: int
    next_state: FusionState
    motion: str = "stop"

    @property
    def name(self) -> str:
        return f"L:{self.lead_move} + F:{self.follow_move} ({self.ticks}t)"


@dataclass(frozen=True)
class FusionSequence:
    start: FusionState
    moves: tuple[JointMove, ...]

    @property
    def move_names(self) -> tuple[str, ...]:
        return tuple(m.name for m in self.moves)

    @property
    def total_ticks(self) -> int:
        return sum(m.ticks for m in self.moves)

    @property
    def is_loop(self) -> bool:
        return len(self.moves) > 0 and self.moves[-1].next_state == self.start


def _allow_all(_state: object) -> bool:
    return True


def _embraces_compatible(lead_state: DanceState, follow_state: DanceState) -> bool:
    ld, fd = lead_state.as_dict(), follow_state.as_dict()
    if "embrace" in ld and "embrace" in fd:
        return ld["embrace"] == fd["embrace"]
    return True


class FusionGraph:
    """
    Synchronized product graph `LeadRole ⊗ FollowRole` backed by `nx.MultiDiGraph`.
    """

    def __init__(self, lead_model: RoleModel, follow_model: RoleModel) -> None:
        if lead_model.role != "lead" or follow_model.role != "follow":
            raise ValueError("FusionGraph requires a lead RoleModel and a follow RoleModel.")
        self.lead_model = lead_model
        self.follow_model = follow_model
        self.name = f"{lead_model.name} x {follow_model.name}"
        self.G: nx.MultiDiGraph = nx.MultiDiGraph(style=self.name)
        self._build()

    def _seed_states(self) -> list[FusionState]:
        seeds: list[FusionState] = []
        for ls in self.lead_model.seed_states():
            for fs in self.follow_model.seed_states():
                if not _embraces_compatible(ls, fs):
                    continue
                ld, fd = ls.as_dict(), fs.as_dict()
                if "lane" in ld and "lane" in fd and ld["lane"] != fd["lane"]:
                    continue
                seeds.append(FusionState(lead=ls, follow=fs, lead_target=ls, follow_target=fs))
        return seeds

    def _expand(self, state: FusionState) -> list[JointMove]:
        if state.lead_busy == 0:
            lead_options = [
                (rule.move, rule.duration, rule.interface, nxt)
                for rule, nxt in self.lead_model.legal_transitions(state.lead)
            ]
        else:
            lead_options = [("(cont)", state.lead_busy, state.lead_iface, state.lead_target)]

        if state.follow_busy == 0:
            follow_options = [
                (rule.move, rule.duration, rule.interface, nxt)
                for rule, nxt in self.follow_model.legal_transitions(state.follow)
            ]
        else:
            follow_options = [("(cont)", state.follow_busy, state.follow_iface, state.follow_target)]

        joint: list[JointMove] = []
        for l_name, l_dur, l_iface, l_dest in lead_options:
            for f_name, f_dur, f_iface, f_dest in follow_options:
                if not l_iface.matches(f_iface):
                    continue
                if not _embraces_compatible(l_dest, f_dest):
                    continue

                dt = min(l_dur, f_dur)
                l_rem = l_dur - dt
                f_rem = f_dur - dt
                shared = l_iface.intersect(f_iface)

                # Defer state update until a dancer's move finishes (rem == 0)
                l_curr = l_dest if l_rem == 0 else state.lead
                f_curr = f_dest if f_rem == 0 else state.follow

                nxt_state = FusionState(
                    lead=l_curr,
                    follow=f_curr,
                    lead_busy=l_rem,
                    follow_busy=f_rem,
                    lead_target=l_dest,
                    follow_target=f_dest,
                    lead_iface=shared if l_rem > 0 else EMPTY_INTERFACE,
                    follow_iface=shared if f_rem > 0 else EMPTY_INTERFACE,
                )
                joint.append(
                    JointMove(
                        lead_move=l_name,
                        follow_move=f_name,
                        ticks=dt,
                        next_state=nxt_state,
                        motion=shared.motion[0] if shared.motion else "stop",
                    )
                )

        return joint

    def _build(self) -> None:
        queue: collections.deque[FusionState] = collections.deque()
        for s in self._seed_states():
            if s not in self.G:
                self.G.add_node(s, label=s.label)
                queue.append(s)

        while queue:
            curr = queue.popleft()
            for jm in self._expand(curr):
                nxt = jm.next_state
                if nxt not in self.G:
                    self.G.add_node(nxt, label=nxt.label)
                    queue.append(nxt)
                self.G.add_edge(curr, nxt, key=jm.name, move=jm, ticks=jm.ticks)

    @property
    def states(self) -> list[FusionState]:
        return list(self.G.nodes)

    def stats(self) -> dict[str, object]:
        sccs = list(nx.strongly_connected_components(self.G))
        out_degrees = [d for _, d in self.G.out_degree()]
        is_sc = nx.is_strongly_connected(self.G) if len(self.G) > 0 else False
        in_sync_count = sum(1 for s in self.G.nodes if s.in_sync)
        embrace_desync = sum(
            1 for s in self.G.nodes if s.in_sync and not _embraces_compatible(s.lead, s.follow)
        )
        async_edges = sum(
            1 for _, _, data in self.G.edges(data=True)
            if data["move"].lead_move == "(cont)" or data["move"].follow_move == "(cont)"
        )
        info: dict[str, object] = {
            "style": self.name,
            "num_states": self.G.number_of_nodes(),
            "in_sync_states": in_sync_count,
            "async_states": self.G.number_of_nodes() - in_sync_count,
            "embrace_desync_states": embrace_desync,
            "num_moves": self.G.number_of_edges(),
            "async_moves": async_edges,
            "avg_out_degree": round(sum(out_degrees) / len(out_degrees), 2) if out_degrees else 0.0,
            "num_sccs": len(sccs),
            "largest_scc": max((len(c) for c in sccs), default=0),
            "strongly_connected": is_sc,
            "dead_ends": sum(1 for d in out_degrees if d == 0),
        }
        if is_sc:
            info["diameter"] = nx.diameter(self.G)
        return info

    def fill_gap(
        self,
        start: FusionState,
        end: FusionState,
        *,
        min_steps: int = 1,
        max_steps: int = 4,
        max_results: int = 8,
        must_include: Iterable[str] = (),
        forbid: Iterable[str] = (),
        state_filter: Callable[[FusionState], bool] = _allow_all,
    ) -> list[FusionSequence]:
        """Find joint sequences bridging `start` -> `end` (matching lead or follow move names)."""
        if start not in self.G or end not in self.G:
            return []

        required = set(must_include)
        forbidden = set(forbid)

        def keep_node(n: FusionState) -> bool:
            return n == start or n == end or state_filter(n)

        def keep_edge(u: FusionState, v: FusionState, key: str) -> bool:
            jm: JointMove = self.G.edges[u, v, key]["move"]
            return jm.lead_move not in forbidden and jm.follow_move not in forbidden

        sub = nx.subgraph_view(self.G, filter_node=keep_node, filter_edge=keep_edge)
        candidates: list[FusionSequence] = []
        seen: set[tuple[str, ...]] = set()

        def record_path(edge_list: list[tuple[FusionState, FusionState, str]]) -> None:
            if len(edge_list) < min_steps:
                return
            moves = tuple(self.G.edges[u, v, k]["move"] for u, v, k in edge_list)
            participating = {m.lead_move for m in moves} | {m.follow_move for m in moves}
            if required and not required.issubset(participating):
                return
            names = tuple(m.name for m in moves)
            if names not in seen:
                seen.add(names)
                candidates.append(FusionSequence(start=start, moves=moves))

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

        candidates.sort(key=lambda s: (len(s.moves), s.total_ticks, s.move_names))
        return candidates[:max_results]

    def discover_common_loops(
        self,
        walk_steps: int = 15000,
        min_len: int = 2,
        max_len: int = 4,
        seed: int = 42,
    ) -> collections.Counter[tuple[str, ...]]:
        """Random walk over the fusion graph counting canonical closed loops."""
        rng = random.Random(seed)
        curr = rng.choice(self.states)
        last_seen: dict[FusionState, int] = {curr: 0}
        history: list[JointMove] = []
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
                    names = tuple(m.name for m in loop_moves)
                    n = len(names)
                    doubled = names + names
                    canon = min(doubled[i : i + n] for i in range(n))
                    loops[canon] += 1
            last_seen[nxt] = step
            curr = nxt

        return loops
