"""Cyclic StateGraph workflow engine with lease fencing-token enforcement."""

from __future__ import annotations

import copy
import logging
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Constants
START = "__start__"
END = "__end__"


class StaleFencingTokenError(RuntimeError):
    """Raised by :meth:`CompiledGraph.invoke` when a run's lease fencing token is older than the newest token the
    graph has run under, or a run carries no token once one has been used: the run's lease was superseded, so it
    may not execute another node."""


class StateGraph:
    """Cyclic state graph engine for deterministic multi-agent workflows.

    Features:
    - Typed state dict or Pydantic model.
    - Explicit node functions mutating state.
    - Linear directed edges and dynamic conditional routing branches.
    - Checkpointed step history for full replayability.
    """

    def __init__(self, state_schema: Optional[Type[BaseModel]] = None) -> None:
        self.state_schema = state_schema
        self.nodes: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}
        self.edges: Dict[str, str] = {}
        self.conditional_edges: Dict[str, Tuple[Callable[[Dict[str, Any]], str], Dict[str, str]]] = {}
        self.entry_point: Optional[str] = None

    def add_node(self, name: str, func: Callable[[Dict[str, Any]], Dict[str, Any]]) -> StateGraph:
        """Register a processing node in the state graph."""
        if name in (START, END):
            raise ValueError(f"Reserved node name '{name}' cannot be explicitly registered")
        if name in self.nodes:
            raise ValueError(f"Node '{name}' already registered")
        self.nodes[name] = func
        return self

    def set_entry_point(self, name: str) -> StateGraph:
        """Designate the initial node for graph execution."""
        if name not in self.nodes:
            raise KeyError(f"Entry point node '{name}' is not registered in graph")
        self.entry_point = name
        return self

    def add_edge(self, from_node: str, to_node: str) -> StateGraph:
        """Add a deterministic directed transition edge between two nodes."""
        if from_node != START and from_node not in self.nodes:
            raise KeyError(f"Source node '{from_node}' not registered")
        if to_node != END and to_node not in self.nodes:
            raise KeyError(f"Target node '{to_node}' not registered")

        if from_node == START:
            self.entry_point = to_node
        else:
            self.edges[from_node] = to_node
        return self

    def add_conditional_edges(
        self,
        source: str,
        condition_fn: Callable[[Dict[str, Any]], str],
        path_map: Dict[str, str],
    ) -> StateGraph:
        """Add dynamic branching from a node based on state evaluation."""
        if source not in self.nodes:
            raise KeyError(f"Source node '{source}' not registered")
        path_map = dict(path_map)  # the caller's dict stays theirs: later edits to it cannot bypass this check
        for target in path_map.values():
            if target != END and target not in self.nodes:
                raise KeyError(f"Branch target node '{target}' not registered")
        self.conditional_edges[source] = (condition_fn, path_map)
        return self

    def compile(self) -> CompiledGraph:
        """Validate and compile graph into an executable pipeline. The compiled graph holds a snapshot of the
        nodes and edges: editing this builder afterwards does not change a graph compiled earlier."""
        if not self.entry_point:
            raise ValueError("StateGraph cannot compile without an entry point")
        return CompiledGraph(
            nodes=self.nodes,
            edges=self.edges,
            conditional_edges=self.conditional_edges,
            entry_point=self.entry_point,
            state_schema=self.state_schema,
        )


class CompiledGraph:
    """Compiled, verified executable state machine.

    It keeps its own copies of the nodes, edges and branch maps it is given, so the route is the one that existed
    when it was built. It also keeps the newest lease fencing token it has run under (see :meth:`invoke`)."""

    def __init__(
        self,
        nodes: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]],
        edges: Dict[str, str],
        conditional_edges: Dict[str, Tuple[Callable[[Dict[str, Any]], str], Dict[str, str]]],
        entry_point: str,
        state_schema: Optional[Type[BaseModel]] = None,
    ) -> None:
        self.nodes = dict(nodes)
        self.edges = dict(edges)
        self.conditional_edges = {
            source: (condition_fn, dict(path_map)) for source, (condition_fn, path_map) in conditional_edges.items()
        }
        self.entry_point = entry_point
        self.state_schema = state_schema
        self._fence_lock = threading.Lock()
        self._fence_high_water: Optional[int] = None

    @property
    def fencing_high_water(self) -> Optional[int]:
        """The newest lease fencing token this graph has run under; ``None`` before any fenced run."""
        return self._fence_high_water

    def _admit_token(self, token: Optional[int]) -> None:
        """Admit a run's token at its start: it must be at least the newest token seen, and becomes the newest."""
        if token is not None and (isinstance(token, bool) or not isinstance(token, int)):
            raise TypeError(f"lease_fencing_token must be an int or None, not {type(token).__name__}")
        with self._fence_lock:
            self._check_token_locked(token)
            if token is not None:
                self._fence_high_water = token

    def _check_token(self, token: Optional[int]) -> None:
        with self._fence_lock:
            self._check_token_locked(token)

    def _check_token_locked(self, token: Optional[int]) -> None:
        high = self._fence_high_water
        if high is None:
            return
        if token is None:
            raise StaleFencingTokenError(
                f"this graph has run under lease fencing token {high}; a run without a token is refused"
            )
        if token < high:
            raise StaleFencingTokenError(
                f"lease fencing token {token} is older than token {high}, which this graph has already run under"
            )

    def invoke(
        self,
        initial_state: Dict[str, Any],
        max_steps: int = 25,
        lease_fencing_token: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute graph with state checkpoints, recursion limits, and optional concurrency fencing.

        Fencing: a run that passes ``lease_fencing_token`` is admitted only when its token is at least the newest
        token this graph has run under, and that token becomes the newest. Before each node runs, and again before
        a node's output is applied, the run's token is checked against the newest one; once a newer holder has run,
        the older run stops with :class:`StaleFencingTokenError` and executes no further node. After the graph has
        run under a token, a run without one is refused the same way, since it could be a superseded holder that
        dropped its token. Runs without a token are unfenced only while no token has been used."""
        self._admit_token(lease_fencing_token)
        current_state = copy.deepcopy(initial_state)
        current_node = self.entry_point
        step_count = 0
        history: List[Dict[str, Any]] = []

        while current_node != END and step_count < max_steps:
            node_fn = self.nodes[current_node]
            checkpoint = {
                "step": step_count,
                "node": current_node,
                "input_state": copy.deepcopy(current_state),
                "fencing_token": lease_fencing_token,
            }

            self._check_token(lease_fencing_token)  # superseded since the last node: run nothing more
            try:
                state_update = node_fn(current_state)
            except Exception as e:
                logger.error(f"Error executing StateGraph node '{current_node}': {e}")
                checkpoint["error"] = str(e)
                history.append(checkpoint)
                raise
            self._check_token(lease_fencing_token)  # superseded while the node ran: do not apply its output
            if isinstance(state_update, dict):
                current_state.update(state_update)

            checkpoint["output_state"] = copy.deepcopy(current_state)
            history.append(checkpoint)
            step_count += 1

            # Determine next node transition
            if current_node in self.conditional_edges:
                cond_fn, path_map = self.conditional_edges[current_node]
                decision_key = cond_fn(current_state)
                if decision_key not in path_map:
                    raise KeyError(
                        f"Conditional routing key '{decision_key}' from node '{current_node}' "
                        f"not found in path map: {list(path_map.keys())}"
                    )
                current_node = path_map[decision_key]
            elif current_node in self.edges:
                current_node = self.edges[current_node]
            else:
                current_node = END

        if step_count >= max_steps and current_node != END:
            raise RecursionError(f"StateGraph exceeded maximum step budget of {max_steps} without reaching END")

        current_state["_graph_history"] = history
        return current_state
