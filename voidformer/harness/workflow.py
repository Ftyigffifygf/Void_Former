"""Customizable Graph/DAG Workflow Engine for the Harness Package.

Execution engine for n8n-style node graphs. The DAG:

- validates edges (unknown nodes, cycles) before execution,
- executes nodes in **topological order** (edges now define real dataflow,
  not just decoration),
- propagates a shared context dict downstream along edges,
- supports per-node retries and downstream skip on node failure.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .node import WorkflowNode


class WorkflowDAG:
    """Directed Acyclic Graph workflow engine supporting drag-and-drop node graph execution."""

    def __init__(self, name: str = "VoidFormer_Team_Workflow"):
        self.name = name
        self.nodes: Dict[str, WorkflowNode] = {}
        self.edges: List[tuple[str, str]] = []

    def add_node(self, node: WorkflowNode) -> None:
        self.nodes[node.node_id] = node

    def add_edge(self, source_id: str, target_id: str) -> None:
        if source_id not in self.nodes or target_id not in self.nodes:
            raise ValueError(
                f"Edge ({source_id} -> {target_id}) references unknown node. "
                f"Known nodes: {sorted(self.nodes)}"
            )
        if (source_id, target_id) in self.edges:
            return  # idempotent edge insertion
        self.edges.append((source_id, target_id))

    # ------------------------------------------------------------------
    # Graph analysis
    # ------------------------------------------------------------------
    def topological_order(self) -> List[str]:
        """Kahn's algorithm; raises ValueError when the graph contains a cycle."""
        indegree = {node_id: 0 for node_id in self.nodes}
        dependents: Dict[str, List[str]] = {node_id: [] for node_id in self.nodes}
        for src, dst in self.edges:
            indegree[dst] += 1
            dependents[src].append(dst)

        ready = [n for n, d in indegree.items() if d == 0]
        order: List[str] = []
        while ready:
            node = ready.pop(0)
            order.append(node)
            for dependent in dependents[node]:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    ready.append(dependent)

        if len(order) != len(self.nodes):
            cyclic = sorted(n for n, d in indegree.items() if d > 0)
            raise ValueError(f"Cycle detected in workflow DAG involving nodes: {cyclic}")
        return order

    def node_dependencies(self, node_id: str) -> List[str]:
        return [src for src, dst in self.edges if dst == node_id]

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def _execute_node(self, node: WorkflowNode, context: Dict[str, Any]) -> bool:
        """Execute one node with its retry policy; returns success.

        A node succeeds when ``execute`` returns without exception and does
        not self-report ``status='failed'`` in the context.
        """
        attempts = getattr(node, "retries", 0) + 1
        for _ in range(attempts):
            try:
                node.execute(context)
                if context.get(node.node_id, {}).get("status") == "failed":
                    continue  # node self-reported failure -> retry
                return True
            except Exception:  # noqa: BLE001 - node isolation boundary
                continue
        context.setdefault(node.node_id, {})["status"] = "failed"
        return False

    def run(self, initial_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Execute the workflow graph in topological order.

        Nodes whose upstream dependencies failed are skipped and marked
        ``status='skipped'``; the returned context maps every node id to its
        execution record.
        """
        context: Dict[str, Any] = dict(initial_context or {})
        order = self.topological_order()
        failed: set[str] = set()

        for node_id in order:
            node = self.nodes[node_id]
            upstream = self.node_dependencies(node_id)
            blocked_by = [dep for dep in upstream if dep in failed]
            if blocked_by:
                context[node_id] = {"status": "skipped", "blocked_by": blocked_by}
                failed.add(node_id)
                continue

            ok = self._execute_node(node, context)
            if not ok:
                failed.add(node_id)

        return context
