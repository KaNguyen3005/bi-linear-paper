# src/models/architecture_tracer.py
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Set, Tuple, Optional
from collections.abc import Iterable, Mapping
import torch
import torch.nn as nn

@dataclass
class ArchitectureNode:
    node_id: str
    name: str
    module_type: str
    depth: int
    input_shapes: List[Tuple[int, ...]] = field(default_factory=list)
    output_shapes: List[Tuple[int, ...]] = field(default_factory=list)
    num_parameters: int = 0
    trainable_parameters: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

class TracedTensor(torch.Tensor):
    tensor_nodes: List[str]

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        out = super().__torch_function__(func, types, args, kwargs)

        parents: Set[str] = set()

        def collect_nodes(obj: Any) -> None:
            if isinstance(obj, TracedTensor):
                parents.update(getattr(obj, "tensor_nodes", []))
            elif isinstance(obj, Mapping):
                for v in obj.values():
                    collect_nodes(v)
            elif isinstance(obj, Iterable) and not isinstance(obj, (str, torch.Tensor)):
                for item in obj:
                    collect_nodes(item)

        collect_nodes(args)
        collect_nodes(kwargs)

        def tag_tensor(obj: Any) -> Any:
            if isinstance(obj, torch.Tensor):
                sub = obj.as_subclass(TracedTensor)
                existing = getattr(sub, "tensor_nodes", [])
                sub.tensor_nodes = list(set(existing) | parents)
                return sub
            elif isinstance(obj, tuple):
                if hasattr(obj, "_fields"):
                    return type(obj)(*(tag_tensor(x) for x in obj))
                return tuple(tag_tensor(x) for x in obj)
            elif isinstance(obj, list):
                return [tag_tensor(x) for x in obj]
            return obj

        return tag_tensor(out)


@dataclass
class ArchitectureGraph:
    nodes: Dict[str, ArchitectureNode] = field(default_factory=dict)
    edges: List[Tuple[str, str]] = field(default_factory=list)

    def add_node(self, node: ArchitectureNode) -> None:
        self.nodes[node.node_id] = node

    def add_edge(self, source_id: str, target_id: str) -> None:
        edge = (source_id, target_id)
        if edge not in self.edges:
            self.edges.append(edge)

    @property
    def total_parameters(self) -> int:
        return sum(n.num_parameters for n in self.nodes.values())

    @property
    def trainable_parameters(self) -> int:
        return sum(n.trainable_parameters for n in self.nodes.values())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_parameters": self.total_parameters,
            "trainable_parameters": self.trainable_parameters,
            "nodes": [node.to_dict() for node in self.nodes.values()],
            "edges": list(self.edges),
        }

    def to_table(self) -> str:
        sep = "=" * 105
        subsep = "-" * 105
        lines = [
            sep,
            f"{'Layer (Node ID)':<24} | {'Type':<22} | {'Input Shape':<24} | {'Output Shape':<20} | {'Param #'}",
            sep,
        ]
        for node in self.nodes.values():
            in_str = ", ".join(str(list(s)) for s in node.input_shapes) if node.input_shapes else "[]"
            out_str = ", ".join(str(list(s)) for s in node.output_shapes) if node.output_shapes else "[]"
            display_name = f"{node.name} ({node.node_id})" if node.name and node.name != node.node_id else node.node_id
            lines.append(
                f"{display_name:<24} | {node.module_type:<22} | {in_str:<24} | {out_str:<20} | {node.num_parameters:>10,d}"
            )
        lines.append(subsep)
        lines.append(f"Total Parameters:     {self.total_parameters:>12,d}")
        lines.append(f"Trainable Parameters: {self.trainable_parameters:>12,d}")
        lines.append(sep)
        return "\n".join(lines)

    def to_mermaid(self, direction: str = "TD") -> str:
        lines = [f"flowchart {direction}"]
        for node in self.nodes.values():
            out_shape_str = ", ".join(str(list(s)) for s in node.output_shapes)
            label = f"\"{node.name}<br/><b>{node.module_type}</b><br/>{out_shape_str}\""
            lines.append(f"    {node.node_id}[{label}]")

        for src, dst in self.edges:
            lines.append(f"    {src} --> {dst}")
        return "\n".join(lines)

    def summary(self) -> str:
        table_str = self.to_table()
        edge_str = "\n".join(f"  {src} --> {dst}" for src, dst in self.edges)
        return f"{table_str}\n\nComputational Dataflow Graph:\n{edge_str}"
