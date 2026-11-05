# src/models/architecture_tracer.py
from __future__ import annotations
import threading
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Set, Tuple, Optional
from collections.abc import Iterable, Mapping
import torch
import torch.nn as nn

_TRACER_LOCK = threading.Lock()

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
    _total_parameters: Optional[int] = None
    _trainable_parameters: Optional[int] = None

    def add_node(self, node: ArchitectureNode) -> None:
        self.nodes[node.node_id] = node

    def add_edge(self, source_id: str, target_id: str) -> None:
        edge = (source_id, target_id)
        if edge not in self.edges:
            self.edges.append(edge)

    @property
    def total_parameters(self) -> int:
        if self._total_parameters is not None:
            return self._total_parameters
        # Deduplicate composite modules by summing across leaf nodes
        leaf_nodes = [
            node for node in self.nodes.values()
            if not any(other_id.startswith(node.node_id + ".") for other_id in self.nodes if other_id != node.node_id)
        ]
        return sum(n.num_parameters for n in leaf_nodes)

    @property
    def trainable_parameters(self) -> int:
        if self._trainable_parameters is not None:
            return self._trainable_parameters
        leaf_nodes = [
            node for node in self.nodes.values()
            if not any(other_id.startswith(node.node_id + ".") for other_id in self.nodes if other_id != node.node_id)
        ]
        return sum(n.trainable_parameters for n in leaf_nodes)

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
        def _sanitize_id(nid: str) -> str:
            return nid.replace(".", "_")

        lines = [f"flowchart {direction}"]
        for node in self.nodes.values():
            s_id = _sanitize_id(node.node_id)
            out_shape_str = ", ".join(str(list(s)) for s in node.output_shapes)
            label = f"\"{node.name}<br/><b>{node.module_type}</b><br/>{out_shape_str}\""
            lines.append(f"    {s_id}[{label}]")

        for src, dst in self.edges:
            lines.append(f"    {_sanitize_id(src)} --> {_sanitize_id(dst)}")
        return "\n".join(lines)

    def summary(self) -> str:
        table_str = self.to_table()
        edge_str = "\n".join(f"  {src} --> {dst}" for src, dst in self.edges)
        return f"{table_str}\n\nComputational Dataflow Graph:\n{edge_str}"


class ArchitectureTracer:
    def __init__(self, depth: int = 1):
        self.max_depth = depth
        self.graph = ArchitectureGraph()
        self.module_stack: List[Tuple[str, nn.Module]] = []
        self._orig_call = nn.Module.__call__
        self._active_context = False
        self._current_model: Optional[nn.Module] = None
        self._module_names: Dict[nn.Module, str] = {}

    def __enter__(self) -> ArchitectureTracer:
        _TRACER_LOCK.acquire()
        self._active_context = True
        nn.Module.__call__ = self._create_custom_call()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            nn.Module.__call__ = self._orig_call
            self._active_context = False
        finally:
            _TRACER_LOCK.release()

    def _get_shapes(self, obj: Any) -> List[Tuple[int, ...]]:
        shapes: List[Tuple[int, ...]] = []
        if isinstance(obj, torch.nn.utils.rnn.PackedSequence):
            shapes.append(tuple(obj.data.shape))
        elif isinstance(obj, torch.Tensor):
            shapes.append(tuple(obj.shape))
        elif isinstance(obj, Mapping):
            for v in obj.values():
                shapes.extend(self._get_shapes(v))
        elif isinstance(obj, Iterable) and not isinstance(obj, (str, torch.Tensor)):
            for x in obj:
                shapes.extend(self._get_shapes(x))
        return shapes

    def _collect_producers(self, obj: Any) -> Set[str]:
        prods: Set[str] = set()
        if isinstance(obj, TracedTensor):
            prods.update(getattr(obj, "tensor_nodes", []))
        elif isinstance(obj, Mapping):
            for v in obj.values():
                prods.update(self._collect_producers(v))
        elif isinstance(obj, Iterable) and not isinstance(obj, (str, torch.Tensor)):
            for item in obj:
                prods.update(self._collect_producers(item))
        return prods

    def _tag_producers(self, obj: Any, node_id: str, retain_existing: bool = False) -> Any:
        if isinstance(obj, torch.Tensor):
            sub = obj.as_subclass(TracedTensor)
            existing = getattr(sub, "tensor_nodes", []) if retain_existing else []
            sub.tensor_nodes = list(set(existing) | {node_id})
            return sub
        elif isinstance(obj, tuple):
            if hasattr(obj, "_fields"):
                return type(obj)(*(self._tag_producers(x, node_id, retain_existing) for x in obj))
            return tuple(self._tag_producers(x, node_id, retain_existing) for x in obj)
        elif isinstance(obj, list):
            return [self._tag_producers(x, node_id, retain_existing) for x in obj]
        return obj

    def _create_custom_call(self):
        tracer = self

        def custom_call(mod: nn.Module, *m_args: Any, **m_kwargs: Any) -> Any:
            depth = len(tracer.module_stack)
            mod_name = tracer._module_names.get(mod, mod.__class__.__name__)
            is_root = (mod is tracer._current_model)

            if not is_root and depth <= tracer.max_depth:
                node_id = mod_name
                prods = tracer._collect_producers((m_args, m_kwargs))
                for p in prods:
                    if p != node_id and p != "input":
                        tracer.graph.add_edge(p, node_id)

                tracer.module_stack.append((node_id, mod))
                try:
                    out = tracer._orig_call(mod, *m_args, **m_kwargs)
                finally:
                    tracer.module_stack.pop()

                in_shapes = tracer._get_shapes((m_args, m_kwargs))
                out_shapes = tracer._get_shapes(out)
                total_params = sum(p.numel() for p in mod.parameters())
                trainable_params = sum(p.numel() for p in mod.parameters() if p.requires_grad)

                node = ArchitectureNode(
                    node_id=node_id,
                    name=mod_name,
                    module_type=mod.__class__.__name__,
                    depth=depth,
                    input_shapes=in_shapes,
                    output_shapes=out_shapes,
                    num_parameters=total_params,
                    trainable_parameters=trainable_params,
                )
                tracer.graph.add_node(node)
                # When returning, include both the child node tags and the parent node tag
                # so downstream nodes can connect to either or both
                return tracer._tag_producers(out, node_id, retain_existing=True)
            else:
                tracer.module_stack.append(("internal", mod))
                try:
                    return tracer._orig_call(mod, *m_args, **m_kwargs)
                finally:
                    tracer.module_stack.pop()

        return custom_call

    def _run_trace(self, model: nn.Module, *args: Any, **kwargs: Any) -> ArchitectureGraph:
        self._current_model = model
        self._module_names = {mod: name if name else model.__class__.__name__ for name, mod in model.named_modules()}
        self.graph._total_parameters = sum(p.numel() for p in model.parameters())
        self.graph._trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

        traced_args = [self._tag_producers(a, "input") for a in args]
        traced_kwargs = {k: self._tag_producers(v, "input") for k, v in kwargs.items()}
        was_training = model.training
        model.eval()
        with torch.no_grad():
            _ = model(*traced_args, **traced_kwargs)
        model.train(was_training)
        return self.graph

    def trace(self, model: nn.Module, *args: Any, **kwargs: Any) -> ArchitectureGraph:
        if self._active_context:
            return self._run_trace(model, *args, **kwargs)
        with self:
            return self._run_trace(model, *args, **kwargs)

def trace_model(
    model: nn.Module,
    *args: Any,
    depth: int = 1,
    **kwargs: Any,
) -> ArchitectureGraph:
    tracer = ArchitectureTracer(depth=depth)
    return tracer.trace(model, *args, **kwargs)
