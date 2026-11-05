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
