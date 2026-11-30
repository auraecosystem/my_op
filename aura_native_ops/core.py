"""Core contracts and deterministic backend dispatch.

The core has no mandatory TensorFlow, PyTorch, or LMLM dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from threading import RLock
from typing import Any, Callable, Dict, Mapping, Optional, Tuple


class Backend(str, Enum):
    TENSORFLOW = "tensorflow"
    PYTORCH = "pytorch"
    LMLM = "lmlm"


class RegistrationError(ValueError):
    """Raised when an operator registration is invalid or duplicated."""


class OperatorNotFoundError(LookupError):
    """Raised when an operator has no implementation for the requested backend."""


@dataclass(frozen=True)
class OperatorSpec:
    """Stable logical identity and basic contract for an operator."""

    name: str
    version: str = "1.0.0"
    description: str = ""
    input_count: Optional[int] = None
    output_count: Optional[int] = None
    metadata: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise RegistrationError("operator name must be a non-empty string")
        if not self.version or not self.version.strip():
            raise RegistrationError("operator version must be a non-empty string")
        if self.input_count is not None and self.input_count < 0:
            raise RegistrationError("input_count cannot be negative")
        if self.output_count is not None and self.output_count < 0:
            raise RegistrationError("output_count cannot be negative")


Implementation = Any


class BackendAdapter:
    """Backend execution boundary.

    Adapters receive an implementation registered for that backend. An adapter
    may validate runtime availability, normalize arguments, and invoke it.
    """

    backend: Backend

    def invoke(
        self,
        operator: OperatorSpec,
        implementation: Implementation,
        inputs: Tuple[Any, ...],
        attributes: Mapping[str, Any],
    ) -> Any:
        raise NotImplementedError


class CallableAdapter(BackendAdapter):
    """Adapter for backends whose implementation is a Python callable."""

    def __init__(self, backend: Backend) -> None:
        self.backend = backend

    def invoke(self, operator, implementation, inputs, attributes):
        if not callable(implementation):
            raise TypeError(
                f"{operator.name!r} implementation for {self.backend.value} "
                "must be callable"
            )
        return implementation(*inputs, **dict(attributes))


class OperatorRegistry:
    """Thread-safe registry of logical operators and backend implementations."""

    def __init__(self) -> None:
        self._specs: Dict[str, OperatorSpec] = {}
        self._implementations: Dict[Tuple[str, Backend], Implementation] = {}
        self._lock = RLock()

    def register(
        self,
        spec: OperatorSpec,
        backend: Backend,
        implementation: Implementation,
        *,
        replace: bool = False,
    ) -> None:
        if not isinstance(spec, OperatorSpec):
            raise TypeError("spec must be an OperatorSpec")
        if not isinstance(backend, Backend):
            backend = Backend(backend)
        key = (spec.name, backend)
        with self._lock:
            existing_spec = self._specs.get(spec.name)
            if existing_spec is not None and existing_spec.version != spec.version:
                raise RegistrationError(
                    f"operator {spec.name!r} already registered at version "
                    f"{existing_spec.version!r}; cannot register {spec.version!r}"
                )
            if key in self._implementations and not replace:
                raise RegistrationError(
                    f"{spec.name!r} already has a {backend.value!r} implementation"
                )
            self._specs.setdefault(spec.name, spec)
            self._implementations[key] = implementation

    def get_spec(self, name: str) -> OperatorSpec:
        with self._lock:
            try:
                return self._specs[name]
            except KeyError as exc:
                raise OperatorNotFoundError(name) from exc

    def get_implementation(self, name: str, backend: Backend) -> Implementation:
        if not isinstance(backend, Backend):
            backend = Backend(backend)
        with self._lock:
            try:
                return self._implementations[(name, backend)]
            except KeyError as exc:
                raise OperatorNotFoundError(
                    f"no {backend.value!r} implementation registered for {name!r}"
                ) from exc

    def list_operators(self) -> Tuple[OperatorSpec, ...]:
        with self._lock:
            return tuple(self._specs[name] for name in sorted(self._specs))

    def available_backends(self, name: str) -> Tuple[Backend, ...]:
        with self._lock:
            if name not in self._specs:
                raise OperatorNotFoundError(name)
            return tuple(
                backend
                for backend in Backend
                if (name, backend) in self._implementations
            )


class NativeOperatorRuntime:
    """Explicit backend dispatcher; never silently falls back across runtimes."""

    def __init__(self, registry: Optional[OperatorRegistry] = None) -> None:
        self.registry = registry or OperatorRegistry()
        self._adapters: Dict[Backend, BackendAdapter] = {
            backend: CallableAdapter(backend) for backend in Backend
        }

    def register_adapter(self, adapter: BackendAdapter, *, replace: bool = False):
        if not isinstance(adapter.backend, Backend):
            raise TypeError("adapter.backend must be a Backend")
        if adapter.backend in self._adapters and not replace:
            raise RegistrationError(
                f"adapter for {adapter.backend.value!r} is already registered"
            )
        self._adapters[adapter.backend] = adapter

    def register(
        self,
        spec: OperatorSpec,
        backend: Backend,
        implementation: Implementation,
        *,
        replace: bool = False,
    ) -> None:
        self.registry.register(spec, backend, implementation, replace=replace)

    def execute(
        self,
        name: str,
        *inputs: Any,
        backend: Backend,
        **attributes: Any,
    ) -> Any:
        if not isinstance(backend, Backend):
            backend = Backend(backend)
        spec = self.registry.get_spec(name)
        if spec.input_count is not None and len(inputs) != spec.input_count:
            raise ValueError(
                f"{name!r} expects {spec.input_count} inputs, got {len(inputs)}"
            )
        implementation = self.registry.get_implementation(name, backend)
        adapter = self._adapters[backend]
        return adapter.invoke(spec, implementation, tuple(inputs), attributes)
