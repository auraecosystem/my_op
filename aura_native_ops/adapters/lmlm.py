"""Adapter for an LMLM runtime exposing execute_operator()."""

from typing import Any, Mapping, Tuple

from ..core import Backend, BackendAdapter, OperatorSpec


class LMLMAdapter(BackendAdapter):
    """Delegate execution to an injected LMLM runtime object.

    The runtime object must implement:
        execute_operator(name, inputs, attributes)
    This keeps LMLM sovereign: this package does not import or emulate its
    execution engine.
    """

    backend = Backend.LMLM

    def __init__(self, executor: Any) -> None:
        if not callable(getattr(executor, "execute_operator", None)):
            raise TypeError("executor must provide execute_operator()")
        self.executor = executor

    def invoke(
        self,
        operator: OperatorSpec,
        implementation: Any,
        inputs: Tuple[Any, ...],
        attributes: Mapping[str, Any],
    ) -> Any:
        return self.executor.execute_operator(
            operator.name,
            inputs=inputs,
            attributes=dict(attributes),
        )
