"""PyTorch adapter; PyTorch is imported only when availability is checked."""

from ..core import Backend, CallableAdapter


class PyTorchAdapter(CallableAdapter):
    def __init__(self) -> None:
        super().__init__(Backend.PYTORCH)

    @staticmethod
    def is_available() -> bool:
        try:
            import torch  # noqa: F401
        except ImportError:
            return False
        return True

    def invoke(self, operator, implementation, inputs, attributes):
        if not self.is_available():
            raise RuntimeError(
                "PyTorch backend requested but torch is not installed"
            )
        return super().invoke(operator, implementation, inputs, attributes)
