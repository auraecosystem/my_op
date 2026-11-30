"""TensorFlow adapter; TensorFlow is imported only when availability is checked."""

from ..core import Backend, CallableAdapter


class TensorFlowAdapter(CallableAdapter):
    def __init__(self) -> None:
        super().__init__(Backend.TENSORFLOW)

    @staticmethod
    def is_available() -> bool:
        try:
            import tensorflow  # noqa: F401
        except ImportError:
            return False
        return True

    def invoke(self, operator, implementation, inputs, attributes):
        if not self.is_available():
            raise RuntimeError(
                "TensorFlow backend requested but tensorflow is not installed"
            )
        return super().invoke(operator, implementation, inputs, attributes)
