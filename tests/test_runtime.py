import unittest

from aura_native_ops import (
    Backend,
    NativeOperatorRuntime,
    OperatorNotFoundError,
    OperatorSpec,
    RegistrationError,
)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.runtime = NativeOperatorRuntime()
        self.spec = OperatorSpec("math.double", input_count=1, output_count=1)

    def test_explicit_backend_dispatch(self):
        self.runtime.register(self.spec, Backend.PYTORCH, lambda value: value * 2)
        self.assertEqual(
            self.runtime.execute("math.double", 21, backend=Backend.PYTORCH), 42
        )

    def test_backend_does_not_fall_back(self):
        self.runtime.register(self.spec, Backend.PYTORCH, lambda value: value * 2)
        with self.assertRaises(OperatorNotFoundError):
            self.runtime.execute("math.double", 21, backend=Backend.TENSORFLOW)

    def test_input_arity_is_checked(self):
        self.runtime.register(self.spec, Backend.PYTORCH, lambda value: value)
        with self.assertRaises(ValueError):
            self.runtime.execute("math.double", 1, 2, backend=Backend.PYTORCH)

    def test_duplicate_registration_is_rejected(self):
        self.runtime.register(self.spec, Backend.PYTORCH, lambda value: value)
        with self.assertRaises(RegistrationError):
            self.runtime.register(self.spec, Backend.PYTORCH, lambda value: value)

    def test_backend_inventory(self):
        self.runtime.register(self.spec, Backend.PYTORCH, lambda value: value)
        self.runtime.register(self.spec, Backend.LMLM, object())
        self.assertEqual(
            self.runtime.registry.available_backends("math.double"),
            (Backend.PYTORCH, Backend.LMLM),
        )


if __name__ == "__main__":
    unittest.main()
