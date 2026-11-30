# Aura Native Operator Framework

## Purpose

This repository now has a backend-neutral operator layer alongside its original
TensorFlow custom-op examples. The layer defines operator identity, registration,
and explicit dispatch without making TensorFlow or PyTorch a mandatory dependency.

LMLM is treated as an independent execution backend. The adapter delegates to an
injected LMLM runtime; it does not wrap LMLM in another framework or make
TensorFlow/PyTorch the control plane.

## Architecture

```text
                 OperatorSpec + OperatorRegistry
                              |
                     NativeOperatorRuntime
                              |
                explicit backend selection
             _________|___________|___________
            |                     |           |
       TensorFlow              PyTorch       LMLM
       adapter                 adapter       adapter
            |                     |           |
      TF custom op          Torch kernel   LMLM executor
```

The existing `tensorflow_zero_out` and `tensorflow_time_two` implementations
remain in place. They are not silently rewritten or replaced by this abstraction.

## Python contract

- `OperatorSpec` identifies an operation by name and version.
- `OperatorRegistry` stores one implementation per operator/backend pair.
- `NativeOperatorRuntime.execute(..., backend=...)` requires an explicit backend.
- Missing implementations raise `OperatorNotFoundError`; there is no implicit
  fallback to another framework.
- Backend adapters own framework-specific validation and invocation.
- The core package imports without importing TensorFlow, PyTorch, or LMLM.

Example:

```python
from aura_native_ops import Backend, NativeOperatorRuntime, OperatorSpec

runtime = NativeOperatorRuntime()
runtime.register(
    OperatorSpec("math.double", input_count=1, output_count=1),
    Backend.PYTORCH,
    lambda tensor: tensor * 2,
)
result = runtime.execute("math.double", tensor, backend=Backend.PYTORCH)
```

For TensorFlow and PyTorch, implementations are callables that operate on the
corresponding framework's tensors. Install and register the matching adapter
when framework availability checks are required:

```python
from aura_native_ops.adapters import TensorFlowAdapter, PyTorchAdapter

runtime.register_adapter(TensorFlowAdapter(), replace=True)
# Or:
runtime.register_adapter(PyTorchAdapter(), replace=True)
```

The LMLM adapter requires an executor with this method:

```python
execute_operator(name, *, inputs, attributes)
```

Register the LMLM adapter with the runtime:

```python
from aura_native_ops.adapters import LMLMAdapter

runtime.register_adapter(LMLMAdapter(lmlm_executor), replace=True)
```

The implementation value registered for the LMLM backend is reserved by the
adapter contract; execution is delegated by operator name to the LMLM executor.

## Compatibility and safety rules

1. Keep operator names and semantic versions stable across backends.
2. Backend selection is explicit; never silently execute on a different backend.
3. Validate dtype, shape, device, layout, and mutability at the adapter/kernel
   boundary before launching native code.
4. Do not pass raw pointers across framework boundaries without an explicit
   ownership and lifetime contract.
5. Keep framework-specific headers and ABI assumptions out of the backend-neutral
   core.
6. Treat CUDA streams, device contexts, synchronization, and allocator ownership
   as backend responsibilities.
7. Never claim cross-backend parity until the same conformance vectors pass on
   each backend.

## Current implementation boundary

This first increment provides the Python registry, dispatch contract, optional
framework availability adapters, an injected LMLM executor adapter, and
framework-independent unit tests. It does not yet provide a stable C ABI,
shared-memory tensor interchange, automatic device placement, kernel compiler,
or production TensorFlow/PyTorch/LMLM native kernels. Those require backend
version and ABI decisions before implementation.

## Validation

Run the framework-independent tests with:

```bash
python -m unittest discover -s tests -v
```

The legacy TensorFlow custom-op build and GPU tests remain separate and require
a compatible TensorFlow/CUDA toolchain.
