# Experimental Native C ABI — Version 1

This document specifies the first native ABI increment. Version 1 is
**experimental** and is not a stable compatibility promise.

## Tensor descriptor

`AuraTensorView` is a borrowed view over caller-owned storage. The caller owns
allocation and lifetime. The implementation must not retain data, dimensions,
strides, or attribute pointers after returning.

- `struct_size`: caller-provided structure size for forward-compatible checks.
- `data`: pointer to the first logical element.
- `dtype`: currently float32 or int32.
- `rank`, `dims`: rank and dimensions; scalar tensors use rank zero.
- `strides`: element strides; null means row-major contiguous.
- `device_type`: CPU or CUDA enum; v1 kernels currently accept CPU only.
- `device_id`: device index, zero for CPU.
- `flags`: reserved and must be zero in v1.

## Execution rules

- Caller allocates outputs before invocation.
- Input and output dtype, rank, and shape must match for the included unary ops.
- Empty tensors are valid and may have null data pointers.
- Non-empty tensors require non-null data pointers.
- Version 1 accepts contiguous tensors only.
- No implicit device transfer, allocation, synchronization, or ownership transfer
  occurs inside the ABI.
- In-place execution is permitted for these elementwise kernels when input and
  output point to the same valid storage.
- Status codes are returned directly and mirrored into the optional status
  structure. Error messages are diagnostic and not a machine-stable interface.

## Included CPU kernels

- `aura_time_two_f32`: multiplies each float32 element by two.
- `aura_zero_out_i32`: copies the first flattened int32 element and zeros the
  remainder; empty input produces empty output.

## Deferred

CUDA stream interoperability, allocator ownership, asynchronous completion,
strided tensor support, quantized dtypes, complex values, opaque framework
handles, and ABI stability are intentionally deferred.
