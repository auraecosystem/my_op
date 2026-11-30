# Aura native operator layer

This directory contains the experimental C ABI and portable CPU reference
kernels. The backend-neutral Python registry lives in
`../aura_native_ops/`.

## Build and test

```bash
cmake -S native_ops -B build/native_ops -DAURA_NATIVE_OPS_BUILD_TESTS=ON
cmake --build build/native_ops --parallel
ctest --test-dir build/native_ops --output-on-failure
```

The ABI is experimental v1, not yet a stable ABI guarantee. See
[ABI_CONTRACT.md](ABI_CONTRACT.md) for tensor layout, ownership, and execution
rules.
