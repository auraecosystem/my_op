#ifndef AURA_NATIVE_OPS_ABI_H_
#define AURA_NATIVE_OPS_ABI_H_

/*
 * Experimental C ABI for Aura native operators.
 *
 * ABI version 1 is an implementation preview, not yet a stability guarantee.
 * Tensor storage remains owned by the caller. All pointers are borrowed for
 * the duration of a call; implementations must not retain them.
 */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(AURA_NATIVE_OPS_BUILD)
#    define AURA_OP_API __declspec(dllexport)
#  else
#    define AURA_OP_API __declspec(dllimport)
#  endif
#else
#  define AURA_OP_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AURA_NATIVE_OPS_ABI_VERSION 1u
#define AURA_TENSOR_MAX_RANK 16u

typedef enum AuraStatusCode {
  AURA_STATUS_OK = 0,
  AURA_STATUS_INVALID_ARGUMENT = 1,
  AURA_STATUS_UNSUPPORTED = 2,
  AURA_STATUS_INTERNAL = 3
} AuraStatusCode;

typedef enum AuraDType {
  AURA_DTYPE_INVALID = 0,
  AURA_DTYPE_FLOAT32 = 1,
  AURA_DTYPE_INT32 = 2
} AuraDType;

typedef enum AuraDeviceType {
  AURA_DEVICE_CPU = 0,
  AURA_DEVICE_CUDA = 1
} AuraDeviceType;

typedef struct AuraStatus {
  uint32_t code;
  char message[256];
} AuraStatus;

/*
 * A borrowed tensor view. dims and strides contain rank entries.
 * A NULL strides pointer means row-major contiguous layout.
 * Version 1 kernels accept CPU, row-major contiguous tensors only.
 */
typedef struct AuraTensorView {
  uint32_t struct_size;
  void* data;
  uint32_t dtype;
  uint32_t rank;
  const int64_t* dims;
  const int64_t* strides;
  uint32_t device_type;
  int32_t device_id;
  uint32_t flags;
} AuraTensorView;

typedef AuraStatusCode (*AuraOperatorFn)(
    const AuraTensorView* inputs,
    uint32_t input_count,
    AuraTensorView* outputs,
    uint32_t output_count,
    const void* attributes,
    size_t attributes_size,
    AuraStatus* status);

AURA_OP_API uint32_t aura_native_ops_abi_version(void);

AURA_OP_API AuraStatusCode aura_time_two_f32(
    const AuraTensorView* input,
    AuraTensorView* output,
    AuraStatus* status);

AURA_OP_API AuraStatusCode aura_zero_out_i32(
    const AuraTensorView* input,
    AuraTensorView* output,
    AuraStatus* status);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* AURA_NATIVE_OPS_ABI_H_ */
