#include "aura_native_ops/abi.h"

#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

void SetStatus(AuraStatus* status, AuraStatusCode code, const char* message) {
  if (status == nullptr) return;
  status->code = static_cast<uint32_t>(code);
  std::snprintf(status->message, sizeof(status->message), "%s", message);
}

bool ElementCount(const AuraTensorView& tensor, uint64_t* count) {
  if (tensor.rank > AURA_TENSOR_MAX_RANK) return false;
  if (tensor.rank != 0 && tensor.dims == nullptr) return false;
  uint64_t total = 1;
  for (uint32_t i = 0; i < tensor.rank; ++i) {
    if (tensor.dims[i] < 0) return false;
    const uint64_t dim = static_cast<uint64_t>(tensor.dims[i]);
    if (dim != 0 && total > std::numeric_limits<uint64_t>::max() / dim) {
      return false;
    }
    total *= dim;
  }
  *count = total;
  return true;
}

bool IsContiguous(const AuraTensorView& tensor) {
  if (tensor.strides == nullptr) return true;
  int64_t expected = 1;
  for (uint32_t i = tensor.rank; i > 0; --i) {
    const uint32_t axis = i - 1;
    if (tensor.strides[axis] != expected) return false;
    if (tensor.dims[axis] != 0 &&
        expected > std::numeric_limits<int64_t>::max() / tensor.dims[axis]) {
      return false;
    }
    expected *= tensor.dims[axis];
  }
  return true;
}

AuraStatusCode ValidatePair(
    const AuraTensorView* input,
    AuraTensorView* output,
    uint32_t dtype,
    uint64_t* count,
    AuraStatus* status) {
  if (input == nullptr || output == nullptr) {
    SetStatus(status, AURA_STATUS_INVALID_ARGUMENT, "input and output are required");
    return AURA_STATUS_INVALID_ARGUMENT;
  }
  if (input->struct_size < sizeof(AuraTensorView) ||
      output->struct_size < sizeof(AuraTensorView)) {
    SetStatus(status, AURA_STATUS_INVALID_ARGUMENT, "tensor view struct_size is too small");
    return AURA_STATUS_INVALID_ARGUMENT;
  }
  if (input->dtype != dtype || output->dtype != dtype) {
    SetStatus(status, AURA_STATUS_INVALID_ARGUMENT, "input/output dtype mismatch");
    return AURA_STATUS_INVALID_ARGUMENT;
  }
  if (input->device_type != AURA_DEVICE_CPU ||
      output->device_type != AURA_DEVICE_CPU) {
    SetStatus(status, AURA_STATUS_UNSUPPORTED, "ABI v1 CPU kernels require CPU tensors");
    return AURA_STATUS_UNSUPPORTED;
  }
  if (input->device_id != 0 || output->device_id != 0) {
    SetStatus(status, AURA_STATUS_INVALID_ARGUMENT, "CPU tensor device_id must be zero");
    return AURA_STATUS_INVALID_ARGUMENT;
  }
  if (input->flags != 0 || output->flags != 0) {
    SetStatus(status, AURA_STATUS_INVALID_ARGUMENT, "ABI v1 tensor flags are reserved and must be zero");
    return AURA_STATUS_INVALID_ARGUMENT;
  }
  if (input->rank != output->rank || input->rank > AURA_TENSOR_MAX_RANK) {
    SetStatus(status, AURA_STATUS_INVALID_ARGUMENT, "input/output rank mismatch");
    return AURA_STATUS_INVALID_ARGUMENT;
  }
  if (input->rank != 0 &&
      (input->dims == nullptr || output->dims == nullptr)) {
    SetStatus(status, AURA_STATUS_INVALID_ARGUMENT, "tensor dimensions are required");
    return AURA_STATUS_INVALID_ARGUMENT;
  }
  for (uint32_t i = 0; i < input->rank; ++i) {
    if (input->dims[i] != output->dims[i]) {
      SetStatus(status, AURA_STATUS_INVALID_ARGUMENT, "input/output shape mismatch");
      return AURA_STATUS_INVALID_ARGUMENT;
    }
  }
  if (!IsContiguous(*input) || !IsContiguous(*output)) {
    SetStatus(status, AURA_STATUS_UNSUPPORTED, "ABI v1 supports contiguous tensors only");
    return AURA_STATUS_UNSUPPORTED;
  }
  if (!ElementCount(*input, count)) {
    SetStatus(status, AURA_STATUS_INVALID_ARGUMENT, "invalid or overflowing tensor shape");
    return AURA_STATUS_INVALID_ARGUMENT;
  }
  if (*count != 0 && (input->data == nullptr || output->data == nullptr)) {
    SetStatus(status, AURA_STATUS_INVALID_ARGUMENT, "non-empty tensor data pointer is null");
    return AURA_STATUS_INVALID_ARGUMENT;
  }
  return AURA_STATUS_OK;
}

}  // namespace

extern "C" {

uint32_t aura_native_ops_abi_version(void) {
  return AURA_NATIVE_OPS_ABI_VERSION;
}

AuraStatusCode aura_time_two_f32(
    const AuraTensorView* input,
    AuraTensorView* output,
    AuraStatus* status) {
  uint64_t count = 0;
  const AuraStatusCode validation =
      ValidatePair(input, output, AURA_DTYPE_FLOAT32, &count, status);
  if (validation != AURA_STATUS_OK) return validation;

  const float* src = static_cast<const float*>(input->data);
  float* dst = static_cast<float*>(output->data);
  for (uint64_t i = 0; i < count; ++i) dst[i] = src[i] * 2.0f;
  SetStatus(status, AURA_STATUS_OK, "ok");
  return AURA_STATUS_OK;
}

AuraStatusCode aura_zero_out_i32(
    const AuraTensorView* input,
    AuraTensorView* output,
    AuraStatus* status) {
  uint64_t count = 0;
  const AuraStatusCode validation =
      ValidatePair(input, output, AURA_DTYPE_INT32, &count, status);
  if (validation != AURA_STATUS_OK) return validation;

  const int32_t* src = static_cast<const int32_t*>(input->data);
  int32_t* dst = static_cast<int32_t*>(output->data);
  for (uint64_t i = 0; i < count; ++i) dst[i] = 0;
  if (count != 0) dst[0] = src[0];
  SetStatus(status, AURA_STATUS_OK, "ok");
  return AURA_STATUS_OK;
}

}  // extern "C"
