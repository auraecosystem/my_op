#include "aura_native_ops/abi.h"

#include <cassert>
#include <cstdint>
#include <iostream>

AuraTensorView View(
    void* data, uint32_t dtype, const int64_t* dims, uint32_t rank) {
  AuraTensorView view{};
  view.struct_size = sizeof(AuraTensorView);
  view.data = data;
  view.dtype = dtype;
  view.rank = rank;
  view.dims = dims;
  view.strides = nullptr;
  view.device_type = AURA_DEVICE_CPU;
  view.device_id = 0;
  view.flags = 0;
  return view;
}

int main() {
  assert(aura_native_ops_abi_version() == AURA_NATIVE_OPS_ABI_VERSION);
  AuraStatus status{};

  const int64_t dims[] = {2, 2};
  float in_f32[] = {1.0f, -2.0f, 3.5f, 0.0f};
  float out_f32[] = {};
  AuraTensorView input_f32 =
      View(in_f32, AURA_DTYPE_FLOAT32, dims, 2);
  AuraTensorView output_f32 =
      View(out_f32, AURA_DTYPE_FLOAT32, dims, 2);
  assert(aura_time_two_f32(&input_f32, &output_f32, &status) == AURA_STATUS_OK);
  assert(out_f32[0] == 2.0f && out_f32[1] == -4.0f);
  assert(out_f32[2] == 7.0f && out_f32[3] == 0.0f);

  int32_t in_i32[] = {9, 8, 7, 6};
  int32_t out_i32[] = {1, 1, 1, 1};
  AuraTensorView input_i32 = View(in_i32, AURA_DTYPE_INT32, dims, 2);
  AuraTensorView output_i32 = View(out_i32, AURA_DTYPE_INT32, dims, 2);
  assert(aura_zero_out_i32(&input_i32, &output_i32, &status) == AURA_STATUS_OK);
  assert(out_i32[0] == 9 && out_i32[1] == 0 &&
         out_i32[2] == 0 && out_i32[3] == 0);

  const int64_t wrong_dims[] = {4};
  AuraTensorView wrong_shape = View(out_f32, AURA_DTYPE_FLOAT32, wrong_dims, 1);
  assert(aura_time_two_f32(&input_f32, &wrong_shape, &status) ==
         AURA_STATUS_INVALID_ARGUMENT);

  AuraTensorView wrong_device = output_f32;
  wrong_device.device_type = AURA_DEVICE_CUDA;
  assert(aura_time_two_f32(&input_f32, &wrong_device, &status) ==
         AURA_STATUS_UNSUPPORTED);

  AuraTensorView wrong_device_id = output_f32;
  wrong_device_id.device_id = 1;
  assert(aura_time_two_f32(&input_f32, &wrong_device_id, &status) ==
         AURA_STATUS_INVALID_ARGUMENT);

  AuraTensorView reserved_flags = output_f32;
  reserved_flags.flags = 1;
  assert(aura_time_two_f32(&input_f32, &reserved_flags, &status) ==
         AURA_STATUS_INVALID_ARGUMENT);

  const int64_t empty_dims[] = {0, 3};
  AuraTensorView empty_in = View(nullptr, AURA_DTYPE_FLOAT32, empty_dims, 2);
  AuraTensorView empty_out = View(nullptr, AURA_DTYPE_FLOAT32, empty_dims, 2);
  assert(aura_time_two_f32(&empty_in, &empty_out, &status) == AURA_STATUS_OK);

  std::cout << "Aura native ABI tests passed\n";
  return 0;
}
