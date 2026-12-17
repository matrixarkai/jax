/* Copyright 2022 The JAX Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "jaxlib/gpu/py_client_gpu.h"

#include <Python.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "include/dlpack/dlpack.h"
#include "nanobind/nanobind.h"
#include "jaxlib/ffi.h"
#include "jaxlib/free_threading.h"
#include "jaxlib/gpu/gpu_kernel_helpers.h"
#include "jaxlib/gpu/vendor.h"
#include "xla/ffi/api/ffi.h"
#include "xla/pjrt/host_callback.h"
#include "xla/pjrt/transpose.h"
#include "xla/primitive_util.h"
#include "xla/python/nb_numpy.h"
#include "xla/python/types.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace nb = nanobind;

namespace jax {
namespace JAX_GPU_NAMESPACE {

struct GpuTransposePlanCache {
  static xla::ffi::TypeId id;
  static xla::ffi::TypeInfo info;

  explicit GpuTransposePlanCache(int capacity) : cache(capacity) {}
  ft_mutex mu;
  xla::TransposePlanCache cache ABSL_GUARDED_BY(mu);
};

xla::ffi::TypeId GpuTransposePlanCache::id =
    xla::ffi::TypeId{reinterpret_cast<intptr_t>(&GpuTransposePlanCache::id)};
xla::ffi::TypeInfo GpuTransposePlanCache::info =
    xla::ffi::MakeTypeInfo<GpuTransposePlanCache>();

XLA_FFI_REGISTER_TYPE(xla::ffi::GetXlaFfiApi(), "GpuTransposePlanCache",
                      &GpuTransposePlanCache::id, &GpuTransposePlanCache::info);

std::pair<xla::ffi::TypeId*, const xla::ffi::TypeInfo*>
GpuTransposePlanCacheTypeInfo() {
  return std::make_pair(&GpuTransposePlanCache::id,
                        &GpuTransposePlanCache::info);
}

static xla::ffi::ErrorOr<std::unique_ptr<GpuTransposePlanCache>>
GpuTransposePlanCacheInstantiate(uint64_t index) {
  return std::make_unique<GpuTransposePlanCache>(16);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    kGpuTransposePlanCacheInstantiate, GpuTransposePlanCacheInstantiate,
    xla::ffi::Ffi::BindInstantiate().Attr<uint64_t>("index"));

namespace {

struct CallbackCopy {
  void* destination;
  const void* source;
  size_t bytes;
};

// Callers retain all source and destination owners until this returns. If a
// launch fails, drain the copies already submitted before releasing storage.
absl::Status RunCallbackCopies(gpuStream_t stream,
                               absl::Span<const CallbackCopy> copies,
                               decltype(gpuMemcpyDeviceToHost) direction) {
  absl::Status status;
  for (const auto& copy : copies) {
    if (copy.bytes == 0) {
      continue;
    }
    status = JAX_AS_STATUS(gpuMemcpyAsync(
        copy.destination, copy.source, copy.bytes, direction, stream));
    if (!status.ok()) {
      break;
    }
  }
  // Even a token-only callback must observe earlier work on this stream.
  status.Update(JAX_AS_STATUS(gpuStreamSynchronize(stream)));
  return status;
}

bool IsPackedCallbackType(size_t bits) { return bits == 2 || bits == 4; }

size_t PackedCallbackBytes(size_t elements, size_t bits) {
  const size_t per_byte = 8 / bits;
  return elements / per_byte + (elements % per_byte != 0);
}

}  // namespace

xla::ffi::Error XlaFfiPythonGpuCallback(gpuStream_t stream,
                                        xla::FfiLoadedHostCallbacks* callbacks,
                                        GpuTransposePlanCache* transpose_cache,
                                        uint64_t index,
                                        xla::ffi::RemainingArgs args,
                                        xla::ffi::RemainingRets rets) {
  size_t arity = args.size();
  std::vector<std::unique_ptr<char[]>> host_input_buffers(arity);
  absl::InlinedVector<CallbackCopy, 8> input_copies;
  // Copy input GPU buffers to host
  for (size_t i = 0; i < arity; ++i) {
    auto arg = args.get<xla::ffi::AnyBuffer>(i);
    auto ptype = static_cast<xla::PrimitiveType>(arg->element_type());
    // TODO(b/395428868): Remove this check once we support subbyte types.
    if (ptype == xla::S1 || ptype == xla::U1) {
      return xla::ffi::Error(xla::ffi::ErrorCode::kUnimplemented,
                             absl::StrFormat("Unsupported primitive type: %s",
                                             PrimitiveType_Name(ptype)));
    }
    if (ptype == xla::TOKEN) {
      continue;
    }
    size_t size_bytes = arg->size_bytes();
    // NOTE(dsuo): FFI arguments and return buffers are sized assuming
    // minimum 1-byte element sizes, even if the data itself is packed. We
    // assume that 2-bit and 4-bit types are packed.
    size_t bits_per_element = xla::primitive_util::BitWidth(ptype);
    if (IsPackedCallbackType(bits_per_element)) {
      size_bytes = PackedCallbackBytes(arg->element_count(), bits_per_element);
    }
    host_input_buffers[i].reset(new char[size_bytes]);
    input_copies.push_back(
        {host_input_buffers[i].get(), arg->untyped_data(), size_bytes});
  }
  if (auto status =
          RunCallbackCopies(stream, input_copies, gpuMemcpyDeviceToHost);
      !status.ok()) {
    return xla::ffi::Error::Internal(status.ToString());
  }
  nb::gil_scoped_acquire gil;
  auto callback = nb::borrow<nb::callable>(
      static_cast<PyObject*>(callbacks->callbacks[index]));
  nb::tuple_builder host_input_arrays(arity);
  for (size_t i = 0; i < arity; ++i) {
    auto arg = args.get<xla::ffi::AnyBuffer>(i);
    auto ptype = static_cast<xla::PrimitiveType>(arg->element_type());
    if (ptype == xla::TOKEN) {
      host_input_arrays.put(nb::none());
      continue;
    }
    auto maybe_dtype = PrimitiveTypeToNbDtype(ptype);
    if (!maybe_dtype.ok()) {
      return xla::ffi::Error::Internal(maybe_dtype.status().ToString());
    }
    auto dtype = maybe_dtype.value();
    auto dims = absl::Span<const int64_t>(arg->dimensions().begin(),
                                          arg->dimensions().size());
    // TODO(b/402422886): Remove this once we form Jax arrays directly instead
    // of packing/unpacking to/from numpy arrays.
    // We pass in data using default numpy layout i.e., std::nullopt.
    size_t bits_per_element = xla::primitive_util::BitWidth(ptype);
    if (IsPackedCallbackType(bits_per_element)) {
      // NOTE(dsuo): FFI arguments and return buffers are sized assuming
      // minimum 1-byte element sizes, even if the data itself is packed. We
      // assume that 2-bit and 4-bit types are packed.
      size_t size_bytes =
          PackedCallbackBytes(arg->element_count(), bits_per_element);
      std::unique_ptr<char[]> buffer(new char[arg->element_count()]);
      xla::UnpackIntN(
          bits_per_element,
          absl::MakeConstSpan(host_input_buffers[i].get(), size_bytes),
          absl::MakeSpan(buffer.get(), arg->element_count()));
      host_input_buffers[i] = std::move(buffer);
    }
    nb::capsule base(host_input_buffers[i].get(), [](void* ptr) noexcept {
      delete[] static_cast<char*>(ptr);
    });
    auto* data = host_input_buffers[i].release();
    auto array = xla::nb_numpy_ndarray(dtype, dims, std::nullopt, data, base);
    array.attr("flags").attr("writeable") = nb::bool_(false);
    host_input_arrays.put(std::move(array));
  }

  // TODO(dsuo): Change this to use the Python vectorcall protocol, which allows
  // you to avoid constructing a tuple for the arguments.
  nb::tuple result_tuple;
  {
    xla::HostCallbackScope scope;
    try {
      auto result_object =
          callback(*nb::borrow<nb::args>(host_input_arrays.commit()));
      result_tuple = nb::cast<nb::tuple>(result_object);
    } catch (nb::python_error& e) {
      return xla::ffi::Error::Internal(
          absl::StrFormat("CpuCallback error calling callback: %s", e.what()));
    }
  }

  if (static_cast<size_t>(PyTuple_GET_SIZE(result_tuple.ptr())) != rets.size()) {
    return xla::ffi::Error::InvalidArgument("GPU callback result arity mismatch");
  }
  std::vector<std::unique_ptr<char[]>> temp_buffers;
  std::vector<nb::object> output_owners;
  absl::InlinedVector<CallbackCopy, 8> output_copies;
  for (size_t i = 0; i < rets.size(); ++i) {
    auto ret = rets.get<xla::ffi::AnyBuffer>(i).value();
    auto ptype = static_cast<xla::PrimitiveType>(ret->element_type());
    // TODO(b/395428868): Remove this check once we support subbyte types.
    if (ptype == xla::S1 || ptype == xla::U1) {
      return xla::ffi::Error(xla::ffi::ErrorCode::kUnimplemented,
                             absl::StrFormat("Unsupported primitive type: %s",
                                             PrimitiveType_Name(ptype)));
    }
    if (ptype == xla::TOKEN) continue;
    nb::object output =
        nb::borrow<nb::object>(PyTuple_GetItem(result_tuple.ptr(), i));
    auto array = xla::nb_numpy_ndarray::ensure(std::move(output));
    if (!array.is_valid()) {
      return xla::ffi::Error::InvalidArgument(
          "GPU callback result could not be converted to a NumPy array");
    }
    absl::Span<int64_t const> strides(
        reinterpret_cast<const int64_t*>(array.strides()), array.ndim());
    // We expect the output to be in default numpy layout.
    auto dims = absl::Span<const int64_t>(ret->dimensions().begin(),
                                          ret->dimensions().size());
    const auto actual_dims = absl::Span<const int64_t>(
        reinterpret_cast<const int64_t*>(array.shape()), array.ndim());
    if (actual_dims != dims ||
        array.itemsize() != xla::primitive_util::ByteWidth(ptype)) {
      return xla::ffi::Error::InvalidArgument(
          "GPU callback result shape or element size mismatch");
    }
    auto maybe_expected_shape = xla::ShapeUtil::MakeValidatedShape(ptype, dims);
    if (!maybe_expected_shape.ok()) {
      return xla::ffi::Error::Internal(
          maybe_expected_shape.status().ToString());
    }
    auto expected_shape = maybe_expected_shape.value();
    auto expected_strides = xla::ByteStridesForShape(expected_shape);

    const void* data = array.data();
    size_t size_bytes = array.size() * array.itemsize();
    if (strides != expected_strides) {
      xla::TransposePlan::Options options;
      options.elem_size_in_bytes = xla::primitive_util::ByteWidth(ptype);
      options.dims = absl::Span<int64_t const>(
          reinterpret_cast<const int64_t*>(array.shape()), array.ndim());
      absl::InlinedVector<int64_t, 4> reversed_layout;
      reversed_layout.resize(expected_shape.dimensions().size());
      absl::c_reverse_copy(expected_shape.layout().minor_to_major(),
                           reversed_layout.begin());
      options.permutation = reversed_layout;
      options.input_striding = xla::TransposePlan::Striding{strides};
      absl::StatusOr<std::shared_ptr<xla::TransposePlan>> maybe_plan;
      {
        ft_lock_guard lock(transpose_cache->mu);
        maybe_plan = transpose_cache->cache.GetOrCreate(options);
      }
      if (!maybe_plan.ok()) {
        return xla::ffi::Error::Internal(maybe_plan.status().ToString());
      }
      auto plan = maybe_plan.value();
      std::unique_ptr<char[]> temp(new char[size_bytes]);
      plan->Execute(data, temp.get());
      data = temp.get();
      temp_buffers.push_back(std::move(temp));
    }

    // TODO(b/402422886): Remove this once we form Jax arrays directly instead
    // of packing/unpacking to/from numpy arrays.
    size_t bits_per_element = xla::primitive_util::BitWidth(ptype);
    if (IsPackedCallbackType(bits_per_element)) {
      // NOTE(dsuo): FFI arguments and return buffers are sized assuming
      // minimum 1-byte element sizes, even if the data itself is packed. We
      // assume that 2-bit and 4-bit types are packed.
      size_t packed_size =
          PackedCallbackBytes(size_bytes, bits_per_element);
      std::unique_ptr<char[]> buffer(new char[packed_size]);
      xla::PackIntN(
          bits_per_element,
          absl::MakeConstSpan(static_cast<const char*>(data), size_bytes),
          absl::MakeSpan(buffer.get(), packed_size));
      data = buffer.get();
      temp_buffers.push_back(std::move(buffer));
      size_bytes = packed_size;
    }

    output_copies.push_back({ret->untyped_data(), data, size_bytes});
    output_owners.push_back(std::move(array));
  }
  // Reacquire the GIL before destroying Python owners on any return path.
  {
    nb::gil_scoped_release release;
    if (auto status =
            RunCallbackCopies(stream, output_copies, gpuMemcpyHostToDevice);
        !status.ok()) {
      return xla::ffi::Error::Internal(status.ToString());
    }
  }
  return xla::ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    kXlaFfiPythonGpuCallback, XlaFfiPythonGpuCallback,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<gpuStream_t>>()
        .Ctx<xla::ffi::UserData<xla::FfiLoadedHostCallbacks>>()
        .Ctx<xla::ffi::State<GpuTransposePlanCache>>()
        .Attr<uint64_t>("index")
        .RemainingArgs()
        .RemainingRets());
XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(),
                         "xla_ffi_python_gpu_callback",
                         absl::AsciiStrToUpper(JAX_GPU_PLUGIN_NAME),
                         {kGpuTransposePlanCacheInstantiate, nullptr, nullptr,
                          kXlaFfiPythonGpuCallback});
XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(),
                         "xla_ffi_partitioned_python_gpu_callback",
                         absl::AsciiStrToUpper(JAX_GPU_PLUGIN_NAME),
                         {kGpuTransposePlanCacheInstantiate, nullptr, nullptr,
                          kXlaFfiPythonGpuCallback});

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    kXlaBufferPythonGpuCallback,
#ifdef JAX_GPU_CUDA
    (jax::XlaBufferCallback<kDLCUDA>),
#elif defined(JAX_GPU_ONEAPI)
    (jax::XlaBufferCallback<kDLOneAPI>),
#else
    (jax::XlaBufferCallback<kDLROCM>),
#endif
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::Context>()
        .Ctx<xla::ffi::DeviceOrdinal>()
        .Ctx<xla::ffi::UserData<xla::FfiLoadedHostCallbacks>>()
        .Attr<uint64_t>("index")
        .RemainingArgs()
        .RemainingRets());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    kXlaBufferPythonGpuCallbackCmdBuffer,
#ifdef JAX_GPU_CUDA
    (jax::XlaBufferCallback<kDLCUDA>),
#elif defined(JAX_GPU_ONEAPI)
    (jax::XlaBufferCallback<kDLOneAPI>),
#else
    (jax::XlaBufferCallback<kDLROCM>),
#endif
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::Context>()
        .Ctx<xla::ffi::DeviceOrdinal>()
        .Ctx<xla::ffi::UserData<xla::FfiLoadedHostCallbacks>>()
        .Attr<uint64_t>("index")
        .RemainingArgs()
        .RemainingRets(),
    {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(),
                         "xla_buffer_python_gpu_callback",
                         absl::AsciiStrToUpper(JAX_GPU_PLUGIN_NAME),
                         kXlaBufferPythonGpuCallback);
XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(),
                         "xla_buffer_python_gpu_callback_cmd_buffer",
                         absl::AsciiStrToUpper(JAX_GPU_PLUGIN_NAME),
                         kXlaBufferPythonGpuCallbackCmdBuffer);

xla::ffi::Error DceSinkImpl(xla::ffi::AnyBuffer x) {
  return xla::ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(dce_sink_gpu_ffi, DceSinkImpl,
                              xla::ffi::Ffi::Bind().Arg<xla::ffi::AnyBuffer>());

XLA_FFI_REGISTER_HANDLER(xla::ffi::GetXlaFfiApi(), "dce_sink",
                         absl::AsciiStrToUpper(JAX_GPU_PLUGIN_NAME),
                         dce_sink_gpu_ffi);

}  // namespace JAX_GPU_NAMESPACE
}  // namespace jax
