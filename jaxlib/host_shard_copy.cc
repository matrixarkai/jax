/* Copyright 2022 The JAX Authors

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

#include "jaxlib/host_shard_copy.h"

#include <cstddef>
#include <cstdint>
#include <limits>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace jax {

absl::StatusOr<int64_t> HostShardByteOffset(
    absl::Span<const int64_t> global_dims, absl::Span<const int64_t> origin,
    absl::Span<const int64_t> shard_dims,
    absl::Span<const int64_t> global_strides) {
  if (origin.size() != global_dims.size() ||
      shard_dims.size() != global_dims.size() ||
      global_strides.size() != global_dims.size()) {
    return absl::InvalidArgumentError("Host copy shard rank mismatch");
  }
  bool empty = false;
  for (size_t d = 0; d < global_dims.size(); ++d) {
    if (origin[d] < 0 || origin[d] > global_dims[d] || shard_dims[d] < 0 ||
        shard_dims[d] > global_dims[d] - origin[d] || global_strides[d] < 0) {
      return absl::InvalidArgumentError("Host copy shard lies outside the array");
    }
    empty |= shard_dims[d] == 0;
  }
  if (empty) {
    return 0;
  }

  int64_t offset = 0;
  for (size_t d = 0; d < global_dims.size(); ++d) {
    const int64_t stride = global_strides[d];
    if (stride != 0 &&
        origin[d] > (std::numeric_limits<int64_t>::max() - offset) / stride) {
      return absl::InvalidArgumentError("Host copy byte offset overflows");
    }
    offset += origin[d] * stride;
  }
  return offset;
}

bool FitsCompactHostRegion(absl::Span<const int64_t> dims,
                           absl::Span<const int64_t> compact_strides,
                           absl::Span<const int64_t> global_strides) {
  if (dims.size() != compact_strides.size() ||
      dims.size() != global_strides.size()) {
    return false;
  }
  for (size_t d = 0; d < dims.size(); ++d) {
    if (dims[d] > 1 && compact_strides[d] != global_strides[d]) {
      return false;
    }
  }
  return true;
}

}  // namespace jax
