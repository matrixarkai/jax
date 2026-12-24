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

#ifndef JAX_JAXLIB_HOST_SHARD_COPY_H_
#define JAX_JAXLIB_HOST_SHARD_COPY_H_

#include <cstdint>

#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace jax {

// Compute a safe byte offset in the global host array. Empty shards use
// offset zero so a zero-byte transfer never constructs an out-of-range pointer.
absl::StatusOr<int64_t> HostShardByteOffset(
    absl::Span<const int64_t> global_dims, absl::Span<const int64_t> origin,
    absl::Span<const int64_t> shard_dims,
    absl::Span<const int64_t> global_strides);

// Checked size of a dense host allocation, including scalar and empty arrays.
absl::StatusOr<int64_t> HostArrayByteSize(absl::Span<const int64_t> dims,
                                        int64_t element_size);

struct HostShardSpan {
  int64_t offset;
  int64_t end;
};

// Validate the exclusive end of the region addressed by the global strides.
// The span includes gaps when the shard must be staged before assembly.
absl::StatusOr<HostShardSpan> PlanHostShardSpan(
    absl::Span<const int64_t> global_dims, absl::Span<const int64_t> origin,
    absl::Span<const int64_t> shard_dims,
    absl::Span<const int64_t> global_strides, int64_t element_size,
    int64_t buffer_bytes);

// A shard can transfer directly only if its compact layout agrees with the
// global stride on every axis that has more than one element.
bool FitsCompactHostRegion(absl::Span<const int64_t> dims,
                           absl::Span<const int64_t> compact_strides,
                           absl::Span<const int64_t> global_strides);

}  // namespace jax

#endif  // JAX_JAXLIB_HOST_SHARD_COPY_H_
