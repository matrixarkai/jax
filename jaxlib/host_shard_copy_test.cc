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

#include <cstdint>
#include <limits>

#include <gtest/gtest.h>
#include "absl/status/status.h"

namespace jax {
namespace {

TEST(HostShardCopyTest, ChoosesDirectAndStagedDomainsIndependently) {
  const int64_t global_shape[] = {8, 6};
  const int64_t global_strides[] = {24, 4};
  const int64_t full_rows[] = {2, 6};
  const int64_t cropped_rows[] = {2, 3};
  const int64_t singleton_row[] = {1, 3};
  const int64_t full_row_strides[] = {24, 4};
  const int64_t crop_strides[] = {12, 4};
  const int64_t origin[] = {4, 1};
  EXPECT_TRUE(FitsCompactHostRegion(full_rows, full_row_strides, global_strides));
  EXPECT_FALSE(FitsCompactHostRegion(cropped_rows, crop_strides, global_strides));
  EXPECT_TRUE(
      FitsCompactHostRegion(singleton_row, crop_strides, global_strides));
  const auto offset =
      HostShardByteOffset(global_shape, origin, cropped_rows, global_strides);
  ASSERT_TRUE(offset.ok()) << offset.status();
  EXPECT_EQ(*offset, 100);
}

TEST(HostShardCopyTest, AcceptsEmptyBoundaryButRejectsInvalidOffsets) {
  const int64_t shape[] = {8, 6};
  const int64_t strides[] = {24, 4};
  const int64_t empty[] = {0, 6};
  const int64_t boundary[] = {8, 0};
  const int64_t nonempty[] = {1, 6};
  auto offset = HostShardByteOffset(shape, boundary, empty, strides);
  ASSERT_TRUE(offset.ok()) << offset.status();
  EXPECT_EQ(*offset, 0);
  EXPECT_EQ(HostShardByteOffset(shape, boundary, nonempty, strides)
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);

  const int64_t large_shape[] = {4, 2};
  const int64_t huge_stride[] = {std::numeric_limits<int64_t>::max(), 4};
  const int64_t late_origin[] = {2, 0};
  const int64_t one[] = {1, 1};
  EXPECT_EQ(HostShardByteOffset(large_shape, late_origin, one, huge_stride)
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(HostShardCopyTest, ComputesCheckedAllocationSizes) {
  const auto scalar = HostArrayByteSize({}, 4);
  ASSERT_TRUE(scalar.ok()) << scalar.status();
  EXPECT_EQ(*scalar, 4);
  const auto empty = HostArrayByteSize({INT64_MAX, 0, INT64_MAX}, 4);
  ASSERT_TRUE(empty.ok()) << empty.status();
  EXPECT_EQ(*empty, 0);
  EXPECT_FALSE(HostArrayByteSize({INT64_MAX, 2}, 4).ok());
  EXPECT_FALSE(HostArrayByteSize({0, -1}, 4).ok());
}

TEST(HostShardCopyTest, ValidatesTheLastByteOfStridedShards) {
  const auto span = PlanHostShardSpan({8, 6}, {2, 4}, {6, 2}, {24, 4}, 4, 192);
  ASSERT_TRUE(span.ok()) << span.status();
  EXPECT_EQ(span->offset, 64);
  EXPECT_EQ(span->end, 192);
  EXPECT_FALSE(PlanHostShardSpan({8, 6}, {2, 4}, {6, 2}, {24, 4}, 4, 191).ok());
  EXPECT_FALSE(PlanHostShardSpan({3}, {0}, {3}, {INT64_MAX}, 1, INT64_MAX).ok());
}

}  // namespace
}  // namespace jax
