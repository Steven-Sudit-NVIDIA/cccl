//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cuda/std/memory>

// Comparing types that only name an indirect in their template arguments, such as iterators, must not consider the
// comparison operators of indirect. Otherwise their constraints depend on themselves.

#include <cuda/std/__memory_>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/span>

#include "../test_comparisons_indirect.h"
#include "test_macros.h"

#if !TEST_CUDA_COMPILER(NVRTC)
#  include <vector>
#endif // !TEST_CUDA_COMPILER(NVRTC)

using cuda::std::indirect;

template <class T>
struct wrapper
{
  int value;

  TEST_FUNC friend bool operator==(const wrapper& lhs, const wrapper& rhs)
  {
    return lhs.value == rhs.value;
  }
  TEST_FUNC friend bool operator!=(const wrapper& lhs, const wrapper& rhs)
  {
    return lhs.value != rhs.value;
  }
  TEST_FUNC friend bool operator<(const wrapper& lhs, const wrapper& rhs)
  {
    return lhs.value < rhs.value;
  }
  TEST_FUNC friend bool operator>(const wrapper& lhs, const wrapper& rhs)
  {
    return lhs.value > rhs.value;
  }
  TEST_FUNC friend bool operator<=(const wrapper& lhs, const wrapper& rhs)
  {
    return lhs.value <= rhs.value;
  }
  TEST_FUNC friend bool operator>=(const wrapper& lhs, const wrapper& rhs)
  {
    return lhs.value >= rhs.value;
  }
};

static_assert(cuda::std::totally_ordered<wrapper<indirect<int>>>);
static_assert(cuda::std::random_access_iterator<cuda::std::span<indirect<int>>::iterator>);
static_assert(cuda::std::random_access_iterator<cuda::std::span<const indirect<int>>::iterator>);
static_assert(!has_less<wrapper<indirect<int>>, indirect<int>>);
static_assert(!has_less<indirect<int>, wrapper<indirect<int>>>);

TEST_FUNC void test()
{
  test_order(wrapper<indirect<int>>{1}, wrapper<indirect<int>>{2}, order::less);

  cuda::std::array<indirect<int>, 2> values{indirect<int>(1), indirect<int>(2)};
  cuda::std::span<indirect<int>> span(values);
  test_order(span.begin(), span.end(), order::less);
  test_order(span.begin(), span.begin(), order::equal);

  int sum = 0;
  for (const auto& value : span)
  {
    sum += *value;
  }
  assert(sum == 3);
}

#if !TEST_CUDA_COMPILER(NVRTC)
void test_vector()
{
  std::vector<indirect<int>> values;
  values.emplace_back(1);
  values.emplace_back(2);
  assert(values.begin() < values.end());
  assert(values.end() > values.begin());
  assert(values.begin() <= values.end());
  assert(values.end() >= values.begin());
  assert(values.begin() != values.end());
  assert(values == values);
}
#endif // !TEST_CUDA_COMPILER(NVRTC)

int main(int, char**)
{
  test();
#if !TEST_CUDA_COMPILER(NVRTC)
  NV_IF_TARGET(NV_IS_HOST, (test_vector();))
#endif // !TEST_CUDA_COMPILER(NVRTC)
  return 0;
}
