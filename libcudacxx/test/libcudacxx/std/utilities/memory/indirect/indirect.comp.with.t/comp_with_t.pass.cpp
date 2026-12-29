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

// template<class U>
//   friend constexpr bool operator==(const indirect& lhs, const U& rhs) noexcept(see below);
// template<class U>
//   friend constexpr auto operator<=>(const indirect& lhs, const U& rhs);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../test_comparisons_indirect.h"
#include "../test_indirect.h"
#include "test_macros.h"

using cuda::std::indirect;

static_assert(noexcept(cuda::std::declval<const indirect<int>&>() == 1));
static_assert(noexcept(1 == cuda::std::declval<const indirect<int>&>()));
static_assert(has_less<indirect<minimal>, minimal>);
static_assert(has_less<minimal, indirect<minimal>>);
static_assert(!has_less<indirect<int>, not_comparable>);
static_assert(!has_less<not_comparable, indirect<int>>);

template <class T, class U = T>
TEST_FUNC void test_type()
{
  indirect<T> two(cuda::std::in_place, 2);
  test_order(two, U(1), order::greater);
  test_order(two, U(2), order::equal);
  test_order(two, U(3), order::less);

  indirect<T> sink(cuda::std::move(two));
  test_order(two, U(1), order::less);
  test_order(two, U(2), order::less);
}

TEST_FUNC void test()
{
  test_type<int>();
  test_type<minimal>();
  test_type<int, long>();

  const float nan = cuda::std::numeric_limits<float>::quiet_NaN();
  test_order(indirect<float>(nan), 1.0f, order::unordered);
  test_order(indirect<float>(1.0f), nan, order::unordered);
}

int main(int, char**)
{
  test();
  return 0;
}
