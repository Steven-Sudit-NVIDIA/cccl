//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef TEST_COMPARISONS_INDIRECT_H
#define TEST_COMPARISONS_INDIRECT_H

#include <cuda/std/cassert>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"

enum class order
{
  less,
  equal,
  greater,
  unordered
};

template <class Lhs, class Rhs>
TEST_FUNC void test_order_one_way(const Lhs& lhs, const Rhs& rhs, order expected)
{
  assert((lhs == rhs) == (expected == order::equal));
  assert((lhs != rhs) == (expected != order::equal));
  assert((lhs < rhs) == (expected == order::less));
  assert((lhs > rhs) == (expected == order::greater));
  assert((lhs <= rhs) == (expected == order::less || expected == order::equal));
  assert((lhs >= rhs) == (expected == order::greater || expected == order::equal));
}

// Checks all comparison operators with the operands in both orders
template <class Lhs, class Rhs>
TEST_FUNC void test_order(const Lhs& lhs, const Rhs& rhs, order expected)
{
  test_order_one_way(lhs, rhs, expected);
  const order reversed = expected == order::less ? order::greater : expected == order::greater ? order::less : expected;
  test_order_one_way(rhs, lhs, reversed);
}

// Provides only the operators that the standard requires
struct minimal
{
  int value;

  TEST_FUNC explicit minimal(int value)
      : value(value)
  {}
  TEST_FUNC friend bool operator==(const minimal& lhs, const minimal& rhs) noexcept
  {
    return lhs.value == rhs.value;
  }
  TEST_FUNC friend bool operator<(const minimal& lhs, const minimal& rhs)
  {
    return lhs.value < rhs.value;
  }
};

struct not_comparable
{};

template <class Lhs, class Rhs, class = void>
inline constexpr bool has_less = false;
template <class Lhs, class Rhs>
inline constexpr bool
  has_less<Lhs, Rhs, cuda::std::void_t<decltype(cuda::std::declval<Lhs>() < cuda::std::declval<Rhs>())>> = true;

#endif // TEST_COMPARISONS_INDIRECT_H
