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

// template<class U, class AA>
//   friend constexpr bool operator==(const indirect& lhs, const indirect<U, AA>& rhs) noexcept(see below);
// template<class U, class AA>
//   friend constexpr auto operator<=>(const indirect& lhs, const indirect<U, AA>& rhs);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../test_comparisons_indirect.h"
#include "../test_indirect.h"
#include "test_macros.h"

using cuda::std::indirect;

static_assert(noexcept(cuda::std::declval<const indirect<int>&>() == cuda::std::declval<const indirect<int>&>()));
static_assert(noexcept(cuda::std::declval<const indirect<minimal>&>()
                       == cuda::std::declval<const indirect<minimal>&>()));
static_assert(has_less<indirect<minimal>, indirect<minimal>>);
static_assert(!has_less<indirect<not_comparable>, indirect<not_comparable>>);
static_assert(!has_less<indirect<int>, indirect<minimal>>);

template <class T, class U = T>
TEST_FUNC void test_type()
{
  indirect<T> one(cuda::std::in_place, 1);
  indirect<U> other_one(cuda::std::in_place, 1);
  indirect<U> two(cuda::std::in_place, 2);
  test_order(one, other_one, order::equal);
  test_order(one, two, order::less);

  indirect<T> valueless(cuda::std::in_place, 1);
  indirect<U> other_valueless(cuda::std::in_place, 2);
  indirect<T> sink(cuda::std::move(valueless));
  indirect<U> other_sink(cuda::std::move(other_valueless));
  test_order(valueless, two, order::less);
  test_order(valueless, other_valueless, order::equal);
}

TEST_FUNC void test()
{
  test_type<int>();
  test_type<minimal>();
  test_type<int, long>();

  { // different allocator types
    using alloc = tracking_allocator<int>;
    alloc_stats stats;
    indirect<int> lhs(1);
    indirect<int, alloc> rhs(cuda::std::allocator_arg, alloc{&stats, 1}, 2);
    test_order(lhs, rhs, order::less);
  }
  { // unordered values
    indirect<float> nan(cuda::std::numeric_limits<float>::quiet_NaN());
    indirect<float> one(1.0f);
    test_order(nan, one, order::unordered);
    test_order(nan, nan, order::unordered);
  }
}

int main(int, char**)
{
  test();
  return 0;
}
