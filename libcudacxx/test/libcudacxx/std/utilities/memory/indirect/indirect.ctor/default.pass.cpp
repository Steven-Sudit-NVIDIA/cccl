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

// constexpr explicit indirect();
// constexpr explicit indirect(allocator_arg_t, const Allocator& a);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>

#include "../test_indirect.h"
#include "test_macros.h"

using cuda::std::indirect;

template <class T>
TEST_FUNC void test_implicit(const T&);

template <class T, class = void>
inline constexpr bool is_implicitly_default_constructible = false;
template <class T>
inline constexpr bool is_implicitly_default_constructible<T, cuda::std::void_t<decltype(test_implicit<const T&>({}))>> =
  true;

static_assert(cuda::std::is_default_constructible_v<indirect<int>>);
static_assert(!is_implicitly_default_constructible<indirect<int>>);
static_assert(!cuda::std::is_default_constructible_v<indirect<int, tracking_allocator<int>>>);

TEST_FUNC void test()
{
  {
    indirect<int> i;
    assert(!i.valueless_after_move());
    assert(*i == 0);
  }
  {
    indirect<pair_like> i;
    assert(i->first == 1);
    assert(i->second == 2);
  }
  {
    alloc_stats stats;
    {
      indirect<int, tracking_allocator<int>> i(cuda::std::allocator_arg, tracking_allocator<int>{&stats, 3});
      assert(*i == 0);
      assert(i.get_allocator().id == 3);
      assert(stats.allocated == 1);
      assert(stats.constructed == 1);
    }
    assert(stats.allocated == 1);
    assert(stats.balanced());
  }
}

int main(int, char**)
{
  test();
  return 0;
}
