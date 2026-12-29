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

// template<class... Us> constexpr explicit indirect(in_place_t, Us&&... us);
// template<class... Us> constexpr explicit indirect(allocator_arg_t, const Allocator& a, in_place_t, Us&&... us);
// template<class I, class... Us> constexpr explicit indirect(in_place_t, initializer_list<I> ilist, Us&&... us);
// template<class I, class... Us>
//   constexpr explicit indirect(allocator_arg_t, const Allocator& a, in_place_t, initializer_list<I> ilist, Us&&...
//   us);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/initializer_list>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../test_indirect.h"
#include "test_macros.h"

using cuda::std::allocator_arg;
using cuda::std::in_place;
using cuda::std::in_place_t;
using cuda::std::indirect;

struct from_list
{
  int sum;
  int extra;

  TEST_FUNC from_list(cuda::std::initializer_list<int>& list, int extra)
      : sum(0)
      , extra(extra)
  {
    for (int value : list)
    {
      sum += value;
    }
  }
};

static_assert(cuda::std::is_constructible_v<indirect<pair_like>, in_place_t, int, int>);
static_assert(!cuda::std::is_constructible_v<indirect<pair_like>, in_place_t, int, int, int>);
static_assert(cuda::std::is_constructible_v<indirect<from_list>, in_place_t, cuda::std::initializer_list<int>, int>);
static_assert(!cuda::std::is_constructible_v<indirect<from_list>, in_place_t, cuda::std::initializer_list<int>>);
// Allocator is not default constructible
static_assert(!cuda::std::is_constructible_v<indirect<int, tracking_allocator<int>>, in_place_t, int>);

TEST_FUNC void test()
{
  {
    indirect<int> i(in_place);
    assert(*i == 0);
  }
  {
    indirect<pair_like> i(in_place, 3, 4);
    assert(i->first == 3);
    assert(i->second == 4);
  }
  {
    indirect<from_list> i(in_place, {1, 2, 3}, 4);
    assert(i->sum == 6);
    assert(i->extra == 4);
  }
  {
    alloc_stats stats;
    {
      using alloc = tracking_allocator<pair_like>;
      indirect<pair_like, alloc> i(allocator_arg, alloc{&stats, 5}, in_place, 3, 4);
      assert(i->first == 3);
      assert(i->second == 4);
      assert(i.get_allocator().id == 5);
    }
    assert(stats.allocated == 1);
    assert(stats.balanced());
  }
  {
    alloc_stats stats;
    {
      using alloc = tracking_allocator<from_list>;
      indirect<from_list, alloc> i(allocator_arg, alloc{&stats, 5}, in_place, {1, 2, 3}, 4);
      assert(i->sum == 6);
      assert(i->extra == 4);
      assert(i.get_allocator().id == 5);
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
