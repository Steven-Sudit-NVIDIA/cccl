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

// template<class U = T> constexpr explicit indirect(U&& u);
// template<class U = T> constexpr explicit indirect(allocator_arg_t, const Allocator& a, U&& u);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../test_indirect.h"
#include "test_macros.h"

using cuda::std::allocator_arg;
using cuda::std::allocator_arg_t;
using cuda::std::indirect;

struct unrelated
{};

using alloc = tracking_allocator<int>;

static_assert(cuda::std::is_constructible_v<indirect<int>, int>);
static_assert(!cuda::std::is_convertible_v<int, indirect<int>>);
static_assert(!cuda::std::is_constructible_v<indirect<int>, unrelated>);
static_assert(!cuda::std::is_constructible_v<indirect<move_only>, const move_only&>);
// Allocator is not default constructible
static_assert(!cuda::std::is_constructible_v<indirect<int, alloc>, int>);
static_assert(cuda::std::is_constructible_v<indirect<int, alloc>, allocator_arg_t, const alloc&, int>);
static_assert(!cuda::std::is_constructible_v<indirect<int, alloc>, allocator_arg_t, const alloc&, unrelated>);

TEST_FUNC void test()
{
  {
    const int value = 42;
    indirect<int> i(value);
    assert(*i == 42);
  }
  { // converting
    indirect<pair_like> i(7);
    assert(i->first == 7);
    assert(i->second == 2);
  }
  { // forwards rvalues
    move_only source(42);
    indirect<move_only> i(cuda::std::move(source));
    assert(i->value == 42);
    assert(source.value == -1);
  }
  { // U defaults to T
    indirect<pair_like> i({3, 4});
    assert(i->first == 3);
    assert(i->second == 4);
  }
  {
    alloc_stats stats;
    {
      indirect<int, alloc> i(allocator_arg, alloc{&stats, 5}, 42);
      assert(*i == 42);
      assert(i.get_allocator().id == 5);
      assert(stats.allocated == 1);
    }
    assert(stats.balanced());
  }
}

int main(int, char**)
{
  test();
  return 0;
}
