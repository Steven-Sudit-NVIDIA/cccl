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

// constexpr void swap(indirect& other) noexcept(see below);
// friend constexpr void swap(indirect& lhs, indirect& rhs) noexcept(see below);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../test_indirect.h"
#include "test_macros.h"

using cuda::std::allocator_arg;
using cuda::std::in_place;
using cuda::std::indirect;

using cuda::std::false_type;
using cuda::std::true_type;

using cuda::std::is_nothrow_swappable_v;
static_assert(is_nothrow_swappable_v<indirect<int>>);
static_assert(is_nothrow_swappable_v<indirect<int, tracking_allocator<int, true_type>>>);
static_assert(cuda::std::is_swappable_v<indirect<int, tracking_allocator<int, false_type>>>);
static_assert(!is_nothrow_swappable_v<indirect<int, tracking_allocator<int, false_type>>>);

struct member_swap
{
  template <class T>
  TEST_FUNC void operator()(T& lhs, T& rhs) const
  {
    lhs.swap(rhs);
  }
};

struct friend_swap
{
  template <class T>
  TEST_FUNC void operator()(T& lhs, T& rhs) const
  {
    swap(lhs, rhs);
  }
};

template <class Swap>
TEST_FUNC void test_swap(Swap do_swap)
{
  { // exchanges the owned objects without moving them
    using type = indirect<move_only>;
    type lhs(in_place, 1);
    type rhs(in_place, 2);
    const move_only* lhs_ptr = cuda::std::addressof(*lhs);
    const move_only* rhs_ptr = cuda::std::addressof(*rhs);
    do_swap(lhs, rhs);
    assert(cuda::std::addressof(*lhs) == rhs_ptr);
    assert(cuda::std::addressof(*rhs) == lhs_ptr);
    assert(lhs->value == 2);
    assert(rhs->value == 1);

    do_swap(lhs, lhs);
    assert(lhs->value == 2);

    type sink(cuda::std::move(rhs));
    do_swap(lhs, rhs);
    assert(lhs.valueless_after_move());
    assert(rhs->value == 2);
  }
  { // equal allocators that do not propagate
    using alloc = tracking_allocator<int, false_type>;
    alloc_stats lhs_stats;
    alloc_stats rhs_stats;
    indirect<int, alloc> lhs(allocator_arg, alloc{&lhs_stats, 1}, 1);
    indirect<int, alloc> rhs(allocator_arg, alloc{&rhs_stats, 1}, 2);
    do_swap(lhs, rhs);
    assert(*lhs == 2);
    assert(*rhs == 1);
    assert(lhs.get_allocator().stats == &lhs_stats);
    assert(rhs.get_allocator().stats == &rhs_stats);
  }
  { // unequal allocators that propagate
    using alloc = tracking_allocator<int, true_type>;
    alloc_stats lhs_stats;
    alloc_stats rhs_stats;
    {
      indirect<int, alloc> lhs(allocator_arg, alloc{&lhs_stats, 1}, 1);
      indirect<int, alloc> rhs(allocator_arg, alloc{&rhs_stats, 2}, 2);
      do_swap(lhs, rhs);
      assert(*lhs == 2);
      assert(*rhs == 1);
      assert(lhs.get_allocator().id == 2);
      assert(rhs.get_allocator().id == 1);
    }
    assert(lhs_stats.balanced());
    assert(rhs_stats.balanced());
  }
}

TEST_FUNC void test()
{
  test_swap(member_swap{});
  test_swap(friend_swap{});
}

int main(int, char**)
{
  test();
  return 0;
}
