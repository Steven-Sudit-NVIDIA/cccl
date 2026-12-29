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

// constexpr indirect& operator=(indirect&& other) noexcept(see below);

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

struct not_movable
{
  int value;

  TEST_FUNC explicit not_movable(int value)
      : value(value)
  {}
  not_movable(not_movable&&) = delete;
};

using cuda::std::is_nothrow_move_assignable_v;
static_assert(is_nothrow_move_assignable_v<indirect<int>>);
static_assert(is_nothrow_move_assignable_v<indirect<int, tracking_allocator<int, true_type>>>);
static_assert(!is_nothrow_move_assignable_v<indirect<int, tracking_allocator<int, false_type>>>);

template <class Propagate>
TEST_FUNC void test_allocator()
{
  using alloc = tracking_allocator<move_only, Propagate>;
  using type  = indirect<move_only, alloc>;

  { // equal allocators transfer ownership
    alloc_stats stats;
    {
      type lhs(allocator_arg, alloc{&stats, 1}, in_place, 1);
      type rhs(allocator_arg, alloc{&stats, 1}, in_place, 2);
      const move_only* ptr = cuda::std::addressof(*rhs);
      assert(cuda::std::addressof(lhs = cuda::std::move(rhs)) == cuda::std::addressof(lhs));
      assert(cuda::std::addressof(*lhs) == ptr);
      assert(rhs.valueless_after_move());
      assert(stats.allocated == 2);
      assert(stats.deallocated == 1);
    }
    assert(stats.balanced());
  }

  alloc_stats lhs_stats;
  alloc_stats rhs_stats;
  { // unequal allocators transfer ownership only if the allocator propagates
    type lhs(allocator_arg, alloc{&lhs_stats, 1}, in_place, 1);
    type rhs(allocator_arg, alloc{&rhs_stats, 2}, in_place, 2);
    lhs = cuda::std::move(rhs);
    assert(lhs->value == 2);
    assert(rhs.valueless_after_move());
    assert(lhs.get_allocator().id == (Propagate::value ? 2 : 1));
    assert(lhs_stats.allocated == (Propagate::value ? 1 : 2));
    assert(rhs_stats.allocated == 1);
    assert(rhs_stats.deallocated == (Propagate::value ? 0 : 1));
  }
  assert(lhs_stats.balanced());
  assert(rhs_stats.balanced());

  { // from and to valueless
    type lhs(allocator_arg, alloc{&lhs_stats, 1}, in_place, 1);
    type rhs(allocator_arg, alloc{&rhs_stats, 2}, in_place, 2);
    type sink(cuda::std::move(rhs));
    lhs = cuda::std::move(rhs);
    assert(lhs.valueless_after_move());
    assert(rhs.valueless_after_move());
    assert(lhs.get_allocator().id == (Propagate::value ? 2 : 1));
    assert(lhs_stats.balanced());

    lhs = cuda::std::move(sink);
    assert(lhs->value == 2);
    assert(sink.valueless_after_move());
  }
  assert(lhs_stats.balanced());
  assert(rhs_stats.balanced());
}

TEST_FUNC void test()
{
  { // T does not need to be movable if ownership is always transferred
    indirect<not_movable> lhs(in_place, 1);
    indirect<not_movable> rhs(in_place, 2);
    lhs = cuda::std::move(rhs);
    assert(lhs->value == 2);
    assert(rhs.valueless_after_move());
  }
  { // self assignment
    indirect<int> i(1);
    indirect<int>& self = i;
    i                   = cuda::std::move(self);
    assert(!i.valueless_after_move());
    assert(*i == 1);
  }
  test_allocator<false_type>();
  test_allocator<true_type>();
}

int main(int, char**)
{
  test();
  return 0;
}
