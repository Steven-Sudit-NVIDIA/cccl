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

// constexpr void swap(polymorphic& other) noexcept(see below);
// friend constexpr void swap(polymorphic& lhs, polymorphic& rhs) noexcept(see below);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../test_polymorphic.h"
#include "test_macros.h"

using cuda::std::allocator_arg;
using cuda::std::in_place_type_t;
using cuda::std::polymorphic;

using cuda::std::false_type;
using cuda::std::true_type;

using cuda::std::is_nothrow_swappable_v;
static_assert(is_nothrow_swappable_v<polymorphic<base>>);
static_assert(is_nothrow_swappable_v<polymorphic<base, tracking_allocator<base, true_type>>>);
static_assert(cuda::std::is_swappable_v<polymorphic<base, tracking_allocator<base, false_type>>>);
static_assert(!is_nothrow_swappable_v<polymorphic<base, tracking_allocator<base, false_type>>>);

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
  { // exchanges owned objects of different types without copying or moving them
    op_counts counts;
    {
      using type = polymorphic<base>;
      type lhs(in_place_type_t<concrete>{}, 1);
      type rhs(in_place_type_t<counting>{}, &counts, 2, 5);
      const base* lhs_ptr = cuda::std::addressof(*lhs);
      const base* rhs_ptr = cuda::std::addressof(*rhs);
      do_swap(lhs, rhs);
      assert(cuda::std::addressof(*lhs) == rhs_ptr);
      assert(cuda::std::addressof(*rhs) == lhs_ptr);
      assert(lhs->id() == 7);
      assert(rhs->id() == 1);

      do_swap(lhs, lhs);
      assert(lhs->value == 2);

      type sink(cuda::std::move(rhs));
      do_swap(lhs, rhs);
      assert(lhs.valueless_after_move());
      assert(rhs->value == 2);
      // The control block still belongs to the owned object
      const type copy(rhs);
      assert(copy->id() == 7);
      assert(counts.copied == 1);
      assert(counts.moved == 0);
    }
    assert(counts.destroyed == 2);
  }
  { // equal allocators that do not propagate
    using alloc = tracking_allocator<base, false_type>;
    using type  = polymorphic<base, alloc>;
    alloc_stats lhs_stats;
    alloc_stats rhs_stats;
    type lhs(allocator_arg, alloc{&lhs_stats, 1}, in_place_type_t<concrete>{}, 1);
    type rhs(allocator_arg, alloc{&rhs_stats, 1}, in_place_type_t<concrete>{}, 2);
    do_swap(lhs, rhs);
    assert(lhs->value == 2);
    assert(rhs->value == 1);
    assert(lhs.get_allocator().stats == &lhs_stats);
    assert(rhs.get_allocator().stats == &rhs_stats);
  }
  { // unequal allocators that propagate
    using alloc = tracking_allocator<base, true_type>;
    using type  = polymorphic<base, alloc>;
    alloc_stats lhs_stats;
    alloc_stats rhs_stats;
    {
      type lhs(allocator_arg, alloc{&lhs_stats, 1}, in_place_type_t<concrete>{}, 1);
      type rhs(allocator_arg, alloc{&rhs_stats, 2}, in_place_type_t<concrete>{}, 2);
      do_swap(lhs, rhs);
      assert(lhs->value == 2);
      assert(rhs->value == 1);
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
