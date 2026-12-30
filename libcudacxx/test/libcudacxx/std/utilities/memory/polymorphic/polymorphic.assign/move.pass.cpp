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

// constexpr polymorphic& operator=(polymorphic&& other) noexcept(see below);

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

using cuda::std::is_nothrow_move_assignable_v;
static_assert(is_nothrow_move_assignable_v<polymorphic<base>>);
static_assert(is_nothrow_move_assignable_v<polymorphic<base, tracking_allocator<base, true_type>>>);
static_assert(!is_nothrow_move_assignable_v<polymorphic<base, tracking_allocator<base, false_type>>>);

template <class Propagate>
TEST_FUNC void test_allocator()
{
  using alloc = tracking_allocator<base, Propagate>;
  using type  = polymorphic<base, alloc>;

  { // equal allocators transfer ownership
    alloc_stats stats;
    {
      type lhs(allocator_arg, alloc{&stats, 1}, in_place_type_t<concrete>{}, 1);
      type rhs(allocator_arg, alloc{&stats, 1}, in_place_type_t<concrete>{}, 2);
      const base* ptr = cuda::std::addressof(*rhs);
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
  op_counts counts;
  { // unequal allocators transfer ownership only if the allocator propagates
    type lhs(allocator_arg, alloc{&lhs_stats, 1}, in_place_type_t<concrete>{}, 1);
    type rhs(allocator_arg, alloc{&rhs_stats, 2}, in_place_type_t<counting>{}, &counts, 2, 5);
    lhs = cuda::std::move(rhs);
    assert(lhs->value == 2);
    assert(lhs->id() == 7);
    assert(rhs.valueless_after_move());
    assert(counts.copied == 0);
    assert(counts.moved == (Propagate::value ? 0 : 1));
    assert(lhs.get_allocator().id == (Propagate::value ? 2 : 1));
    assert(lhs_stats.allocated == (Propagate::value ? 1 : 2));
    assert(rhs_stats.allocated == 1);
    assert(rhs_stats.deallocated == (Propagate::value ? 0 : 1));
  }
  assert(lhs_stats.balanced());
  assert(rhs_stats.balanced());

  { // from and to valueless
    type lhs(allocator_arg, alloc{&lhs_stats, 1}, in_place_type_t<concrete>{}, 1);
    type rhs(allocator_arg, alloc{&rhs_stats, 2}, in_place_type_t<concrete>{}, 2);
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
  { // transfers ownership without moving the owned object
    op_counts counts;
    {
      polymorphic<base> lhs(in_place_type_t<concrete>{}, 1);
      polymorphic<base> rhs(in_place_type_t<counting>{}, &counts, 2, 5);
      lhs = cuda::std::move(rhs);
      assert(lhs->id() == 7);
      assert(rhs.valueless_after_move());
      assert(counts.moved == 0);
    }
    assert(counts.destroyed == 1);
  }
  { // self assignment
    polymorphic<base> p(in_place_type_t<concrete>{}, 1);
    polymorphic<base>& self = p;
    p                       = cuda::std::move(self);
    assert(!p.valueless_after_move());
    assert(p->value == 1);
  }
  test_allocator<false_type>();
  test_allocator<true_type>();
}

int main(int, char**)
{
  test();
  return 0;
}
