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

// constexpr polymorphic& operator=(const polymorphic& other);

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

// Objects are only assignable from the same polymorphic type
static_assert(cuda::std::is_copy_assignable_v<polymorphic<base>>);
static_assert(!cuda::std::is_assignable_v<polymorphic<base>&, polymorphic<concrete>>);
static_assert(!cuda::std::is_assignable_v<polymorphic<base>&, concrete>);

template <class Propagate>
TEST_FUNC void test_allocator(int rhs_id)
{
  using alloc = tracking_allocator<base, Propagate>;
  using type  = polymorphic<base, alloc>;

  alloc_stats lhs_stats;
  alloc_stats rhs_stats;
  op_counts counts;
  { // always constructs a new owned object
    type lhs(allocator_arg, alloc{&lhs_stats, 1}, in_place_type_t<concrete>{}, 1);
    const type rhs(allocator_arg, alloc{&rhs_stats, rhs_id}, in_place_type_t<counting>{}, &counts, 2, 5);
    const int copies = lhs_stats.alloc_copied + rhs_stats.alloc_copied;
    assert(cuda::std::addressof(lhs = rhs) == cuda::std::addressof(lhs));
    // One rebound copy each to create and to destroy an object, and one to propagate the allocator
    assert(lhs_stats.alloc_copied + rhs_stats.alloc_copied == copies + (Propagate::value ? 3 : 2));
    assert(lhs->value == 2);
    assert(lhs->id() == 7);
    assert(rhs->value == 2);
    assert(counts.copied == 1);
    assert(lhs.get_allocator().id == (Propagate::value ? rhs_id : 1));
    assert(lhs_stats.allocated == (Propagate::value ? 1 : 2));
    assert(rhs_stats.allocated == (Propagate::value ? 2 : 1));
    assert(lhs_stats.deallocated == 1);
  }
  assert(counts.destroyed == 2);
  assert(lhs_stats.balanced());
  assert(rhs_stats.balanced());

  { // from valueless
    type lhs(allocator_arg, alloc{&lhs_stats, 1}, in_place_type_t<concrete>{}, 1);
    type rhs(allocator_arg, alloc{&rhs_stats, rhs_id}, in_place_type_t<concrete>{}, 2);
    type sink(cuda::std::move(rhs));
    lhs = rhs;
    assert(lhs.valueless_after_move());
    assert(lhs.get_allocator().id == (Propagate::value ? rhs_id : 1));
    assert(lhs_stats.balanced());
  }
  assert(rhs_stats.balanced());

  { // to valueless
    type lhs(allocator_arg, alloc{&lhs_stats, 1}, in_place_type_t<concrete>{}, 1);
    const type rhs(allocator_arg, alloc{&rhs_stats, rhs_id}, in_place_type_t<concrete>{}, 2);
    type sink(cuda::std::move(lhs));
    lhs = rhs;
    assert(lhs->value == 2);
    assert(lhs.get_allocator().id == (Propagate::value ? rhs_id : 1));
  }
  assert(lhs_stats.balanced());
  assert(rhs_stats.balanced());
}

TEST_FUNC void test()
{
  { // copies are deep and change the type of the owned object
    op_counts counts;
    {
      polymorphic<base> lhs(in_place_type_t<concrete>{}, 1);
      polymorphic<base> rhs(in_place_type_t<counting>{}, &counts, 2, 5);
      lhs = rhs;
      assert(lhs->value == 2);
      assert(lhs->id() == 7);
      lhs->value = 3;
      assert(rhs->value == 2);
    }
    assert(counts.destroyed == 2);
  }
  { // T does not need to be assignable
    polymorphic<abstract> lhs(implements_abstract{});
    const polymorphic<abstract> rhs(implements_abstract{});
    lhs = rhs;
    assert(lhs->id() == 3);
  }
  { // self assignment
    op_counts counts;
    polymorphic<base> p(in_place_type_t<counting>{}, &counts, 1);
    const polymorphic<base>& self = p;
    p                             = self;
    assert(p->value == 1);
    assert(counts.copied == 0);

    polymorphic<base> sink(cuda::std::move(p));
    p = self;
    assert(p.valueless_after_move());
  }
  { // both valueless
    polymorphic<base> lhs(in_place_type_t<concrete>{}, 1);
    polymorphic<base> rhs(in_place_type_t<concrete>{}, 2);
    polymorphic<base> lhs_sink(cuda::std::move(lhs));
    polymorphic<base> rhs_sink(cuda::std::move(rhs));
    lhs = rhs;
    assert(lhs.valueless_after_move());
  }
  test_allocator<false_type>(1);
  test_allocator<false_type>(2);
  test_allocator<true_type>(1);
  test_allocator<true_type>(2);
}

int main(int, char**)
{
  test();
  return 0;
}
