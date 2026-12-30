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

// constexpr indirect& operator=(const indirect& other);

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

template <class Propagate>
TEST_FUNC void test_allocator()
{
  using alloc = tracking_allocator<int, Propagate>;
  using type  = indirect<int, alloc>;

  { // equal allocators assign to the owned object
    alloc_stats lhs_stats;
    alloc_stats rhs_stats;
    type lhs(allocator_arg, alloc{&lhs_stats, 1}, 1);
    const type rhs(allocator_arg, alloc{&rhs_stats, 1}, 2);
    const int* ptr   = cuda::std::addressof(*lhs);
    const int copies = lhs_stats.alloc_copied + rhs_stats.alloc_copied;
    assert(cuda::std::addressof(lhs = rhs) == cuda::std::addressof(lhs));
    assert(*lhs == 2);
    assert(cuda::std::addressof(*lhs) == ptr);
    // Only propagating the allocator needs a copy of it
    assert(lhs_stats.alloc_copied + rhs_stats.alloc_copied == copies + (Propagate::value ? 1 : 0));
    assert(lhs_stats.allocated == 1);
    assert(rhs_stats.allocated == 1);
    // Only a propagating allocator is replaced
    assert(lhs.get_allocator().stats == (Propagate::value ? &rhs_stats : &lhs_stats));
  }

  alloc_stats lhs_stats;
  alloc_stats rhs_stats;
  { // unequal allocators construct a new owned object
    type lhs(allocator_arg, alloc{&lhs_stats, 1}, 1);
    const type rhs(allocator_arg, alloc{&rhs_stats, 2}, 2);
    const int copies = lhs_stats.alloc_copied + rhs_stats.alloc_copied;
    lhs              = rhs;
    assert(lhs_stats.alloc_copied + rhs_stats.alloc_copied == copies + (Propagate::value ? 1 : 0));
    assert(*lhs == 2);
    assert(*rhs == 2);
    assert(lhs.get_allocator().id == (Propagate::value ? 2 : 1));
    assert(lhs_stats.allocated == (Propagate::value ? 1 : 2));
    assert(rhs_stats.allocated == (Propagate::value ? 2 : 1));
    assert(lhs_stats.deallocated == 1);
  }
  assert(lhs_stats.balanced());
  assert(rhs_stats.balanced());

  { // from valueless
    type lhs(allocator_arg, alloc{&lhs_stats, 1}, 1);
    type rhs(allocator_arg, alloc{&rhs_stats, 2}, 2);
    type sink(cuda::std::move(rhs));
    lhs = rhs;
    assert(lhs.valueless_after_move());
    assert(lhs.get_allocator().id == (Propagate::value ? 2 : 1));
    assert(lhs_stats.balanced());
  }
  assert(rhs_stats.balanced());

  { // to valueless
    type lhs(allocator_arg, alloc{&lhs_stats, 1}, 1);
    const type rhs(allocator_arg, alloc{&rhs_stats, 2}, 2);
    type sink(cuda::std::move(lhs));
    lhs = rhs;
    assert(*lhs == 2);
    assert(lhs.get_allocator().id == (Propagate::value ? 2 : 1));
  }
  assert(lhs_stats.balanced());
  assert(rhs_stats.balanced());
}

TEST_FUNC void test()
{
  { // copies are deep
    indirect<int> lhs(1);
    indirect<int> rhs(2);
    lhs = rhs;
    assert(*lhs == 2);
    *lhs = 3;
    assert(*rhs == 2);
  }
  { // self assignment
    indirect<int> i(1);
    const indirect<int>& self = i;
    i                         = self;
    assert(*i == 1);

    indirect<int> sink(cuda::std::move(i));
    i = self;
    assert(i.valueless_after_move());
  }
  { // both valueless
    indirect<int> lhs(1);
    indirect<int> rhs(2);
    indirect<int> lhs_sink(cuda::std::move(lhs));
    indirect<int> rhs_sink(cuda::std::move(rhs));
    lhs = rhs;
    assert(lhs.valueless_after_move());
  }
  test_allocator<false_type>();
  test_allocator<true_type>();
}

int main(int, char**)
{
  test();
  return 0;
}
