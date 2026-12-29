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

// If assignment throws, valueless_after_move() does not change and failed constructions have no effect.

// UNSUPPORTED: nvrtc
// NVRTC only compiles device code, which does not support exceptions.

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <nv/target>

#include "../test_indirect.h"
#include "test_macros.h"

using cuda::std::allocator_arg;
using cuda::std::in_place;
using cuda::std::indirect;

using cuda::std::false_type;
using cuda::std::true_type;

#if TEST_HAS_EXCEPTIONS()
struct throws_on_transfer
{
  int value;

  TEST_FUNC explicit throws_on_transfer(int value)
      : value(value)
  {
    if (value < 0)
    {
      NV_IF_TARGET(NV_IS_HOST, (throw 42;))
    }
  }
  TEST_FUNC throws_on_transfer(const throws_on_transfer& other)
      : value(other.value)
  {
    NV_IF_TARGET(NV_IS_HOST, (throw 42;))
  }
  TEST_FUNC throws_on_transfer(throws_on_transfer&& other)
      : value(other.value)
  {
    NV_IF_TARGET(NV_IS_HOST, (throw 42;))
  }
  TEST_FUNC throws_on_transfer& operator=(const throws_on_transfer&)
  {
    NV_IF_TARGET(NV_IS_HOST, (throw 42;))
    return *this;
  }
  TEST_FUNC throws_on_transfer& operator=(int)
  {
    return *this;
  }
};

template <class Lhs, class Rhs>
void test_throws(Lhs& lhs, Rhs&& rhs)
{
  bool caught = false;
  try
  {
    lhs = cuda::std::forward<Rhs>(rhs);
  }
  catch (int)
  {
    caught = true;
  }
  assert(caught);
}

template <class Propagate>
void test_exceptions()
{
  using alloc = tracking_allocator<throws_on_transfer, Propagate>;
  using type  = indirect<throws_on_transfer, alloc>;

  alloc_stats stats;
  { // copy with unequal allocators
    type lhs(allocator_arg, alloc{&stats, 1}, in_place, 1);
    const type rhs(allocator_arg, alloc{&stats, 2}, in_place, 2);
    test_throws(lhs, rhs);
    assert(lhs->value == 1);
    assert(lhs.get_allocator().id == 1);
    assert(rhs->value == 2);

    type sink(cuda::std::move(lhs));
    test_throws(lhs, rhs);
    assert(lhs.valueless_after_move());
    assert(lhs.get_allocator().id == 1);
  }
  assert(stats.balanced());
  { // copy with equal allocators
    type lhs(allocator_arg, alloc{&stats, 1}, in_place, 1);
    const type rhs(allocator_arg, alloc{&stats, 1}, in_place, 2);
    test_throws(lhs, rhs);
    assert(!lhs.valueless_after_move());
  }
  assert(stats.balanced());
  { // constructing from a value
    type lhs(allocator_arg, alloc{&stats, 1}, in_place, 1);
    type sink(cuda::std::move(lhs));
    test_throws(lhs, -1);
    assert(lhs.valueless_after_move());
  }
  assert(stats.balanced());
}

void test_move_exceptions()
{
  using alloc = tracking_allocator<throws_on_transfer>;
  using type  = indirect<throws_on_transfer, alloc>;

  alloc_stats stats;
  {
    type lhs(allocator_arg, alloc{&stats, 1}, in_place, 1);
    type rhs(allocator_arg, alloc{&stats, 2}, in_place, 2);
    test_throws(lhs, cuda::std::move(rhs));
    assert(lhs->value == 1);
    assert(rhs->value == 2);
  }
  assert(stats.balanced());
}

void test()
{
  test_exceptions<false_type>();
  test_exceptions<true_type>();
  test_move_exceptions();
}
#endif // TEST_HAS_EXCEPTIONS()

int main(int, char**)
{
#if TEST_HAS_EXCEPTIONS()
  NV_IF_TARGET(NV_IS_HOST, (test();))
#endif // TEST_HAS_EXCEPTIONS()
  return 0;
}
