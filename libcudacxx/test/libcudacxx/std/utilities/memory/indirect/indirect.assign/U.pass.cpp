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

// template<class U = T> constexpr indirect& operator=(U&& u);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../test_indirect.h"
#include "test_macros.h"

using cuda::std::allocator_arg;
using cuda::std::in_place;
using cuda::std::indirect;

struct unrelated
{};

struct records_assignment
{
  int value;
  bool assigned = false;

  TEST_FUNC records_assignment(int value)
      : value(value)
  {}
  TEST_FUNC records_assignment& operator=(int other)
  {
    value    = other;
    assigned = true;
    return *this;
  }
};

struct only_constructible
{
  TEST_FUNC only_constructible(int);
  void operator=(int) = delete;
};

struct only_assignable
{
  TEST_FUNC void operator=(int);
};

using cuda::std::is_assignable_v;
static_assert(is_assignable_v<indirect<int>&, int>);
static_assert(is_assignable_v<indirect<records_assignment>&, int>);
static_assert(!is_assignable_v<indirect<int>&, unrelated>);
static_assert(!is_assignable_v<indirect<only_constructible>&, int>);
static_assert(!is_assignable_v<indirect<only_assignable>&, int>);

TEST_FUNC void test()
{
  { // assigns to the owned object
    indirect<records_assignment> i(1);
    const records_assignment* ptr = cuda::std::addressof(*i);
    assert(cuda::std::addressof(i = 2) == cuda::std::addressof(i));
    assert(i->value == 2);
    assert(i->assigned);
    assert(cuda::std::addressof(*i) == ptr);
  }
  { // constructs the owned object
    indirect<records_assignment> i(1);
    indirect<records_assignment> sink(cuda::std::move(i));
    i = 2;
    assert(!i.valueless_after_move());
    assert(i->value == 2);
    assert(!i->assigned);
  }
  { // uses the stored allocator
    using alloc = tracking_allocator<int>;
    alloc_stats stats;
    {
      indirect<int, alloc> i(allocator_arg, alloc{&stats, 1}, 1);
      i = 2;
      assert(stats.allocated == 1);
      indirect<int, alloc> sink(cuda::std::move(i));
      i = 3;
      assert(*i == 3);
      assert(*sink == 2);
      assert(stats.allocated == 2);
    }
    assert(stats.balanced());
  }
}

int main(int, char**)
{
  test();
  return 0;
}
