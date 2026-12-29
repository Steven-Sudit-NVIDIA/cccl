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

// constexpr indirect(const indirect& other);
// constexpr indirect(allocator_arg_t, const Allocator& a, const indirect& other);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/utility>

#include "../test_indirect.h"
#include "test_macros.h"

using cuda::std::indirect;

TEST_FUNC void test()
{
  { // copies are deep
    indirect<int> source(42);
    indirect<int> copy(source);
    assert(*copy == 42);
    assert(cuda::std::addressof(*copy) != cuda::std::addressof(*source));
    *copy = 1;
    assert(*source == 42);
  }
  { // copying a valueless object
    indirect<int> source(42);
    indirect<int> sink(cuda::std::move(source));
    indirect<int> copy(source);
    assert(copy.valueless_after_move());
    indirect<int> copy_alloc(cuda::std::allocator_arg, cuda::std::allocator<int>{}, source);
    assert(copy_alloc.valueless_after_move());
  }
  { // the allocator comes from select_on_container_copy_construction
    alloc_stats stats;
    {
      using alloc = tracking_allocator<int>;
      indirect<int, alloc> source(cuda::std::allocator_arg, alloc{&stats, 1}, 42);
      indirect<int, alloc> copy(source);
      assert(*copy == 42);
      assert(copy.get_allocator().id == 101);
      assert(stats.allocated == 2);
    }
    assert(stats.balanced());
  }
  { // the allocator is the provided one
    alloc_stats stats;
    {
      using alloc = tracking_allocator<int>;
      indirect<int, alloc> source(cuda::std::allocator_arg, alloc{&stats, 1}, 42);
      indirect<int, alloc> copy(cuda::std::allocator_arg, alloc{&stats, 2}, source);
      assert(*copy == 42);
      assert(copy.get_allocator().id == 2);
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
