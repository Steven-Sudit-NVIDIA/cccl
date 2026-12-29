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

// constexpr ~indirect();

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/utility>

#include "../test_indirect.h"
#include "test_macros.h"

struct counts_destruction
{
  int* count;

  TEST_FUNC explicit counts_destruction(int* count)
      : count(count)
  {}
  TEST_FUNC ~counts_destruction()
  {
    ++*count;
  }
};

TEST_FUNC void test()
{
  {
    int count = 0;
    {
      cuda::std::indirect<counts_destruction> i(cuda::std::in_place, &count);
      assert(count == 0);
    }
    assert(count == 1);
  }
  { // a valueless object does not destroy anything
    int count = 0;
    {
      cuda::std::indirect<counts_destruction> source(cuda::std::in_place, &count);
      {
        cuda::std::indirect<counts_destruction> dest(cuda::std::move(source));
      }
      assert(count == 1);
    }
    assert(count == 1);
  }
  { // destruction and deallocation go through the allocator
    alloc_stats stats;
    {
      using alloc = tracking_allocator<int>;
      cuda::std::indirect<int, alloc> i(cuda::std::allocator_arg, alloc{&stats, 1}, 42);
      assert(stats.destroyed == 0);
      assert(stats.deallocated == 0);
    }
    assert(stats.destroyed == 1);
    assert(stats.deallocated == 1);
  }
}

int main(int, char**)
{
  test();
  return 0;
}
