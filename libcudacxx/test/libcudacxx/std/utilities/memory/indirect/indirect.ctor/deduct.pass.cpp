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

// template<class Value> indirect(Value) -> indirect<Value>;
// template<class Allocator, class Value>
//   indirect(allocator_arg_t, Allocator, Value)
//     -> indirect<Value, typename allocator_traits<Allocator>::template rebind_alloc<Value>>;

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>

#include "../test_indirect.h"
#include "test_macros.h"

using cuda::std::is_same_v;

TEST_FUNC void test()
{
  {
    cuda::std::indirect i(42);
    static_assert(is_same_v<decltype(i), cuda::std::indirect<int>>);
    assert(*i == 42);
  }
  { // copying does not nest
    cuda::std::indirect source(42);
    cuda::std::indirect copy(source);
    static_assert(is_same_v<decltype(copy), cuda::std::indirect<int>>);
    assert(*copy == 42);
  }
  { // the allocator is rebound
    alloc_stats stats;
    {
      cuda::std::indirect i(cuda::std::allocator_arg, tracking_allocator<char>{&stats, 1}, 42);
      static_assert(is_same_v<decltype(i), cuda::std::indirect<int, tracking_allocator<int>>>);
      assert(*i == 42);
    }
    assert(stats.balanced());
  }
}

int main(int, char**)
{
  test();
  return 0;
}
