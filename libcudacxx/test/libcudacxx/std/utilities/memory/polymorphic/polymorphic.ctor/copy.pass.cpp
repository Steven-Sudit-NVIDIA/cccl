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

// constexpr polymorphic(const polymorphic& other);
// constexpr polymorphic(allocator_arg_t, const Allocator& a, const polymorphic& other);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/utility>

#include "../test_polymorphic.h"
#include "test_macros.h"

using cuda::std::allocator_arg;
using cuda::std::in_place_type_t;
using cuda::std::polymorphic;

TEST_FUNC void test()
{
  { // copies are deep and preserve the type
    op_counts counts;
    {
      polymorphic<base> source(in_place_type_t<counting>{}, &counts, 42, 5);
      polymorphic<base> copy(source);
      assert(copy->value == 42);
      assert(copy->id() == 7);
      assert(counts.copied == 1);
      assert(cuda::std::addressof(*copy) != cuda::std::addressof(*source));
      copy->value = 1;
      assert(source->value == 42);
    }
    assert(counts.destroyed == 2);
  }
  { // copying a valueless object
    polymorphic<base> source(in_place_type_t<concrete>{});
    polymorphic<base> sink(cuda::std::move(source));
    polymorphic<base> copy(source);
    assert(copy.valueless_after_move());
    polymorphic<base> copy_alloc(allocator_arg, cuda::std::allocator<base>{}, source);
    assert(copy_alloc.valueless_after_move());
  }
  { // the allocator comes from select_on_container_copy_construction
    alloc_stats stats;
    {
      using alloc = tracking_allocator<base>;
      polymorphic<base, alloc> source(allocator_arg, alloc{&stats, 1}, in_place_type_t<concrete>{}, 42);
      polymorphic<base, alloc> copy(source);
      assert(copy->value == 42);
      assert(copy.get_allocator().id == 101);
      assert(stats.allocated == 2);
    }
    assert(stats.balanced());
  }
  { // the allocator is the provided one
    alloc_stats source_stats;
    alloc_stats copy_stats;
    {
      using alloc = tracking_allocator<base>;
      polymorphic<base, alloc> source(allocator_arg, alloc{&source_stats, 1}, in_place_type_t<concrete>{}, 42);
      polymorphic<base, alloc> copy(allocator_arg, alloc{&copy_stats, 2}, source);
      assert(copy->value == 42);
      assert(copy.get_allocator().id == 2);
      assert(source_stats.allocated == 1);
      assert(copy_stats.allocated == 1);
    }
    assert(source_stats.balanced());
    assert(copy_stats.balanced());
  }
}

int main(int, char**)
{
  test();
  return 0;
}
