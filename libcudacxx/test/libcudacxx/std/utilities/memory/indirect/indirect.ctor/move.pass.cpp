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

// constexpr indirect(indirect&& other) noexcept;
// constexpr indirect(allocator_arg_t, const Allocator& a, indirect&& other) noexcept(see below);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../test_indirect.h"
#include "test_macros.h"

using cuda::std::allocator_arg;
using cuda::std::allocator_arg_t;
using cuda::std::indirect;

using default_alloc = cuda::std::allocator<move_only>;
using alloc         = tracking_allocator<move_only>;

static_assert(cuda::std::is_nothrow_move_constructible_v<indirect<move_only>>);
static_assert(cuda::std::is_nothrow_move_constructible_v<indirect<move_only, alloc>>);
static_assert(
  cuda::std::is_nothrow_constructible_v<indirect<move_only>, allocator_arg_t, const default_alloc&, indirect<move_only>>);
static_assert(
  !cuda::std::
    is_nothrow_constructible_v<indirect<move_only, alloc>, allocator_arg_t, const alloc&, indirect<move_only, alloc>>);

TEST_FUNC void test()
{
  { // moving transfers the owned object
    indirect<move_only> source(cuda::std::in_place, 42);
    const move_only* ptr = cuda::std::addressof(*source);
    indirect<move_only> dest(cuda::std::move(source));
    assert(source.valueless_after_move());
    assert(cuda::std::addressof(*dest) == ptr);
    assert(dest->value == 42);

    indirect<move_only> from_valueless(cuda::std::move(source));
    assert(from_valueless.valueless_after_move());
  }
  { // allocators that are always equal
    indirect<move_only> source(cuda::std::in_place, 42);
    const move_only* ptr = cuda::std::addressof(*source);
    indirect<move_only> dest(allocator_arg, default_alloc{}, cuda::std::move(source));
    assert(source.valueless_after_move());
    assert(cuda::std::addressof(*dest) == ptr);
  }
  { // equal allocators
    alloc_stats stats;
    {
      indirect<move_only, alloc> source(allocator_arg, alloc{&stats, 1}, cuda::std::in_place, 42);
      const move_only* ptr = cuda::std::addressof(*source);
      indirect<move_only, alloc> dest(allocator_arg, alloc{&stats, 1}, cuda::std::move(source));
      assert(source.valueless_after_move());
      assert(cuda::std::addressof(*dest) == ptr);
      assert(stats.allocated == 1);
    }
    assert(stats.balanced());
  }
  { // unequal allocators
    alloc_stats source_stats;
    alloc_stats dest_stats;
    {
      indirect<move_only, alloc> source(allocator_arg, alloc{&source_stats, 1}, cuda::std::in_place, 42);
      indirect<move_only, alloc> dest(allocator_arg, alloc{&dest_stats, 2}, cuda::std::move(source));
      assert(source.valueless_after_move());
      assert(dest->value == 42);
      assert(dest.get_allocator().id == 2);
      assert(source_stats.balanced());
      assert(dest_stats.allocated == 1);

      indirect<move_only, alloc> from_valueless(allocator_arg, alloc{&dest_stats, 3}, cuda::std::move(source));
      assert(from_valueless.valueless_after_move());
      assert(dest_stats.allocated == 1);
    }
    assert(source_stats.balanced());
    assert(dest_stats.balanced());
  }
}

int main(int, char**)
{
  test();
  return 0;
}
