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

// constexpr polymorphic(polymorphic&& other) noexcept;
// constexpr polymorphic(allocator_arg_t, const Allocator& a, polymorphic&& other) noexcept(see below);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../test_polymorphic.h"
#include "test_macros.h"

using cuda::std::allocator_arg;
using cuda::std::allocator_arg_t;
using cuda::std::in_place_type_t;
using cuda::std::polymorphic;

using default_alloc = cuda::std::allocator<base>;
using alloc         = tracking_allocator<base>;

static_assert(cuda::std::is_nothrow_move_constructible_v<polymorphic<base>>);
static_assert(cuda::std::is_nothrow_move_constructible_v<polymorphic<base, alloc>>);
static_assert(
  cuda::std::is_nothrow_constructible_v<polymorphic<base>, allocator_arg_t, const default_alloc&, polymorphic<base>>);
static_assert(
  !cuda::std::
    is_nothrow_constructible_v<polymorphic<base, alloc>, allocator_arg_t, const alloc&, polymorphic<base, alloc>>);

TEST_FUNC void test()
{
  { // moving transfers the owned object
    op_counts counts;
    {
      polymorphic<base> source(in_place_type_t<counting>{}, &counts, 42, 5);
      const base* ptr = cuda::std::addressof(*source);
      polymorphic<base> dest(cuda::std::move(source));
      assert(source.valueless_after_move());
      assert(cuda::std::addressof(*dest) == ptr);
      assert(dest->id() == 7);

      polymorphic<base> from_valueless(cuda::std::move(source));
      assert(from_valueless.valueless_after_move());
    }
    assert(counts.moved == 0);
    assert(counts.destroyed == 1);
  }
  { // allocators that are always equal
    polymorphic<base> source(in_place_type_t<concrete>{}, 42);
    const base* ptr = cuda::std::addressof(*source);
    polymorphic<base> dest(allocator_arg, default_alloc{}, cuda::std::move(source));
    assert(source.valueless_after_move());
    assert(cuda::std::addressof(*dest) == ptr);
  }
  { // equal allocators
    alloc_stats stats;
    {
      polymorphic<base, alloc> source(allocator_arg, alloc{&stats, 1}, in_place_type_t<concrete>{}, 42);
      const base* ptr = cuda::std::addressof(*source);
      polymorphic<base, alloc> dest(allocator_arg, alloc{&stats, 1}, cuda::std::move(source));
      assert(source.valueless_after_move());
      assert(cuda::std::addressof(*dest) == ptr);
      assert(stats.allocated == 1);
    }
    assert(stats.balanced());
  }
  { // unequal allocators move the owned object and preserve its type
    alloc_stats source_stats;
    alloc_stats dest_stats;
    op_counts counts;
    {
      polymorphic<base, alloc> source(
        allocator_arg, alloc{&source_stats, 1}, in_place_type_t<counting>{}, &counts, 42, 5);
      polymorphic<base, alloc> dest(allocator_arg, alloc{&dest_stats, 2}, cuda::std::move(source));
      assert(source.valueless_after_move());
      assert(dest->value == 42);
      assert(dest->id() == 7);
      assert(dest.get_allocator().id == 2);
      assert(counts.copied == 0);
      assert(counts.moved == 1);
      assert(source_stats.balanced());
      assert(dest_stats.allocated == 1);

      polymorphic<base, alloc> from_valueless(allocator_arg, alloc{&dest_stats, 3}, cuda::std::move(source));
      assert(from_valueless.valueless_after_move());
      assert(dest_stats.allocated == 1);
    }
    assert(counts.destroyed == 2);
    assert(source_stats.balanced());
    assert(dest_stats.balanced());
  }
}

int main(int, char**)
{
  test();
  return 0;
}
