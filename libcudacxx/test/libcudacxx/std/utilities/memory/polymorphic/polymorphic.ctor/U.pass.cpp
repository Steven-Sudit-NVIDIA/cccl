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

// template<class U = T> constexpr explicit polymorphic(U&& u);
// template<class U = T> constexpr explicit polymorphic(allocator_arg_t, const Allocator& a, U&& u);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../test_polymorphic.h"
#include "test_macros.h"

using cuda::std::allocator_arg;
using cuda::std::allocator_arg_t;
using cuda::std::polymorphic;

using alloc = tracking_allocator<base>;

static_assert(cuda::std::is_constructible_v<polymorphic<base>, concrete>);
static_assert(cuda::std::is_constructible_v<polymorphic<base>, const concrete&>);
static_assert(cuda::std::is_constructible_v<polymorphic<concrete>, concrete>);
static_assert(cuda::std::is_constructible_v<polymorphic<abstract>, implements_abstract>);
static_assert(!cuda::std::is_convertible_v<concrete, polymorphic<base>>);
// The type of u must be publicly derived from T and copy constructible
static_assert(!cuda::std::is_constructible_v<polymorphic<concrete>, int>);
static_assert(!cuda::std::is_constructible_v<polymorphic<concrete>, counting>);
static_assert(!cuda::std::is_constructible_v<polymorphic<concrete>, private_derived>);
static_assert(!cuda::std::is_constructible_v<polymorphic<concrete>, not_copyable>);
// Allocator is not default constructible
static_assert(!cuda::std::is_constructible_v<polymorphic<base, alloc>, concrete>);
static_assert(cuda::std::is_constructible_v<polymorphic<base, alloc>, allocator_arg_t, const alloc&, concrete>);
static_assert(!cuda::std::is_constructible_v<polymorphic<base, alloc>, allocator_arg_t, const alloc&, int>);

TEST_FUNC void test()
{
  { // copies lvalues and moves rvalues
    op_counts counts;
    {
      counting source(&counts, 42, 5);
      polymorphic<base> from_lvalue(source);
      assert(from_lvalue->value == 42);
      assert(from_lvalue->id() == 7);
      assert(counts.copied == 1);
      assert(counts.moved == 0);

      polymorphic<base> from_rvalue(cuda::std::move(source));
      assert(from_rvalue->value == 42);
      assert(from_rvalue->id() == 7);
      assert(counts.copied == 1);
      assert(counts.moved == 1);
    }
    assert(counts.destroyed == 3);
  }
  { // T can be abstract
    polymorphic<abstract> p(implements_abstract{});
    assert(p->id() == 3);
  }
  { // U defaults to T
    polymorphic<pair_like> p({3, 4});
    assert(p->first == 3);
    assert(p->second == 4);
  }
  {
    alloc_stats stats;
    {
      polymorphic<base, alloc> p(allocator_arg, alloc{&stats, 5}, concrete(42));
      assert(p->value == 42);
      assert(p->id() == 1);
      assert(p.get_allocator().id == 5);
      assert(stats.allocated == 1);
    }
    assert(stats.balanced());
  }
}

int main(int, char**)
{
  test();
  return 0;
}
