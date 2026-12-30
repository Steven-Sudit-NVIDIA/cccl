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

// template<class U, class... Ts> constexpr explicit polymorphic(in_place_type_t<U>, Ts&&... ts);
// template<class U, class... Ts>
//   constexpr explicit polymorphic(allocator_arg_t, const Allocator& a, in_place_type_t<U>, Ts&&... ts);
// template<class U, class I, class... Us>
//   constexpr explicit polymorphic(in_place_type_t<U>, initializer_list<I> ilist, Us&&... us);
// template<class U, class I, class... Us>
//   constexpr explicit polymorphic(allocator_arg_t, const Allocator& a, in_place_type_t<U>, initializer_list<I> ilist,
//                                  Us&&... us);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/initializer_list>
#include <cuda/std/type_traits>

#include "../test_polymorphic.h"
#include "test_macros.h"

using cuda::std::allocator_arg;
using cuda::std::in_place_type_t;
using cuda::std::polymorphic;

using alloc = tracking_allocator<base>;
using list  = cuda::std::initializer_list<int>;

static_assert(cuda::std::is_constructible_v<polymorphic<base>, in_place_type_t<concrete>, int>);
static_assert(!cuda::std::is_constructible_v<polymorphic<base>, in_place_type_t<concrete>, int, int>);
static_assert(cuda::std::is_constructible_v<polymorphic<base>, in_place_type_t<counting>, list, op_counts*, int>);
static_assert(!cuda::std::is_constructible_v<polymorphic<base>, in_place_type_t<counting>, list>);
// U must be cv-unqualified, publicly derived from T and copy constructible
static_assert(!cuda::std::is_constructible_v<polymorphic<base>, in_place_type_t<const concrete>, int>);
static_assert(!cuda::std::is_constructible_v<polymorphic<base>, in_place_type_t<int>, int>);
static_assert(!cuda::std::is_constructible_v<polymorphic<concrete>, in_place_type_t<private_derived>>);
static_assert(!cuda::std::is_constructible_v<polymorphic<concrete>, in_place_type_t<not_copyable>>);
// Allocator is not default constructible
static_assert(!cuda::std::is_constructible_v<polymorphic<base, alloc>, in_place_type_t<concrete>, int>);

TEST_FUNC void test()
{
  {
    polymorphic<base> p(in_place_type_t<concrete>{});
    assert(p->value == 1);
    assert(p->id() == 1);
  }
  { // the object is constructed in place
    op_counts counts;
    {
      polymorphic<base> p(in_place_type_t<counting>{}, &counts, 42, 5);
      assert(p->value == 42);
      assert(p->id() == 7);
      assert(counts.copied == 0);
      assert(counts.moved == 0);
    }
    assert(counts.destroyed == 1);
  }
  {
    op_counts counts;
    polymorphic<base> p(in_place_type_t<counting>{}, {1, 2, 3}, &counts, 5);
    assert(p->value == 6);
    assert(p->id() == 7);
  }
  {
    alloc_stats stats;
    {
      polymorphic<base, alloc> p(allocator_arg, alloc{&stats, 5}, in_place_type_t<concrete>{}, 42);
      assert(p->value == 42);
      assert(p.get_allocator().id == 5);
    }
    assert(stats.allocated == 1);
    assert(stats.balanced());
  }
  {
    alloc_stats stats;
    op_counts counts;
    {
      polymorphic<base, alloc> p(allocator_arg, alloc{&stats, 5}, in_place_type_t<counting>{}, {1, 2, 3}, &counts, 5);
      assert(p->value == 6);
      assert(p->id() == 7);
      assert(p.get_allocator().id == 5);
    }
    assert(stats.allocated == 1);
    assert(stats.balanced());
  }
}

int main(int, char**)
{
  test();
  return 0;
}
