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

// constexpr explicit polymorphic();
// constexpr explicit polymorphic(allocator_arg_t, const Allocator& a);

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>

#include "../test_polymorphic.h"
#include "test_macros.h"

using cuda::std::allocator_arg;
using cuda::std::polymorphic;

using alloc = tracking_allocator<concrete>;

template <class T>
TEST_FUNC void test_implicit(const T&);

template <class T, class = void>
inline constexpr bool is_implicitly_default_constructible = false;
template <class T>
inline constexpr bool is_implicitly_default_constructible<T, cuda::std::void_t<decltype(test_implicit<const T&>({}))>> =
  true;

static_assert(cuda::std::is_default_constructible_v<polymorphic<concrete>>);
static_assert(!is_implicitly_default_constructible<polymorphic<concrete>>);
static_assert(!cuda::std::is_default_constructible_v<polymorphic<concrete, alloc>>);

TEST_FUNC void test()
{
  {
    polymorphic<concrete> p;
    assert(!p.valueless_after_move());
    assert(p->value == 1);
    assert(p->id() == 1);
  }
  { // T does not need to be a class
    polymorphic<int> p;
    assert(*p == 0);
  }
  {
    alloc_stats stats;
    {
      polymorphic<concrete, alloc> p(allocator_arg, alloc{&stats, 3});
      assert(p->id() == 1);
      assert(p.get_allocator().id == 3);
      assert(stats.allocated == 1);
      assert(stats.constructed == 1);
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
