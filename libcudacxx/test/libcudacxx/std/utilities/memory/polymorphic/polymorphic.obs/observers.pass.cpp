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

// constexpr const T& operator*() const noexcept;
// constexpr T& operator*() noexcept;
// constexpr const_pointer operator->() const noexcept;
// constexpr pointer operator->() noexcept;
// constexpr bool valueless_after_move() const noexcept;
// constexpr allocator_type get_allocator() const noexcept;

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../test_polymorphic.h"
#include "test_macros.h"

using cuda::std::declval;
using cuda::std::is_same_v;

using type = cuda::std::polymorphic<base>;

static_assert(is_same_v<decltype(*declval<type&>()), base&>);
static_assert(is_same_v<decltype(*declval<const type&>()), const base&>);
static_assert(is_same_v<decltype(*declval<type>()), base&>);
static_assert(is_same_v<decltype(*declval<const type>()), const base&>);
static_assert(is_same_v<decltype(declval<type&>().operator->()), base*>);
static_assert(is_same_v<decltype(declval<const type&>().operator->()), const base*>);
static_assert(is_same_v<decltype(declval<const type&>().valueless_after_move()), bool>);
static_assert(is_same_v<decltype(declval<const type&>().get_allocator()), cuda::std::allocator<base>>);

static_assert(noexcept(*declval<type&>()));
static_assert(noexcept(*declval<const type&>()));
static_assert(noexcept(declval<type&>().operator->()));
static_assert(noexcept(declval<const type&>().operator->()));
static_assert(noexcept(declval<const type&>().valueless_after_move()));
static_assert(noexcept(declval<const type&>().get_allocator()));

TEST_FUNC void test()
{
  op_counts counts;
  type p(cuda::std::in_place_type_t<counting>{}, &counts, 42, 5);
  const type& cp = p;
  assert((*p).value == 42);
  assert((*cp).id() == 7);
  assert(cuda::std::addressof(*p) == p.operator->());
  assert(cuda::std::addressof(*cp) == cp.operator->());

  p->value = 5;
  assert(cp->value == 5);
  (*p).value = 6;
  assert(cp->value == 6);
  assert(!p.valueless_after_move());
}

int main(int, char**)
{
  test();
  return 0;
}
