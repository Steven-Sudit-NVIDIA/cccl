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

// constexpr const T& operator*() const & noexcept;
// constexpr T& operator*() & noexcept;
// constexpr const T&& operator*() const && noexcept;
// constexpr T&& operator*() && noexcept;
// constexpr const_pointer operator->() const noexcept;
// constexpr pointer operator->() noexcept;
// constexpr bool valueless_after_move() const noexcept;
// constexpr allocator_type get_allocator() const noexcept;

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../test_indirect.h"
#include "test_macros.h"

using cuda::std::declval;
using cuda::std::indirect;
using cuda::std::is_same_v;

using type = indirect<pair_like>;

static_assert(is_same_v<decltype(*declval<type&>()), pair_like&>);
static_assert(is_same_v<decltype(*declval<const type&>()), const pair_like&>);
static_assert(is_same_v<decltype(*declval<type>()), pair_like&&>);
static_assert(is_same_v<decltype(*declval<const type>()), const pair_like&&>);
static_assert(is_same_v<decltype(declval<type&>().operator->()), pair_like*>);
static_assert(is_same_v<decltype(declval<const type&>().operator->()), const pair_like*>);
static_assert(is_same_v<decltype(declval<const type&>().valueless_after_move()), bool>);
static_assert(is_same_v<decltype(declval<const type&>().get_allocator()), cuda::std::allocator<pair_like>>);

static_assert(noexcept(*declval<type&>()));
static_assert(noexcept(*declval<const type&>()));
static_assert(noexcept(*declval<type>()));
static_assert(noexcept(*declval<const type>()));
static_assert(noexcept(declval<type&>().operator->()));
static_assert(noexcept(declval<const type&>().operator->()));
static_assert(noexcept(declval<const type&>().valueless_after_move()));
static_assert(noexcept(declval<const type&>().get_allocator()));

TEST_FUNC void test()
{
  {
    type i(cuda::std::in_place, 3, 4);
    const type& ci = i;
    assert((*i).first == 3);
    assert((*ci).second == 4);
    assert(cuda::std::addressof(*i) == i.operator->());
    assert(cuda::std::addressof(*ci) == ci.operator->());

    i->first = 5;
    assert(ci->first == 5);
    (*i).second = 6;
    assert(ci->second == 6);
    assert(!i.valueless_after_move());
  }
  { // an rvalue gives an rvalue
    indirect<move_only> i(cuda::std::in_place, 42);
    move_only value(*cuda::std::move(i));
    assert(value.value == 42);
    assert(!i.valueless_after_move());
    assert(i->value == -1);
  }
}

int main(int, char**)
{
  test();
  return 0;
}
