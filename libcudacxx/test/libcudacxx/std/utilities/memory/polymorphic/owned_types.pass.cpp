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

// polymorphic with owned types that need special care: over-aligned, final, with an overloaded operator&, or not
// movable

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/utility>

#include "test_macros.h"

using cuda::std::in_place_type_t;
using cuda::std::polymorphic;

struct base
{
  int value = 1;

  TEST_FUNC virtual int id() const
  {
    return 0;
  }
};

struct alignas(64) over_aligned : base
{
  TEST_FUNC int id() const override
  {
    return 1;
  }
};

struct final_type final : base
{
  TEST_FUNC int id() const override
  {
    return 2;
  }
};

struct overloaded_address : base
{
  TEST_FUNC int id() const override
  {
    return 3;
  }
  void operator&() const = delete;
};

// Can be copied, but overload resolution selects the deleted move constructor for rvalues. Moving a polymorphic with an
// allocator that is always equal does not move the owned object.
struct deleted_move : base
{
  deleted_move()                    = default;
  deleted_move(const deleted_move&) = default;
  deleted_move(deleted_move&&)      = delete;
  TEST_FUNC int id() const override
  {
    return 4;
  }
};

template <class T>
TEST_FUNC void test(int id)
{
  polymorphic<base> p(in_place_type_t<T>{});
  assert(p->id() == id);
  assert(reinterpret_cast<cuda::std::uintptr_t>(static_cast<const T*>(p.operator->())) % alignof(T) == 0);

  polymorphic<base> copy(p);
  copy->value = 2;
  assert(copy->id() == id);
  assert(reinterpret_cast<cuda::std::uintptr_t>(static_cast<const T*>(copy.operator->())) % alignof(T) == 0);
  assert(p->value == 1);

  p = copy;
  assert(p->value == 2);

  copy = cuda::std::move(p);
  assert(copy->id() == id);
  assert(p.valueless_after_move());

  // The type of the owned object is also T
  polymorphic<T> same{in_place_type_t<T>{}};
  assert(same->id() == id);
}

int main(int, char**)
{
  test<over_aligned>(1);
  test<final_type>(2);
  test<overloaded_address>(3);
  test<deleted_move>(4);
  return 0;
}
