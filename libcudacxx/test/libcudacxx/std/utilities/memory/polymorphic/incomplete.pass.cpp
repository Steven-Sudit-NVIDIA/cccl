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

// T may be incomplete when naming polymorphic<T> and declaring members of that type

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/utility>

#include "test_macros.h"

// Never completed, so that the instantiations below cannot see a complete type
struct never_completed;

TEST_FUNC void move_assign(cuda::std::polymorphic<never_completed>& lhs, cuda::std::polymorphic<never_completed>& rhs)
{
  lhs = cuda::std::move(rhs);
}

TEST_FUNC void swap_members(cuda::std::polymorphic<never_completed>& lhs, cuda::std::polymorphic<never_completed>& rhs)
{
  lhs.swap(rhs);
}

struct node;

struct holder
{
  cuda::std::polymorphic<node> child;

  TEST_FUNC explicit holder(int value);
  TEST_FUNC holder(const holder&);
  TEST_FUNC holder(holder&&) noexcept;
  TEST_FUNC ~holder();
};

static_assert(sizeof(holder) == 2 * sizeof(node*));

struct node
{
  int value;

  TEST_FUNC explicit node(int value)
      : value(value)
  {}
};

TEST_FUNC holder::holder(int value)
    : child(cuda::std::in_place_type_t<node>{}, value)
{}
TEST_FUNC holder::holder(const holder&)     = default;
TEST_FUNC holder::holder(holder&&) noexcept = default;
TEST_FUNC holder::~holder()                 = default;

TEST_FUNC void test()
{
  holder source(42);
  holder copy(source);
  assert(copy.child->value == 42);
  holder moved(cuda::std::move(source));
  assert(moved.child->value == 42);
  assert(source.child.valueless_after_move());
}

int main(int, char**)
{
  test();
  return 0;
}
