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

// indirect with owned types that need special care: over-aligned, final, with an overloaded operator&

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/utility>

#include "test_macros.h"

using cuda::std::indirect;

struct alignas(64) over_aligned
{
  int value = 1;
};

struct final_type final
{
  int value = 1;
};

struct overloaded_address
{
  int value = 1;

  void operator&() const = delete;
};

template <class T>
TEST_FUNC void test()
{
  indirect<T> i;
  assert(i->value == 1);
  assert(reinterpret_cast<cuda::std::uintptr_t>(i.operator->()) % alignof(T) == 0);

  indirect<T> copy(i);
  copy->value = 2;
  assert(reinterpret_cast<cuda::std::uintptr_t>(copy.operator->()) % alignof(T) == 0);
  assert(i->value == 1);

  i = copy;
  assert(i->value == 2);

  copy = cuda::std::move(i);
  assert(copy->value == 2);
  assert(i.valueless_after_move());
}

int main(int, char**)
{
  test<over_aligned>();
  test<final_type>();
  test<overloaded_address>();
  return 0;
}
