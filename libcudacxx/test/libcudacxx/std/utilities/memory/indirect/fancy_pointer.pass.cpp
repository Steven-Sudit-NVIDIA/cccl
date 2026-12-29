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

// indirect works with allocators whose pointer type is not a raw pointer

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/utility>

#include "min_allocator.h"
#include "test_indirect.h"
#include "test_macros.h"

using type = cuda::std::indirect<pair_like, min_allocator<pair_like>>;

TEST_FUNC void test()
{
  type i(cuda::std::in_place, 3, 4);
  assert(i->first == 3);
  assert((*i).second == 4);

  type copy(i);
  assert(copy->first == 3);

  type moved(cuda::std::move(i));
  assert(i.valueless_after_move());
  assert(moved->second == 4);

  i = moved;
  assert(i->first == 3);
  i = cuda::std::move(copy);
  assert(copy.valueless_after_move());
  assert(i->first == 3);
  i.swap(copy);
  assert(i.valueless_after_move());
  assert(copy->first == 3);
}

int main(int, char**)
{
  test();
  return 0;
}
