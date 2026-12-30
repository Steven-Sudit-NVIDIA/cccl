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

// polymorphic works with allocators whose pointer is not a raw pointer

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/utility>

#include "min_allocator.h"
#include "test_polymorphic.h"

TEST_FUNC void test()
{
  using type = cuda::std::polymorphic<base, min_allocator<base>>;
  op_counts counts;
  {
    type source(cuda::std::in_place_type_t<counting>{}, &counts, 42, 5);
    type copy(source);
    assert(copy->value == 42);
    assert((*copy).id() == 7);
    type moved(cuda::std::move(source));
    assert(source.valueless_after_move());
    assert(moved->id() == 7);
    assert(counts.copied == 1);
  }
  assert(counts.destroyed == 2);
}

int main(int, char**)
{
  test();
  return 0;
}
