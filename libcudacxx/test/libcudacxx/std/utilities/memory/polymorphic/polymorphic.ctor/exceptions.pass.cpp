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

// The storage is deallocated if constructing the owned object throws.

// UNSUPPORTED: nvrtc
// NVRTC only compiles device code, which does not support exceptions.

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/utility>

#include <nv/target>

#include "../test_polymorphic.h"
#include "test_macros.h"

#if TEST_HAS_EXCEPTIONS()
struct throws
{
  throws() = default;
  TEST_FUNC throws(int)
  {
    NV_IF_TARGET(NV_IS_HOST, (throw 42;))
  }
  TEST_FUNC throws(const throws&)
  {
    NV_IF_TARGET(NV_IS_HOST, (throw 42;))
  }
  TEST_FUNC throws(throws&&)
  {
    NV_IF_TARGET(NV_IS_HOST, (throw 42;))
  }
};

using alloc = tracking_allocator<throws>;
using type  = cuda::std::polymorphic<throws, alloc>;

template <class... Args>
void test_throws(alloc_stats& stats, Args&&... args)
{
  const int allocated = stats.allocated;
  bool caught         = false;
  try
  {
    type i(cuda::std::allocator_arg, alloc{&stats, 2}, cuda::std::forward<Args>(args)...);
    assert(false);
  }
  catch (int)
  {
    caught = true;
  }
  assert(caught);
  assert(stats.allocated == allocated + 1);
}

void test_exceptions()
{
  alloc_stats stats;
  {
    test_throws(stats, throws{});
    test_throws(stats, cuda::std::in_place_type_t<throws>{}, 1);
    assert(stats.balanced());
    assert(stats.constructed == 0);

    type source(cuda::std::allocator_arg, alloc{&stats, 1});
    test_throws(stats, source);
    assert(!source.valueless_after_move());
    // The allocators are unequal, so this move constructs a new owned object
    test_throws(stats, cuda::std::move(source));
    assert(!source.valueless_after_move());
  }
  assert(stats.balanced());
}
#endif // TEST_HAS_EXCEPTIONS()

int main(int, char**)
{
#if TEST_HAS_EXCEPTIONS()
  NV_IF_TARGET(NV_IS_HOST, (test_exceptions();))
#endif // TEST_HAS_EXCEPTIONS()
  return 0;
}
