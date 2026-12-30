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

// Member types and layout of polymorphic

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>

#include "min_allocator.h"

using cuda::std::is_same_v;
using cuda::std::polymorphic;

using type = polymorphic<int>;
static_assert(is_same_v<type, polymorphic<int, cuda::std::allocator<int>>>);
static_assert(is_same_v<type::value_type, int>);
static_assert(is_same_v<type::allocator_type, cuda::std::allocator<int>>);
static_assert(is_same_v<type::pointer, int*>);
static_assert(is_same_v<type::const_pointer, const int*>);

using fancy = polymorphic<int, min_allocator<int>>;
static_assert(is_same_v<fancy::pointer, min_pointer<int>>);
static_assert(is_same_v<fancy::const_pointer, min_pointer<const int>>);

// An empty allocator does not take up space
static_assert(sizeof(type) == 2 * sizeof(int*));

int main(int, char**)
{
  return 0;
}
