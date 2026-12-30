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

// The program is ill-formed if the value_type of Allocator is not T

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/utility>

int main(int, char**)
{
  using type                           = cuda::std::polymorphic<int, cuda::std::allocator<char>>;
  [[maybe_unused]] constexpr auto size = sizeof(type);
  return 0;
}
