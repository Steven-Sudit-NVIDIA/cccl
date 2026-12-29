//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___FUNCTIONAL_HASH_PROJECTION_H
#define _CUDA___FUNCTIONAL_HASH_PROJECTION_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

//! @brief Registers a key type for which `cuda::hash` hashes an object that the key refers to, instead of the bytes of
//! the key itself.
//!
//! By default a type is not registered and its own bytes are hashed. To register one, specialize this template with
//! - `static constexpr bool __is_registered = true`,
//! - `type`, the cv-unqualified type of the object to hash, and
//! - `static const type* __get(const _Key&) noexcept`, which returns the object to hash, or null if there is none.
//!
//! Only register a type if two keys are equal exactly when both have no object or when their objects are equal. This
//! cannot be deduced from the interface of a type: pointers can be dereferenced too, but compare their addresses.
template <typename _Key>
struct __hash_projection
{
  static constexpr bool __is_registered = false;
};

_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___FUNCTIONAL_HASH_PROJECTION_H
