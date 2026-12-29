//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___FWD_INDIRECT_H
#define _CUDA_STD___FWD_INDIRECT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__functional/hash/projection.h>
#include <cuda/std/__fwd/allocator.h>
#include <cuda/std/__memory/addressof.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <class _Tp, class _Allocator = allocator<_Tp>>
class _CCCL_TYPE_VISIBILITY_DEFAULT indirect;

template <class _Tp>
inline constexpr bool __is_cuda_std_indirect_v = false;
template <class _Tp, class _Allocator>
inline constexpr bool __is_cuda_std_indirect_v<indirect<_Tp, _Allocator>> = true;

_CCCL_END_NAMESPACE_CUDA_STD

_CCCL_BEGIN_NAMESPACE_CUDA

template <class _Tp, class _Allocator>
struct __hash_projection<::cuda::std::indirect<_Tp, _Allocator>>
{
  static constexpr bool __is_registered = true;
  using type                            = _Tp;

  [[nodiscard]] _CCCL_API static constexpr const type*
  __get(const ::cuda::std::indirect<_Tp, _Allocator>& __key) noexcept
  {
    return !__key.valueless_after_move() ? ::cuda::std::addressof(*__key) : nullptr;
  }
};

_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___FWD_INDIRECT_H
