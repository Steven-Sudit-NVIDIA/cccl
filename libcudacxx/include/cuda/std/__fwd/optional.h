//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023-24 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___FWD_OPTIONAL_H
#define _CUDA_STD___FWD_OPTIONAL_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__functional/hash/projection.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__type_traits/remove_cvref.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <class _Tp>
class _CCCL_TYPE_VISIBILITY_DEFAULT optional;

template <class _Tp>
inline constexpr bool __is_cuda_std_optional_v = false;
template <class _Tp>
inline constexpr bool __is_cuda_std_optional_v<optional<_Tp>> = true;

_CCCL_END_NAMESPACE_CUDA_STD

_CCCL_BEGIN_NAMESPACE_CUDA

template <class _Tp>
struct __hash_projection<::cuda::std::optional<_Tp>>
{
  static constexpr bool __is_registered = true;
  using type                            = ::cuda::std::remove_cvref_t<_Tp>;

  [[nodiscard]] _CCCL_API static constexpr const type* __get(const ::cuda::std::optional<_Tp>& __key) noexcept
  {
    return __key.has_value() ? ::cuda::std::addressof(*__key) : nullptr;
  }
};

_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___FWD_OPTIONAL_H
