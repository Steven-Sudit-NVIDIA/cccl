//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___FUNCTIONAL_HASH_H
#define _CUDA___FUNCTIONAL_HASH_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__functional/hash/murmurhash3.h>
#include <cuda/__functional/hash/projection.h>
#include <cuda/__functional/hash/xxhash.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/remove_cv.h>
#include <cuda/std/cstdint>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

//! @brief Hash algorithms supported by `cuda::hash`.
enum class hash_algorithm
{
  xxhash_32,
  xxhash_64,
  murmurhash3_32,
  murmurhash3_x86_128,
  murmurhash3_x64_128
};

//! @brief A hash function class specialized for different hash algorithms.
//!
//! @tparam _Key The type of the values to hash
//! @tparam _Algorithm The hash algorithm to use, defaults to `hash_algorithm::xxhash_64`
template <typename _Key, hash_algorithm _Algorithm = hash_algorithm::xxhash_64>
class hash;

//! @brief Hashes the object that `__hash_projection` selects for a key instead of the key itself.
template <typename _Key, hash_algorithm _Algorithm, typename _Seed>
class __projected_hash
{
  using __projection_t = __hash_projection<::cuda::std::remove_cv_t<_Key>>;

  hash<typename __projection_t::type, _Algorithm> __hash_;

public:
  //! @brief Constructs the hash function with the given `seed`.
  //!
  //! @param __seed A custom number to randomize the resulting hash value
  _CCCL_HOST_DEVICE_API constexpr explicit __projected_hash(_Seed __seed = 0)
      : __hash_{__seed}
  {}

  //! @brief Returns the hash value of the selected object, or a fixed value if there is none.
  // The return type is deduced, because it is the result type of the selected algorithm.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(const _Key& __key) const noexcept
  {
    const typename __projection_t::type* __ptr = __projection_t::__get(__key);
    using __result_t                           = decltype(__hash_(*__ptr));
    return __ptr != nullptr ? __hash_(*__ptr) : static_cast<__result_t>(-1);
  }
};

template <typename _Key, hash_algorithm _Algorithm, typename _Seed, typename _ByteHash>
using __select_hash_t =
  ::cuda::std::conditional_t<__hash_projection<::cuda::std::remove_cv_t<_Key>>::__is_registered,
                             __projected_hash<_Key, _Algorithm, _Seed>,
                             _ByteHash>;

template <typename _Key>
class hash<_Key, hash_algorithm::xxhash_32>
    : private __select_hash_t<_Key, hash_algorithm::xxhash_32, ::cuda::std::uint32_t, ::cuda::__xxhash_32<_Key>>
{
  using __base = __select_hash_t<_Key, hash_algorithm::xxhash_32, ::cuda::std::uint32_t, ::cuda::__xxhash_32<_Key>>;

public:
  using __base::__base;
  using __base::operator();
};

template <typename _Key>
class hash<_Key, hash_algorithm::xxhash_64>
    : private __select_hash_t<_Key, hash_algorithm::xxhash_64, ::cuda::std::uint64_t, ::cuda::__xxhash_64<_Key>>
{
  using __base = __select_hash_t<_Key, hash_algorithm::xxhash_64, ::cuda::std::uint64_t, ::cuda::__xxhash_64<_Key>>;

public:
  using __base::__base;
  using __base::operator();
};

template <typename _Key>
class hash<_Key, hash_algorithm::murmurhash3_32>
    : private __select_hash_t<_Key, hash_algorithm::murmurhash3_32, ::cuda::std::uint32_t, ::cuda::__murmurhash3_32<_Key>>
{
  using __base =
    __select_hash_t<_Key, hash_algorithm::murmurhash3_32, ::cuda::std::uint32_t, ::cuda::__murmurhash3_32<_Key>>;

public:
  using __base::__base;
  using __base::operator();
};

#if _CCCL_HAS_INT128()

template <typename _Key>
class hash<_Key, hash_algorithm::murmurhash3_x86_128>
    : private __select_hash_t<_Key,
                              hash_algorithm::murmurhash3_x86_128,
                              ::cuda::std::uint32_t,
                              ::cuda::__murmurhash3_x86_128<_Key>>
{
  using __base =
    __select_hash_t<_Key, hash_algorithm::murmurhash3_x86_128, ::cuda::std::uint32_t, ::cuda::__murmurhash3_x86_128<_Key>>;

public:
  using __base::__base;
  using __base::operator();
};

template <typename _Key>
class hash<_Key, hash_algorithm::murmurhash3_x64_128>
    : private __select_hash_t<_Key,
                              hash_algorithm::murmurhash3_x64_128,
                              ::cuda::std::uint64_t,
                              ::cuda::__murmurhash3_x64_128<_Key>>
{
  using __base =
    __select_hash_t<_Key, hash_algorithm::murmurhash3_x64_128, ::cuda::std::uint64_t, ::cuda::__murmurhash3_x64_128<_Key>>;

public:
  using __base::__base;
  using __base::operator();
};

#else // _CCCL_HAS_INT128()

template <typename _Key>
class hash<_Key, hash_algorithm::murmurhash3_x86_128>
{
  static_assert(::cuda::std::__always_false_v<_Key>,
                "cuda::hash with hash_algorithm::murmurhash3_x86_128 requires compiler support for __int128");
};

template <typename _Key>
class hash<_Key, hash_algorithm::murmurhash3_x64_128>
{
  static_assert(::cuda::std::__always_false_v<_Key>,
                "cuda::hash with hash_algorithm::murmurhash3_x64_128 requires compiler support for __int128");
};

#endif // _CCCL_HAS_INT128()

_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___FUNCTIONAL_HASH_H
