//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// The hash algorithms are host/device functions. They load through memcpy, which is not tile code.

// cuda::hash of a cuda::std::optional hashes the contained object

#include <cuda/functional>
#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/optional>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "hash_test_helper.h"
#include "test_macros.h"

using cuda::std::nullopt;
using cuda::std::optional;

// Spans hash the bytes of contiguous keys, which is not possible for keys whose contained objects are hashed
static_assert(cuda::std::is_invocable_v<cuda::hash<int>, cuda::std::span<int>>);
static_assert(!cuda::std::is_invocable_v<cuda::hash<optional<int>>, cuda::std::span<optional<int>>>);

// Constructs a key in storage with the given content, which remains in its padding and unused bytes
template <class Key>
struct dirty_storage
{
  alignas(Key) unsigned char bytes[sizeof(Key)];

  TEST_HOST_DEVICE_FUNC explicit dirty_storage(unsigned char content)
  {
    for (cuda::std::size_t i = 0; i < sizeof(Key); ++i)
    {
      bytes[i] = content;
    }
  }

  template <class... Args>
  TEST_HOST_DEVICE_FUNC const Key& emplace(Args&&... args)
  {
    return *::new (static_cast<void*>(bytes)) Key(cuda::std::forward<Args>(args)...);
  }
};

template <cuda::hash_algorithm Algorithm, class T>
TEST_HOST_DEVICE_FUNC void test_value(const T& value, const T& other)
{
  using result_type = typename hash_result<Algorithm>::type;
  using hasher      = cuda::hash<optional<T>, Algorithm>;
  static_assert(cuda::std::is_same_v<decltype(hasher{}(cuda::std::declval<const optional<T>&>())), result_type>);
  static_assert(noexcept(cuda::std::declval<const hasher&>()(cuda::std::declval<const optional<T>&>())));

  { // engaged
    dirty_storage<optional<T>> lhs_storage(0x11);
    dirty_storage<optional<T>> rhs_storage(0x22);
    const optional<T>& lhs = lhs_storage.emplace(value);
    const optional<T>& rhs = rhs_storage.emplace(value);
    assert(hasher{}(lhs) == hasher{}(rhs));
    assert(hasher{}(lhs) != hasher{}(optional<T>(other)));
    assert(hasher{}(lhs) == (cuda::hash<T, Algorithm>{}(value)));
    assert(hasher{42}(lhs) == (cuda::hash<T, Algorithm>{42}(value)));
    assert((cuda::hash<const optional<T>, Algorithm>{}(lhs)) == hasher{}(lhs));
  }
  { // disengaged
    dirty_storage<optional<T>> lhs_storage(0x11);
    dirty_storage<optional<T>> rhs_storage(0x22);
    assert(hasher{}(lhs_storage.emplace()) == hasher{}(rhs_storage.emplace(nullopt)));
  }
}

template <cuda::hash_algorithm Algorithm>
TEST_HOST_DEVICE_FUNC void test_algorithm()
{
  test_value<Algorithm>(1, 2);
  test_value<Algorithm>(cuda::std::int64_t{1}, cuda::std::int64_t{2});
  test_value<Algorithm>(large_key<32>(1), large_key<32>(2));

  const auto expected = cuda::hash<int, Algorithm>{}(1);
  { // const and reference contents
    int lhs = 1;
    int rhs = 1;
    assert((cuda::hash<optional<const int>, Algorithm>{}(optional<const int>(1))) == expected);
    assert((cuda::hash<optional<int&>, Algorithm>{}(optional<int&>(lhs))) == expected);
    assert((cuda::hash<optional<int&>, Algorithm>{}(optional<int&>(rhs))) == expected);
    assert((cuda::hash<optional<const int&>, Algorithm>{}(optional<const int&>(lhs))) == expected);
  }
  { // hashers can be copy-list-initialized
    cuda::hash<int, Algorithm> int_hasher           = {};
    cuda::hash<optional<int>, Algorithm> opt_hasher = {};
    assert(int_hasher(1) == expected);
    assert(opt_hasher(optional<int>(1)) == expected);
  }
  { // nested
    using nested = optional<cuda::std::indirect<int>>;
    assert((cuda::hash<nested, Algorithm>{}(nested(cuda::std::in_place, 1))) == expected);
    assert((cuda::hash<optional<optional<int>>, Algorithm>{}(optional<optional<int>>(optional<int>(1)))) == expected);
  }
  { // pointers compare their addresses, so these are what is hashed
    int values[2] = {1, 1};
    cuda::hash<int*, Algorithm> hasher{};
    assert(hasher(&values[0]) != hasher(&values[1]));
  }
}

TEST_HOST_DEVICE_FUNC void test()
{
  test_algorithm<cuda::hash_algorithm::xxhash_32>();
  test_algorithm<cuda::hash_algorithm::xxhash_64>();
  test_algorithm<cuda::hash_algorithm::murmurhash3_32>();
#if _CCCL_HAS_INT128()
  test_algorithm<cuda::hash_algorithm::murmurhash3_x86_128>();
  test_algorithm<cuda::hash_algorithm::murmurhash3_x64_128>();
#endif // _CCCL_HAS_INT128()
}

int main(int, char**)
{
  test();
  return 0;
}
