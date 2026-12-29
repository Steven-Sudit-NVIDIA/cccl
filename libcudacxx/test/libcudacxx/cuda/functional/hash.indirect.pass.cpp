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

// cuda::hash of a cuda::std::indirect hashes the owned object

#include <cuda/functional>
#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "hash_test_helper.h"
#include "test_macros.h"

using cuda::std::indirect;

template <cuda::hash_algorithm Algorithm, class T>
TEST_HOST_DEVICE_FUNC void test_value(const T& value, const T& other)
{
  using result_type = typename hash_result<Algorithm>::type;
  using hasher      = cuda::hash<indirect<T>, Algorithm>;
  static_assert(cuda::std::is_same_v<decltype(hasher{}(cuda::std::declval<const indirect<T>&>())), result_type>);
  static_assert(noexcept(cuda::std::declval<const hasher&>()(cuda::std::declval<const indirect<T>&>())));

  const indirect<T> lhs(value);
  const indirect<T> rhs(value);
  const indirect<T> different(other);
  assert(hasher{}(lhs) == hasher{}(rhs));
  assert(hasher{}(lhs) != hasher{}(different));
  assert(hasher{}(lhs) == (cuda::hash<T, Algorithm>{}(value)));
  assert(hasher{42}(lhs) == (cuda::hash<T, Algorithm>{42}(value)));
  assert(hasher{42}(lhs) != hasher{}(lhs));
}

template <cuda::hash_algorithm Algorithm>
TEST_HOST_DEVICE_FUNC void test_algorithm()
{
  test_value<Algorithm>(1, 2);
  test_value<Algorithm>(cuda::std::int64_t{1}, cuda::std::int64_t{2});
  test_value<Algorithm>(large_key<32>(1), large_key<32>(2));

  { // nested
    const indirect<indirect<int>> nested(cuda::std::in_place, 1);
    assert((cuda::hash<indirect<indirect<int>>, Algorithm>{}(nested)) == (cuda::hash<int, Algorithm>{}(1)));
  }
  { // valueless
    cuda::hash<indirect<int>, Algorithm> hasher{};
    indirect<int> lhs(1);
    indirect<int> rhs(2);
    indirect<int> lhs_sink(cuda::std::move(lhs));
    indirect<int> rhs_sink(cuda::std::move(rhs));
    assert(hasher(lhs) == hasher(rhs));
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
