//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef TEST_INDIRECT_H
#define TEST_INDIRECT_H

#include <cuda/std/__memory_>
#include <cuda/std/cstddef>
#include <cuda/std/type_traits>

#include "test_macros.h"

struct alloc_stats
{
  int allocated    = 0;
  int deallocated  = 0;
  int constructed  = 0;
  int destroyed    = 0;
  int alloc_copied = 0; // copies of the allocator, including rebound ones

  TEST_FUNC bool balanced() const
  {
    return allocated == deallocated && constructed == destroyed;
  }
};

// Stateful allocator that compares unequal for different ids and records its use in a caller-provided object, since
// device code cannot use the static counters of test_allocator. Propagate selects all propagate_on_container_* traits.
template <class T, class Propagate = cuda::std::false_type>
struct tracking_allocator
{
  using value_type                             = T;
  using is_always_equal                        = cuda::std::false_type;
  using propagate_on_container_copy_assignment = Propagate;
  using propagate_on_container_move_assignment = Propagate;
  using propagate_on_container_swap            = Propagate;

  alloc_stats* stats;
  int id;

  TEST_FUNC tracking_allocator(alloc_stats* stats, int id)
      : stats(stats)
      , id(id)
  {}

  TEST_FUNC tracking_allocator(const tracking_allocator& other)
      : stats(other.stats)
      , id(other.id)
  {
    ++stats->alloc_copied;
  }

  template <class U>
  TEST_FUNC tracking_allocator(const tracking_allocator<U, Propagate>& other)
      : stats(other.stats)
      , id(other.id)
  {
    ++stats->alloc_copied;
  }

  tracking_allocator& operator=(const tracking_allocator&) = default;

  TEST_FUNC T* allocate(cuda::std::size_t n)
  {
    ++stats->allocated;
    return cuda::std::allocator<T>{}.allocate(n);
  }

  TEST_FUNC void deallocate(T* ptr, cuda::std::size_t n)
  {
    ++stats->deallocated;
    cuda::std::allocator<T>{}.deallocate(ptr, n);
  }

  template <class U, class... Args>
  TEST_FUNC void construct(U* ptr, Args&&... args)
  {
    ::new (static_cast<void*>(ptr)) U(cuda::std::forward<Args>(args)...);
    ++stats->constructed;
  }

  template <class U>
  TEST_FUNC void destroy(U* ptr)
  {
    ++stats->destroyed;
    ptr->~U();
  }

  // Makes it observable that copy construction asks the allocator which allocator to use
  TEST_FUNC tracking_allocator select_on_container_copy_construction() const
  {
    return tracking_allocator{stats, id + 100};
  }

  TEST_FUNC friend bool operator==(const tracking_allocator& lhs, const tracking_allocator& rhs)
  {
    return lhs.id == rhs.id;
  }
  TEST_FUNC friend bool operator!=(const tracking_allocator& lhs, const tracking_allocator& rhs)
  {
    return lhs.id != rhs.id;
  }
};

struct move_only
{
  int value;

  TEST_FUNC explicit move_only(int value)
      : value(value)
  {}
  TEST_FUNC move_only(move_only&& other) noexcept
      : value(other.value)
  {
    other.value = -1;
  }
  move_only(const move_only&) = delete;
};

struct pair_like
{
  int first;
  int second;

  TEST_FUNC pair_like(int first = 1, int second = 2)
      : first(first)
      , second(second)
  {}
};

#endif // TEST_INDIRECT_H
