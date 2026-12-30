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

// constexpr ~polymorphic();

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/utility>

#include "../test_polymorphic.h"
#include "test_macros.h"

using cuda::std::allocator_arg;
using cuda::std::in_place_type_t;
using cuda::std::polymorphic;

struct public_dtor_base
{
  int* base_count;

  TEST_FUNC explicit public_dtor_base(int* base_count)
      : base_count(base_count)
  {}
  TEST_FUNC ~public_dtor_base()
  {
    ++*base_count;
  }
};

struct public_dtor_derived : public_dtor_base
{
  int* derived_count;

  TEST_FUNC public_dtor_derived(int* base_count, int* derived_count)
      : public_dtor_base(base_count)
      , derived_count(derived_count)
  {}
  TEST_FUNC ~public_dtor_derived()
  {
    ++*derived_count;
  }
};

// Its destroy member can also be called with a pointer to a derived object, but would then only destroy the base
template <class T>
struct destroying_allocator
{
  using value_type = T;

  destroying_allocator() = default;
  template <class U>
  TEST_FUNC destroying_allocator(const destroying_allocator<U>&) noexcept
  {}

  TEST_FUNC T* allocate(cuda::std::size_t n)
  {
    return cuda::std::allocator<T>{}.allocate(n);
  }
  TEST_FUNC void deallocate(T* ptr, cuda::std::size_t n)
  {
    cuda::std::allocator<T>{}.deallocate(ptr, n);
  }
  TEST_FUNC void destroy(T* ptr)
  {
    ptr->~T();
  }
  TEST_FUNC friend bool operator==(const destroying_allocator&, const destroying_allocator&)
  {
    return true;
  }
  TEST_FUNC friend bool operator!=(const destroying_allocator&, const destroying_allocator&)
  {
    return false;
  }
};

template <class Allocator>
TEST_FUNC void test_destroys_derived()
{
  int base_count    = 0;
  int derived_count = 0;
  {
    polymorphic<public_dtor_base, Allocator> p(in_place_type_t<public_dtor_derived>{}, &base_count, &derived_count);
  }
  assert(base_count == 1);
  assert(derived_count == 1);
}

TEST_FUNC void test()
{
  test_destroys_derived<cuda::std::allocator<public_dtor_base>>();
  test_destroys_derived<destroying_allocator<public_dtor_base>>();
  { // destroys the whole object, although the destructor of base is not virtual
    op_counts counts;
    {
      polymorphic<base> p(in_place_type_t<counting>{}, &counts, 42);
      assert(counts.destroyed == 0);
    }
    assert(counts.destroyed == 1);
  }
  { // a valueless object does not destroy anything
    op_counts counts;
    {
      polymorphic<base> source(in_place_type_t<counting>{}, &counts, 42);
      {
        polymorphic<base> dest(cuda::std::move(source));
      }
      assert(counts.destroyed == 1);
    }
    assert(counts.destroyed == 1);
  }
  { // destruction and deallocation go through the allocator
    alloc_stats stats;
    {
      using alloc = tracking_allocator<base>;
      polymorphic<base, alloc> p(allocator_arg, alloc{&stats, 1}, in_place_type_t<concrete>{}, 42);
      assert(stats.destroyed == 0);
      assert(stats.deallocated == 0);
    }
    assert(stats.destroyed == 1);
    assert(stats.deallocated == 1);
  }
}

int main(int, char**)
{
  test();
  return 0;
}
