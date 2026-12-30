//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef TEST_POLYMORPHIC_H
#define TEST_POLYMORPHIC_H

#include <cuda/std/initializer_list>

#include "../indirect/test_indirect.h"
#include "test_macros.h"

// The destructor is deliberately not virtual, since polymorphic does not need it
struct base
{
  int value;

  TEST_FUNC explicit base(int value = 1)
      : value(value)
  {}
  TEST_FUNC virtual int id() const
  {
    return 0;
  }

protected:
  base(const base&)            = default;
  base& operator=(const base&) = default;
  ~base()                      = default;
};

struct concrete : base
{
  using base::base;
  TEST_FUNC int id() const override
  {
    return 1;
  }
};

struct padding_base
{
  long long padding[2] = {-1, -1};

  TEST_FUNC virtual int unrelated() const
  {
    return -1;
  }
};

// The base subobject is not at the start of the object. Counts how it is used in a caller-provided object.
struct op_counts
{
  int copied    = 0;
  int moved     = 0;
  int destroyed = 0;
};

struct counting
    : padding_base
    , base
{
  op_counts* counts;
  int extra;

  TEST_FUNC counting(op_counts* counts, int value, int extra = 0)
      : base(value)
      , counts(counts)
      , extra(extra)
  {}
  TEST_FUNC counting(cuda::std::initializer_list<int>& list, op_counts* counts, int extra)
      : base(0)
      , counts(counts)
      , extra(extra)
  {
    for (int element : list)
    {
      value += element;
    }
  }
  TEST_FUNC counting(const counting& other)
      : padding_base(other)
      , base(other.value)
      , counts(other.counts)
      , extra(other.extra)
  {
    ++counts->copied;
  }
  TEST_FUNC counting(counting&& other) noexcept
      : padding_base(other)
      , base(other.value)
      , counts(other.counts)
      , extra(other.extra)
  {
    other.value = -1;
    ++counts->moved;
  }
  TEST_FUNC ~counting()
  {
    ++counts->destroyed;
  }
  TEST_FUNC int id() const override
  {
    return 2 + extra;
  }
};

struct abstract
{
  TEST_FUNC virtual int id() const = 0;
};

struct implements_abstract : abstract
{
  TEST_FUNC int id() const override
  {
    return 3;
  }
};

struct private_derived : private concrete
{};

struct not_copyable : concrete
{
  TEST_FUNC not_copyable() {}
  not_copyable(const not_copyable&) = delete;
};

#endif // TEST_POLYMORPHIC_H
