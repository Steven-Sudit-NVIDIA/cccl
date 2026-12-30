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

// The source of an assignment may be a subobject of the object owned by the destination

// Destroying a recursive type is recursive, so its stack size cannot be determined statically
// ADDITIONAL_COMPILE_OPTIONS_PTXAS: --suppress-stack-size-warning

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../test_indirect.h"
#include "test_macros.h"

using cuda::std::allocator_arg;
using cuda::std::in_place;
using cuda::std::indirect;

using cuda::std::false_type;
using cuda::std::true_type;

template <class Propagate>
struct node
{
  using alloc = tracking_allocator<node, Propagate>;

  // The copy assignment operator of node must not access the source after assigning next, which destroys it
  int value;
  cuda::std::optional<indirect<node, alloc>> next;

  TEST_FUNC explicit node(int value)
      : value(value)
  {}
};

template <class Propagate>
TEST_FUNC void test_subobject(int head_id, int next_id)
{
  using alloc = typename node<Propagate>::alloc;
  using type  = indirect<node<Propagate>, alloc>;

  // Device code cannot bind a reference to cuda::std::allocator_arg, so emplace needs a temporary
  using cuda::std::allocator_arg_t;

  alloc_stats stats;
  { // move
    type head(allocator_arg, alloc{&stats, head_id}, in_place, 1);
    head->next.emplace(allocator_arg_t{}, alloc{&stats, next_id}, in_place, 2);
    head = cuda::std::move(*head->next);
    assert(head->value == 2);
    assert(!head->next.has_value());
  }
  assert(stats.balanced());
  { // copy
    type head(allocator_arg, alloc{&stats, head_id}, in_place, 1);
    head->next.emplace(allocator_arg_t{}, alloc{&stats, next_id}, in_place, 2);
    head = cuda::std::as_const(*head->next);
    assert(head->value == 2);
    assert(!head->next.has_value());
  }
  assert(stats.balanced());
  { // valueless source
    type head(allocator_arg, alloc{&stats, head_id}, in_place, 1);
    head->next.emplace(allocator_arg_t{}, alloc{&stats, next_id}, in_place, 2);
    type sink(cuda::std::move(*head->next));
    head = cuda::std::as_const(*head->next);
    assert(head.valueless_after_move());
    assert(head.get_allocator().id == (Propagate::value ? next_id : head_id));
  }
  assert(stats.balanced());
}

TEST_FUNC void test()
{
  test_subobject<false_type>(1, 1);
  test_subobject<false_type>(1, 2);
  test_subobject<true_type>(1, 1);
  test_subobject<true_type>(1, 2);
}

int main(int, char**)
{
  test();
  return 0;
}
