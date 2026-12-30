//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___MEMORY_INDIRECT_H
#define _CUDA_STD___MEMORY_INDIRECT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__fwd/indirect.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__memory/allocator.h>
#include <cuda/std/__memory/allocator_arg_t.h>
#include <cuda/std/__memory/allocator_traits.h>
#include <cuda/std/__memory/compressed_pair.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_array.h>
#include <cuda/std/__type_traits/is_assignable.h>
#include <cuda/std/__type_traits/is_constructible.h>
#include <cuda/std/__type_traits/is_convertible.h>
#include <cuda/std/__type_traits/is_copy_assignable.h>
#include <cuda/std/__type_traits/is_copy_constructible.h>
#include <cuda/std/__type_traits/is_default_constructible.h>
#include <cuda/std/__type_traits/is_move_constructible.h>
#include <cuda/std/__type_traits/is_object.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/remove_cv.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__utility/declval.h>
#include <cuda/std/__utility/exception_guard.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/in_place.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/__utility/swap.h>
#include <cuda/std/initializer_list>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// The standard orders indirect with synth-three-way, which only needs operator<, but also handles unordered values such
// as NaN. Without operator<=> we use the matching operator of the owned type and only fall back to operator< without
// it.
namespace __indirect
{
template <class _Tp, class _Up, class = void>
inline constexpr bool __has_less = false;
template <class _Tp, class _Up>
inline constexpr bool __has_less<
  _Tp,
  _Up,
  enable_if_t<is_convertible_v<decltype(::cuda::std::declval<const _Tp&>() < ::cuda::std::declval<const _Up&>()), bool>>> =
  true;

template <class _Tp, class _Up, class = void>
inline constexpr bool __has_greater = false;
template <class _Tp, class _Up>
inline constexpr bool __has_greater<
  _Tp,
  _Up,
  enable_if_t<is_convertible_v<decltype(::cuda::std::declval<const _Tp&>() > ::cuda::std::declval<const _Up&>()), bool>>> =
  true;

template <class _Tp, class _Up, class = void>
inline constexpr bool __has_less_equal = false;
template <class _Tp, class _Up>
inline constexpr bool __has_less_equal<
  _Tp,
  _Up,
  enable_if_t<
    is_convertible_v<decltype(::cuda::std::declval<const _Tp&>() <= ::cuda::std::declval<const _Up&>()), bool>>> = true;

template <class _Tp, class _Up, class = void>
inline constexpr bool __has_greater_equal = false;
template <class _Tp, class _Up>
inline constexpr bool __has_greater_equal<
  _Tp,
  _Up,
  enable_if_t<
    is_convertible_v<decltype(::cuda::std::declval<const _Tp&>() >= ::cuda::std::declval<const _Up&>()), bool>>> = true;

template <class _Tp, class _Up>
inline constexpr bool __is_ordered_with = __has_less<_Tp, _Up> && __has_less<_Up, _Tp>;

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp, class _Up>
[[nodiscard]] _CCCL_API constexpr bool __less(const _Tp& __lhs, const _Up& __rhs)
{
  return static_cast<bool>(__lhs < __rhs);
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp, class _Up>
[[nodiscard]] _CCCL_API constexpr bool __greater(const _Tp& __lhs, const _Up& __rhs)
{
  if constexpr (__has_greater<_Tp, _Up>)
  {
    return static_cast<bool>(__lhs > __rhs);
  }
  else
  {
    return static_cast<bool>(__rhs < __lhs);
  }
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp, class _Up>
[[nodiscard]] _CCCL_API constexpr bool __less_equal(const _Tp& __lhs, const _Up& __rhs)
{
  if constexpr (__has_less_equal<_Tp, _Up>)
  {
    return static_cast<bool>(__lhs <= __rhs);
  }
  else
  {
    return !static_cast<bool>(__rhs < __lhs);
  }
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp, class _Up>
[[nodiscard]] _CCCL_API constexpr bool __greater_equal(const _Tp& __lhs, const _Up& __rhs)
{
  if constexpr (__has_greater_equal<_Tp, _Up>)
  {
    return static_cast<bool>(__lhs >= __rhs);
  }
  else
  {
    return !static_cast<bool>(__lhs < __rhs);
  }
}
} // namespace __indirect

//! @brief Owns a dynamically allocated object of type @c _Tp and gives it value semantics: copies are deep and @c const
//! propagates to the owned object.
//!
//! An @c indirect is valueless only after it has been moved from. Accessing the owned object of a valueless @c indirect
//! is undefined behavior.
//!
//! @note The owned object lives in memory obtained from @c _Allocator. With the default allocator, an @c indirect must
//! be created, accessed and destroyed in the same execution space, so one created on the host cannot be used in a
//! kernel.
//!
//! @tparam _Tp The type of the owned object, which may be incomplete when naming the specialization
//! @tparam _Allocator The allocator providing the storage for the owned object
template <class _Tp, class _Allocator>
class _CCCL_TYPE_VISIBILITY_DEFAULT indirect
{
  static_assert(is_object_v<_Tp>, "cuda::std::indirect<T> requires T to be an object type");
  static_assert(!is_array_v<_Tp>, "cuda::std::indirect<T> requires T not to be an array type");
  static_assert(is_same_v<_Tp, remove_cv_t<_Tp>>, "cuda::std::indirect<T> requires T not to be cv-qualified");
  static_assert(!is_same_v<_Tp, in_place_t> && !__is_cuda_std_inplace_type_v<_Tp>,
                "cuda::std::indirect<T> requires T not to be in_place_t or a specialization of in_place_type_t");

  using __alloc_traits _CCCL_NODEBUG = allocator_traits<_Allocator>;

  static_assert(is_same_v<_Tp, typename __alloc_traits::value_type>,
                "cuda::std::indirect<T, Allocator> requires the value_type of Allocator to be T");

public:
  using value_type     = _Tp;
  using allocator_type = _Allocator;
  using pointer        = typename __alloc_traits::pointer;
  using const_pointer  = typename __alloc_traits::const_pointer;

private:
  __compressed_pair<pointer, _Allocator> __data_;

  struct __deallocate_storage
  {
    _Allocator& __alloc_;
    pointer& __ptr_;

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_API _CCCL_CONSTEXPR_CXX20 void operator()() const noexcept
    {
      __alloc_traits::deallocate(__alloc_, __ptr_, 1);
    }
  };

  //! @brief Allocates storage with @c __alloc and constructs an object in it.
  _CCCL_EXEC_CHECK_DISABLE
  template <class... _Args>
  [[nodiscard]] _CCCL_API _CCCL_CONSTEXPR_CXX20 static pointer
  __allocate_and_construct(_Allocator& __alloc, _Args&&... __args)
  {
    pointer __ptr = __alloc_traits::allocate(__alloc, 1);
    auto __guard  = ::cuda::std::__make_exception_guard(__deallocate_storage{__alloc, __ptr});
    __alloc_traits::construct(__alloc, ::cuda::std::__to_raw_pointer(__ptr), ::cuda::std::forward<_Args>(__args)...);
    __guard.__complete();
    return __ptr;
  }

  //! @brief Gives up ownership of the owned object, leaving @c *this valueless.
  [[nodiscard]] _CCCL_API constexpr pointer __release_ptr() noexcept
  {
    pointer __ptr   = __data_.first();
    __data_.first() = nullptr;
    return __ptr;
  }

  //! @brief Returns whether storage allocated by @c __other can be deallocated by @c *this.
  _CCCL_EXEC_CHECK_DISABLE
  [[nodiscard]] _CCCL_API constexpr bool __has_equal_allocator([[maybe_unused]] const indirect& __other) const noexcept
  {
    if constexpr (__alloc_traits::is_always_equal::value)
    {
      return true;
    }
    else
    {
      return __data_.second() == __other.__data_.second();
    }
  }

  //! @brief Destroys the owned object, if there is one, and takes ownership of @c __ptr.
  _CCCL_API _CCCL_CONSTEXPR_CXX20 void __replace_owned(pointer __ptr) noexcept
  {
    __destroy_owned();
    __data_.first() = __ptr;
  }

  //! @brief Destroys the owned object, if there is one, leaving @c *this valueless.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 void __destroy_owned() noexcept
  {
    if (!valueless_after_move())
    {
      pointer __ptr = __release_ptr();
      __alloc_traits::destroy(__data_.second(), ::cuda::std::__to_raw_pointer(__ptr));
      __alloc_traits::deallocate(__data_.second(), __ptr, 1);
    }
  }

  //! @brief Copies the object owned by @c __other. Uses @c __alloc if this requires a new owned object.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 void __copy_assign_owned(const indirect& __other, _Allocator& __alloc)
  {
    if (__other.valueless_after_move())
    {
      __destroy_owned();
    }
    else if (!valueless_after_move() && __has_equal_allocator(__other))
    {
      **this = *__other;
    }
    else
    {
      __replace_owned(__allocate_and_construct(__alloc, *__other));
    }
  }

public:
  //! @brief Constructs the owned object with an empty argument list.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Alloc2 = _Allocator)
  _CCCL_REQUIRES(is_default_constructible_v<_Alloc2>)
  _CCCL_API _CCCL_CONSTEXPR_CXX20 explicit indirect()
      : __data_(__value_init_tag{}, __value_init_tag{})
  {
    static_assert(is_default_constructible_v<_Tp>, "indirect() requires T to be default constructible");
    __data_.first() = __allocate_and_construct(__data_.second());
  }

  //! @brief Constructs the owned object with an empty argument list, using the allocator @c __alloc.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 explicit indirect(allocator_arg_t, const _Allocator& __alloc)
      : __data_(__value_init_tag{}, __alloc)
  {
    static_assert(is_default_constructible_v<_Tp>,
                  "indirect(allocator_arg_t, const Allocator&) requires T to be default constructible");
    __data_.first() = __allocate_and_construct(__data_.second());
  }

  //! @brief Copies the object owned by @c __other. The result is valueless if @c __other is valueless.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 indirect(const indirect& __other)
      : __data_(__value_init_tag{}, __alloc_traits::select_on_container_copy_construction(__other.__data_.second()))
  {
    static_assert(is_copy_constructible_v<_Tp>, "indirect(const indirect&) requires T to be copy constructible");
    if (!__other.valueless_after_move())
    {
      __data_.first() = __allocate_and_construct(__data_.second(), *__other);
    }
  }

  //! @brief Copies the object owned by @c __other, using the allocator @c __alloc. The result is valueless if @c
  //! __other is valueless.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 indirect(allocator_arg_t, const _Allocator& __alloc, const indirect& __other)
      : __data_(__value_init_tag{}, __alloc)
  {
    static_assert(is_copy_constructible_v<_Tp>,
                  "indirect(allocator_arg_t, const Allocator&, const indirect&) requires T to be copy constructible");
    if (!__other.valueless_after_move())
    {
      __data_.first() = __allocate_and_construct(__data_.second(), *__other);
    }
  }

  //! @brief Takes ownership of the object owned by @c __other, leaving @c __other valueless.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API constexpr indirect(indirect&& __other) noexcept
      : __data_(__other.__release_ptr(), ::cuda::std::move(__other.__data_.second()))
  {}

  //! @brief Uses the allocator @c __alloc and takes ownership of the object owned by @c __other if the allocators are
  //! equal. Otherwise move constructs a new owned object. Leaves @c __other valueless.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 indirect(allocator_arg_t, const _Allocator& __alloc, indirect&& __other) noexcept(
    __alloc_traits::is_always_equal::value)
      : __data_(__value_init_tag{}, __alloc)
  {
    if constexpr (__alloc_traits::is_always_equal::value)
    {
      __data_.first() = __other.__release_ptr();
    }
    else
    {
      static_assert(sizeof(_Tp) != 0, // NOLINT(bugprone-sizeof-expression)
                    "indirect(allocator_arg_t, const Allocator&, indirect&&) requires T to be complete");
      if (__other.valueless_after_move())
      {
        return;
      }
      if (__has_equal_allocator(__other))
      {
        __data_.first() = __other.__release_ptr();
      }
      else
      {
        __data_.first() = __allocate_and_construct(__data_.second(), *::cuda::std::move(__other));
        __other.__destroy_owned();
      }
    }
  }

  // The first constraint must come first, so that copying an indirect of an incomplete type does not check whether that
  // type is constructible.
  // NOLINTBEGIN(bugprone-forwarding-reference-overload)
  //! @brief Constructs the owned object from @c __u.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES((!is_same_v<remove_cvref_t<_Up>, indirect>) _CCCL_AND(!is_same_v<remove_cvref_t<_Up>, in_place_t>)
                   _CCCL_AND is_constructible_v<_Tp, _Up> _CCCL_AND is_default_constructible_v<_Allocator>)
  _CCCL_API _CCCL_CONSTEXPR_CXX20 explicit indirect(_Up&& __u)
      : __data_(__value_init_tag{}, __value_init_tag{})
  {
    __data_.first() = __allocate_and_construct(__data_.second(), ::cuda::std::forward<_Up>(__u));
  }
  // NOLINTEND(bugprone-forwarding-reference-overload)

  //! @brief Constructs the owned object from @c __u, using the allocator @c __alloc.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES((!is_same_v<remove_cvref_t<_Up>, indirect>) _CCCL_AND(!is_same_v<remove_cvref_t<_Up>, in_place_t>)
                   _CCCL_AND is_constructible_v<_Tp, _Up>)
  _CCCL_API _CCCL_CONSTEXPR_CXX20 explicit indirect(allocator_arg_t, const _Allocator& __alloc, _Up&& __u)
      : __data_(__value_init_tag{}, __alloc)
  {
    __data_.first() = __allocate_and_construct(__data_.second(), ::cuda::std::forward<_Up>(__u));
  }

  //! @brief Constructs the owned object from @c __args.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class... _Args)
  _CCCL_REQUIRES(is_constructible_v<_Tp, _Args...> _CCCL_AND is_default_constructible_v<_Allocator>)
  _CCCL_API _CCCL_CONSTEXPR_CXX20 explicit indirect(in_place_t, _Args&&... __args)
      : __data_(__value_init_tag{}, __value_init_tag{})
  {
    __data_.first() = __allocate_and_construct(__data_.second(), ::cuda::std::forward<_Args>(__args)...);
  }

  //! @brief Constructs the owned object from @c __args, using the allocator @c __alloc.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class... _Args)
  _CCCL_REQUIRES(is_constructible_v<_Tp, _Args...>)
  _CCCL_API
  _CCCL_CONSTEXPR_CXX20 explicit indirect(allocator_arg_t, const _Allocator& __alloc, in_place_t, _Args&&... __args)
      : __data_(__value_init_tag{}, __alloc)
  {
    __data_.first() = __allocate_and_construct(__data_.second(), ::cuda::std::forward<_Args>(__args)...);
  }

  //! @brief Constructs the owned object from @c __il and @c __args.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Ip, class... _Args)
  _CCCL_REQUIRES(
    is_constructible_v<_Tp, initializer_list<_Ip>&, _Args...> _CCCL_AND is_default_constructible_v<_Allocator>)
  _CCCL_API _CCCL_CONSTEXPR_CXX20 explicit indirect(in_place_t, initializer_list<_Ip> __il, _Args&&... __args)
      : __data_(__value_init_tag{}, __value_init_tag{})
  {
    __data_.first() = __allocate_and_construct(__data_.second(), __il, ::cuda::std::forward<_Args>(__args)...);
  }

  //! @brief Constructs the owned object from @c __il and @c __args, using the allocator @c __alloc.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Ip, class... _Args)
  _CCCL_REQUIRES(is_constructible_v<_Tp, initializer_list<_Ip>&, _Args...>)
  _CCCL_API _CCCL_CONSTEXPR_CXX20 explicit indirect(
    allocator_arg_t, const _Allocator& __alloc, in_place_t, initializer_list<_Ip> __il, _Args&&... __args)
      : __data_(__value_init_tag{}, __alloc)
  {
    __data_.first() = __allocate_and_construct(__data_.second(), __il, ::cuda::std::forward<_Args>(__args)...);
  }

  //! @brief Destroys the owned object, if there is one, and deallocates its storage.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 ~indirect()
  {
    static_assert(sizeof(_Tp) != 0, "~indirect() requires T to be complete"); // NOLINT(bugprone-sizeof-expression)
    __destroy_owned();
  }

  // __other may be a subobject of the object owned by *this, e.g. when removing the head of a linked list. The
  // assignment operators must therefore not access __other after modifying or destroying the previously owned object.
  // Copy assignment may have to assign to the owned object. Whether that supports a subobject as the source depends on
  // the assignment operator of _Tp.

  //! @brief Copies the object owned by @c __other. Assigns to the owned object if there is one and the allocators are
  //! equal, otherwise constructs a new owned object. Leaves @c *this valueless if @c __other is valueless.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 indirect& operator=(const indirect& __other)
  {
    static_assert(is_copy_assignable_v<_Tp>, "operator=(const indirect&) requires T to be copy assignable");
    static_assert(is_copy_constructible_v<_Tp>, "operator=(const indirect&) requires T to be copy constructible");
    if (this == ::cuda::std::addressof(__other))
    {
      return *this;
    }

    if constexpr (__alloc_traits::propagate_on_container_copy_assignment::value)
    {
      _Allocator __alloc(__other.__data_.second());
      __copy_assign_owned(__other, __alloc);
      __data_.second() = __alloc;
    }
    else
    {
      __copy_assign_owned(__other, __data_.second());
    }
    return *this;
  }

  //! @brief Takes ownership of the object owned by @c __other if the allocator propagates or the allocators are equal.
  //! Otherwise move constructs a new owned object. Leaves @c __other valueless, unless it is @c *this.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 indirect& operator=(indirect&& __other) noexcept(
    __alloc_traits::propagate_on_container_move_assignment::value || __alloc_traits::is_always_equal::value)
  {
    if (this == ::cuda::std::addressof(__other))
    {
      return *this;
    }

    if constexpr (__alloc_traits::propagate_on_container_move_assignment::value)
    {
      _Allocator __alloc(__other.__data_.second());
      __replace_owned(__other.__release_ptr());
      __data_.second() = ::cuda::std::move(__alloc);
    }
    else if constexpr (__alloc_traits::is_always_equal::value)
    {
      __replace_owned(__other.__release_ptr());
    }
    else
    {
      static_assert(is_move_constructible_v<_Tp>, "operator=(indirect&&) requires T to be move constructible");
      if (__other.valueless_after_move() || __has_equal_allocator(__other))
      {
        __replace_owned(__other.__release_ptr());
      }
      else
      {
        pointer __ptr = __allocate_and_construct(__data_.second(), *::cuda::std::move(__other));
        __other.__destroy_owned();
        __replace_owned(__ptr);
      }
    }
    return *this;
  }

  //! @brief Assigns @c __u to the owned object, or constructs the owned object from @c __u if @c *this is valueless.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES((!is_same_v<remove_cvref_t<_Up>, indirect>)
                   _CCCL_AND is_constructible_v<_Tp, _Up> _CCCL_AND is_assignable_v<_Tp&, _Up>)
  _CCCL_API _CCCL_CONSTEXPR_CXX20 indirect& operator=(_Up&& __u)
  {
    if (valueless_after_move())
    {
      __data_.first() = __allocate_and_construct(__data_.second(), ::cuda::std::forward<_Up>(__u));
    }
    else
    {
      **this = ::cuda::std::forward<_Up>(__u);
    }
    return *this;
  }

  //! @brief Exchanges the owned objects without accessing them. Also exchanges the allocators if they propagate on
  //! swap.
  //! @pre The allocators are equal or propagate on swap
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API constexpr void swap(indirect& __other) noexcept(
    __alloc_traits::propagate_on_container_swap::value || __alloc_traits::is_always_equal::value)
  {
    if constexpr (__alloc_traits::propagate_on_container_swap::value)
    {
      using ::cuda::std::swap;
      swap(__data_.second(), __other.__data_.second());
    }
    else
    {
      _CCCL_ASSERT(__has_equal_allocator(__other), "indirect::swap called with unequal allocators");
    }
    pointer __ptr           = __data_.first();
    __data_.first()         = __other.__data_.first();
    __other.__data_.first() = __ptr;
  }

  //! @brief Equivalent to @c __lhs.swap(__rhs).
  _CCCL_API friend constexpr void swap(indirect& __lhs, indirect& __rhs) noexcept(noexcept(__lhs.swap(__rhs)))
  {
    __lhs.swap(__rhs);
  }

  //! @brief Accesses the owned object.
  //! @pre @c *this is not valueless
  [[nodiscard]] _CCCL_API constexpr const _Tp& operator*() const& noexcept
  {
    _CCCL_ASSERT(!valueless_after_move(), "indirect operator* called on a valueless object");
    return *__data_.first();
  }

  //! @copydoc operator*
  [[nodiscard]] _CCCL_API constexpr _Tp& operator*() & noexcept
  {
    _CCCL_ASSERT(!valueless_after_move(), "indirect operator* called on a valueless object");
    return *__data_.first();
  }

  //! @copydoc operator*
  [[nodiscard]] _CCCL_API constexpr const _Tp&& operator*() const&& noexcept
  {
    _CCCL_ASSERT(!valueless_after_move(), "indirect operator* called on a valueless object");
    return ::cuda::std::move(static_cast<const _Tp&>(*__data_.first()));
  }

  //! @copydoc operator*
  [[nodiscard]] _CCCL_API constexpr _Tp&& operator*() && noexcept
  {
    _CCCL_ASSERT(!valueless_after_move(), "indirect operator* called on a valueless object");
    return ::cuda::std::move(*__data_.first());
  }

  //! @brief Returns a pointer to the owned object.
  //! @pre @c *this is not valueless
  [[nodiscard]] _CCCL_API constexpr const_pointer operator->() const noexcept
  {
    _CCCL_ASSERT(!valueless_after_move(), "indirect operator-> called on a valueless object");
    return __data_.first();
  }

  //! @copydoc operator->
  [[nodiscard]] _CCCL_API constexpr pointer operator->() noexcept
  {
    _CCCL_ASSERT(!valueless_after_move(), "indirect operator-> called on a valueless object");
    return __data_.first();
  }

  //! @brief Returns whether @c *this has no owned object, which is only possible after it has been moved from.
  [[nodiscard]] _CCCL_API constexpr bool valueless_after_move() const noexcept
  {
    return __data_.first() == nullptr;
  }

  //! @brief Returns a copy of the stored allocator.
  _CCCL_EXEC_CHECK_DISABLE
  [[nodiscard]] _CCCL_API constexpr allocator_type get_allocator() const noexcept
  {
    return __data_.second();
  }

  // C++20 synthesizes operator!= and the comparisons with reversed operands from operator==. Not declaring them avoids
  // ambiguities with the comparison operators of other wrapper types.

  //! @brief Compares the owned objects. Two valueless objects are equal.
  _CCCL_EXEC_CHECK_DISABLE
  template <class _Up, class _Allocator2>
  [[nodiscard]] _CCCL_API friend constexpr bool
  operator==(const indirect& __lhs, const indirect<_Up, _Allocator2>& __rhs) noexcept(
    noexcept(static_cast<bool>(::cuda::std::declval<const _Tp&>() == ::cuda::std::declval<const _Up&>())))
  {
    if (__lhs.valueless_after_move() || __rhs.valueless_after_move())
    {
      return __lhs.valueless_after_move() == __rhs.valueless_after_move();
    }
    return static_cast<bool>(*__lhs == *__rhs);
  }

  //! @brief Compares the owned object with @c __rhs. A valueless @c indirect is not equal to any value.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up)
  _CCCL_REQUIRES((!__is_cuda_std_indirect_v<_Up>) )
  [[nodiscard]] _CCCL_API friend constexpr bool operator==(const indirect& __lhs, const _Up& __rhs) noexcept(
    noexcept(static_cast<bool>(::cuda::std::declval<const _Tp&>() == __rhs)))
  {
    return !__lhs.valueless_after_move() && static_cast<bool>(*__lhs == __rhs);
  }

#if _CCCL_STD_VER <= 2017
  _CCCL_EXEC_CHECK_DISABLE
  template <class _Up, class _Allocator2>
  [[nodiscard]] _CCCL_API friend constexpr bool
  operator!=(const indirect& __lhs, const indirect<_Up, _Allocator2>& __rhs) noexcept(noexcept(__lhs == __rhs))
  {
    return !(__lhs == __rhs);
  }

  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up)
  _CCCL_REQUIRES((!__is_cuda_std_indirect_v<_Up>) )
  [[nodiscard]] _CCCL_API friend constexpr bool
  operator==(const _Up& __lhs, const indirect& __rhs) noexcept(noexcept(__rhs == __lhs))
  {
    return __rhs == __lhs;
  }

  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up)
  _CCCL_REQUIRES((!__is_cuda_std_indirect_v<_Up>) )
  [[nodiscard]] _CCCL_API friend constexpr bool
  operator!=(const indirect& __lhs, const _Up& __rhs) noexcept(noexcept(__lhs == __rhs))
  {
    return !(__lhs == __rhs);
  }

  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up)
  _CCCL_REQUIRES((!__is_cuda_std_indirect_v<_Up>) )
  [[nodiscard]] _CCCL_API friend constexpr bool
  operator!=(const _Up& __lhs, const indirect& __rhs) noexcept(noexcept(__rhs == __lhs))
  {
    return !(__rhs == __lhs);
  }
#endif // _CCCL_STD_VER <= 2017

  //! @brief Compares the owned objects. A valueless @c indirect is less than any other.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up, class _Allocator2)
  _CCCL_REQUIRES(__indirect::__is_ordered_with<_Tp, _Up>)
  [[nodiscard]] _CCCL_API friend constexpr bool operator<(const indirect& __lhs, const indirect<_Up, _Allocator2>& __rhs)
  {
    if (__lhs.valueless_after_move() || __rhs.valueless_after_move())
    {
      return __lhs.valueless_after_move() && !__rhs.valueless_after_move();
    }
    return ::cuda::std::__indirect::__less(*__lhs, *__rhs);
  }

  //! @brief Compares the owned objects. A valueless @c indirect is less than any other.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up, class _Allocator2)
  _CCCL_REQUIRES(__indirect::__is_ordered_with<_Tp, _Up>)
  [[nodiscard]] _CCCL_API friend constexpr bool operator>(const indirect& __lhs, const indirect<_Up, _Allocator2>& __rhs)
  {
    if (__lhs.valueless_after_move() || __rhs.valueless_after_move())
    {
      return !__lhs.valueless_after_move() && __rhs.valueless_after_move();
    }
    return ::cuda::std::__indirect::__greater(*__lhs, *__rhs);
  }

  //! @brief Compares the owned objects. A valueless @c indirect is less than any other.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up, class _Allocator2)
  _CCCL_REQUIRES(__indirect::__is_ordered_with<_Tp, _Up>)
  [[nodiscard]] _CCCL_API friend constexpr bool
  operator<=(const indirect& __lhs, const indirect<_Up, _Allocator2>& __rhs)
  {
    if (__lhs.valueless_after_move() || __rhs.valueless_after_move())
    {
      return __lhs.valueless_after_move() || !__rhs.valueless_after_move();
    }
    return ::cuda::std::__indirect::__less_equal(*__lhs, *__rhs);
  }

  //! @brief Compares the owned objects. A valueless @c indirect is less than any other.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up, class _Allocator2)
  _CCCL_REQUIRES(__indirect::__is_ordered_with<_Tp, _Up>)
  [[nodiscard]] _CCCL_API friend constexpr bool
  operator>=(const indirect& __lhs, const indirect<_Up, _Allocator2>& __rhs)
  {
    if (__lhs.valueless_after_move() || __rhs.valueless_after_move())
    {
      return !__lhs.valueless_after_move() || __rhs.valueless_after_move();
    }
    return ::cuda::std::__indirect::__greater_equal(*__lhs, *__rhs);
  }
};

// These are not hidden friends, because a friend is also considered for types that only name an indirect in their
// template arguments, such as iterators. Checking the constraint would then repeat the same comparison and depend on
// itself. Deducing the indirect operand discards such types before the constraint is checked.

//! @brief Compares the owned object with @c __rhs. A valueless @c indirect is less than any value.
_CCCL_EXEC_CHECK_DISABLE
_CCCL_TEMPLATE(class _Tp, class _Allocator, class _Up)
_CCCL_REQUIRES((!__is_cuda_std_indirect_v<_Up>) _CCCL_AND __indirect::__is_ordered_with<_Tp, _Up>)
[[nodiscard]] _CCCL_API constexpr bool operator<(const indirect<_Tp, _Allocator>& __lhs, const _Up& __rhs)
{
  return __lhs.valueless_after_move() || ::cuda::std::__indirect::__less(*__lhs, __rhs);
}

//! @brief Compares @c __lhs with the owned object. A valueless @c indirect is less than any value.
_CCCL_EXEC_CHECK_DISABLE
_CCCL_TEMPLATE(class _Tp, class _Allocator, class _Up)
_CCCL_REQUIRES((!__is_cuda_std_indirect_v<_Up>) _CCCL_AND __indirect::__is_ordered_with<_Tp, _Up>)
[[nodiscard]] _CCCL_API constexpr bool operator>(const _Up& __lhs, const indirect<_Tp, _Allocator>& __rhs)
{
  return __rhs < __lhs;
}

//! @brief Compares the owned object with @c __rhs. A valueless @c indirect is less than any value.
_CCCL_EXEC_CHECK_DISABLE
_CCCL_TEMPLATE(class _Tp, class _Allocator, class _Up)
_CCCL_REQUIRES((!__is_cuda_std_indirect_v<_Up>) _CCCL_AND __indirect::__is_ordered_with<_Tp, _Up>)
[[nodiscard]] _CCCL_API constexpr bool operator>(const indirect<_Tp, _Allocator>& __lhs, const _Up& __rhs)
{
  return !__lhs.valueless_after_move() && ::cuda::std::__indirect::__greater(*__lhs, __rhs);
}

//! @brief Compares @c __lhs with the owned object. A valueless @c indirect is less than any value.
_CCCL_EXEC_CHECK_DISABLE
_CCCL_TEMPLATE(class _Tp, class _Allocator, class _Up)
_CCCL_REQUIRES((!__is_cuda_std_indirect_v<_Up>) _CCCL_AND __indirect::__is_ordered_with<_Tp, _Up>)
[[nodiscard]] _CCCL_API constexpr bool operator<(const _Up& __lhs, const indirect<_Tp, _Allocator>& __rhs)
{
  return __rhs > __lhs;
}

//! @brief Compares the owned object with @c __rhs. A valueless @c indirect is less than any value.
_CCCL_EXEC_CHECK_DISABLE
_CCCL_TEMPLATE(class _Tp, class _Allocator, class _Up)
_CCCL_REQUIRES((!__is_cuda_std_indirect_v<_Up>) _CCCL_AND __indirect::__is_ordered_with<_Tp, _Up>)
[[nodiscard]] _CCCL_API constexpr bool operator<=(const indirect<_Tp, _Allocator>& __lhs, const _Up& __rhs)
{
  return __lhs.valueless_after_move() || ::cuda::std::__indirect::__less_equal(*__lhs, __rhs);
}

//! @brief Compares @c __lhs with the owned object. A valueless @c indirect is less than any value.
_CCCL_EXEC_CHECK_DISABLE
_CCCL_TEMPLATE(class _Tp, class _Allocator, class _Up)
_CCCL_REQUIRES((!__is_cuda_std_indirect_v<_Up>) _CCCL_AND __indirect::__is_ordered_with<_Tp, _Up>)
[[nodiscard]] _CCCL_API constexpr bool operator>=(const _Up& __lhs, const indirect<_Tp, _Allocator>& __rhs)
{
  return __rhs <= __lhs;
}

//! @brief Compares the owned object with @c __rhs. A valueless @c indirect is less than any value.
_CCCL_EXEC_CHECK_DISABLE
_CCCL_TEMPLATE(class _Tp, class _Allocator, class _Up)
_CCCL_REQUIRES((!__is_cuda_std_indirect_v<_Up>) _CCCL_AND __indirect::__is_ordered_with<_Tp, _Up>)
[[nodiscard]] _CCCL_API constexpr bool operator>=(const indirect<_Tp, _Allocator>& __lhs, const _Up& __rhs)
{
  return !__lhs.valueless_after_move() && ::cuda::std::__indirect::__greater_equal(*__lhs, __rhs);
}

//! @brief Compares @c __lhs with the owned object. A valueless @c indirect is less than any value.
_CCCL_EXEC_CHECK_DISABLE
_CCCL_TEMPLATE(class _Tp, class _Allocator, class _Up)
_CCCL_REQUIRES((!__is_cuda_std_indirect_v<_Up>) _CCCL_AND __indirect::__is_ordered_with<_Tp, _Up>)
[[nodiscard]] _CCCL_API constexpr bool operator<=(const _Up& __lhs, const indirect<_Tp, _Allocator>& __rhs)
{
  return __rhs >= __lhs;
}

template <class _Value>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES indirect(_Value) -> indirect<_Value>;

template <class _Allocator, class _Value>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES indirect(allocator_arg_t, _Allocator, _Value)
  -> indirect<_Value, typename allocator_traits<_Allocator>::template rebind_alloc<_Value>>;

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___MEMORY_INDIRECT_H
