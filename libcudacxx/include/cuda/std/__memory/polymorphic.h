//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___MEMORY_POLYMORPHIC_H
#define _CUDA_STD___MEMORY_POLYMORPHIC_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__concepts/derived_from.h>
#include <cuda/std/__fwd/polymorphic.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__memory/allocator.h>
#include <cuda/std/__memory/allocator_arg_t.h>
#include <cuda/std/__memory/allocator_traits.h>
#include <cuda/std/__memory/compressed_pair.h>
#include <cuda/std/__memory/construct_at.h>
#include <cuda/std/__memory/pointer_traits.h>
#include <cuda/std/__type_traits/is_array.h>
#include <cuda/std/__type_traits/is_constructible.h>
#include <cuda/std/__type_traits/is_copy_constructible.h>
#include <cuda/std/__type_traits/is_default_constructible.h>
#include <cuda/std/__type_traits/is_object.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/remove_cv.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__utility/exception_guard.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/in_place.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/__utility/swap.h>
#include <cuda/std/initializer_list>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

//! @brief Owns a dynamically allocated object of type @c _Tp or of a type publicly derived from it, and gives it value
//! semantics: copies are deep and preserve the type of the owned object, and @c const propagates to the owned object.
//!
//! @c _Tp does not need a virtual destructor. A @c polymorphic is valueless only after it has been moved from.
//! Accessing the owned object of a valueless @c polymorphic is undefined behavior.
//!
//! @note The owned object lives in memory obtained from @c _Allocator, and is copied and destroyed through virtual
//! functions. A @c polymorphic must therefore be created, accessed and destroyed in the same execution space with any
//! allocator, so one created on the host cannot be used in a kernel.
//!
//! @tparam _Tp The type through which the owned object is accessed, which may be incomplete when naming the
//! specialization
//! @tparam _Allocator The allocator providing the storage for the owned object
template <class _Tp, class _Allocator>
class _CCCL_TYPE_VISIBILITY_DEFAULT polymorphic
{
  static_assert(is_object_v<_Tp>, "cuda::std::polymorphic<T> requires T to be an object type");
  static_assert(!is_array_v<_Tp>, "cuda::std::polymorphic<T> requires T not to be an array type");
  static_assert(is_same_v<_Tp, remove_cv_t<_Tp>>, "cuda::std::polymorphic<T> requires T not to be cv-qualified");
  static_assert(!is_same_v<_Tp, in_place_t> && !__is_cuda_std_inplace_type_v<_Tp>,
                "cuda::std::polymorphic<T> requires T not to be in_place_t or a specialization of in_place_type_t");

  using __alloc_traits _CCCL_NODEBUG = allocator_traits<_Allocator>;

  static_assert(is_same_v<_Tp, typename __alloc_traits::value_type>,
                "cuda::std::polymorphic<T, Allocator> requires the value_type of Allocator to be T");

public:
  using value_type     = _Tp;
  using allocator_type = _Allocator;
  using pointer        = typename __alloc_traits::pointer;
  using const_pointer  = typename __alloc_traits::const_pointer;

private:
  struct __control_block;

  //! @brief Refers to the owned object and to the control block that contains it. Both are null if there is no object.
  //!
  //! The offset of the object in the control block depends on the type of the owned object, e.g. because of alignment
  //! or multiple inheritance. The object pointer could be stored in the control block instead, but then every access
  //! would need another load.
  struct __handle
  {
    __control_block* __block_ = nullptr;
    _Tp* __object_            = nullptr;
  };

  //! @brief Contains the owned object and provides the operations that depend on its type.
  struct __control_block
  {
    //! @brief Copies the owned object into a new control block allocated with @c __alloc.
    [[nodiscard]] _CCCL_API _CCCL_CONSTEXPR_CXX20 virtual __handle __copy(_Allocator& __alloc) const = 0;

    //! @brief Moves the owned object into a new control block allocated with @c __alloc.
    //! @pre @c _Allocator is not always equal
    [[nodiscard]] _CCCL_API _CCCL_CONSTEXPR_CXX20 virtual __handle __move(_Allocator& __alloc) = 0;

    //! @brief Destroys the owned object and deallocates the control block with @c __alloc.
    _CCCL_API _CCCL_CONSTEXPR_CXX20 virtual void __destroy(_Allocator& __alloc) noexcept = 0;

  protected:
    // Control blocks are only destroyed through __destroy
    _CCCL_HIDE_FROM_ABI ~__control_block() = default;
  };

  template <class _Up>
  struct __typed_control_block final : __control_block
  {
    using __block_traits _CCCL_NODEBUG = typename __alloc_traits::template rebind_traits<__typed_control_block>;
    using __block_alloc _CCCL_NODEBUG  = typename __block_traits::allocator_type;
    using __block_ptr _CCCL_NODEBUG    = typename __block_traits::pointer;

    // The allocator constructs and destroys the owned object. This must not be done with _Allocator itself, because an
    // allocator may provide destroy(value_type*), which would destroy only the _Tp subobject. __block_alloc is used
    // instead, so that a single rebound copy of the allocator is enough.
    union
    {
      _Up __value_;
    };

    _CCCL_API _CCCL_CONSTEXPR_CXX20 __typed_control_block() noexcept {}
    _CCCL_API _CCCL_CONSTEXPR_CXX20 ~__typed_control_block() {}

    struct __deallocate_block
    {
      __block_alloc& __alloc_;
      __block_ptr& __ptr_;

      _CCCL_EXEC_CHECK_DISABLE
      _CCCL_API _CCCL_CONSTEXPR_CXX20 void operator()() const noexcept
      {
        __block_traits::deallocate(__alloc_, __ptr_, 1);
      }
    };

    //! @brief Allocates a control block with @c __alloc and constructs the owned object in it.
    _CCCL_EXEC_CHECK_DISABLE
    template <class... _Args>
    [[nodiscard]] _CCCL_API _CCCL_CONSTEXPR_CXX20 static __handle __make(_Allocator& __alloc, _Args&&... __args)
    {
      __block_alloc __rebound(__alloc);
      __block_ptr __ptr              = __block_traits::allocate(__rebound, 1);
      auto __guard                   = ::cuda::std::__make_exception_guard(__deallocate_block{__rebound, __ptr});
      __typed_control_block* __block = ::cuda::std::__construct_at(::cuda::std::__to_raw_pointer(__ptr));
      __block_traits::construct(
        __rebound, ::cuda::std::addressof(__block->__value_), ::cuda::std::forward<_Args>(__args)...);
      __guard.__complete();
      return __handle{__block, ::cuda::std::addressof(__block->__value_)};
    }

    _CCCL_EXEC_CHECK_DISABLE
    [[nodiscard]] _CCCL_API _CCCL_CONSTEXPR_CXX20 __handle __copy(_Allocator& __alloc) const override
    {
      return __make(__alloc, __value_);
    }

    _CCCL_EXEC_CHECK_DISABLE
    [[nodiscard]] _CCCL_API _CCCL_CONSTEXPR_CXX20 __handle __move(_Allocator& __alloc) override
    {
      // Being virtual, this function is always instantiated. Do not generate code for allocators that never need it.
      if constexpr (__alloc_traits::is_always_equal::value)
      {
        _CCCL_UNREACHABLE();
      }
      else
      {
        return __make(__alloc, ::cuda::std::move(__value_));
      }
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_API _CCCL_CONSTEXPR_CXX20 void __destroy(_Allocator& __alloc) noexcept override
    {
      __block_alloc __rebound(__alloc);
      __block_ptr __ptr = pointer_traits<__block_ptr>::pointer_to(*this);
      __block_traits::destroy(__rebound, ::cuda::std::addressof(__value_));
      ::cuda::std::__destroy_at(this);
      __block_traits::deallocate(__rebound, __ptr, 1);
    }
  };

  __compressed_pair<__handle, _Allocator> __data_;

  //! @brief Constructs an owned object of type @c _Up from @c __args.
  template <class _Up, class... _Args>
  _CCCL_API _CCCL_CONSTEXPR_CXX20 void __construct_owned(_Args&&... __args)
  {
    __data_.first() = __typed_control_block<_Up>::__make(__data_.second(), ::cuda::std::forward<_Args>(__args)...);
  }

  //! @brief Copies the owned object, if there is one, into a new control block allocated with @c __alloc.
  [[nodiscard]] _CCCL_API _CCCL_CONSTEXPR_CXX20 __handle __copy_owned(_Allocator& __alloc) const
  {
    return valueless_after_move() ? __handle{} : __data_.first().__block_->__copy(__alloc);
  }

  //! @brief Gives up ownership of the owned object, leaving @c *this valueless.
  [[nodiscard]] _CCCL_API constexpr __handle __release_handle() noexcept
  {
    const __handle __owned = __data_.first();
    __data_.first()        = __handle{};
    return __owned;
  }

  //! @brief Returns whether storage allocated by @c __other can be deallocated by @c *this.
  _CCCL_EXEC_CHECK_DISABLE
  [[nodiscard]] _CCCL_API constexpr bool
  __has_equal_allocator([[maybe_unused]] const polymorphic& __other) const noexcept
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

  //! @brief Destroys the owned object, if there is one, leaving @c *this valueless.
  _CCCL_API _CCCL_CONSTEXPR_CXX20 void __destroy_owned() noexcept
  {
    if (!valueless_after_move())
    {
      __release_handle().__block_->__destroy(__data_.second());
    }
  }

  //! @brief Destroys the owned object, if there is one, and takes ownership of @c __owned.
  _CCCL_API _CCCL_CONSTEXPR_CXX20 void __replace_owned(__handle __owned) noexcept
  {
    __destroy_owned();
    __data_.first() = __owned;
  }

  template <class _Up, class... _Args>
  static constexpr bool __can_own =
    derived_from<_Up, _Tp> && is_constructible_v<_Up, _Args...> && is_copy_constructible_v<_Up>;

public:
  //! @brief Constructs an owned object of type @c _Tp with an empty argument list.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Alloc2 = _Allocator)
  _CCCL_REQUIRES(is_default_constructible_v<_Alloc2>)
  _CCCL_API _CCCL_CONSTEXPR_CXX20 explicit polymorphic()
      : __data_(__value_init_tag{}, __value_init_tag{})
  {
    static_assert(is_default_constructible_v<_Tp>, "polymorphic() requires T to be default constructible");
    static_assert(is_copy_constructible_v<_Tp>, "polymorphic() requires T to be copy constructible");
    __construct_owned<_Tp>();
  }

  //! @brief Constructs an owned object of type @c _Tp with an empty argument list, using the allocator @c __alloc.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 explicit polymorphic(allocator_arg_t, const _Allocator& __alloc)
      : __data_(__value_init_tag{}, __alloc)
  {
    static_assert(is_default_constructible_v<_Tp>,
                  "polymorphic(allocator_arg_t, const Allocator&) requires T to be default constructible");
    static_assert(is_copy_constructible_v<_Tp>,
                  "polymorphic(allocator_arg_t, const Allocator&) requires T to be copy constructible");
    __construct_owned<_Tp>();
  }

  //! @brief Copies the object owned by @c __other, preserving its type. The result is valueless if @c __other is
  //! valueless.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 polymorphic(const polymorphic& __other)
      : __data_(__value_init_tag{}, __alloc_traits::select_on_container_copy_construction(__other.__data_.second()))
  {
    __data_.first() = __other.__copy_owned(__data_.second());
  }

  //! @brief Copies the object owned by @c __other, preserving its type and using the allocator @c __alloc. The result
  //! is valueless if @c __other is valueless.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 polymorphic(allocator_arg_t, const _Allocator& __alloc, const polymorphic& __other)
      : __data_(__value_init_tag{}, __alloc)
  {
    __data_.first() = __other.__copy_owned(__data_.second());
  }

  //! @brief Takes ownership of the object owned by @c __other, leaving @c __other valueless.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API constexpr polymorphic(polymorphic&& __other) noexcept
      : __data_(__other.__release_handle(), ::cuda::std::move(__other.__data_.second()))
  {}

  //! @brief Uses the allocator @c __alloc and takes ownership of the object owned by @c __other if the allocators are
  //! equal. Otherwise move constructs a new owned object of the same type. Leaves @c __other valueless.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 polymorphic(
    allocator_arg_t, const _Allocator& __alloc, polymorphic&& __other) noexcept(__alloc_traits::is_always_equal::value)
      : __data_(__value_init_tag{}, __alloc)
  {
    if (__other.valueless_after_move() || __has_equal_allocator(__other))
    {
      __data_.first() = __other.__release_handle();
    }
    else
    {
      __data_.first() = __other.__data_.first().__block_->__move(__data_.second());
      __other.__destroy_owned();
    }
  }

  // The first constraint must come first, so that copying a polymorphic of an incomplete type does not check whether
  // that type is constructible. NOLINTBEGIN(bugprone-forwarding-reference-overload)
  //! @brief Constructs an owned object of the type of @c __u from @c __u.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(
    (!is_same_v<remove_cvref_t<_Up>, polymorphic>) _CCCL_AND(!__is_cuda_std_inplace_type_v<remove_cvref_t<_Up>>)
      _CCCL_AND __can_own<remove_cvref_t<_Up>, _Up> _CCCL_AND is_default_constructible_v<_Allocator>)
  _CCCL_API _CCCL_CONSTEXPR_CXX20 explicit polymorphic(_Up&& __u)
      : __data_(__value_init_tag{}, __value_init_tag{})
  {
    __construct_owned<remove_cvref_t<_Up>>(::cuda::std::forward<_Up>(__u));
  }
  // NOLINTEND(bugprone-forwarding-reference-overload)

  //! @brief Constructs an owned object of the type of @c __u from @c __u, using the allocator @c __alloc.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES((!is_same_v<remove_cvref_t<_Up>, polymorphic>) _CCCL_AND(
    !__is_cuda_std_inplace_type_v<remove_cvref_t<_Up>>) _CCCL_AND __can_own<remove_cvref_t<_Up>, _Up>)
  _CCCL_API _CCCL_CONSTEXPR_CXX20 explicit polymorphic(allocator_arg_t, const _Allocator& __alloc, _Up&& __u)
      : __data_(__value_init_tag{}, __alloc)
  {
    __construct_owned<remove_cvref_t<_Up>>(::cuda::std::forward<_Up>(__u));
  }

  //! @brief Constructs an owned object of type @c _Up from @c __args.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up, class... _Args)
  _CCCL_REQUIRES(is_same_v<remove_cvref_t<_Up>, _Up> _CCCL_AND __can_own<_Up, _Args...> _CCCL_AND
                   is_default_constructible_v<_Allocator>)
  _CCCL_API _CCCL_CONSTEXPR_CXX20 explicit polymorphic(in_place_type_t<_Up>, _Args&&... __args)
      : __data_(__value_init_tag{}, __value_init_tag{})
  {
    __construct_owned<_Up>(::cuda::std::forward<_Args>(__args)...);
  }

  //! @brief Constructs an owned object of type @c _Up from @c __args, using the allocator @c __alloc.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up, class... _Args)
  _CCCL_REQUIRES(is_same_v<remove_cvref_t<_Up>, _Up> _CCCL_AND __can_own<_Up, _Args...>)
  _CCCL_API _CCCL_CONSTEXPR_CXX20 explicit polymorphic(
    allocator_arg_t, const _Allocator& __alloc, in_place_type_t<_Up>, _Args&&... __args)
      : __data_(__value_init_tag{}, __alloc)
  {
    __construct_owned<_Up>(::cuda::std::forward<_Args>(__args)...);
  }

  //! @brief Constructs an owned object of type @c _Up from @c __il and @c __args.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up, class _Ip, class... _Args)
  _CCCL_REQUIRES(is_same_v<remove_cvref_t<_Up>, _Up> _CCCL_AND
                   __can_own<_Up, initializer_list<_Ip>&, _Args...> _CCCL_AND is_default_constructible_v<_Allocator>)
  _CCCL_API
  _CCCL_CONSTEXPR_CXX20 explicit polymorphic(in_place_type_t<_Up>, initializer_list<_Ip> __il, _Args&&... __args)
      : __data_(__value_init_tag{}, __value_init_tag{})
  {
    __construct_owned<_Up>(__il, ::cuda::std::forward<_Args>(__args)...);
  }

  //! @brief Constructs an owned object of type @c _Up from @c __il and @c __args, using the allocator @c __alloc.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Up, class _Ip, class... _Args)
  _CCCL_REQUIRES(is_same_v<remove_cvref_t<_Up>, _Up> _CCCL_AND __can_own<_Up, initializer_list<_Ip>&, _Args...>)
  _CCCL_API _CCCL_CONSTEXPR_CXX20 explicit polymorphic(
    allocator_arg_t, const _Allocator& __alloc, in_place_type_t<_Up>, initializer_list<_Ip> __il, _Args&&... __args)
      : __data_(__value_init_tag{}, __alloc)
  {
    __construct_owned<_Up>(__il, ::cuda::std::forward<_Args>(__args)...);
  }

  //! @brief Destroys the owned object, if there is one, and deallocates its storage.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 ~polymorphic()
  {
    static_assert(sizeof(_Tp) != 0, "~polymorphic() requires T to be complete"); // NOLINT(bugprone-sizeof-expression)
    __destroy_owned();
  }

  // __other may be a subobject of the object owned by *this, e.g. when removing the head of a linked list. The
  // assignment operators must therefore not access __other after destroying the previously owned object.

  //! @brief Replaces the owned object with a copy of the object owned by @c __other, preserving its type. Leaves
  //! @c *this valueless if @c __other is valueless. Has no effect if copying throws.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 polymorphic& operator=(const polymorphic& __other)
  {
    static_assert(sizeof(_Tp) != 0, // NOLINT(bugprone-sizeof-expression)
                  "operator=(const polymorphic&) requires T to be complete");
    if (this == ::cuda::std::addressof(__other))
    {
      return *this;
    }

    // The owned objects may have different types, so the previously owned object cannot be reused
    if constexpr (__alloc_traits::propagate_on_container_copy_assignment::value)
    {
      _Allocator __alloc(__other.__data_.second());
      __replace_owned(__other.__copy_owned(__alloc));
      __data_.second() = __alloc;
    }
    else
    {
      __replace_owned(__other.__copy_owned(__data_.second()));
    }
    return *this;
  }

  //! @brief Takes ownership of the object owned by @c __other if the allocator propagates or the allocators are equal.
  //! Otherwise move constructs a new owned object of the same type. Leaves @c __other valueless, unless it is @c *this.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API _CCCL_CONSTEXPR_CXX20 polymorphic& operator=(polymorphic&& __other) noexcept(
    __alloc_traits::propagate_on_container_move_assignment::value || __alloc_traits::is_always_equal::value)
  {
    if (this == ::cuda::std::addressof(__other))
    {
      return *this;
    }

    if constexpr (__alloc_traits::propagate_on_container_move_assignment::value)
    {
      _Allocator __alloc(__other.__data_.second());
      __replace_owned(__other.__release_handle());
      __data_.second() = ::cuda::std::move(__alloc);
    }
    else if constexpr (__alloc_traits::is_always_equal::value)
    {
      __replace_owned(__other.__release_handle());
    }
    else
    {
      static_assert(sizeof(_Tp) != 0, // NOLINT(bugprone-sizeof-expression)
                    "operator=(polymorphic&&) requires T to be complete");
      if (__other.valueless_after_move() || __has_equal_allocator(__other))
      {
        __replace_owned(__other.__release_handle());
      }
      else
      {
        const __handle __owned = __other.__data_.first().__block_->__move(__data_.second());
        __other.__destroy_owned();
        __replace_owned(__owned);
      }
    }
    return *this;
  }

  //! @brief Exchanges the owned objects without accessing them. Also exchanges the allocators if they propagate on
  //! swap.
  //! @pre The allocators are equal or propagate on swap
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API constexpr void swap(polymorphic& __other) noexcept(
    __alloc_traits::propagate_on_container_swap::value || __alloc_traits::is_always_equal::value)
  {
    if constexpr (__alloc_traits::propagate_on_container_swap::value)
    {
      using ::cuda::std::swap;
      swap(__data_.second(), __other.__data_.second());
    }
    else
    {
      _CCCL_ASSERT(__has_equal_allocator(__other), "polymorphic::swap called with unequal allocators");
    }
    const __handle __owned  = __data_.first();
    __data_.first()         = __other.__data_.first();
    __other.__data_.first() = __owned;
  }

  //! @brief Equivalent to @c __lhs.swap(__rhs).
  _CCCL_API friend constexpr void swap(polymorphic& __lhs, polymorphic& __rhs) noexcept(noexcept(__lhs.swap(__rhs)))
  {
    __lhs.swap(__rhs);
  }

  //! @brief Accesses the owned object.
  //! @pre @c *this is not valueless
  [[nodiscard]] _CCCL_API constexpr const _Tp& operator*() const noexcept
  {
    _CCCL_ASSERT(!valueless_after_move(), "polymorphic operator* called on a valueless object");
    return *__data_.first().__object_;
  }

  //! @copydoc operator*
  [[nodiscard]] _CCCL_API constexpr _Tp& operator*() noexcept
  {
    _CCCL_ASSERT(!valueless_after_move(), "polymorphic operator* called on a valueless object");
    return *__data_.first().__object_;
  }

  //! @brief Returns a pointer to the owned object.
  //! @pre @c *this is not valueless
  [[nodiscard]] _CCCL_API constexpr const_pointer operator->() const noexcept
  {
    _CCCL_ASSERT(!valueless_after_move(), "polymorphic operator-> called on a valueless object");
    return pointer_traits<const_pointer>::pointer_to(**this);
  }

  //! @copydoc operator->
  [[nodiscard]] _CCCL_API constexpr pointer operator->() noexcept
  {
    _CCCL_ASSERT(!valueless_after_move(), "polymorphic operator-> called on a valueless object");
    return pointer_traits<pointer>::pointer_to(**this);
  }

  //! @brief Returns whether @c *this has no owned object, which is only possible after it has been moved from.
  [[nodiscard]] _CCCL_API constexpr bool valueless_after_move() const noexcept
  {
    return __data_.first().__object_ == nullptr;
  }

  //! @brief Returns a copy of the stored allocator.
  _CCCL_EXEC_CHECK_DISABLE
  [[nodiscard]] _CCCL_API constexpr allocator_type get_allocator() const noexcept
  {
    return __data_.second();
  }
};

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___MEMORY_POLYMORPHIC_H
