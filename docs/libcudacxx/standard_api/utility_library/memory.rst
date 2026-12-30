.. _libcudacxx-standard-api-utility-memory:

<cuda/std/memory>
===================

Provided functionalities
------------------------

- ``cuda::std::addressof``. See the C++ documentation of `std::addressof <https://en.cppreference.com/w/cpp/memory/addressof>`_
- ``cuda::std::align``. See the C++ documentation of `std::align <https://en.cppreference.com/w/cpp/memory/align>`_
- ``cuda::std::assume_aligned``. See the C++ documentation of `std::assume_aligned <https://en.cppreference.com/w/cpp/memory/assume_aligned>`_
- ``cuda::std::indirect``. See the C++ documentation of `std::indirect <https://en.cppreference.com/w/cpp/memory/indirect>`_
- ``cuda::std::polymorphic``. See the C++ documentation of `std::polymorphic <https://en.cppreference.com/w/cpp/memory/polymorphic>`_
- Uninitialized memory algorithms. See the C++ documentation `<https://en.cppreference.com/w/cpp/memory>`_

Extensions
----------

-  Most features are available from C++11 onwards.
-  ``cuda::std::addressof`` is constexpr from C++11 on if compiler support is available
-  ``cuda::std::assume_aligned`` is constexpr from C++14 on
-  ``cuda::std::indirect`` and ``cuda::std::polymorphic`` are C++26 features that are available from C++17 onwards

Restrictions
------------

- `construct_at` and is only available in C++20 as that is explicitly mentioned in the standard
- The specialized memory algorithms are not parallel
- ``cuda::std::indirect`` and ``cuda::std::polymorphic`` cannot be used in constant expressions
- There is no ``cuda::std::hash`` specialization for ``cuda::std::indirect``. Use
  :ref:`cuda::hash <libcudacxx-extended-api-functional-hash>`, which hashes the owned object
- With the default allocator, a ``cuda::std::indirect`` must be created, accessed and destroyed either only on the host or
  only on the device. For example, one created on the host cannot be used in a kernel
- A ``cuda::std::polymorphic`` must be created, accessed and destroyed either only on the host or only on the device with
  any allocator, even one that provides memory accessible from both. It calls virtual functions to copy and destroy the
  owned object, and these can only be called on the side where the object was created
- A ``cuda::std::polymorphic`` that owns an object of a type with a virtual base class likely does not work in device
  code. Creating such an object may end the kernel early without an error, even without ``cuda::std::polymorphic``. This
  has not been confirmed, because testing it could disrupt other work on the same GPU, including the display
- As in the C++ standard, constructing a ``cuda::std::polymorphic<Base>`` from an object uses the static type of the
  argument. Given a ``Base& b`` that refers to a ``Derived``, ``cuda::std::polymorphic<Base>(b)`` copies only the
  ``Base`` part. To own a ``Derived``, pass an expression of that type or use ``cuda::std::in_place_type<Derived>``
- Destroying or copying a recursive type, such as a list node that owns the next node through a ``cuda::std::indirect``
  or ``cuda::std::polymorphic``, is itself recursive. In device code ``ptxas`` may warn that the stack size cannot be
  statically determined, and long chains can overflow the stack. The per-thread stack size can be raised with
  ``cudaDeviceSetLimit`` and ``cudaLimitStackSize``
