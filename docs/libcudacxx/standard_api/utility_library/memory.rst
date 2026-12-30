.. _libcudacxx-standard-api-utility-memory:

<cuda/std/memory>
===================

Provided functionalities
------------------------

- ``cuda::std::addressof``. See the C++ documentation of `std::addressof <https://en.cppreference.com/w/cpp/memory/addressof>`_
- ``cuda::std::align``. See the C++ documentation of `std::align <https://en.cppreference.com/w/cpp/memory/align>`_
- ``cuda::std::assume_aligned``. See the C++ documentation of `std::assume_aligned <https://en.cppreference.com/w/cpp/memory/assume_aligned>`_
- ``cuda::std::indirect``. See the C++ documentation of `std::indirect <https://en.cppreference.com/w/cpp/memory/indirect>`_
- Uninitialized memory algorithms. See the C++ documentation `<https://en.cppreference.com/w/cpp/memory>`_

Extensions
----------

-  Most features are available from C++11 onwards.
-  ``cuda::std::addressof`` is constexpr from C++11 on if compiler support is available
-  ``cuda::std::assume_aligned`` is constexpr from C++14 on
-  ``cuda::std::indirect`` is a C++26 feature that is available from C++17 onwards

Restrictions
------------

- `construct_at` and is only available in C++20 as that is explicitly mentioned in the standard
- The specialized memory algorithms are not parallel
- ``cuda::std::indirect`` cannot be used in constant expressions
- There is no ``cuda::std::hash`` specialization for ``cuda::std::indirect``. Use
  :ref:`cuda::hash <libcudacxx-extended-api-functional-hash>`, which hashes the owned object
- With the default allocator, a ``cuda::std::indirect`` must be created, accessed and destroyed either only on the host or
  only on the device. For example, one created on the host cannot be used in a kernel
- Destroying or copying a recursive type, such as a list node that owns the next node through a ``cuda::std::indirect``,
  is itself recursive. In device code ``ptxas`` may warn that the stack size cannot be statically determined, and long
  chains can overflow the stack. The per-thread stack size can be raised with ``cudaDeviceSetLimit`` and
  ``cudaLimitStackSize``
