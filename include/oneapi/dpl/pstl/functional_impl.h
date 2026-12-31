// -*- C++ -*-
//===-- functional_impl.h -------------------------------------------------===//
//
// Copyright (C) Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// This file incorporates work covered by the following copyright and permission
// notice:
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
//
//===----------------------------------------------------------------------===//

#ifndef _ONEDPL_FUNCTIONAL_IMPL_H
#define _ONEDPL_FUNCTIONAL_IMPL_H

#include "onedpl_config.h"

#include <utility>     // for std::forward
#include <functional>  // for std::greater, std::less, std::invoke
#include <type_traits> // for std::invoke_result_t

namespace oneapi
{
namespace dpl
{

struct identity
{
    using is_transparent = void;

    template <typename _T>
    constexpr _T&&
    operator()(_T&& t) const noexcept
    {
        return std::forward<_T>(t);
    }
};

template <typename _T>
struct maximum
{
    constexpr const _T&
    operator()(const _T& a, const _T& b) const
    {
        return std::greater<_T>()(a, b) ? a : b;
    }
};

template <typename _T>
struct minimum
{
    constexpr const _T&
    operator()(const _T& a, const _T& b) const
    {
        return std::less<_T>()(a, b) ? a : b;
    }
};

#if _ONEDPL_CPP20_NUMERIC_RANGE_ALGORITHMS_PRESENT
// [[no_unique_address]] is ignored with the MSVC ABI, while the SYCL device compiler honors it, so the layouts of
// the host and the device would differ; [[msvc::no_unique_address]] is honored by both there
#    if defined(_MSC_VER)
#        define _ONEDPL_NO_UNIQUE_ADDRESS [[msvc::no_unique_address]]
#    elif __has_cpp_attribute(no_unique_address)
#        define _ONEDPL_NO_UNIQUE_ADDRESS [[no_unique_address]]
#    else
#        define _ONEDPL_NO_UNIQUE_ADDRESS
#    endif

// binary_operation of P3732R2 serves the numeric range algorithms
template <typename _BinaryOp, typename _Identity>
struct binary_operation
{
    // std::invoke, as the algorithms constrain their operations with std::invocable; the return type keeps the call
    // operator SFINAE-friendly, so that the constraints of an algorithm see whether the wrapped operation is invocable
    template <typename _T1, typename _T2>
    std::invoke_result_t<const _BinaryOp&, _T1, _T2>
    operator()(_T1&& __t1, _T2&& __t2) const
    {
        return std::invoke(op, std::forward<_T1>(__t1), std::forward<_T2>(__t2));
    }

    _ONEDPL_NO_UNIQUE_ADDRESS _BinaryOp op;
    _ONEDPL_NO_UNIQUE_ADDRESS _Identity operation_identity;
};
#endif // _ONEDPL_CPP20_NUMERIC_RANGE_ALGORITHMS_PRESENT

namespace __internal
{
// The reduction of a range algorithm of P3732R2 with an identity by the rules of P3732R2 (section 3.2): the backends
// take the identity only of such a reduction, while the C++17 algorithms pass their operations as they are, so an
// operation_identity of them is not taken
template <typename _BinaryOp>
struct __reduction_with_identity
{
    template <typename _T1, typename _T2>
    std::invoke_result_t<const _BinaryOp&, _T1, _T2>
    operator()(_T1&& __t1, _T2&& __t2) const
    {
        return std::invoke(__op, std::forward<_T1>(__t1), std::forward<_T2>(__t2));
    }

    _BinaryOp __op;
};

// The operation a backend recognizes for its dedicated code paths and passes to the native algorithms, e.g. the SYCL
// group algorithms, which accept only their own operations: the operation wrapped into binary_operation, or the
// operation itself
template <typename _BinaryOp>
const _BinaryOp&
__native_binary_op(const _BinaryOp& __op)
{
    return __op;
}

#if _ONEDPL_CPP20_NUMERIC_RANGE_ALGORITHMS_PRESENT
template <typename _BinaryOp, typename _Identity>
const _BinaryOp&
__native_binary_op(const binary_operation<_BinaryOp, _Identity>& __op)
{
    return __op.op;
}
#endif // _ONEDPL_CPP20_NUMERIC_RANGE_ALGORITHMS_PRESENT

template <typename _BinaryOp>
decltype(auto)
__native_binary_op(const __reduction_with_identity<_BinaryOp>& __op)
{
    return __native_binary_op(__op.__op);
}

template <typename _BinaryOp>
using __native_binary_op_t = std::decay_t<decltype(__native_binary_op(std::declval<const _BinaryOp&>()))>;

// The identity of an operation by the rules of P3732R2 (section 3.2): a run-time value, the member
// operation_identity of the operation object (as of binary_operation), otherwise a compile-time one, the variable
// template operation_identity of the operation type for the type of the result; without either, the operation has no
// identity
template <typename _BinaryOp, typename = void>
struct __has_runtime_identity : std::false_type
{
};

template <typename _BinaryOp>
struct __has_runtime_identity<_BinaryOp, std::void_t<decltype(std::declval<const _BinaryOp&>().operation_identity)>>
    : std::true_type
{
};

// Whether operation_identity names a member that is not a template, e.g. a run-time identity (P3732R2, section 3.2)
template <typename _BinaryOp, typename = void>
struct __has_non_template_operation_identity : std::false_type
{
};

template <typename _BinaryOp>
struct __has_non_template_operation_identity<_BinaryOp, std::void_t<decltype(&_BinaryOp::operation_identity)>>
    : std::true_type
{
};

template <typename _BinaryOp, typename _Tp, typename = void>
struct __has_compile_identity_impl : std::false_type
{
};

template <typename _BinaryOp, typename _Tp>
struct __has_compile_identity_impl<_BinaryOp, _Tp, std::void_t<decltype(_BinaryOp::template operation_identity<_Tp>)>>
    : std::true_type
{
};

// The template keyword is not applied to a member that is not a template: GCC rejects it as a hard error
template <typename _BinaryOp, typename _Tp>
struct __has_compile_identity : std::conjunction<std::negation<__has_non_template_operation_identity<_BinaryOp>>,
                                                 __has_compile_identity_impl<_BinaryOp, _Tp>>
{
};

template <typename _BinaryOp, typename _Tp>
inline constexpr bool __has_operation_identity_v =
    __has_runtime_identity<_BinaryOp>::value || __has_compile_identity<_BinaryOp, _Tp>::value;

template <typename _Tp, typename _BinaryOp>
constexpr _Tp
__operation_identity_value(const _BinaryOp& __op)
{
    static_assert(__has_operation_identity_v<_BinaryOp, _Tp>, "the operation has no identity");
    if constexpr (__has_runtime_identity<_BinaryOp>::value)
        return static_cast<_Tp>(__op.operation_identity);
    else
        return static_cast<_Tp>(_BinaryOp::template operation_identity<_Tp>);
}

// The identity the backends take: only the one of the reduction of a range algorithm
template <typename _BinaryOp, typename _Tp>
inline constexpr bool __has_identity_v = false;

template <typename _BinaryOp, typename _Tp>
inline constexpr bool __has_identity_v<__reduction_with_identity<_BinaryOp>, _Tp> =
    __has_operation_identity_v<_BinaryOp, _Tp>;

template <typename _Tp, typename _BinaryOp>
constexpr _Tp
__identity_value(const __reduction_with_identity<_BinaryOp>& __op)
{
    return __operation_identity_value<_Tp>(__op.__op);
}
} // namespace __internal

} // namespace dpl
} // namespace oneapi

#endif // _ONEDPL_FUNCTIONAL_IMPL_H
