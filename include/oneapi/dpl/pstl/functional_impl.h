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

#include <utility>    // for std::forward
#include <functional> // for std::greater, std::less, std::invoke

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

// [[no_unique_address]] is ignored with the MSVC ABI, while the SYCL device compiler honors it, so the layouts of
// the host and the device would differ; [[msvc::no_unique_address]] is honored by both there
#if defined(_MSC_VER)
#    define _ONEDPL_NO_UNIQUE_ADDRESS [[msvc::no_unique_address]]
#elif __has_cpp_attribute(no_unique_address)
#    define _ONEDPL_NO_UNIQUE_ADDRESS [[no_unique_address]]
#else
#    define _ONEDPL_NO_UNIQUE_ADDRESS
#endif

template <class BinaryOp, class Identity>
struct binary_operation
{
    decltype(auto)
    operator()(auto&& a, auto&& b) const
    {
        // TODO why without std::invoke in P3732R2 ?
        //return op(std::forward<decltype(a)>(a), std::forward<decltype(b)>(b));
        return std::invoke(op, std::forward<decltype(a)>(a), std::forward<decltype(b)>(b));
    }

    _ONEDPL_NO_UNIQUE_ADDRESS BinaryOp op;
    _ONEDPL_NO_UNIQUE_ADDRESS Identity identity;
};

} // namespace dpl
} // namespace oneapi

#endif // _ONEDPL_FUNCTIONAL_IMPL_H
