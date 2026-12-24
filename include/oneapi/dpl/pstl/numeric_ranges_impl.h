// -*- C++ -*-
//===----------------------------------------------------------------------===//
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

#ifndef _ONEDPL_NUMERIC_RANGES_IMPL_H
#define _ONEDPL_NUMERIC_RANGES_IMPL_H

#if _ONEDPL_CPP20_RANGES_PRESENT

#    include <ranges>
#    include <utility>

#    include "execution_impl.h"
#    include "numeric_fwd.h"
#    include "utils_ranges.h" // for __min_size_calc

namespace oneapi
{
namespace dpl
{
namespace __internal
{
namespace __ranges
{

//---------------------------------------------------------------------------------------------------------------------
// pattern_transform_reduce (version with unary and binary functions)
//---------------------------------------------------------------------------------------------------------------------

template <typename _Tag, typename _ExecutionPolicy, typename _R, typename _Tp, typename _BinaryOperation,
          typename _UnaryOperation>
_Tp
__pattern_transform_reduce_ranges(_Tag __tag, _ExecutionPolicy&& __exec, _R&& __r, _Tp __init,
                                  _BinaryOperation __binary_op, _UnaryOperation __unary_op)
{
    static_assert(oneapi::dpl::__internal::__is_host_dispatch_tag_v<_Tag>);

    return oneapi::dpl::__internal::__pattern_transform_reduce(
        __tag, std::forward<_ExecutionPolicy>(__exec), std::ranges::begin(__r),
        std::ranges::begin(__r) + std::ranges::size(__r), std::move(__init), __binary_op, __unary_op);
}

//---------------------------------------------------------------------------------------------------------------------
// pattern_transform_reduce (version with two binary functions)
//---------------------------------------------------------------------------------------------------------------------

template <typename _Tag, typename _ExecutionPolicy, typename _R1, typename _R2, typename _Tp,
          typename _BinaryOperation1, typename _BinaryOperation2>
_Tp
__pattern_transform_reduce_ranges(_Tag __tag, _ExecutionPolicy&& __exec, _R1&& __r1, _R2&& __r2, _Tp __init,
                                  _BinaryOperation1 __binary_op1, _BinaryOperation2 __binary_op2)
{
    static_assert(oneapi::dpl::__internal::__is_host_dispatch_tag_v<_Tag>);

    const auto __n = oneapi::dpl::__ranges::__min_size_calc{}(__r1, __r2);

    return oneapi::dpl::__internal::__pattern_transform_reduce(
        __tag, std::forward<_ExecutionPolicy>(__exec), std::ranges::begin(__r1), std::ranges::begin(__r1) + __n,
        std::ranges::begin(__r2), std::move(__init), __binary_op1, __binary_op2);
}

} // namespace __ranges
} // namespace __internal
} // namespace dpl
} // namespace oneapi

#endif // _ONEDPL_CPP20_RANGES_PRESENT

#endif // _ONEDPL_NUMERIC_RANGES_IMPL_H
