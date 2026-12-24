// -*- C++ -*-
//===-- function.h ---------------------------------------------------------===//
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

#ifndef _ONEDPL_INTERNAL_FUNCTION_H
#define _ONEDPL_INTERNAL_FUNCTION_H

#include <utility>
#if _ONEDPL_BACKEND_SYCL
#    include "../pstl/hetero/dpcpp/parallel_backend_sycl_utils.h"
#endif
#include "../functional" // TODO: replace with <functional> or remove
#include <tuple>

namespace oneapi
{
namespace dpl
{
namespace __internal
{

// Used by: reduce_by_segment on host
template <typename Output1, typename Output2>
class scatter_and_accumulate_fun
{
  public:
    scatter_and_accumulate_fun(Output1 _result1, Output2 _result2) : result1(_result1), result2(_result2) {}

    template <typename _T>
    void
    operator()(_T&& x) const
    {
        using ::std::get;
        if (::std::get<2>(x))
        {
            result1[::std::get<1>(x)] = ::std::get<0>(x);
        }
        if (::std::get<4>(x))
        {
            result2[::std::get<1>(x)] = ::std::get<3>(x);
        }
    }

  private:
    Output1 result1;
    Output2 result2;
};

// Used by: *_by_segment algorithms
template <typename _ValueType, typename _FlagType, typename _BinaryOp>
struct __segmented_scan_fun
{
    // __x is a partial result or, when a scan starts a partial result from two elements, an element as __y is:
    // the result is a tuple of values in both cases
    template <typename _T1, typename _T2>
    oneapi::dpl::__internal::tuple<_ValueType, _FlagType>
    operator()(const _T1& __x, const _T2& __y) const
    {
        using std::get;
        if (get<1>(__y))
            return {get<0>(__y), get<1>(__y)};
        // the operation gets a value first in both cases: it binds without a copy to a partial result
        const _ValueType& __x_value = get<0>(__x);
        return {__binary_op(__x_value, get<0>(__y)), get<1>(__x)};
    }

    _BinaryOp __binary_op;
};

// Used by: exclusive_scan_by_segment with the host policies. The scan runs over tuples of an input value of _ValueType
// and its flag, 1 at the head of a segment, starting from a partial result of init. A partial result is a tuple of a
// value of _Tp, the type of init, and a flag set if it covers a head. At the head of a segment the operation applies to
// init and the value, so every partial result comes from the operation and the values reach it as they are, as for
// exclusive_scan.
template <typename _ValueType, typename _Tp, typename _FlagType, typename _BinaryOp>
struct __segmented_exclusive_scan_fun
{
    using __partial_result_t = oneapi::dpl::__internal::tuple<_Tp, _FlagType>;

    // __x and __y are partial results or input elements: a scan may start a partial result from two elements
    template <typename _T1, typename _T2>
    __partial_result_t
    operator()(const _T1& __x, const _T2& __y) const
    {
        using std::get;
        if (get<1>(__y))
        {
            if constexpr (std::is_same_v<_T2, __partial_result_t>)
                return __y;
            else
                return __partial_result_t(__binary_op(__init, get<0>(__y)), _FlagType{1});
        }
        if constexpr (std::is_same_v<_T1, __partial_result_t>)
        {
            return __partial_result_t(__binary_op(get<0>(__x), get<0>(__y)), get<1>(__x));
        }
        else
        {
            if (get<1>(__x))
                return __partial_result_t(__binary_op(__binary_op(__init, get<0>(__x)), get<0>(__y)), _FlagType{1});
            // the operation gets a value first, as with a partial result: an element of zipped values is a tuple of
            // references
            const _ValueType& __x_value = get<0>(__x);
            return __partial_result_t(__binary_op(__x_value, get<0>(__y)), _FlagType{0});
        }
    }

    _BinaryOp __binary_op;
    _Tp __init;
};

} // namespace __internal
} // namespace dpl
} // namespace oneapi
#endif // _ONEDPL_INTERNAL_FUNCTION_H
