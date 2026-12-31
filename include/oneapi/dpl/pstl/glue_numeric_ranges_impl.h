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

#ifndef _ONEDPL_GLUE_NUMERIC_RANGES_IMPL_H
#define _ONEDPL_GLUE_NUMERIC_RANGES_IMPL_H

#include "execution_defs.h"
#include "utils_ranges.h"
#include "glue_numeric_defs.h"
#include "functional_impl.h" // for oneapi::dpl::identity

#if _ONEDPL_CPP20_RANGES_PRESENT
#    include <algorithm>  // for std::min
#    include <concepts>   // for std::copy_constructible, std::invocable, std::movable, std::assignable_from
#    include <functional> // for std::invoke
#    include <iterator>   // for std::indirect_result_t
#    include <ranges>
#    include <type_traits>
#    include <utility>

#    include "numeric_ranges_impl.h"
#endif

#if _ONEDPL_HETERO_BACKEND
#    include "hetero/numeric_ranges_impl_hetero.h"
#    include "ranges_defs.h" // for views::all_read, views::all_write
#endif

namespace oneapi
{
namespace dpl
{

namespace experimental
{
namespace ranges
{

#if _ONEDPL_CPP20_RANGES_PRESENT
namespace __internal
{
// The concepts of the identity rules of P3732R2 (section 3.2); the backends use the traits they are defined with
// TODO: nothing uses these concepts yet. P3732R2 (section 5.10.2.3) dispatches on the identity inside the definitions
// of the algorithms, and the code that would use an identity here (the local accumulators of the host backends, the
// device kernels) is also built in C++17, so it uses the traits. Use the concepts for a dispatch at the level of the
// C++20 range patterns, if one is needed.
template <typename _BinaryOperation>
concept __has_runtime_identity = oneapi::dpl::__internal::__has_runtime_identity<_BinaryOperation>::value;

template <typename _BinaryOperation, typename _Tp>
concept __has_compile_identity = oneapi::dpl::__internal::__has_compile_identity<_BinaryOperation, _Tp>::value;

// The exposition-only concepts indirectly-binary-foldable-impl and indirectly-binary-foldable of P3732R2, stated for
// the type _Ref of the reduced elements instead of an iterator type, so that they also apply to the results of the
// transformations of transform_reduce
template <typename _F, typename _Tp, typename _Ref, typename _U>
concept __binary_foldable_impl =
    std::movable<_Tp> && std::movable<_U> && std::convertible_to<_Tp, _U> && std::invocable<_F&, _U, _Ref> &&
    std::assignable_from<_U&, std::invoke_result_t<_F&, _U, _Ref>> && std::invocable<_F&, _Ref, _U> &&
    std::assignable_from<_U&, std::invoke_result_t<_F&, _Ref, _U>>;

template <typename _F, typename _Tp, typename _Ref>
concept __binary_foldable =
    std::copy_constructible<_F> && std::invocable<_F&, _Tp, _Ref> &&
    std::convertible_to<std::invoke_result_t<_F&, _Tp, _Ref>, std::decay_t<std::invoke_result_t<_F&, _Tp, _Ref>>> &&
    std::invocable<_F&, _Ref, _Tp> &&
    std::convertible_to<std::invoke_result_t<_F&, _Ref, _Tp>, std::decay_t<std::invoke_result_t<_F&, _Ref, _Tp>>> &&
    __binary_foldable_impl<_F, _Tp, _Ref, std::decay_t<std::invoke_result_t<_F&, _Tp, _Ref>>>;
// TODO: the parallel implementations also call the reduction with two partial results, which these concepts do not
// require (nor do the concepts of P3732R2); for an operation without an identity (P3732R2, section 3.2) they also call
// it with two transformed elements and convert a transformed element to the type of the result. Decide whether to
// require it here or to report the gap to the authors of the paper.

// The type of the result of a reduction, deduced as std::ranges::fold_left does
template <typename _F, typename _Tp, typename _Ref>
using __fold_result_t = std::decay_t<std::invoke_result_t<_F&, _Tp, _Ref>>;

// The reference types of std::views::transform(__r, __unary_op) and std::views::zip_transform(__binary_op, __r1, __r2),
// i.e. of the elements that transform_reduce reduces
template <typename _UnaryOperation, typename _R>
using __unary_transform_reference_t = std::indirect_result_t<_UnaryOperation&, std::ranges::iterator_t<_R>>;

template <typename _BinaryOperation, typename _R1, typename _R2>
using __binary_transform_reference_t =
    std::indirect_result_t<_BinaryOperation&, std::ranges::iterator_t<_R1>, std::ranges::iterator_t<_R2>>;

} // namespace __internal
#endif // _ONEDPL_CPP20_RANGES_PRESENT

// [transform.reduce]

// One function object holds two sets of overloads:
// - the overloads of P3732R2, constrained, C++20 only;
// - the original experimental overloads, unconstrained, which also accept what is not a C++20 range, e.g. sycl::buffer.
// If both accept a call, the overload of P3732R2 is chosen as the more constrained one. The constraints are compared
// only if each function parameter has the type of the template parameter with the same index in both overloads
// ([temp.func.order]/8), so keep the order of the template parameters the same with respect to the function parameters;
// otherwise such a call is ambiguous.
// TODO: P3732R2 has no wording for transform_reduce yet. The signatures, the default type of the initial value and the
// number of the reduced elements of the binary version (the size of the shorter range) are extrapolated from
// ranges::reduce, std::views::transform and std::views::zip_transform; revisit them when the wording appears.
// TODO: bump ONEDPL_HAS_RANGE_ALGORITHMS and describe transform_reduce in parallel_range_algorithms.rst.
struct __internal::__transform_reduce_fn
{
#if _ONEDPL_CPP20_RANGES_PRESENT
  private:
    // A pointer to a member is wrapped into a lambda that calls it with std::invoke; other callables are passed as they
    // are, so that the backends still recognize the operations they have dedicated code paths for, e.g. std::plus
    // TODO: unlike in the other range algorithms, the callables are not wrapped into __unary_op / __binary_op, so a
    // transformation or a reduction with a non-const operator() does not compile with a device policy.
    template <typename _F>
    static auto
    __callable(_F __f)
    {
        if constexpr (std::is_member_pointer_v<_F>)
            return [__f](auto&&... __args) -> decltype(auto) {
                return std::invoke(__f, std::forward<decltype(__args)>(__args)...);
            };
        else
            return __f;
    }

    // The reduction: one with an identity by the rules of P3732R2 (section 3.2) is wrapped into
    // __reduction_with_identity, so that the backends take the identity, which they do not for the C++17 algorithms
    template <typename _Result, typename _F>
    static auto
    __reduction(_F __f)
    {
        if constexpr (oneapi::dpl::__internal::__has_operation_identity_v<_F, _Result>)
            return oneapi::dpl::__internal::__reduction_with_identity<_F>{__f};
        else
            return __callable(__f);
    }

  public:
    // The default type of the initial value is the value type of std::views::transform(__r, __unary_op),
    // as the default type of the initial value of ranges::reduce in P3732R2 is the value type of the input range
    template <typename _ExecutionPolicy, std::ranges::random_access_range _R, std::copy_constructible _UnaryOperation,
              typename _Tp = std::remove_cvref_t<__unary_transform_reference_t<_UnaryOperation, _R>>,
              typename _BinaryOperation>
        requires oneapi::dpl::is_execution_policy_v<std::remove_cvref_t<_ExecutionPolicy>> &&
                 std::ranges::sized_range<_R> &&
                 __binary_foldable<_BinaryOperation, _Tp, __unary_transform_reference_t<_UnaryOperation, _R>>
    __fold_result_t<_BinaryOperation, _Tp, __unary_transform_reference_t<_UnaryOperation, _R>>
    operator()(_ExecutionPolicy&& __exec, _R&& __r, _Tp __init, _BinaryOperation __binary_op,
               _UnaryOperation __unary_op) const
    {
        using _Result = __fold_result_t<_BinaryOperation, _Tp, __unary_transform_reference_t<_UnaryOperation, _R>>;

        const auto __dispatch_tag = oneapi::dpl::__ranges::__select_backend(__exec);
        return oneapi::dpl::__internal::__ranges::__pattern_transform_reduce_ranges(
            __dispatch_tag, std::forward<_ExecutionPolicy>(__exec), std::forward<_R>(__r),
            static_cast<_Result>(std::move(__init)), __reduction<_Result>(__binary_op), __callable(__unary_op));
    }

    // Reduces the results of __binary_op2 for the pairs of elements of __r1 and __r2 with the same index, up to the
    // size of the shorter range, as std::views::zip_transform(__binary_op2, __r1, __r2) gives them
    template <typename _ExecutionPolicy, std::ranges::random_access_range _R1, std::ranges::random_access_range _R2,
              std::copy_constructible _BinaryOperation2,
              typename _Tp = std::remove_cvref_t<__binary_transform_reference_t<_BinaryOperation2, _R1, _R2>>,
              typename _BinaryOperation1>
        requires oneapi::dpl::is_execution_policy_v<std::remove_cvref_t<_ExecutionPolicy>> &&
                 std::ranges::sized_range<_R1> && std::ranges::sized_range<_R2> &&
                 __binary_foldable<_BinaryOperation1, _Tp, __binary_transform_reference_t<_BinaryOperation2, _R1, _R2>>
    __fold_result_t<_BinaryOperation1, _Tp, __binary_transform_reference_t<_BinaryOperation2, _R1, _R2>>
    operator()(_ExecutionPolicy&& __exec, _R1&& __r1, _R2&& __r2, _Tp __init, _BinaryOperation1 __binary_op1,
               _BinaryOperation2 __binary_op2) const
    {
        using _Result =
            __fold_result_t<_BinaryOperation1, _Tp, __binary_transform_reference_t<_BinaryOperation2, _R1, _R2>>;

        const auto __dispatch_tag = oneapi::dpl::__ranges::__select_backend(__exec);
        return oneapi::dpl::__internal::__ranges::__pattern_transform_reduce_ranges(
            __dispatch_tag, std::forward<_ExecutionPolicy>(__exec), std::forward<_R1>(__r1), std::forward<_R2>(__r2),
            static_cast<_Result>(std::move(__init)), __reduction<_Result>(__binary_op1), __callable(__binary_op2));
    }
#endif // _ONEDPL_CPP20_RANGES_PRESENT

#if _ONEDPL_HETERO_BACKEND
    template <typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _Tp>
    oneapi::dpl::__internal::__enable_if_execution_policy<_ExecutionPolicy, _Tp>
    operator()(_ExecutionPolicy&& __exec, _Range1&& __rng1, _Range2&& __rng2, _Tp __init) const
    {
        const auto __dispatch_tag = oneapi::dpl::__ranges::__select_backend(__exec, __rng1, __rng2);

        using _ValueType = oneapi::dpl::__internal::__value_t<_Range1>;
        return oneapi::dpl::__internal::__ranges::__pattern_transform_reduce(
            __dispatch_tag, std::forward<_ExecutionPolicy>(__exec), views::all_read(std::forward<_Range1>(__rng1)),
            views::all_read(std::forward<_Range2>(__rng2)), std::move(__init), std::plus<_ValueType>(),
            std::multiplies<_ValueType>());
    }

    template <typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _BinaryOperation2, typename _Tp,
              typename _BinaryOperation1>
    oneapi::dpl::__internal::__enable_if_execution_policy<_ExecutionPolicy, _Tp>
    operator()(_ExecutionPolicy&& __exec, _Range1&& __rng1, _Range2&& __rng2, _Tp __init,
               _BinaryOperation1 __binary_op1, _BinaryOperation2 __binary_op2) const
    {
        const auto __dispatch_tag = oneapi::dpl::__ranges::__select_backend(__exec, __rng1, __rng2);

        return oneapi::dpl::__internal::__ranges::__pattern_transform_reduce(
            __dispatch_tag, std::forward<_ExecutionPolicy>(__exec), views::all_read(std::forward<_Range1>(__rng1)),
            views::all_read(std::forward<_Range2>(__rng2)), std::move(__init), __binary_op1, __binary_op2);
    }

    template <typename _ExecutionPolicy, typename _Range, typename _UnaryOperation, typename _Tp,
              typename _BinaryOperation>
    oneapi::dpl::__internal::__enable_if_execution_policy<_ExecutionPolicy, _Tp>
    operator()(_ExecutionPolicy&& __exec, _Range&& __rng, _Tp __init, _BinaryOperation __binary_op,
               _UnaryOperation __unary_op) const
    {
        const auto __dispatch_tag = oneapi::dpl::__ranges::__select_backend(__exec, __rng);

        return oneapi::dpl::__internal::__ranges::__pattern_transform_reduce(
            __dispatch_tag, std::forward<_ExecutionPolicy>(__exec), views::all_read(std::forward<_Range>(__rng)),
            std::move(__init), __binary_op, __unary_op);
    }
#endif // _ONEDPL_HETERO_BACKEND
}; //__transform_reduce_fn
inline constexpr __internal::__transform_reduce_fn transform_reduce;

#if _ONEDPL_HETERO_BACKEND

// [reduce]

template <typename _ExecutionPolicy, typename _Range, typename _Tp, typename _BinaryOperation>
oneapi::dpl::__internal::__enable_if_execution_policy<_ExecutionPolicy, _Tp>
reduce(_ExecutionPolicy&& __exec, _Range&& __rng, _Tp __init, _BinaryOperation __binary_op)
{
    return transform_reduce(std::forward<_ExecutionPolicy>(__exec), std::forward<_Range>(__rng), std::move(__init),
                            __binary_op, oneapi::dpl::identity{});
}

template <typename _ExecutionPolicy, typename _Range, typename _Tp>
oneapi::dpl::__internal::__enable_if_execution_policy<_ExecutionPolicy, _Tp>
reduce(_ExecutionPolicy&& __exec, _Range&& __rng, _Tp __init)
{
    return transform_reduce(std::forward<_ExecutionPolicy>(__exec), std::forward<_Range>(__rng), std::move(__init),
                            std::plus<_Tp>(), oneapi::dpl::identity{});
}

template <typename _ExecutionPolicy, typename _Range>
oneapi::dpl::__internal::__enable_if_execution_policy<_ExecutionPolicy, oneapi::dpl::__internal::__value_t<_Range>>
reduce(_ExecutionPolicy&& __exec, _Range&& __rng)
{
    using _ValueType = oneapi::dpl::__internal::__value_t<_Range>;
    return transform_reduce(std::forward<_ExecutionPolicy>(__exec), std::forward<_Range>(__rng), _ValueType{},
                            std::plus<_ValueType>(), oneapi::dpl::identity{});
}

// [exclusive.scan]

template <typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _Tp>
oneapi::dpl::__internal::__enable_if_execution_policy<_ExecutionPolicy,
                                                      oneapi::dpl::__internal::__difference_t<_Range2>>
exclusive_scan(_ExecutionPolicy&& __exec, _Range1&& __rng1, _Range2&& __rng2, _Tp __init)
{
    return transform_exclusive_scan(std::forward<_ExecutionPolicy>(__exec), std::forward<_Range1>(__rng1),
                                    std::forward<_Range2>(__rng2), __init, std::plus<_Tp>(), oneapi::dpl::identity{});
}

template <typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _Tp, typename _BinaryOperation>
oneapi::dpl::__internal::__enable_if_execution_policy<_ExecutionPolicy,
                                                      oneapi::dpl::__internal::__difference_t<_Range2>>
exclusive_scan(_ExecutionPolicy&& __exec, _Range1&& __rng1, _Range2&& __rng2, _Tp __init, _BinaryOperation __binary_op)
{
    return transform_exclusive_scan(std::forward<_ExecutionPolicy>(__exec), std::forward<_Range1>(__rng1),
                                    std::forward<_Range2>(__rng2), __init, __binary_op, oneapi::dpl::identity{});
}

// [inclusive.scan]

template <typename _ExecutionPolicy, typename _Range1, typename _Range2>
oneapi::dpl::__internal::__enable_if_execution_policy<_ExecutionPolicy,
                                                      oneapi::dpl::__internal::__difference_t<_Range2>>
inclusive_scan(_ExecutionPolicy&& __exec, _Range1&& __rng1, _Range2&& __rng2)
{
    using _ValueType = oneapi::dpl::__internal::__value_t<_Range1>;
    return transform_inclusive_scan(std::forward<_ExecutionPolicy>(__exec), std::forward<_Range1>(__rng1),
                                    std::forward<_Range2>(__rng2), std::plus<_ValueType>(), oneapi::dpl::identity{});
}

template <typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _BinaryOperation>
oneapi::dpl::__internal::__enable_if_execution_policy<_ExecutionPolicy,
                                                      oneapi::dpl::__internal::__difference_t<_Range2>>
inclusive_scan(_ExecutionPolicy&& __exec, _Range1&& __rng1, _Range2&& __rng2, _BinaryOperation __binary_op)
{
    return transform_inclusive_scan(std::forward<_ExecutionPolicy>(__exec), std::forward<_Range1>(__rng1),
                                    std::forward<_Range2>(__rng2), __binary_op, oneapi::dpl::identity{});
}

template <typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _Tp, typename _BinaryOperation>
oneapi::dpl::__internal::__enable_if_execution_policy<_ExecutionPolicy,
                                                      oneapi::dpl::__internal::__difference_t<_Range2>>
inclusive_scan(_ExecutionPolicy&& __exec, _Range1&& __rng1, _Range2&& __rng2, _BinaryOperation __binary_op, _Tp __init)
{
    return transform_inclusive_scan(std::forward<_ExecutionPolicy>(__exec), std::forward<_Range1>(__rng1),
                                    std::forward<_Range2>(__rng2), __binary_op, oneapi::dpl::identity{}, __init);
}

// [transform.exclusive.scan]

template <typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _Tp, typename _BinaryOperation,
          typename _UnaryOperation>
oneapi::dpl::__internal::__enable_if_execution_policy<_ExecutionPolicy,
                                                      oneapi::dpl::__internal::__difference_t<_Range2>>
transform_exclusive_scan(_ExecutionPolicy&& __exec, _Range1&& __rng1, _Range2&& __rng2, _Tp __init,
                         _BinaryOperation __binary_op, _UnaryOperation __unary_op)
{
    const auto __dispatch_tag = oneapi::dpl::__ranges::__select_backend(__exec, __rng1, __rng2);

    return oneapi::dpl::__internal::__ranges::__pattern_transform_scan(
        __dispatch_tag, ::std::forward<_ExecutionPolicy>(__exec), views::all_read(::std::forward<_Range1>(__rng1)),
        views::all_write(::std::forward<_Range2>(__rng2)), __unary_op, __init, __binary_op,
        /*inclusive=*/::std::false_type());
}

// [transform.inclusive.scan]

template <typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _BinaryOperation,
          typename _UnaryOperation, typename _Tp>
oneapi::dpl::__internal::__enable_if_execution_policy<_ExecutionPolicy,
                                                      oneapi::dpl::__internal::__difference_t<_Range2>>
transform_inclusive_scan(_ExecutionPolicy&& __exec, _Range1&& __rng1, _Range2&& __rng2, _BinaryOperation __binary_op,
                         _UnaryOperation __unary_op, _Tp __init)
{
    const auto __dispatch_tag = oneapi::dpl::__ranges::__select_backend(__exec, __rng1, __rng2);

    return oneapi::dpl::__internal::__ranges::__pattern_transform_scan(
        __dispatch_tag, ::std::forward<_ExecutionPolicy>(__exec), views::all_read(::std::forward<_Range1>(__rng1)),
        views::all_write(::std::forward<_Range2>(__rng2)), __unary_op, __init, __binary_op,
        /*inclusive=*/::std::true_type());
}

template <typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _UnaryOperation,
          typename _BinaryOperation>
oneapi::dpl::__internal::__enable_if_execution_policy<_ExecutionPolicy,
                                                      oneapi::dpl::__internal::__difference_t<_Range2>>
transform_inclusive_scan(_ExecutionPolicy&& __exec, _Range1&& __rng1, _Range2&& __rng2, _BinaryOperation __binary_op,
                         _UnaryOperation __unary_op)
{
    const auto __dispatch_tag = oneapi::dpl::__ranges::__select_backend(__exec, __rng1, __rng2);

    return oneapi::dpl::__internal::__ranges::__pattern_transform_scan(
        __dispatch_tag, ::std::forward<_ExecutionPolicy>(__exec), views::all_read(::std::forward<_Range1>(__rng1)),
        views::all_write(::std::forward<_Range2>(__rng2)), __unary_op, __binary_op, /*inclusive=*/::std::true_type());
}

#endif //_ONEDPL_HETERO_BACKEND

} // namespace ranges
} // namespace experimental

} // namespace dpl
} // namespace oneapi

#endif // _ONEDPL_GLUE_NUMERIC_RANGES_IMPL_H
