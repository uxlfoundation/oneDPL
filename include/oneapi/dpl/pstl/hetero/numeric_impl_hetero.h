// -*- C++ -*-
//===-- numeric_impl_hetero.h ---------------------------------------------===//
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

#ifndef _ONEDPL_NUMERIC_IMPL_HETERO_H
#define _ONEDPL_NUMERIC_IMPL_HETERO_H

#include <iterator>
#include "../parallel_backend.h"
#include "../utils.h"
#if _ONEDPL_BACKEND_SYCL
#    include "dpcpp/execution_sycl_defs.h"
#    include "algorithm_impl_hetero.h" // to use __pattern_walk2_brick
#    include "dpcpp/parallel_backend_sycl_reduce_by_segment_fixed.h"
#    include "dpcpp/parallel_backend_sycl_reduce_by_segment_offsets.h"
#    include "dpcpp/parallel_backend_sycl_utils.h"
#    include "dpcpp/unseq_backend_sycl.h"
#endif

namespace oneapi
{
namespace dpl
{
namespace __internal
{

//------------------------------------------------------------------------
// transform_reduce (version with two binary functions)
//------------------------------------------------------------------------

template <typename _BackendTag, typename _ExecutionPolicy, typename _RandomAccessIterator1,
          typename _RandomAccessIterator2, typename _Tp, typename _BinaryOperation1, typename _BinaryOperation2>
_Tp
__pattern_transform_reduce(__hetero_tag<_BackendTag>, _ExecutionPolicy&& __exec, _RandomAccessIterator1 __first1,
                           _RandomAccessIterator1 __last1, _RandomAccessIterator2 __first2, _Tp __init,
                           _BinaryOperation1 __binary_op1, _BinaryOperation2 __binary_op2)
{
    if (__first1 == __last1)
        return __init;

    using _Functor = unseq_backend::walk_n<_BinaryOperation2>;
    using _RepackedTp = __internal::__repacked_tuple_t<_Tp>;

    auto __n = __last1 - __first1;
    auto __keep1 = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::read>();
    auto __buf1 = __keep1(__first1, __last1);
    auto __keep2 = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::read>();
    auto __buf2 = __keep2(__first2, __first2 + __n);

    return oneapi::dpl::__par_backend_hetero::__parallel_transform_reduce<_RepackedTp,
                                                                          std::true_type /*is_commutative*/>(
               _BackendTag{}, std::forward<_ExecutionPolicy>(__exec), __binary_op1, _Functor{__binary_op2},
               unseq_backend::__init_value<_RepackedTp>{__init}, __buf1.all_view(), __buf2.all_view());
}

//------------------------------------------------------------------------
// transform_reduce (with unary and binary functions)
//------------------------------------------------------------------------

template <typename _BackendTag, typename _ExecutionPolicy, typename _ForwardIterator, typename _Tp,
          typename _BinaryOperation, typename _UnaryOperation>
_Tp
__pattern_transform_reduce(__hetero_tag<_BackendTag>, _ExecutionPolicy&& __exec, _ForwardIterator __first,
                           _ForwardIterator __last, _Tp __init, _BinaryOperation __binary_op,
                           _UnaryOperation __unary_op)
{
    if (__first == __last)
        return __init;

    using _Functor = unseq_backend::walk_n<_UnaryOperation>;
    using _RepackedTp = __internal::__repacked_tuple_t<_Tp>;

    auto __keep = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::read>();
    auto __buf = __keep(__first, __last);

    return oneapi::dpl::__par_backend_hetero::__parallel_transform_reduce<_RepackedTp,
                                                                          std::true_type /*is_commutative*/>(
               _BackendTag{}, std::forward<_ExecutionPolicy>(__exec), __binary_op, _Functor{__unary_op},
               unseq_backend::__init_value<_RepackedTp>{__init}, __buf.all_view());
}

//------------------------------------------------------------------------
// transform_scan
//------------------------------------------------------------------------

#if _ONEDPL_BACKEND_SYCL
template <sycl::access::mode _Mode1, sycl::access::mode _Mode2, typename _T, typename _Allocator>
bool
__iterators_possibly_equal(const sycl_iterator<_Mode1, _T, _Allocator>& __it1,
                           const sycl_iterator<_Mode2, _T, _Allocator>& __it2)
{
    const auto buf1 = __it1.get_buffer();
    const auto buf2 = __it2.get_buffer();

    // If two different sycl iterators belongs to the different sycl buffers, they are different
    if (buf1 != buf2)
        return false;

    // We are unable to compare two sycl_iterator's if one of them is sub_buffer and assume that
    // two different sycl iterators are equal.
    if (buf1.is_sub_buffer() || buf2.is_sub_buffer())
        return true;

    return __it1 == __it2;
}
#endif // _ONEDPL_BACKEND_SYCL

template <typename _BackendTag, typename _ExecutionPolicy, typename _Iterator1, typename _Iterator2,
          typename _UnaryOperation, typename _InitType, typename _BinaryOperation, typename _Inclusive>
_Iterator2
__pattern_transform_scan_base(__hetero_tag<_BackendTag> __tag, _ExecutionPolicy&& __exec, _Iterator1 __first,
                              _Iterator1 __last, _Iterator2 __result, _UnaryOperation __unary_op, _InitType __init,
                              _BinaryOperation __binary_op, _Inclusive)
{
    if (__first == __last)
        return __result;

    const auto __n = __last - __first;

    auto __keep1 = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::read>();
    auto __buf1 = __keep1(__first, __last);

    auto __keep2 = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::write,
                                                           /*_IsNoInitRequested=*/true>();
    auto __buf2 = __keep2(__result, __result + __n);

    oneapi::dpl::__par_backend_hetero::__parallel_transform_scan(
        _BackendTag{}, ::std::forward<_ExecutionPolicy>(__exec), __buf1.all_view(), __buf2.all_view(), __n, __unary_op,
        __init, __binary_op, _Inclusive{})
        .__checked_deferrable_wait();

    return __result + __n;
}
template <typename _BackendTag, typename _ExecutionPolicy, typename _Iterator1, typename _Iterator2,
          typename _UnaryOperation, typename _Type, typename _BinaryOperation, typename _Inclusive>
_Iterator2
__pattern_transform_scan(__hetero_tag<_BackendTag> __tag, _ExecutionPolicy&& __exec, _Iterator1 __first,
                         _Iterator1 __last, _Iterator2 __result, _UnaryOperation __unary_op, _Type __init,
                         _BinaryOperation __binary_op, _Inclusive)
{
    using _RepackedType = __internal::__repacked_tuple_t<_Type>;
    using _InitType = unseq_backend::__init_value<_RepackedType>;

    return __pattern_transform_scan_base(__tag, ::std::forward<_ExecutionPolicy>(__exec), __first, __last, __result,
                                         __unary_op, _InitType{__init}, __binary_op, _Inclusive{});
}

// scan without initial element
template <typename _BackendTag, typename _ExecutionPolicy, typename _Iterator1, typename _Iterator2,
          typename _UnaryOperation, typename _BinaryOperation, typename _Inclusive>
_Iterator2
__pattern_transform_scan(__hetero_tag<_BackendTag> __tag, _ExecutionPolicy&& __exec, _Iterator1 __first,
                         _Iterator1 __last, _Iterator2 __result, _UnaryOperation __unary_op,
                         _BinaryOperation __binary_op, _Inclusive)
{
    using _Type = typename ::std::iterator_traits<_Iterator1>::value_type;
    using _RepackedType = __internal::__repacked_tuple_t<_Type>;
    using _InitType = unseq_backend::__no_init_value<_RepackedType>;

    return __pattern_transform_scan_base(__tag, ::std::forward<_ExecutionPolicy>(__exec), __first, __last, __result,
                                         __unary_op, _InitType{}, __binary_op, _Inclusive{});
}

//------------------------------------------------------------------------
// adjacent_difference
//------------------------------------------------------------------------

// a wrapper for the policy is required to avoid the kernel naming issue
template <typename Name>
struct adjacent_difference_wrapper
{
};

template <typename _BackendTag, typename _ExecutionPolicy, typename _ForwardIterator1, typename _ForwardIterator2,
          typename _BinaryOperation>
_ForwardIterator2
__pattern_adjacent_difference(__hetero_tag<_BackendTag>, _ExecutionPolicy&& __exec, _ForwardIterator1 __first,
                              _ForwardIterator1 __last, _ForwardIterator2 __d_first, _BinaryOperation __op)
{
    auto __n = __last - __first;
    if (__n <= 0)
        return __d_first;

    _ForwardIterator2 __d_last = __d_first + __n;

#if !__SYCL_UNNAMED_LAMBDA__
    // if we have the only element, just copy it according to the specification
    if (__n == 1)
    {
        auto __wrapped_policy = __par_backend_hetero::make_wrapped_policy<adjacent_difference_wrapper>(
            ::std::forward<_ExecutionPolicy>(__exec));

        __internal::__pattern_walk2_brick(__hetero_tag<_BackendTag>{}, __wrapped_policy, __first, __last, __d_first,
                                          __internal::__brick_copy<__hetero_tag<_BackendTag>>{});
    }
    else
#endif
    {
        oneapi::dpl::__internal::__transform_functor<_BinaryOperation, std::true_type> __fn{__op};

        auto __keep1 = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::read>();
        auto __buf1 = __keep1(__first, __last);
        auto __keep2 = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::write,
                                                               /*_IsNoInitRequested=*/true>();
        auto __buf2 = __keep2(__d_first, __d_last);

        using _Function = unseq_backend::walk_adjacent_difference<decltype(__fn)>;

        oneapi::dpl::__par_backend_hetero::__parallel_for(_BackendTag{}, __exec,
                                                          _Function{__fn, static_cast<std::size_t>(__n)}, __n,
                                                          __buf1.all_view(), __buf2.all_view())
            .__checked_deferrable_wait();
    }

    return __d_last;
}

//------------------------------------------------------------------------
// segmented numeric algorithms
//------------------------------------------------------------------------

template <typename _Name>
struct __copy_keys_values_wrapper;

template <typename _BackendTag, typename _ExecutionPolicy, typename _Iterator1, typename _Iterator2,
          typename _Iterator3, typename _Iterator4, typename _BinaryPredicate, typename _BinaryOperator>
typename std::iterator_traits<_Iterator3>::difference_type
__pattern_reduce_by_segment(__hetero_tag<_BackendTag> __tag, _ExecutionPolicy&& __exec, _Iterator1 __keys_first,
                            _Iterator1 __keys_last, _Iterator2 __values_first, _Iterator3 __out_keys_first,
                            _Iterator4 __out_values_first, _BinaryPredicate __binary_pred, _BinaryOperator __binary_op)
{
    const std::size_t __n = std::distance(__keys_first, __keys_last);

    if (__n == 0)
        return 0;

    if (__n == 1)
    {
        __brick_copy<__hetero_tag<_BackendTag>> __copy_op{};

        oneapi::dpl::__internal::__pattern_walk2_n(
            __tag, oneapi::dpl::__par_backend_hetero::make_wrapped_policy<__copy_keys_values_wrapper>(__exec),
            oneapi::dpl::make_zip_iterator(__keys_first, __values_first), 1,
            oneapi::dpl::make_zip_iterator(__out_keys_first, __out_values_first), __copy_op);

        return 1;
    }

    auto __keep_keys = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::read>();
    auto __keys = __keep_keys(__keys_first, __keys_last);
    auto __keep_values = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::read>();
    auto __values = __keep_values(__values_first, __values_first + __n);
    auto __keep_key_outputs = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::read_write>();
    auto __out_keys = __keep_key_outputs(__out_keys_first, __out_keys_first + __n);
    auto __keep_value_outputs =
        oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::read_write>();
    auto __out_values = __keep_value_outputs(__out_values_first, __out_values_first + __n);
    return oneapi::dpl::__par_backend_hetero::__parallel_reduce_by_segment(
        _BackendTag{}, std::forward<_ExecutionPolicy>(__exec), __keys.all_view(), __values.all_view(),
        __out_keys.all_view(), __out_values.all_view(), __binary_pred, __binary_op);
}

//------------------------------------------------------------------------
// reduce_by_segment with segments defined by offsets
//------------------------------------------------------------------------

template <typename _BackendTag, typename _ExecutionPolicy, typename _RandomAccessInputIt, typename _SegmentNum,
          typename _RandomAccessOffsetIt, typename _RandomAccessOutputIt, typename _InitType, typename _BinaryOperation>
_RandomAccessOutputIt
__pattern_reduce_by_segment_offsets(__hetero_tag<_BackendTag>, _ExecutionPolicy&& __exec, _RandomAccessInputIt __first,
                                    _RandomAccessInputIt __last, _RandomAccessOutputIt __result,
                                    _SegmentNum __num_segments, _RandomAccessOffsetIt __offsets, _InitType __init,
                                    _BinaryOperation __binary_op)
{
    if (__num_segments <= 0)
        return __result;

    using _Acc = __reduction_accumulator_t<_BinaryOperation, _RandomAccessInputIt, _InitType>;
    // The type of the index arithmetic; signed, as a reversed segment has a negative length. At least 64-bit: an
    // unsigned count of segments fits, and the GPU paths choose 32-bit indices only where the sums past the sizes fit
    using _Size = std::common_type_t<std::int64_t, std::make_signed_t<decltype((__last - __first) + __num_segments)>>;

    // Converted once, on the host: every kernel starts from this accumulator
    _Acc __init_acc = std::move(__init);

    // Not no_init: the short and the long segments are written by different kernels
    auto __keep_result = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::write>();
    auto __result_buf = __keep_result(__result, __result + __num_segments);

    if (__first == __last)
    {
        __par_backend_hetero::__parallel_reduce_by_segment_offsets_fill(
            _BackendTag{}, std::forward<_ExecutionPolicy>(__exec), __result_buf.all_view(), _Size(__num_segments),
            __init_acc);
        return __result + __num_segments;
    }

    auto __keep_input = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::read>();
    auto __input_buf = __keep_input(__first, __last);
    auto __keep_offsets = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::read>();
    auto __offsets_buf = __keep_offsets(__offsets, __offsets + __num_segments + 1);

    __par_backend_hetero::__parallel_reduce_by_segment_offsets<_Acc>{}(
        _BackendTag{}, std::forward<_ExecutionPolicy>(__exec), __input_buf.all_view(), __offsets_buf.all_view(),
        __result_buf.all_view(), _Size(__last - __first), _Size(__num_segments), std::move(__init_acc), __binary_op);

    return __result + __num_segments;
}

#if _ONEDPL_FPGA_DEVICE
template <typename _ExecutionPolicy, typename _RandomAccessInputIt, typename _SegmentNum,
          typename _RandomAccessOffsetIt, typename _RandomAccessOutputIt, typename _InitType, typename _BinaryOperation>
_RandomAccessOutputIt
__pattern_reduce_by_segment_offsets(__hetero_tag<__fpga_backend_tag>, _ExecutionPolicy&&, _RandomAccessInputIt,
                                    _RandomAccessInputIt, _RandomAccessOutputIt __result, _SegmentNum,
                                    _RandomAccessOffsetIt, _InitType, _BinaryOperation)
{
    static_assert(__always_false_v<_ExecutionPolicy>, "reduce_by_segment with offsets does not support FPGA policies");
    return __result;
}
#endif // _ONEDPL_FPGA_DEVICE

// The caller returns for no segments and for a negative length
template <typename _BackendTag, typename _ExecutionPolicy, typename _RandomAccessInputIt, typename _SegmentNum,
          typename _SegmentLength, typename _RandomAccessOutputIt, typename _InitType, typename _BinaryOperation>
_RandomAccessOutputIt
__pattern_reduce_by_segment_fixed(__hetero_tag<_BackendTag>, _ExecutionPolicy&& __exec, _RandomAccessInputIt __first,
                                  _RandomAccessInputIt __last, _RandomAccessOutputIt __result,
                                  _SegmentNum __num_segments, _SegmentLength __segment_length, _InitType __init,
                                  _BinaryOperation __binary_op)
{
    using _Acc = __reduction_accumulator_t<_BinaryOperation, _RandomAccessInputIt, _InitType>;
    // The type of the index arithmetic, signed and at least 64-bit as for the offsets
    using _Size = std::common_type_t<std::int64_t, std::make_signed_t<decltype((__last - __first) + __num_segments)>>;

    // Converted once, on the host: every kernel starts from this accumulator
    _Acc __init_acc = std::move(__init);

    const _Size __n = __last - __first;
    // Not longer than the input, so that no segment bound overflows; zero for an empty input
    const _Size __length = __clamp_to_size_and_cast<_Size>(__segment_length, __n);

    // Not no_init: the segments within the input and past it are written by different kernels
    auto __keep_result = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::write>();
    auto __result_buf = __keep_result(__result, __result + __num_segments);

    // A zero length or an empty input: every segment is empty
    if (__length == 0)
    {
        __par_backend_hetero::__parallel_reduce_by_segment_offsets_fill(
            _BackendTag{},
            __par_backend_hetero::make_wrapped_policy<__par_backend_hetero::__segmented_reduce_fixed_empty_wrapper>(
                std::forward<_ExecutionPolicy>(__exec)),
            __result_buf.all_view(), _Size(__num_segments), __init_acc);
        return __result + __num_segments;
    }

    auto __keep_input = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::read>();
    auto __input_buf = __keep_input(__first, __last);

    __par_backend_hetero::__parallel_reduce_by_segment_fixed<_Acc>{}(
        _BackendTag{}, std::forward<_ExecutionPolicy>(__exec), __input_buf.all_view(), __result_buf.all_view(), __n,
        _Size(__num_segments), __length, std::move(__init_acc), __binary_op);

    return __result + __num_segments;
}

#if _ONEDPL_FPGA_DEVICE
template <typename _ExecutionPolicy, typename _RandomAccessInputIt, typename _SegmentNum, typename _SegmentLength,
          typename _RandomAccessOutputIt, typename _InitType, typename _BinaryOperation>
_RandomAccessOutputIt
__pattern_reduce_by_segment_fixed(__hetero_tag<__fpga_backend_tag>, _ExecutionPolicy&&, _RandomAccessInputIt,
                                  _RandomAccessInputIt, _RandomAccessOutputIt __result, _SegmentNum, _SegmentLength,
                                  _InitType, _BinaryOperation)
{
    static_assert(__always_false_v<_ExecutionPolicy>,
                  "reduce_by_segment with fixed-length segments does not support FPGA policies");
    return __result;
}
#endif // _ONEDPL_FPGA_DEVICE

template <typename _BackendTag, typename _Policy, typename _InputIterator1, typename _InputIterator2,
          typename _OutputIterator, typename _BinaryPredicate, typename _Operator, typename _Inclusive,
          typename _InitType>
_OutputIterator
__pattern_scan_by_segment_impl(__hetero_tag<_BackendTag>, _Policy&& __policy, _InputIterator1 __first1,
                               _InputIterator1 __last1, _InputIterator2 __first2, _OutputIterator __result,
                               _BinaryPredicate __binary_pred, _Operator __binary_op, _Inclusive, _InitType __init)
{
    const auto __n = std::distance(__first1, __last1);

    // Check for empty element ranges
    if (__n <= 0)
        return __result;

    namespace __bknd = oneapi::dpl::__par_backend_hetero;

    auto __keep_keys = oneapi::dpl::__ranges::__get_sycl_range<__bknd::access_mode::read>();
    auto __key_buf = __keep_keys(__first1, __last1);
    auto __keep_values = oneapi::dpl::__ranges::__get_sycl_range<__bknd::access_mode::read>();
    auto __value_buf = __keep_values(__first2, __first2 + __n);
    auto __keep_value_outputs = oneapi::dpl::__ranges::__get_sycl_range<__bknd::access_mode::read_write>();
    auto __value_output_buf = __keep_value_outputs(__result, __result + __n);

    __bknd::__parallel_scan_by_segment<_Inclusive::value>(
        _BackendTag{}, std::forward<_Policy>(__policy), __key_buf.all_view(), __value_buf.all_view(),
        __value_output_buf.all_view(), __binary_pred, __binary_op, __init);
    return __result + __n;
}

template <typename _BackendTag, typename _Policy, typename _InputIterator1, typename _InputIterator2,
          typename _OutputIterator, typename _BinaryPredicate, typename _Operator, typename _Inclusive, typename _T>
_OutputIterator
__pattern_scan_by_segment(__hetero_tag<_BackendTag> __tag, _Policy&& __policy, _InputIterator1 __first1,
                          _InputIterator1 __last1, _InputIterator2 __first2, _OutputIterator __result,
                          _BinaryPredicate __binary_pred, _Operator __binary_op, _Inclusive __is_inclusive, _T __init)
{
    return __pattern_scan_by_segment_impl(__tag, std::forward<_Policy>(__policy), __first1, __last1, __first2, __result,
                                          __binary_pred, __binary_op, __is_inclusive,
                                          unseq_backend::__init_value<_T>{__init});
}

template <typename _BackendTag, typename _Policy, typename _InputIterator1, typename _InputIterator2,
          typename _OutputIterator, typename _BinaryPredicate, typename _Operator, typename _Inclusive>
_OutputIterator
__pattern_scan_by_segment(__hetero_tag<_BackendTag> __tag, _Policy&& __policy, _InputIterator1 __first1,
                          _InputIterator1 __last1, _InputIterator2 __first2, _OutputIterator __result,
                          _BinaryPredicate __binary_pred, _Operator __binary_op, _Inclusive __is_inclusive)
{
    return __pattern_scan_by_segment_impl(__tag, std::forward<_Policy>(__policy), __first1, __last1, __first2, __result,
                                          __binary_pred, __binary_op, __is_inclusive, unseq_backend::__no_init_value{});
}

} // namespace __internal
} // namespace dpl
} // namespace oneapi

#endif // _ONEDPL_NUMERIC_IMPL_HETERO_H
