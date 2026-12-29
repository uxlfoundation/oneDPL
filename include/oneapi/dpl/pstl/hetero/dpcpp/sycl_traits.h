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

// This file contains some specialization SYCL traits for some oneDPL types.
//
// Fancy iterators and internal functors which are device copyable when their
// template arguments are also device copyable should be explicitly specialized
// as such. This is important when template argument member variables may be
// device copyable but not trivially copyable.
// Include this header before a kernel submit SYCL code.

#ifndef _ONEDPL_SYCL_TRAITS_H
#define _ONEDPL_SYCL_TRAITS_H

#if _ONEDPL_CPP20_RANGES_PRESENT
#    include <ranges>
#endif

#if _ONEDPL_SYCL_DEVICE_COPYABLE_SPECIALIZATION_BROKEN
// Prior to the particular version of SYCL library implementation, sycl::is_device_copyable relied upon a second
// template parameter to resolve ambiguity with the general is_trivially_copyable trait. This does not follow the SYCL
// specification, but is required to support older versions of SYCL library. Without this workaround, the user will face a
// compile time error of ambiguous partial template specialization.
#    define _ONEDPL_SPECIALIZE_FOR(TYPE, ...)                                                                          \
        TYPE<__VA_ARGS__>, std::enable_if_t<!std::is_trivially_copyable_v<TYPE<__VA_ARGS__>>>
#else
#    define _ONEDPL_SPECIALIZE_FOR(TYPE, ...) TYPE<__VA_ARGS__>
#endif

// namespaces in this file:
//      namespace oneapi::dpl::__internal
//      namespace oneapi::dpl::__internal::__ranges
//      namespace oneapi::dpl::ranges::__internal
//      namespace oneapi::dpl::experimental::ranges::__internal
//      namespace oneapi::dpl::__par_backend_hetero
//      namespace oneapi::dpl::unseq_backend
//      namespace oneapi::dpl::internal
//      namespace oneapi::dpl

namespace oneapi::dpl::__internal
{

template <typename... _Ts>
struct __are_all_device_copyable : std::conjunction<sycl::is_device_copyable<_Ts>...>
{
};

template <typename _Pred>
class __not_pred;

template <typename _Pred>
class __reorder_pred;

template <typename _Pred>
class __pred_at_index;

template <typename _Pred, bool _Flag>
class __unique_at_index;

template <typename _Tp>
class __equal_value;

template <typename _Tp>
class __not_equal_value;

template <typename _Tp>
class __set_value;

template <typename _F, typename _Proj>
struct __unary_op;

template <typename _F, typename _Proj1, typename _Proj2>
struct __binary_op;

template <typename _Pred, typename _RevTag>
class __transform_functor;

template <typename _UnaryOper, typename _UnaryPred>
class __transform_if_unary_functor;

template <typename _BinaryOper, typename _BinaryPred>
class __transform_if_binary_functor;

template <typename _Tp, typename _Pred>
class __replace_functor;

template <typename _Tp, typename _Pred>
class __replace_copy_functor;

template <typename _Generator>
struct generate_functor;

template <typename _Tp, typename _Pred>
struct __search_n_unary_predicate;

template <class _Comp>
struct __is_heap_check;

template <class _Tag, typename _Tp, typename>
struct __brick_fill;

template <class _Tag, typename _Tp, typename>
struct __brick_fill_n;

template <typename... T>
struct tuple;

template <typename InputIterator, typename StrictWeakOrdering, typename _ValueType>
struct __lower_bound_impl_fn;

template <typename InputIterator, typename StrictWeakOrdering, typename _ValueType>
struct __upper_bound_impl_fn;

template <typename InputIterator, typename StrictWeakOrdering, typename _ValueType>
struct __binary_search_impl_fn;

#if _ONEDPL_CPP20_RANGES_PRESENT
template <typename _T, typename _Proj>
struct __ranges_equal_value;
#endif

template <typename _ReduceValueType, typename _Compare>
struct __pattern_min_element_reduce_fn;

template <typename _Compare, typename _ReduceValueType>
struct __pattern_minmax_element_reduce_fn;

template <typename _Predicate>
struct __pattern_count_transform_fn;

template <typename _Predicate>
struct __pattern_is_partitioned_transform_fn;

template <typename _Compare, typename _ReduceValueType>
struct __pattern_lexicographical_compare_transform_fn;

template <typename _Tp>
struct __pattern_search_n_fn;

template <typename _BinaryPredicate>
struct __parallel_reduce_by_segment_fallback_fn1;

template <typename _BinaryPredicate>
struct __parallel_reduce_by_segment_fallback_fn2;

template <typename _ValueType, typename _FlagType, typename _BinaryOp>
struct __segmented_scan_fun;

template <typename _T, typename _Predicate>
struct __replace_if_fun;

template <typename Output1, typename Output2>
class scatter_and_accumulate_fun;

} // namespace oneapi::dpl::__internal

template <typename _Pred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__not_pred, _Pred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Pred>
{
};

template <typename _Pred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__reorder_pred, _Pred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Pred>
{
};

template <typename _Pred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__pred_at_index, _Pred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Pred>
{
};

template <typename _Pred, bool _Flag>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__unique_at_index, _Pred, _Flag)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Pred>
{
};

template <typename _Tp>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__equal_value, _Tp)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Tp>
{
};

template <typename _Tp>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__not_equal_value, _Tp)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Tp>
{
};

template <typename _Tp>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__set_value, _Tp)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Tp>
{
};

template <typename _F, typename _Proj>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__unary_op, _F, _Proj)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_F, _Proj>
{
};

template <typename _F, typename _Proj1, typename _Proj2>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__binary_op, _F, _Proj1, _Proj2)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_F, _Proj1, _Proj2>
{
};

template <typename _Pred, typename _RevTag>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__transform_functor, _Pred, _RevTag)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Pred>
{
};

template <typename _UnaryOper, typename _UnaryPred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__transform_if_unary_functor,
                                                       _UnaryOper, _UnaryPred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_UnaryOper, _UnaryPred>
{
};

template <typename _BinaryOper, typename _BinaryPred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__transform_if_binary_functor,
                                                       _BinaryOper, _BinaryPred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryOper, _BinaryPred>
{
};

template <typename _Tp, typename _Pred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__replace_functor, _Tp, _Pred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Tp, _Pred>
{
};

template <typename _Tp, typename _Pred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__replace_copy_functor, _Tp, _Pred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Tp, _Pred>
{
};

template <typename _Generator>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::generate_functor, _Generator)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Generator>
{
};

template <class _Tag, typename _Tp, typename _EnableIfPlaceholder>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__brick_fill, _Tag, _Tp,
                                                       _EnableIfPlaceholder)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Tp>
{
};

template <class _Tag, typename _Tp, typename _EnableIfPlaceholder>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__brick_fill_n, _Tag, _Tp,
                                                       _EnableIfPlaceholder)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Tp>
{
};

template <typename _Tp, typename _Pred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__search_n_unary_predicate, _Tp, _Pred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Tp, _Pred>
{
};

template <class _Comp>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__is_heap_check, _Comp)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Comp>
{
};

template <typename... _Types>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::tuple, _Types...)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Types...>
{
};

template <typename InputIterator, typename StrictWeakOrdering, typename _ValueType>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__lower_bound_impl_fn, InputIterator,
                                                       StrictWeakOrdering, _ValueType)>
    : oneapi::dpl::__internal::__are_all_device_copyable<InputIterator, StrictWeakOrdering, _ValueType>
{
};

template <typename InputIterator, typename StrictWeakOrdering, typename _ValueType>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__upper_bound_impl_fn, InputIterator,
                                                       StrictWeakOrdering, _ValueType)>
    : oneapi::dpl::__internal::__are_all_device_copyable<InputIterator, StrictWeakOrdering, _ValueType>
{
};

template <typename InputIterator, typename StrictWeakOrdering, typename _ValueType>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__binary_search_impl_fn, InputIterator,
                                                       StrictWeakOrdering, _ValueType)>
    : oneapi::dpl::__internal::__are_all_device_copyable<InputIterator, StrictWeakOrdering, _ValueType>
{
};

#if _ONEDPL_CPP20_RANGES_PRESENT
template <typename _T, typename _Proj>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__ranges_equal_value, _T, _Proj)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_T, _Proj>
{
};
#endif

template <typename _ReduceValueType, typename _Compare>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__pattern_min_element_reduce_fn,
                                                       _ReduceValueType, _Compare)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_ReduceValueType, _Compare>
{
};

template <typename _Compare, typename _ReduceValueType>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__pattern_minmax_element_reduce_fn,
                                                       _Compare, _ReduceValueType)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Compare, _ReduceValueType>
{
};

template <typename _Predicate>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__pattern_count_transform_fn,
                                                       _Predicate)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Predicate>
{
};

template <typename _Predicate>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__pattern_is_partitioned_transform_fn,
                                                       _Predicate)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Predicate>
{
};

template <typename _Compare, typename _ReduceValueType>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__internal::__pattern_lexicographical_compare_transform_fn, _Compare, _ReduceValueType)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Compare, _ReduceValueType>
{
};

template <typename _Tp>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__pattern_search_n_fn, _Tp)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Tp>
{
};

template <typename _BinaryPredicate>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__internal::__parallel_reduce_by_segment_fallback_fn1, _BinaryPredicate)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryPredicate>
{
};

template <typename _BinaryPredicate>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__internal::__parallel_reduce_by_segment_fallback_fn2, _BinaryPredicate)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryPredicate>
{
};

template <typename _ValueType, typename _FlagType, typename _BinaryOp>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__segmented_scan_fun, _ValueType,
                                                       _FlagType, _BinaryOp)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryOp>
{
};

template <typename _T, typename _Predicate>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__replace_if_fun, _T, _Predicate)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_T, _Predicate>
{
};

template <typename Output1, typename Output2>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::scatter_and_accumulate_fun, Output1,
                                                       Output2)>
    : oneapi::dpl::__internal::__are_all_device_copyable<Output1, Output2>
{
};

namespace oneapi::dpl::__internal::__ranges
{

template <typename _Tp>
struct __pattern_search_n_fn;

} // namespace oneapi::dpl::__internal::__ranges

template <typename _Tp>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::__ranges::__pattern_search_n_fn, _Tp)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Tp>
{
};

namespace oneapi::dpl::experimental::ranges::__internal
{

template <typename _UnaryOperation>
struct __transform_fn;

template <typename _BinaryOperation>
struct __transform_fn2;

} // namespace oneapi::dpl::experimental::ranges::__internal

template <typename _UnaryOperation>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::experimental::ranges::__internal::__transform_fn,
                                                       _UnaryOperation)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_UnaryOperation>
{
};

template <typename _BinaryOperation>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::experimental::ranges::__internal::__transform_fn2,
                                                       _BinaryOperation)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryOperation>
{
};

namespace oneapi::dpl::__par_backend_hetero
{

template <typename _UnaryOp, typename _InitType>
struct __gen_transform_input;

template <typename _BinaryPred>
struct __gen_red_by_seg_reduce_input;

template <typename _BinaryPred>
struct __gen_red_by_seg_scan_input;

template <typename _BinaryPred>
struct __gen_scan_by_seg_reduce_input;

template <typename _BinaryPred>
struct __gen_scan_by_seg_scan_input;

template <typename _Predicate, typename _RangeTransform>
struct __gen_mask;

template <typename _BinaryPredicate>
struct __gen_unique_mask;

template <typename _GenMask, typename _RetType>
struct __gen_count_mask;

template <typename _GenMask, typename _RetType, typename _RangeTransform>
struct __gen_expand_count_mask;

template <typename _GenMask, typename _RetType>
struct __gen_count_mask_and_copy;

template <typename _GenMask, typename _RetType>
struct __gen_expand_count_mask_from_copy;

template <int32_t __offset, typename _Assign, bool __unique_copy>
struct __write_to_id_if;

template <typename _BinaryPred>
struct __write_red_by_seg;

template <bool __is_inclusive, typename _InitWrapper, typename _BinaryOp>
struct __write_scan_by_seg;

template <typename _Pred, std::size_t __vector_size>
struct __early_exit_find_or;

template <typename _Range, typename _Compare>
struct __leaf_sorter;

template <typename _BinaryOp>
struct __red_by_seg_op;

template <typename _BinaryOp>
struct __scan_by_seg_op;

template <typename _SetOpCount, typename _BoundsProvider, typename _RetType, typename _Compare, typename _Proj1,
          typename _Proj2>
struct __gen_set_balanced_path;

template <typename _SetOpCount, typename _TempData, typename _RetType, typename _Compare, typename _Proj1,
          typename _Proj2>
struct __gen_set_op_from_known_balanced_path;

template <bool __is_inclusive, bool __is_unique_pattern_v, typename _ScanOpsTag, typename _GenReduceInput,
          typename _ReduceOp, typename _InitType, typename _KernelName>
struct __parallel_reduce_then_scan_reduce_submitter;

template <bool _Bounded, bool __is_inclusive, bool __is_unique_pattern_v, typename _ScanOpsTag, typename _ReduceOp,
          typename _GenScanInput, typename _ScanInputTransform, typename _WriteOp, typename _InitType,
          typename _KernelName>
struct __parallel_reduce_then_scan_scan_submitter;

template <typename _GenInput, typename _KernelName>
struct __partition_set_balanced_path_submitter;

template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_short_brick;

template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_chunk_brick;

template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_combine_brick;

template <typename _Acc, typename _KernelName, typename _TailKernelName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_flat_submitter;

template <typename _Acc, typename _KernelName, typename _CappedKernelName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_work_group_submitter;

template <typename _Acc, typename _KernelName, typename _CappedKernelName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_sub_group_submitter;

template <typename _Acc, typename _KernelName, typename _CappedKernelName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_lane_submitter;

template <typename _Acc, typename _BinaryOperation>
struct __segmented_reduce_fixed_one_element;

template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_fixed_short_brick;

template <typename _Acc, typename _KernelName, typename _BinaryOperation>
struct __segmented_reduce_fixed_lane_submitter;

template <typename _Acc, typename _KernelName, typename _BinaryOperation, std::uint32_t _SegmentsPerSubGroup>
struct __segmented_reduce_fixed_sub_group_submitter;

} // namespace oneapi::dpl::__par_backend_hetero

template <typename _UnaryOp, typename _InitType>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__gen_transform_input,
                                                       _UnaryOp, _InitType)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_UnaryOp>
{
};

template <typename _Predicate, typename _RangeTransform>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__gen_mask, _Predicate,
                                                       _RangeTransform)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Predicate>
{
};

template <typename _BinaryPred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__gen_red_by_seg_reduce_input,
                                                       _BinaryPred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryPred>
{
};

template <typename _BinaryPred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__gen_red_by_seg_scan_input,
                                                       _BinaryPred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryPred>
{
};

template <typename _BinaryPred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__gen_scan_by_seg_reduce_input, _BinaryPred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryPred>
{
};

template <typename _BinaryPred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__gen_scan_by_seg_scan_input,
                                                       _BinaryPred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryPred>
{
};

template <typename _BinaryPredicate>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__gen_unique_mask,
                                                       _BinaryPredicate)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryPredicate>
{
};

template <typename _GenMask, typename _RetType>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__gen_count_mask, _GenMask,
                                                       _RetType)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_GenMask>
{
};

template <typename _GenMask, typename _RetType, typename _RangeTransform>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__gen_expand_count_mask,
                                                       _GenMask, _RetType, _RangeTransform)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_GenMask>
{
};

template <typename _GenMask, typename _RetType>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__gen_count_mask_and_copy,
                                                       _GenMask, _RetType)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_GenMask>
{
};

template <typename _GenMask, typename _RetType>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__gen_expand_count_mask_from_copy, _GenMask, _RetType)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_GenMask>
{
};

template <int32_t __offset, typename _Assign, bool __unique_copy>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__write_to_id_if, __offset,
                                                       _Assign, __unique_copy)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Assign>
{
};

template <typename _BinaryPred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__write_red_by_seg,
                                                       _BinaryPred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryPred>
{
};

template <bool __is_inclusive, typename _InitWrapper, typename _BinaryOp>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__write_scan_by_seg,
                                                       __is_inclusive, _InitWrapper, _BinaryOp)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_InitWrapper, _BinaryOp>
{
};

template <typename _Pred, std::size_t __vector_size>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__early_exit_find_or, _Pred,
                                                       __vector_size)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Pred>
{
};

template <typename _Range, typename _Compare>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__leaf_sorter, _Range,
                                                       _Compare)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Range, _Compare>
{
};

template <typename _BinaryOp>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__red_by_seg_op, _BinaryOp)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryOp>
{
};

template <typename _BinaryOp>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__scan_by_seg_op, _BinaryOp)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryOp>
{
};

template <typename _SetOpCount, typename _BoundsProvider, typename _Compare, typename _Proj1, typename _Proj2,
          typename _RetType>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__par_backend_hetero::__gen_set_balanced_path,
                                                       _SetOpCount, _BoundsProvider, _RetType, _Compare, _Proj1,
                                                       _Proj2)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_SetOpCount, _BoundsProvider, _Compare, _Proj1, _Proj2>
{
};

template <typename _SetOpCount, typename _TempData, typename _RetType, typename _Compare, typename _Proj1,
          typename _Proj2>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__gen_set_op_from_known_balanced_path, _SetOpCount, _TempData, _RetType,
    _Compare, _Proj1, _Proj2)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_SetOpCount, _Compare, _Proj1, _Proj2>
{
};

// Submitters that capture member variables via *this into the kernel lambda must have device copyable specializations
// if their members may not be trivially copyable.
template <bool __is_inclusive, bool __is_unique_pattern_v, typename _ScanOpsTag, typename _GenReduceInput,
          typename _ReduceOp, typename _InitType, typename... _KernelName>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__parallel_reduce_then_scan_reduce_submitter, __is_inclusive,
    __is_unique_pattern_v, _ScanOpsTag, _GenReduceInput, _ReduceOp, _InitType, _KernelName...)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_GenReduceInput, _ReduceOp, _InitType>
{
};

template <bool _Bounded, bool __is_inclusive, bool __is_unique_pattern_v, typename _ScanOpsTag, typename _ReduceOp,
          typename _GenScanInput, typename _ScanInputTransform, typename _WriteOp, typename _InitType,
          typename... _KernelName>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__parallel_reduce_then_scan_scan_submitter, _Bounded, __is_inclusive,
    __is_unique_pattern_v, _ScanOpsTag, _ReduceOp, _GenScanInput, _ScanInputTransform, _WriteOp, _InitType,
    _KernelName...)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_ReduceOp, _GenScanInput, _ScanInputTransform, _WriteOp,
                                                         _InitType>
{
};
template <typename _GenInput, typename KernelName>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__partition_set_balanced_path_submitter, _GenInput, KernelName)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_GenInput>
{
};

template <typename _Acc, typename _Size, typename _BinaryOperation>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__segmented_reduce_short_brick, _Acc, _Size, _BinaryOperation)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Size, _Acc, _BinaryOperation>
{
};

template <typename _Acc, typename _Size, typename _BinaryOperation>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__segmented_reduce_chunk_brick, _Acc, _Size, _BinaryOperation)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Size, _Acc, _BinaryOperation>
{
};

template <typename _Acc, typename _Size, typename _BinaryOperation>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__segmented_reduce_combine_brick, _Acc, _Size, _BinaryOperation)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Size, _Acc, _BinaryOperation>
{
};

template <typename _Acc, typename _KernelName, typename _TailKernelName, typename _BinaryOperation, typename _Tuning>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__segmented_reduce_flat_submitter, _Acc, _KernelName, _TailKernelName,
    _BinaryOperation, _Tuning)> : oneapi::dpl::__internal::__are_all_device_copyable<_Acc, _BinaryOperation>
{
};

template <typename _Acc, typename _KernelName, typename _CappedKernelName, typename _BinaryOperation, typename _Tuning>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__segmented_reduce_work_group_submitter, _Acc, _KernelName, _CappedKernelName,
    _BinaryOperation, _Tuning)> : oneapi::dpl::__internal::__are_all_device_copyable<_Acc, _BinaryOperation>
{
};

template <typename _Acc, typename _KernelName, typename _CappedKernelName, typename _BinaryOperation, typename _Tuning>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__segmented_reduce_sub_group_submitter, _Acc, _KernelName, _CappedKernelName,
    _BinaryOperation, _Tuning)> : oneapi::dpl::__internal::__are_all_device_copyable<_Acc, _BinaryOperation>
{
};

template <typename _Acc, typename _KernelName, typename _CappedKernelName, typename _BinaryOperation, typename _Tuning>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__segmented_reduce_lane_submitter, _Acc, _KernelName, _CappedKernelName,
    _BinaryOperation, _Tuning)> : oneapi::dpl::__internal::__are_all_device_copyable<_Acc, _BinaryOperation>
{
};

template <typename _Acc, typename _BinaryOperation>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__segmented_reduce_fixed_one_element, _Acc, _BinaryOperation)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Acc, _BinaryOperation>
{
};

template <typename _Acc, typename _Size, typename _BinaryOperation>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__segmented_reduce_fixed_short_brick, _Acc, _Size, _BinaryOperation)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Size, _Acc, _BinaryOperation>
{
};

template <typename _Acc, typename _KernelName, typename _BinaryOperation>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__segmented_reduce_fixed_lane_submitter, _Acc, _KernelName, _BinaryOperation)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Acc, _BinaryOperation>
{
};

template <typename _Acc, typename _KernelName, typename _BinaryOperation, std::uint32_t _SegmentsPerSubGroup>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(
    oneapi::dpl::__par_backend_hetero::__segmented_reduce_fixed_sub_group_submitter, _Acc, _KernelName,
    _BinaryOperation, _SegmentsPerSubGroup)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Acc, _BinaryOperation>
{
};

namespace oneapi::dpl::unseq_backend
{

template <typename _F>
struct walk_n;

template <typename _F>
struct walk_n_vectors_or_scalars;

template <typename _F>
struct walk_adjacent_difference;

template <typename _Operation1, typename _Operation2, typename _Tp, typename _Commutative, std::uint8_t _VecSize>
struct transform_reduce;

template <typename _BinaryOperation1, typename _Tp>
struct reduce_over_group;

template <typename _Pred>
struct single_match_pred_by_idx;

template <typename _Pred>
struct single_match_pred;

template <typename _Pred>
struct adjacent_match_pred;

template <typename _Pred>
struct multiple_match_pred;

template <typename _Pred, typename _Tp, typename _Size>
struct n_elem_match_pred;

template <typename _Pred>
struct first_match_pred;

template <typename _InitType>
struct __init_value;

template <typename _SizeA, typename _SizeB, typename _Compare, typename _ProjA, typename _ProjB>
struct __brick_includes;

template <typename _BinaryOperator, typename _Size>
struct __brick_reduce_idx;

} // namespace oneapi::dpl::unseq_backend

template <typename _F>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::unseq_backend::walk_n, _F)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_F>
{
};

template <typename _F>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::unseq_backend::walk_n_vectors_or_scalars, _F)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_F>
{
};

template <typename _F>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::unseq_backend::walk_adjacent_difference, _F)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_F>
{
};

template <typename _Operation1, typename _Operation2, typename _Tp, typename _Commutative, std::uint8_t _VecSize>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::unseq_backend::transform_reduce, _Operation1,
                                                       _Operation2, _Tp, _Commutative, _VecSize)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Operation1, _Operation2, _Tp>
{
};

template <typename _BinaryOperation1, typename _Tp>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::unseq_backend::reduce_over_group, _BinaryOperation1,
                                                       _Tp)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryOperation1, _Tp>
{
};

template <typename _Pred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::unseq_backend::single_match_pred_by_idx, _Pred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Pred>
{
};

template <typename _Pred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::unseq_backend::single_match_pred, _Pred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Pred>
{
};

template <typename _Pred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::unseq_backend::adjacent_match_pred, _Pred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Pred>
{
};

template <typename _Pred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::unseq_backend::multiple_match_pred, _Pred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Pred>
{
};

template <typename _Pred, typename _Tp, typename _Size>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::unseq_backend::n_elem_match_pred, _Pred, _Tp,
                                                       _Size)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Pred, _Tp, _Size>
{
};

template <typename _Pred>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::unseq_backend::first_match_pred, _Pred)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Pred>
{
};

template <typename _InitType>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::unseq_backend::__init_value, _InitType)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_InitType>
{
};

template <typename _SizeA, typename _SizeB, typename _Compare, typename _ProjA, typename _ProjB>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::unseq_backend::__brick_includes, _SizeA, _SizeB,
                                                       _Compare, _ProjA, _ProjB)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_SizeA, _SizeB, _Compare, _ProjA, _ProjB>
{
};

template <typename _BinaryOperator, typename _Size>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::unseq_backend::__brick_reduce_idx, _BinaryOperator,
                                                       _Size)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_BinaryOperator, _Size>
{
};

namespace oneapi::dpl::__internal
{

template <sycl::access_mode Mode, typename T, typename Allocator>
struct sycl_iterator;

} // namespace oneapi::dpl::__internal

// sycl_iterator is not device_copyable: it wraps a sycl::buffer and is only usable on the host. This
// specialization is more specialized than any user-provided template <class T> struct is_device_copyable<T>
// specialization, so it takes precedence and keeps sycl_iterator from being mistaken for a directly-passable,
// device-ready iterator.
template <sycl::access_mode Mode, typename T, typename Allocator>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__internal::sycl_iterator, Mode, T, Allocator)>
    : std::false_type
{
};

namespace oneapi::dpl::internal
{

enum class search_algorithm;

template <typename Comp, typename T, search_algorithm func>
struct __custom_brick;

} // namespace oneapi::dpl::internal

template <typename Comp, typename T, oneapi::dpl::internal::search_algorithm func>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::internal::__custom_brick, Comp, T, func)>
    : oneapi::dpl::__internal::__are_all_device_copyable<Comp, T>
{
};

namespace oneapi::dpl
{

template <typename... _Types>
class zip_iterator;

template <typename _Iter, typename _UnaryFunc>
class transform_iterator;

template <typename SourceIterator, typename _Permutation>
class permutation_iterator;

} // namespace oneapi::dpl

template <typename... _Types>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::zip_iterator, _Types...)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Types...>
{
};

template <typename _Iter, typename _UnaryFunc>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::transform_iterator, _Iter, _UnaryFunc)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Iter, _UnaryFunc>
{
};

template <typename SourceIterator, typename _Permutation>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::permutation_iterator, SourceIterator, _Permutation)>
    : oneapi::dpl::__internal::__are_all_device_copyable<SourceIterator, _Permutation>
{
};

// zip_view device copyable specializations

namespace oneapi::dpl::__ranges
{

template <typename... _Ranges>
class zip_view;

} // namespace oneapi::dpl::__ranges

template <typename... _Ranges>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::__ranges::zip_view, _Ranges...)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Ranges...>
{
};

#if _ONEDPL_CPP20_RANGES_PRESENT

namespace oneapi::dpl::ranges::__internal
{

template <std::ranges::input_range... _Views>
    requires((std::ranges::view<_Views> && ...) && (sizeof...(_Views) > 0))
class zip_view;

} // namespace oneapi::dpl::ranges::__internal

template <typename... _Views>
struct sycl::is_device_copyable<_ONEDPL_SPECIALIZE_FOR(oneapi::dpl::ranges::__internal::zip_view, _Views...)>
    : oneapi::dpl::__internal::__are_all_device_copyable<_Views...>
{
};

#endif // _ONEDPL_CPP20_RANGES_PRESENT

#undef _ONEDPL_SPECIALIZE_FOR

#endif // _ONEDPL_SYCL_TRAITS_H
