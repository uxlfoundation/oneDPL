/*
 *  Copyright (c) Intel Corporation
 *
 *  Copyright 2008-2013 NVIDIA Corporation
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 */

#ifndef _ONEDPL_BY_SEGMENT_EXTENSION_DEFS_H
#define _ONEDPL_BY_SEGMENT_EXTENSION_DEFS_H

#include "../pstl/onedpl_config.h"
#include <type_traits> // std::is_integral, std::negation, std::decay_t
#include <utility>     // std::pair

namespace oneapi
{
namespace dpl
{

template <typename Policy, typename InputIterator1, typename InputIterator2, typename OutputIterator>
oneapi::dpl::__internal::__enable_if_execution_policy<Policy, OutputIterator>
exclusive_scan_by_segment(Policy&& policy, InputIterator1 first1, InputIterator1 last1, InputIterator2 first2,
                          OutputIterator result);

template <typename Policy, typename InputIterator1, typename InputIterator2, typename OutputIterator, typename T>
oneapi::dpl::__internal::__enable_if_execution_policy<Policy, OutputIterator>
exclusive_scan_by_segment(Policy&& policy, InputIterator1 first1, InputIterator1 last1, InputIterator2 first2,
                          OutputIterator result, T init);

template <typename Policy, typename InputIterator1, typename InputIterator2, typename OutputIterator, typename T,
          typename BinaryPredicate>
oneapi::dpl::__internal::__enable_if_execution_policy<Policy, OutputIterator>
exclusive_scan_by_segment(Policy&& policy, InputIterator1 first1, InputIterator1 last1, InputIterator2 first2,
                          OutputIterator result, T init, BinaryPredicate binary_pred);

template <typename Policy, typename InputIterator1, typename InputIterator2, typename OutputIterator, typename T,
          typename BinaryPredicate, typename BinaryOperator>
oneapi::dpl::__internal::__enable_if_execution_policy<Policy, OutputIterator>
exclusive_scan_by_segment(Policy&& policy, InputIterator1 first1, InputIterator1 last1, InputIterator2 first2,
                          OutputIterator result, T init, BinaryPredicate binary_pred, BinaryOperator binary_op);

template <typename Policy, typename InputIterator1, typename InputIterator2, typename OutputIterator>
oneapi::dpl::__internal::__enable_if_execution_policy<Policy, OutputIterator>
inclusive_scan_by_segment(Policy&& policy, InputIterator1 first1, InputIterator1 last1, InputIterator2 first2,
                          OutputIterator result);

template <typename Policy, typename InputIterator1, typename InputIterator2, typename OutputIterator,
          typename BinaryPredicate>
oneapi::dpl::__internal::__enable_if_execution_policy<Policy, OutputIterator>
inclusive_scan_by_segment(Policy&& policy, InputIterator1 first1, InputIterator1 last1, InputIterator2 first2,
                          OutputIterator result, BinaryPredicate binary_pred);

template <typename Policy, typename InputIterator1, typename InputIterator2, typename OutputIterator,
          typename BinaryPredicate, typename BinaryOperator>
oneapi::dpl::__internal::__enable_if_execution_policy<Policy, OutputIterator>
inclusive_scan_by_segment(Policy&& policy, InputIterator1 first1, InputIterator1 last1, InputIterator2 first2,
                          OutputIterator result, BinaryPredicate binary_pred, BinaryOperator binary_op);

template <typename Policy, typename InputIterator1, typename InputIterator2, typename OutputIterator1,
          typename OutputIterator2>
__internal::__returns<std::pair<OutputIterator1, OutputIterator2>, __internal::__enable_if_execution_policy<Policy>>
reduce_by_segment(Policy&& policy, InputIterator1 first1, InputIterator1 last1, InputIterator2 first2,
                  OutputIterator1 result1, OutputIterator2 result2);

template <typename Policy, typename InputIterator1, typename InputIterator2, typename OutputIterator1,
          typename OutputIterator2, typename BinaryPred>
__internal::__returns<std::pair<OutputIterator1, OutputIterator2>,
    __internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<Policy>>,
                              std::negation<std::is_integral<OutputIterator1>>>>
reduce_by_segment(Policy&& policy, InputIterator1 first1, InputIterator1 last1, InputIterator2 first2,
                  OutputIterator1 result1, OutputIterator2 result2, BinaryPred binary_pred);

template <typename Policy, typename InputIterator1, typename InputIterator2, typename OutputIterator1,
          typename OutputIterator2, typename BinaryPred, typename BinaryOperator>
__internal::__returns<std::pair<OutputIterator1, OutputIterator2>,
    __internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<Policy>>,
                              std::negation<std::is_integral<OutputIterator1>>>>
reduce_by_segment(Policy&& policy, InputIterator1 first1, InputIterator1 last1, InputIterator2 first2,
                  OutputIterator1 result1, OutputIterator2 result2, BinaryPred binary_pred, BinaryOperator binary_op);

namespace experimental
{
// Segments defined by offsets: an integral offsets argument selects the fixed-length overloads below
template <typename Policy, typename InputIterator, typename OutputIterator, typename SegmentNumT,
          typename OffsetIterator, typename T>
__internal::__returns<OutputIterator, __internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<Policy>>,
                                                                std::is_integral<SegmentNumT>,
                                                                std::negation<std::is_integral<OffsetIterator>>>>
reduce_by_segment(Policy&& policy, InputIterator first, InputIterator last, OutputIterator result,
                  SegmentNumT num_segments, OffsetIterator offsets, T init);

template <typename Policy, typename InputIterator, typename OutputIterator, typename SegmentNumT,
          typename OffsetIterator, typename T, typename BinaryOperator>
__internal::__returns<OutputIterator, __internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<Policy>>,
                                                                std::is_integral<SegmentNumT>,
                                                                std::negation<std::is_integral<OffsetIterator>>>>
reduce_by_segment(Policy&& policy, InputIterator first, InputIterator last, OutputIterator result,
                  SegmentNumT num_segments, OffsetIterator offsets, T init, BinaryOperator binary_op);

// Segments of a fixed length
template <typename Policy, typename InputIterator, typename OutputIterator, typename SegmentNumT,
          typename SegmentLengthT, typename T>
__internal::__returns<OutputIterator,
                      __internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<Policy>>,
                                                std::is_integral<SegmentNumT>, std::is_integral<SegmentLengthT>>>
reduce_by_segment(Policy&& policy, InputIterator first, InputIterator last, OutputIterator result,
                  SegmentNumT num_segments, SegmentLengthT segment_length, T init);

template <typename Policy, typename InputIterator, typename OutputIterator, typename SegmentNumT,
          typename SegmentLengthT, typename T, typename BinaryOperator>
__internal::__returns<OutputIterator,
                      __internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<Policy>>,
                                                std::is_integral<SegmentNumT>, std::is_integral<SegmentLengthT>>>
reduce_by_segment(Policy&& policy, InputIterator first, InputIterator last, OutputIterator result,
                  SegmentNumT num_segments, SegmentLengthT segment_length, T init, BinaryOperator binary_op);

} // namespace experimental
} // end namespace dpl
} // end namespace oneapi

#endif // _ONEDPL_BY_SEGMENT_EXTENSION_DEFS_H
