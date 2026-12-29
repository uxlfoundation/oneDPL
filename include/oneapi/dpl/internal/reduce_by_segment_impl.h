/*  Copyright (c) Intel Corporation
 *
 *  Copyright 2008-2013 NVIDIA Corporation
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *
 *  Copyright (c) 2013, NVIDIA CORPORATION.  All rights reserved.
 * 
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the NVIDIA CORPORATION nor the
 *       names of its contributors may be used to endorse or promote products
 *       derived from this software without specific prior written permission.
 * 
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" 
 *  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 *  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
 *  ARE DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
 *  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 *  (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 *  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 *  ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 *  (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 *  SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#ifndef _ONEDPL_REDUCE_BY_SEGMENT_IMPL_H
#define _ONEDPL_REDUCE_BY_SEGMENT_IMPL_H

#include <algorithm> // std::min
#include <cstdint>
#include <type_traits>
#include <utility>
#include <iterator> // std::distance

#include "by_segment_extension_defs.h"

#include "../pstl/glue_numeric_impl.h"
#include "../pstl/glue_algorithm_impl.h" // TODO: replace the use of for_each & transform with __pattern_walk3

#include "../pstl/iterator_impl.h"
#include "function.h"
#include "../pstl/utils.h"

namespace oneapi
{
namespace dpl
{
namespace internal
{

template <typename Name>
class Reduce1;
template <typename Name>
class Reduce2;
template <typename Name>
class Reduce3;
template <typename Name>
class Reduce4;

template <class _Tag, typename Policy, typename InputIterator1, typename InputIterator2, typename OutputIterator1,
          typename OutputIterator2, typename BinaryPred, typename BinaryOperator>
std::pair<OutputIterator1, OutputIterator2>
reduce_by_segment_impl(_Tag, Policy&& policy, InputIterator1 first1, InputIterator1 last1, InputIterator2 first2,
                       OutputIterator1 result1, OutputIterator2 result2, BinaryPred binary_pred,
                       BinaryOperator binary_op)
{
    static_assert(__internal::__is_host_dispatch_tag_v<_Tag>);

    // The algorithm reduces values in [first2, first2 + (last1-first1)) where the associated
    // keys for the values are equal to the adjacent key. This function's implementation is a derivative work
    // and responsible for the second copyright notice in this header.
    //
    // Example: keys          = { 1, 2, 3, 4, 1, 1, 3, 3, 1, 1, 3, 3, 0 } -- [first1, last1)
    //          values        = { 1, 2, 3, 4, 1, 1, 3, 3, 1, 1, 3, 3, 0 } -- [first2, first2+n)
    //
    //          keys_result   = { 1, 2, 3, 4, 1, 3, 1, 3, 0 } -- result1
    //          values_result = { 1, 2, 3, 4, 2, 6, 2, 6, 0 } -- result2

    const auto n = std::distance(first1, last1);

    if (n <= 0)
        return std::make_pair(result1, result2);
    else if (n == 1)
    {
        *result1 = *first1;
        *result2 = *first2;
        return std::make_pair(result1 + 1, result2 + 1);
    }

    using FlagType = std::uint64_t;
    using ValueType = typename std::iterator_traits<InputIterator2>::value_type;
    using CountType = std::uint64_t;

    // buffer that is used to store a flag indicating if the associated key is not equal to
    // the next key, and thus its associated sum should be part of the final result
    oneapi::dpl::__par_backend::__buffer<FlagType> _mask(n + 1);
    auto mask = _mask.get();
    mask[0] = 1;

    // instead of copying mask, use shifted sequence:
    mask[n] = 1;

    // Identify where the first key in a sequence of equivalent keys is located
    oneapi::dpl::transform(policy, first1, last1 - 1, first1 + 1, _mask.get() + 1,
                           oneapi::dpl::__internal::__not_pred<BinaryPred>(binary_pred));

    // for example: _mask = { 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1}

    // buffer stores the sums of values associated with a given key. Sums are copied with
    // a shift into result2, and the shift is computed at the same time as the sums, so the
    // sums can't be written to result2 directly.
    oneapi::dpl::__par_backend::__buffer<ValueType> _scanned_values(n);

    // Buffer is used to store results of the scan of the mask. Values indicate which position
    // in result2 needs to be written with the scanned_values element.
    oneapi::dpl::__par_backend::__buffer<FlagType> _scanned_tail_flags(n);

    // Compute the sum of the segments. scanned_tail_flags values are not used.
    oneapi::dpl::inclusive_scan(
        policy, make_zip_iterator(first2, _mask.get()), make_zip_iterator(first2, _mask.get()) + n,
        make_zip_iterator(_scanned_values.get(), _scanned_tail_flags.get()),
        oneapi::dpl::__internal::__segmented_scan_fun<ValueType, FlagType, BinaryOperator>{binary_op});

    // for example: _scanned_values     = { 1, 2, 3, 4, 1, 2, 3, 6, 1, 2, 3, 6, 0 }

    // Compute the indices each segment sum should be written
    oneapi::dpl::exclusive_scan(policy, _mask.get() + 1, _mask.get() + n + 1, _scanned_tail_flags.get(), CountType(0),
                                std::plus<CountType>());

    // for example: _scanned_tail_flags = { 0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8 }

    auto scanned_tail_flags = _scanned_tail_flags.get();
    auto scanned_values = _scanned_values.get();

    // number of unique segments
    CountType N = scanned_tail_flags[n - 1] + 1;

    // scatter the keys and accumulated values
    oneapi::dpl::for_each(std::forward<Policy>(policy),
                          make_zip_iterator(first1, scanned_tail_flags, mask, scanned_values, mask + 1),
                          make_zip_iterator(first1, scanned_tail_flags, mask, scanned_values, mask + 1) + n,
                          __internal::scatter_and_accumulate_fun<OutputIterator1, OutputIterator2>(result1, result2));

    // for example: result1 = {1, 2, 3, 4, 1, 3, 1, 3, 0}
    // for example: result2 = {1, 2, 3, 4, 2, 6, 2, 6, 0}

    return std::make_pair(result1 + N, result2 + N);
}

#if _ONEDPL_BACKEND_SYCL

template <typename _BackendTag, typename Policy, typename InputIterator1, typename InputIterator2,
          typename OutputIterator1, typename OutputIterator2, typename BinaryPred, typename BinaryOperator>
std::pair<OutputIterator1, OutputIterator2>
reduce_by_segment_impl(__internal::__hetero_tag<_BackendTag> __tag, Policy&& policy, InputIterator1 first1,
                       InputIterator1 last1, InputIterator2 first2, OutputIterator1 result1, OutputIterator2 result2,
                       BinaryPred binary_pred, BinaryOperator binary_op)
{
    // The algorithm reduces values in [first2, first2 + (last1-first1)) where the associated
    // keys for the values are equal to the adjacent key.
    //
    // Example: keys          = { 1, 2, 3, 4, 1, 1, 3, 3, 1, 1, 3, 3, 0 } -- [first1, last1)
    //          values        = { 1, 2, 3, 4, 1, 1, 3, 3, 1, 1, 3, 3, 0 } -- [first2, first2+n)
    //
    //          keys_result   = { 1, 2, 3, 4, 1, 3, 1, 3, 0 } -- result1
    //          values_result = { 1, 2, 3, 4, 2, 6, 2, 6, 0 } -- result2

    if (first1 == last1)
        return std::make_pair(result1, result2);

    // number of unique keys
    const auto __n = oneapi::dpl::__internal::__pattern_reduce_by_segment(
        __tag, std::forward<Policy>(policy), first1, last1, first2, result1, result2, binary_pred, binary_op);

    return std::make_pair(result1 + __n, result2 + __n);
}

template <typename _BackendTag, typename _Policy, typename _RandomAccessInputIt, typename _SegmentNum,
          typename _RandomAccessOffsetIt, typename _RandomAccessOutputIt, typename _InitType, typename _BinaryOperation>
_RandomAccessOutputIt
reduce_by_segment_offsets_impl(__internal::__hetero_tag<_BackendTag> __tag, _Policy&& __policy,
                               _RandomAccessInputIt __first, _RandomAccessInputIt __last,
                               _RandomAccessOutputIt __result, _SegmentNum __num_segments,
                               _RandomAccessOffsetIt __offsets, _InitType __init, _BinaryOperation __binary_op)
{
    return oneapi::dpl::__internal::__pattern_reduce_by_segment_offsets(__tag, std::forward<_Policy>(__policy), __first,
                                                                        __last, __result, __num_segments, __offsets,
                                                                        __init, __binary_op);
}

template <typename _BackendTag, typename _Policy, typename _RandomAccessInputIt, typename _SegmentNum,
          typename _SegmentLength, typename _RandomAccessOutputIt, typename _InitType, typename _BinaryOperation>
_RandomAccessOutputIt
reduce_by_segment_fixed_impl(__internal::__hetero_tag<_BackendTag> __tag, _Policy&& __policy,
                             _RandomAccessInputIt __first, _RandomAccessInputIt __last, _RandomAccessOutputIt __result,
                             _SegmentNum __num_segments, _SegmentLength __segment_length, _InitType __init,
                             _BinaryOperation __binary_op)
{
    return oneapi::dpl::__internal::__pattern_reduce_by_segment_fixed(__tag, std::forward<_Policy>(__policy), __first,
                                                                      __last, __result, __num_segments,
                                                                      __segment_length, __init, __binary_op);
}
#endif

//------------------------------------------------------------------------
// reduce_by_segment with segments defined by offsets
//------------------------------------------------------------------------

// The host policies, the segments one after another, each one from its own offsets clamped to the input, as on a device
template <typename _Tag, typename _Policy, typename _RandomAccessInputIt, typename _SegmentNum,
          typename _RandomAccessOffsetIt, typename _RandomAccessOutputIt, typename _InitType, typename _BinaryOperation>
_RandomAccessOutputIt
reduce_by_segment_offsets_impl(_Tag, _Policy&&, _RandomAccessInputIt __first, _RandomAccessInputIt __last,
                               _RandomAccessOutputIt __result, _SegmentNum __num_segments,
                               _RandomAccessOffsetIt __offsets, _InitType __init, _BinaryOperation __binary_op)
{
    static_assert(__internal::__is_host_dispatch_tag_v<_Tag>);

    using oneapi::dpl::__internal::__clamp_to_size_and_cast;
    using oneapi::dpl::__internal::__serial_accumulate;

    using _Acc = __internal::__reduction_accumulator_t<_BinaryOperation, _RandomAccessInputIt, _InitType>;
    using _Size = typename std::iterator_traits<_RandomAccessInputIt>::difference_type;

    const _Size __n = __last - __first;

    _RandomAccessOutputIt __this_segment = __result;
    for (_SegmentNum __segment = 0; __segment < __num_segments; ++__segment)
    {
        *__this_segment = __serial_accumulate<_Acc>(__first, __clamp_to_size_and_cast<_Size>(__offsets[__segment], __n),
                                                    __clamp_to_size_and_cast<_Size>(__offsets[__segment + 1], __n),
                                                    __init, __binary_op);
        ++__this_segment;
    }

    return __this_segment;
}

//------------------------------------------------------------------------
// reduce_by_segment with segments of a fixed length
//------------------------------------------------------------------------

// The host policies, the segments one after another. Within the input every segment has __segment_length elements but
// the last one, which takes the rest of the input; the segments beyond the input are empty and get the init
template <typename _Tag, typename _Policy, typename _RandomAccessInputIt, typename _SegmentNum, typename _SegmentLength,
          typename _RandomAccessOutputIt, typename _InitType, typename _BinaryOperation>
_RandomAccessOutputIt
reduce_by_segment_fixed_impl(_Tag, _Policy&&, _RandomAccessInputIt __first, _RandomAccessInputIt __last,
                             _RandomAccessOutputIt __result, _SegmentNum __num_segments,
                             _SegmentLength __segment_length, _InitType __init, _BinaryOperation __binary_op)
{
    static_assert(__internal::__is_host_dispatch_tag_v<_Tag>);

    using oneapi::dpl::__internal::__serial_accumulate;

    using _Acc = __internal::__reduction_accumulator_t<_BinaryOperation, _RandomAccessInputIt, _InitType>;
    using _Size = typename std::iterator_traits<_RandomAccessInputIt>::difference_type;

    const _Size __n = __last - __first;
    // Not longer than the input, so that the segment bounds stay within it
    const _Size __length = __internal::__clamp_to_size_and_cast<_Size>(__segment_length, __n);

    _RandomAccessOutputIt __this_segment = __result;
    _Size __begin = 0;
    // A counter of the promoted type: with an unsigned counter narrower than int, icx and icpx at -O2 run this loop a
    // wrong number of times for more segments than half its range (from 129 for 8 bits, from 32769 for 16 bits)
    for (decltype(+__num_segments) __segment = 0; __segment < __num_segments; ++__segment)
    {
        const _Size __end = __begin + std::min(__length, __n - __begin);
        *__this_segment = __serial_accumulate<_Acc>(__first, __begin, __end, __init, __binary_op);
        __begin = __end;
        ++__this_segment;
    }

    return __this_segment;
}

} // namespace internal

template <typename Policy, typename InputIterator1, typename InputIterator2, typename OutputIterator1,
          typename OutputIterator2, typename BinaryPred, typename BinaryOperator>
__internal::__returns<std::pair<OutputIterator1, OutputIterator2>,
    __internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<Policy>>,
                              std::negation<std::is_integral<OutputIterator1>>>>
reduce_by_segment(Policy&& policy, InputIterator1 first1, InputIterator1 last1, InputIterator2 first2,
                  OutputIterator1 result1, OutputIterator2 result2, BinaryPred binary_pred, BinaryOperator binary_op)
{
    const auto __dispatch_tag = oneapi::dpl::__internal::__select_backend(policy, first1, first2, result1, result2);

    return internal::reduce_by_segment_impl(__dispatch_tag, std::forward<Policy>(policy), first1, last1, first2,
                                            result1, result2, binary_pred, binary_op);
}

template <typename Policy, typename InputIt1, typename InputIt2, typename OutputIt1, typename OutputIt2,
          typename BinaryPred>
__internal::__returns<std::pair<OutputIt1, OutputIt2>,
    __internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<Policy>>,
                              std::negation<std::is_integral<OutputIt1>>>>
reduce_by_segment(Policy&& policy, InputIt1 first1, InputIt1 last1, InputIt2 first2, OutputIt1 result1,
                  OutputIt2 result2, BinaryPred binary_pred)
{
    using T = typename std::iterator_traits<InputIt2>::value_type;

    return reduce_by_segment(std::forward<Policy>(policy), first1, last1, first2, result1, result2, binary_pred,
                             std::plus<T>());
}

template <typename Policy, typename InputIt1, typename InputIt2, typename OutputIt1, typename OutputIt2>
__internal::__returns<std::pair<OutputIt1, OutputIt2>, __internal::__enable_if_execution_policy<Policy>>
reduce_by_segment(Policy&& policy, InputIt1 first1, InputIt1 last1, InputIt2 first2, OutputIt1 result1,
                  OutputIt2 result2)
{
    using T = typename std::iterator_traits<InputIt1>::value_type;

    return reduce_by_segment(std::forward<Policy>(policy), first1, last1, first2, result1, result2, std::equal_to<T>());
}

namespace experimental
{
template <typename Policy, typename InputIterator, typename OutputIterator, typename SegmentNumT,
          typename OffsetIterator, typename T, typename BinaryOperator>
__internal::__returns<OutputIterator, __internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<Policy>>,
                                                                std::is_integral<SegmentNumT>,
                                                                std::negation<std::is_integral<OffsetIterator>>>>
reduce_by_segment(Policy&& policy, InputIterator first, InputIterator last, OutputIterator result,
                  SegmentNumT num_segments, OffsetIterator offsets, T init, BinaryOperator binary_op)
{
    static_assert(std::is_integral_v<SegmentNumT> && !std::is_same_v<SegmentNumT, bool>,
                  "The number of segments of reduce_by_segment must be of an integral type other than bool");

    using _Offset = typename std::iterator_traits<OffsetIterator>::value_type;
    static_assert(std::is_integral_v<_Offset> && !std::is_same_v<_Offset, bool>,
                  "The offsets of reduce_by_segment must be of an integral type other than bool");

    const auto __dispatch_tag = oneapi::dpl::__internal::__select_backend(policy, first, offsets, result);

    return oneapi::dpl::internal::reduce_by_segment_offsets_impl(__dispatch_tag, std::forward<Policy>(policy), first,
                                                                 last, result, num_segments, offsets, init, binary_op);
}

template <typename Policy, typename InputIterator, typename OutputIterator, typename SegmentNumT,
          typename OffsetIterator, typename T>
__internal::__returns<OutputIterator, __internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<Policy>>,
                                                                std::is_integral<SegmentNumT>,
                                                                std::negation<std::is_integral<OffsetIterator>>>>
reduce_by_segment(Policy&& policy, InputIterator first, InputIterator last, OutputIterator result,
                  SegmentNumT num_segments, OffsetIterator offsets, T init)
{
    return reduce_by_segment(std::forward<Policy>(policy), first, last, result, num_segments, offsets, init,
                             std::plus<>());
}

template <typename Policy, typename InputIterator, typename OutputIterator, typename SegmentNumT,
          typename SegmentLengthT, typename T, typename BinaryOperator>
__internal::__returns<OutputIterator,
                      __internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<Policy>>,
                                                std::is_integral<SegmentNumT>, std::is_integral<SegmentLengthT>>>
reduce_by_segment(Policy&& policy, InputIterator first, InputIterator last, OutputIterator result,
                  SegmentNumT num_segments, SegmentLengthT segment_length, T init, BinaryOperator binary_op)
{
    static_assert(!std::is_same_v<SegmentNumT, bool>,
                  "The number of segments of reduce_by_segment must be of an integral type other than bool");
    static_assert(!std::is_same_v<SegmentLengthT, bool>,
                  "The segment length of reduce_by_segment must be of an integral type other than bool");

    // No segments or a negative length: the input is not read and the output is not written
    if (num_segments <= 0)
        return result;
    if constexpr (std::is_signed_v<SegmentLengthT>)
    {
        if (segment_length < 0)
            return result;
    }

    const auto __dispatch_tag = oneapi::dpl::__internal::__select_backend(policy, first, result);

    return oneapi::dpl::internal::reduce_by_segment_fixed_impl(__dispatch_tag, std::forward<Policy>(policy), first,
                                                               last, result, num_segments, segment_length, init,
                                                               binary_op);
}

template <typename Policy, typename InputIterator, typename OutputIterator, typename SegmentNumT,
          typename SegmentLengthT, typename T>
__internal::__returns<OutputIterator,
                      __internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<Policy>>,
                                                std::is_integral<SegmentNumT>, std::is_integral<SegmentLengthT>>>
reduce_by_segment(Policy&& policy, InputIterator first, InputIterator last, OutputIterator result,
                  SegmentNumT num_segments, SegmentLengthT segment_length, T init)
{
    return reduce_by_segment(std::forward<Policy>(policy), first, last, result, num_segments, segment_length, init,
                             std::plus<>());
}

} // namespace experimental

template <typename Policy, typename InputIterator1, typename InputIterator2, typename OutputIterator1,
          typename OutputIterator2, typename BinaryPred, typename BinaryOperator>
oneapi::dpl::__internal::__enable_if_execution_policy<Policy, std::pair<OutputIterator1, OutputIterator2>>
reduce_by_key(Policy&& policy, InputIterator1 first1, InputIterator1 last1, InputIterator2 first2,
              OutputIterator1 result1, OutputIterator2 result2, BinaryPred binary_pred, BinaryOperator binary_op)
{
    return reduce_by_segment(std::forward<Policy>(policy), first1, last1, first2, result1, result2, binary_pred,
                             binary_op);
}

template <typename Policy, typename InputIt1, typename InputIt2, typename OutputIt1, typename OutputIt2,
          typename BinaryPred>
oneapi::dpl::__internal::__enable_if_execution_policy<Policy, std::pair<OutputIt1, OutputIt2>>
reduce_by_key(Policy&& policy, InputIt1 first1, InputIt1 last1, InputIt2 first2, OutputIt1 result1, OutputIt2 result2,
              BinaryPred binary_pred)
{
    return reduce_by_segment(std::forward<Policy>(policy), first1, last1, first2, result1, result2, binary_pred);
}

template <typename Policy, typename InputIt1, typename InputIt2, typename OutputIt1, typename OutputIt2>
oneapi::dpl::__internal::__enable_if_execution_policy<Policy, std::pair<OutputIt1, OutputIt2>>
reduce_by_key(Policy&& policy, InputIt1 first1, InputIt1 last1, InputIt2 first2, OutputIt1 result1, OutputIt2 result2)
{
    return reduce_by_segment(std::forward<Policy>(policy), first1, last1, first2, result1, result2);
}
} // end namespace dpl
} // end namespace oneapi

#endif // _ONEDPL_REDUCE_BY_SEGMENT_IMPL_H
