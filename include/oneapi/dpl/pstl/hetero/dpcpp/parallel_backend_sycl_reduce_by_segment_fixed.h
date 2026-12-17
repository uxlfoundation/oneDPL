// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Copyright (C) UXL Foundation Contributors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_FIXED_H
#define _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_FIXED_H

#include <cassert> // assert

#include "parallel_backend_sycl_reduce_by_segment_common.h"

namespace oneapi
{
namespace dpl
{
namespace __par_backend_hetero
{

//------------------------------------------------------------------------
// reduce_by_segment with segments of a fixed length
//------------------------------------------------------------------------

// The segments that have elements: each has __length elements but the last one, which may have only the rest of the
// input. The segments after them are empty and get the init by a fill
template <typename _Size>
struct __segmented_reduce_fixed_layout
{
    _Size __input_size = {};   // the end of the last segment, which the paths take as the input size
    _Size __length = {};       // in [1, __input_size]
    _Size __num_segments = {}; // in [1, ceil(__input_size / __length)]

    // The first element of a segment below __num_segments; below __input_size, so it does not overflow
    _Size
    __begin(const _Size __segment) const
    {
        return __segment * __length;
    }

    // The number of elements of a segment below __num_segments
    _Size
    __segment_length(const _Size __segment) const
    {
        return std::min(__length, __input_size - __begin(__segment));
    }
};

// The offsets of the segments with elements, computed: the paths of the offsets take them in place of an array.
// The first elements of the segments lie below the end, so their products do not overflow;
// the end of the last segment is given, as __num_segments * __length may overflow
template <typename _Size>
struct __segmented_reduce_fixed_offsets
{
    using value_type = _Size;

    _Size __length = {};
    _Size __num_segments = {};
    _Size __end = {};

    template <typename _Index>
    _Size
    operator[](const _Index __idx) const
    {
        return _Size(__idx) < __num_segments ? _Size(__idx) * __length : __end;
    }

    // The offsets of the segments with elements and the end of the last one, for the views of the chunk path
    std::size_t
    size() const
    {
        return std::size_t(__num_segments) + 1;
    }
};

// The work-group per segment path of the fixed-length segments: as that of the offsets, but beyond the inputs whose
// work-group the offsets fit to the average, segments of up to __max_one_sub_group_length elements, known from the
// length, get a work-group of one largest sub-group in place of the largest size of the flat path
struct __segmented_reduce_fixed_work_group_tuning : __segmented_reduce_work_group_tuning
{
    static constexpr std::size_t __max_one_sub_group_length = 256;

    static std::size_t
    __work_group_size(const sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes,
                      const std::size_t __input_size, const std::size_t __num_segments)
    {
        if (__input_size > __max_fitted_input_size &&
            oneapi::dpl::__internal::__dpl_ceiling_div(__input_size, __num_segments) <= __max_one_sub_group_length)
            return __sub_group_sizes.second;
        return __segmented_reduce_work_group_tuning::__work_group_size(__q, __sub_group_sizes, __input_size,
                                                                       __num_segments);
    }
};

// The paths by the length, chosen on the host; the bounds come from the measurements of the offsets paths
struct __segmented_reduce_fixed_tuning
{
    // Several segments per sub-group, a lane per segment, up to this many largest sub-groups of elements: a sub-group
    // per segment is slower for shorter segments. For a small input, only up to the smallest sub-group size: beyond it
    // the sub-group per segment path of the offsets is faster there
    static constexpr std::size_t __max_lane_length_in_sub_groups = 2;
    // Of those, the segments that could load in vectors but do not begin aligned take a sub-group each instead, from
    // this length and up to this many segments: a sub-group per segment is faster there, a lane per segment is for
    // shorter segments and for more of them
    static constexpr std::size_t __min_unaligned_sub_group_length = 35;
    static constexpr std::size_t __max_unaligned_sub_group_segments = std::size_t(1) << 16;

    // Up to this length a sub-group per segment, with at least the segments of __segmented_reduce_sub_group_tuning
    static constexpr std::size_t __max_sub_group_length = 1024;
    // With this many segments per hardware thread, a sub-group per two segments: their loads in flight together, and
    // still enough sub-groups to keep the device busy
    static constexpr std::size_t __min_paired_segments_per_thread = 4;
    // Segments of up to this many bytes load in vectors in the sub-group path; longer ones by elements, as their
    // vector loads were slower
    static constexpr std::size_t __max_sub_group_vector_bytes = 3072;

    // Beyond the small inputs of __segmented_reduce_work_group_tuning, a work-group per segment up to this length and
    // this many elements per hardware thread, with at least its __min_guarded_segments segments; else the flat path
    static constexpr std::size_t __max_work_group_length = std::size_t(1) << 15;
    static constexpr std::size_t __max_work_group_inputs_per_thread = 2048;
    // Segments up to this length keep a work-group per segment up to this many elements per hardware thread: their
    // work-groups are busy enough that the flat path does not catch up
    static constexpr std::size_t __max_dense_work_group_length = 8192;
    static constexpr std::size_t __max_dense_work_group_inputs_per_thread = 8192;
};

template <typename _Name>
class __segmented_reduce_fixed_empty_wrapper;
template <typename _Name>
class __segmented_reduce_fixed_beyond_wrapper;
template <typename _Name>
class __segmented_reduce_fixed_one_wrapper;
template <typename _Name>
class __segmented_reduce_fixed_segment_wrapper;
template <typename _Name>
class __segmented_reduce_fixed_chunk_wrapper;

// Segments of one element: the operation on the init and the element, as the host policies compute it
template <typename _Acc, typename _BinaryOperation>
struct __segmented_reduce_fixed_one_element
{
    _Acc __init;
    mutable _BinaryOperation __binary_op;

    template <typename _Value, typename _Out>
    void
    operator()(_Value&& __value, _Out&& __output) const
    {
        _Acc __acc = std::invoke(__binary_op, __init, std::forward<_Value>(__value));
        __output = std::move(__acc);
    }
};

// A work-item per segment with elements, in a loop of its length: for short segments on any device and type
template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_fixed_short_brick
{
    static constexpr std::uint8_t __iters_per_item = 1;
    static constexpr std::uint8_t __vector_size = 1;

    __segmented_reduce_fixed_layout<_Size> __layout;
    _Acc __init; // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    template <typename _IsFull, typename _Params, typename _Result, typename _Input>
    void
    operator()(_IsFull, const std::size_t __idx, _Params, const _Result __result, const _Input __input) const
    {
        const _Size __segment = _Size(__idx);
        const _Size __begin = __layout.__begin(__segment);
        __result[__idx] = oneapi::dpl::__internal::__serial_accumulate<_Acc>(
            __input, __begin, __begin + __layout.__segment_length(__segment), __init, __binary_op);
    }
};

template <typename... _Name>
class __segmented_reduce_fixed_lane_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_lane_vector_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_sub_group_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_sub_group_vector_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_sub_group_pairs_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_sub_group_vector_pairs_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_work_group_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_work_group_capped_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_flat_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_flat_tail_kernel;

// GPU, arithmetic types, short segments: a work-item per segment, from the operation on the init and the first element,
// the loads of a step in flight, as in the lane per tiny segment of the flat path of the offsets
template <typename _Acc, typename _KernelName, typename _BinaryOperation>
struct __segmented_reduce_fixed_lane_submitter;

template <typename _Acc, typename... _Name, typename _BinaryOperation>
struct __segmented_reduce_fixed_lane_submitter<_Acc, __internal::__optional_kernel_name<_Name...>, _BinaryOperation>
{
    static_assert(std::is_arithmetic_v<_Acc>, "the lane path takes arithmetic accumulators only");

    _Acc __init; // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    // _ByVectors: the segments begin at addresses aligned to 16 bytes (checked by the caller), loaded in vectors
    template <typename _InRange, typename _OutRange, typename _Index, bool _ByVectors>
    void
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OutRange&& __result, const __segmented_reduce_fixed_layout<_Index> __layout,
               std::bool_constant<_ByVectors>) const
    {
        const std::size_t __work_group_size =
            __segmented_reduce_flat_tuning::__compute_max_work_group_size(__q, __sub_group_sizes);
        const std::size_t __num_work_groups =
            oneapi::dpl::__internal::__dpl_ceiling_div(std::size_t(__layout.__num_segments), __work_group_size);

        __q.submit([&](sycl::handler& __cgh) {
               oneapi::dpl::__ranges::__require_access(__cgh, __input, __result);

               __cgh.parallel_for<_Name...>(
                   sycl::nd_range<1>(sycl::range<1>(__num_work_groups * __work_group_size),
                                     sycl::range<1>(__work_group_size)),
                   [=, *this](sycl::nd_item<1> __item) {
                       const std::size_t __segment = __item.get_global_id(0);
                       if (__segment >= std::size_t(__layout.__num_segments))
                           return;

                       const _Index __begin = __layout.__begin(_Index(__segment));
                       // Short, so it fits in 32 bits
                       const std::uint32_t __length = std::uint32_t(__layout.__segment_length(_Index(__segment)));
                       if constexpr (_ByVectors)
                       {
                           using _T = std::remove_cv_t<std::remove_pointer_t<decltype(__input.begin())>>;
                           // Four elements per vector, two for 8-byte types: at most 16 bytes
                           constexpr std::uint32_t __vector_width = std::min<std::uint32_t>(4, 16 / sizeof(_T));
                           using _V = sycl::vec<_T, __vector_width>;

                           if (__length % __vector_width == 0)
                           {
                               const _T* __data = __input.begin() + __begin;
                               auto __load_vector = [&](const std::uint32_t __vector_index) -> _Acc {
                                   _V __values;
                                   __values.load(0, sycl::address_space_cast<sycl::access::address_space::generic_space,
                                                                             sycl::access::decorated::no>(
                                                        __data + __vector_width * __vector_index));
                                   if constexpr (__vector_width == 2)
                                       return __reduce_pair<_Acc>(_T(__values[0]), _T(__values[1]), __binary_op);
                                   else
                                       return __reduce_four<_Acc>(_T(__values[0]), _T(__values[1]), _T(__values[2]),
                                                                  _T(__values[3]), __binary_op);
                               };
                               __result[__segment] =
                                   __fold_strided(__reduce_pair<_Acc>(__init, __load_vector(0), __binary_op), 1,
                                                  __length / __vector_width, 1, __load_vector, __binary_op);
                               return;
                           }
                       }
                       auto __load = [&](const std::uint32_t __i) -> decltype(auto) {
                           return __input[__begin + _Index(__i)];
                       };

                       // One lane per segment, hence stride 1
                       __result[__segment] = __fold_strided(__reduce_pair<_Acc>(__init, __load(0), __binary_op), 1,
                                                            __length, 1, __load, __binary_op);
                   });
           })
            .wait_and_throw();
    }
};

// GPU, arithmetic types, segments up to __max_sub_group_length: a sub-group per _SegmentsPerSubGroup (one or two)
// consecutive segments, as in the sub-group per segment path of the offsets, but with the segments computed. Its lanes
// fold the elements strided by the sub-group size, lane 0 from op(init, first element), then a reduction over the
// sub-group combines the lanes, with no local memory or barrier. Two segments of the full length fold together, so
// that their loads are in flight together. _ByVectors: the segments begin at addresses aligned to 16 bytes (checked by
// the caller), and those of the full length load in vectors; the last one, if shorter, by elements
template <typename _Acc, typename _KernelName, typename _BinaryOperation, std::uint32_t _SegmentsPerSubGroup>
struct __segmented_reduce_fixed_sub_group_submitter;

template <typename _Acc, typename... _Name, typename _BinaryOperation, std::uint32_t _SegmentsPerSubGroup>
struct __segmented_reduce_fixed_sub_group_submitter<_Acc, __internal::__optional_kernel_name<_Name...>,
                                                    _BinaryOperation, _SegmentsPerSubGroup>
{
    static_assert(_SegmentsPerSubGroup == 1 || _SegmentsPerSubGroup == 2);

    _Acc __init; // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    template <typename _InRange, typename _OutRange, typename _Index, bool _ByVectors>
    void
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OutRange&& __result, const __segmented_reduce_fixed_layout<_Index> __layout,
               std::bool_constant<_ByVectors>) const
    {
        const std::uint32_t __work_group_size =
            __segmented_reduce_flat_tuning::__compute_max_work_group_size(__q, __sub_group_sizes);
        // A work-group holds as many sub-groups of the largest supported size; with smaller sub-groups it has more of
        // them, and the surplus ones idle
        const std::uint32_t __sub_groups_per_work_group = __work_group_size / __sub_group_sizes.second;
        const std::size_t __num_work_groups = oneapi::dpl::__internal::__dpl_ceiling_div(
            std::size_t(__layout.__num_segments), std::size_t(__sub_groups_per_work_group) * _SegmentsPerSubGroup);

        __q.submit([&](sycl::handler& __cgh) {
               oneapi::dpl::__ranges::__require_access(__cgh, __input, __result);

               __cgh.parallel_for<_Name...>(
                   sycl::nd_range<1>(sycl::range<1>(__num_work_groups * __work_group_size),
                                     sycl::range<1>(__work_group_size)),
                   [=, *this](sycl::nd_item<1> __item) [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(
                       __get_req_sub_group_size_device())]] {
                       const __dpl_sycl::__sub_group __sg = __item.get_sub_group();
                       const std::uint32_t __sg_size = __get_actual_sub_group_size(__sg);
                       const std::uint32_t __lane = __sg.get_local_linear_id();
                       const std::uint32_t __sg_id = __sg.get_group_linear_id();
                       const std::size_t __first =
                           (__item.get_group(0) * std::size_t(__sub_groups_per_work_group) + __sg_id) *
                           _SegmentsPerSubGroup;

                       // Uniform across the sub-group, which does not synchronize with the others
                       if (__sg_id >= __sub_groups_per_work_group || __first >= std::size_t(__layout.__num_segments))
                           return;

                       const _Index __begin = __layout.__begin(_Index(__first));
                       // Up to __max_sub_group_length per segment, so it fits in 32 bits
                       const std::uint32_t __length = std::uint32_t(__layout.__length);
                       // The elements of the segments of this sub-group: fewer if it has the last, shorter segment, or
                       // only the last segment
                       const std::uint32_t __span = std::uint32_t(
                           std::min(__layout.__input_size - __begin, _Index(_SegmentsPerSubGroup) * __layout.__length));
                       if (__span == _SegmentsPerSubGroup * __length)
                       {
                           if constexpr (_ByVectors)
                           {
                               using _T = std::remove_cv_t<std::remove_pointer_t<decltype(__input.begin())>>;
                               // Four elements per vector, two for 8-byte types: at most 16 bytes
                               constexpr std::uint32_t __vector_width = std::min<std::uint32_t>(4, 16 / sizeof(_T));
                               using _V = sycl::vec<_T, __vector_width>;

                               // A segment of the full length is a multiple of the vector
                               const _T* __data = __input.begin() + __begin;
                               __reduce_full(
                                   __sg, __sg_size, __lane, __result, __first, __length / __vector_width,
                                   [&](const std::uint32_t __vector_index) -> _Acc {
                                       _V __values;
                                       __values.load(
                                           0, sycl::address_space_cast<sycl::access::address_space::generic_space,
                                                                       sycl::access::decorated::no>(
                                                  __data + __vector_width * __vector_index));
                                       if constexpr (__vector_width == 2)
                                           return __reduce_pair<_Acc>(_T(__values[0]), _T(__values[1]), __binary_op);
                                       else
                                           return __reduce_four<_Acc>(_T(__values[0]), _T(__values[1]), _T(__values[2]),
                                                                      _T(__values[3]), __binary_op);
                                   });
                           }
                           else
                           {
                               __reduce_full(__sg, __sg_size, __lane, __result, __first, __length,
                                             [&](const std::uint32_t __i) -> decltype(auto) {
                                                 return __input[__begin + _Index(__i)];
                                             });
                           }
                           return;
                       }
                       // The last, shorter segment, after the one before it if the sub-group has both
                       for (std::uint32_t __offset = 0; __offset < __span; __offset += __length)
                       {
                           const std::uint32_t __segment_length = std::min(__length, __span - __offset);
                           const _Acc __acc = __reduce_units(__sg, __sg_size, __lane, __segment_length,
                                                             [&](const std::uint32_t __i) -> decltype(auto) {
                                                                 return __input[__begin + _Index(__offset + __i)];
                                                             });
                           if (__lane == 0)
                               __result[__first + __offset / __length] = __acc;
                       }
                   });
           })
            .wait_and_throw();
    }

  private:
    // Folds the __units units of a segment by __load, vectors or elements, onto lane 0: lane j from unit j strided by
    // the sub-group size, lane 0 from op(init, unit 0). Lanes past the units load the first one to stay in bounds,
    // and the active lane count excludes them
    template <typename _Load>
    _Acc
    __reduce_units(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sg_size, const std::uint32_t __lane,
                   const std::uint32_t __units, const _Load __load) const
    {
        auto&& __first = __load(__lane < __units ? __lane : 0);
        _Acc __acc = __lane == 0 ? __reduce_pair<_Acc>(__init, __first, __binary_op) : _Acc(__first);
        __acc = __fold_strided(__acc, __lane + __sg_size, __units, __sg_size, __load, __binary_op);
        return __reduce_active_lanes<_Acc>(__sg, __sg_size, __acc, std::min(__units, __sg_size), __binary_op);
    }

    // The _SegmentsPerSubGroup segments of the full length from __first, __units units each, the units of the second
    // after those of the first
    template <typename _OutRange, typename _Load>
    void
    __reduce_full(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sg_size, const std::uint32_t __lane,
                  const _OutRange& __result, const std::size_t __first, const std::uint32_t __units,
                  const _Load __load) const
    {
        if constexpr (_SegmentsPerSubGroup == 1)
        {
            const _Acc __acc = __reduce_units(__sg, __sg_size, __lane, __units, __load);
            if (__lane == 0)
                __result[__first] = __acc;
        }
        else
        {
            // As in __reduce_units, a step loads a unit of each segment
            const std::uint32_t __unit = __lane < __units ? __lane : 0;
            auto&& __first0 = __load(__unit);
            auto&& __first1 = __load(__units + __unit);
            _Acc __acc0 = __lane == 0 ? __reduce_pair<_Acc>(__init, __first0, __binary_op) : _Acc(__first0);
            _Acc __acc1 = __lane == 0 ? __reduce_pair<_Acc>(__init, __first1, __binary_op) : _Acc(__first1);
            for (std::uint32_t __u = __lane + __sg_size; __u < __units; __u += __sg_size)
            {
                auto&& __x0 = __load(__u);
                auto&& __x1 = __load(__units + __u);
                __acc0 = __reduce_pair<_Acc>(std::move(__acc0), __x0, __binary_op);
                __acc1 = __reduce_pair<_Acc>(std::move(__acc1), __x1, __binary_op);
            }
            const std::uint32_t __active = std::min(__units, __sg_size);
            __acc0 = __reduce_active_lanes<_Acc>(__sg, __sg_size, __acc0, __active, __binary_op);
            __acc1 = __reduce_active_lanes<_Acc>(__sg, __sg_size, __acc1, __active, __binary_op);
            if (__lane == 0)
            {
                __result[__first] = __acc0;
                __result[__first + 1] = __acc1;
            }
        }
    }
};

// Reduces the segments of a fixed length of [0, __input_size) into __num_segments results. By the length:
// - one element: the operation on the init and the element;
// - GPU, arithmetic types, short (by the sub-group sizes of the device): several segments per sub-group, a lane each;
// - GPU, arithmetic types, up to a thousand elements and enough segments: a sub-group per segment;
// - GPU, arithmetic types, longer: the paths of the offsets, a work-group per segment or their flat path over pieces
//   of the input, with the offsets computed and no cap, as no segment is longer;
// - otherwise: a work-item per segment, or for longer segments the chunk path of the offsets
template <typename _Acc, typename _ChunkTuning = __segmented_reduce_chunk_tuning,
          typename _Tuning = __segmented_reduce_fixed_tuning>
struct __parallel_reduce_by_segment_fixed
{
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OutRange, typename _Size,
              typename _BinaryOperation>
    void
    operator()(_BackendTag, _ExecutionPolicy&& __exec, _InRange&& __input, _OutRange&& __result,
               const _Size __input_size, const _Size __num_segments, const _Size __length, const _Acc __init,
               _BinaryOperation __binary_op) const
    {
        static_assert(std::is_signed_v<_Size>, "The size type must be signed");

        // A zero length and an empty input are handled by the caller
        assert(__input_size > 0 && __num_segments > 0 && __length > 0 && __length <= __input_size);

        // The segments with elements, computed without __input_size + __length, which may overflow
        const _Size __num_with_elements =
            std::min(__num_segments, __input_size / __length + _Size(__input_size % __length != 0));
        // The input up to the end of the last segment with elements, so that the paths over the input do not read the
        // rest; the begin of that segment lies within the input, so the end does not overflow
        const _Size __last_begin = (__num_with_elements - 1) * __length;
        const __segmented_reduce_fixed_layout<_Size> __layout{
            __last_begin + std::min(__length, __input_size - __last_begin), __length, __num_with_elements};

        // The segments past the input are empty: a fill writes the init into them
        if (__num_with_elements < __num_segments)
            __parallel_reduce_by_segment_offsets_fill(
                _BackendTag{}, make_wrapped_policy<__segmented_reduce_fixed_beyond_wrapper>(__exec),
                oneapi::dpl::__ranges::drop_view_simple(__result, __num_with_elements),
                __num_segments - __num_with_elements, __init);

        // Segments of one element: an element-wise kernel, any device and type, computes op(init, element) for each
        if (__length == 1)
        {
            using _OneElement = __segmented_reduce_fixed_one_element<_Acc, _BinaryOperation>;
            const std::size_t __count = std::size_t(__num_with_elements);
            __parallel_for(
                _BackendTag{}, make_wrapped_policy<__segmented_reduce_fixed_one_wrapper>(__exec),
                unseq_backend::walk_n_vectors_or_scalars<_OneElement>(_OneElement{__init, __binary_op}, __count),
                __count, __input, __result)
                .event()
                .wait_and_throw();
            return;
        }

        sycl::queue __q = __exec.queue();
        const bool __is_gpu = __q.get_device().is_gpu();

        // GPU, arithmetic types: a lane, a sub-group or a work-group per segment, or the flat path
        if (__try_reduce_on_gpu(__exec, __q, __is_gpu, __input, __result, __layout, __init, __binary_op))
            return;

        // Other devices and types: a work-item per segment, or per chunk of the longer segments
        __reduce_by_work_items(_BackendTag{}, __exec, __q, __is_gpu, __input, __result, __layout, __init, __binary_op);
    }

  private:
    // Arithmetic input and accumulator on a GPU that lists sub-group sizes: the paths of __reduce_on_gpu, with 32-bit
    // indices when they fit
    template <typename _ExecutionPolicy, typename _InRange, typename _OutRange, typename _Size,
              typename _BinaryOperation>
    static bool
    __try_reduce_on_gpu(_ExecutionPolicy&&, sycl::queue& __q, const bool __is_gpu, _InRange& __input,
                        _OutRange& __result, const __segmented_reduce_fixed_layout<_Size> __layout, const _Acc& __init,
                        _BinaryOperation __binary_op)
    {
        if constexpr (std::is_arithmetic_v<_Acc> &&
                      std::is_arithmetic_v<oneapi::dpl::__internal::__value_t<std::decay_t<_InRange>>>)
        {
            const __segmented_reduce_sub_group_sizes __sub_group_sizes =
                __is_gpu ? oneapi::dpl::__internal::__min_max_sub_group_size(__q)
                         : __segmented_reduce_sub_group_sizes(0, 0);
            if (__sub_group_sizes.second != 0)
            {
                using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;

                // 32-bit indices when the input size fits, with room for sums past it: GPUs emulate 64-bit arithmetic
                using _Index32 = std::int32_t;
                if constexpr (sizeof(_Size) > sizeof(_Index32))
                {
                    if (__layout.__input_size <= _Size(std::numeric_limits<_Index32>::max() / 2))
                    {
                        const __segmented_reduce_fixed_layout<_Index32> __layout32{_Index32(__layout.__input_size),
                                                                                   _Index32(__layout.__length),
                                                                                   _Index32(__layout.__num_segments)};
                        __reduce_on_gpu<_CustomName>(__q, __sub_group_sizes, __input, __result, __layout32, __init,
                                                     __binary_op);
                        return true;
                    }
                }

                __reduce_on_gpu<_CustomName>(__q, __sub_group_sizes, __input, __result, __layout, __init, __binary_op);
                return true;
            }
        }

        return false;
    }

    // Whether the segments may load in vectors of 16 bytes: a pointer input of an arithmetic type of 1, 2, 4 or 8
    // bytes, where sycl::vec::load works
    template <typename _InRange>
    static constexpr bool
    __may_load_vectors()
    {
#if _ONEDPL_SYCL2020_VEC_LOAD_BROKEN
        return false;
#else
        if constexpr (__has_pointer_begin_v<_InRange>)
        {
            using _T = std::remove_cv_t<std::remove_pointer_t<decltype(std::declval<const _InRange&>().begin())>>;

            return std::is_arithmetic_v<_T> && !std::is_same_v<_T, bool> &&
                   (sizeof(_T) == 1 || sizeof(_T) == 2 || sizeof(_T) == 4 || sizeof(_T) == 8);
        }
        else
            return false;
#endif
    }

    // With __may_load_vectors: whether every segment begins at an address aligned to 16 bytes, as the input does and
    // the length is a multiple of 16 bytes
    template <typename _InRange>
    static bool
    __segments_aligned(const _InRange& __input, const std::size_t __length)
    {
        using _T = std::remove_cv_t<std::remove_pointer_t<decltype(__input.begin())>>;

        return __length * sizeof(_T) % 16 == 0 && reinterpret_cast<std::uintptr_t>(__input.begin()) % 16 == 0;
    }

    // Whether segments short enough for a lane each are left to a sub-group each: the ones that could load in vectors
    // but do not begin aligned, by the bounds of the tuning
    template <typename _InRange>
    static bool
    __unaligned_by_sub_groups(const _InRange& __input, const std::size_t __length, const std::size_t __num_segments)
    {
        if constexpr (__may_load_vectors<_InRange>())
            return __length >= _Tuning::__min_unaligned_sub_group_length &&
                   __num_segments <= _Tuning::__max_unaligned_sub_group_segments &&
                   !__segments_aligned(__input, __length);
        else
            return false;
    }

    // A sub-group per segment, or with __pairs per two segments; the kernel names by the number of segments
    template <typename _KernelName, typename _PairsKernelName, bool _ByVectors, typename _InRange, typename _OutRange,
              typename _Index, typename _BinaryOperation>
    static void
    __reduce_by_sub_groups(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes,
                           _InRange& __input, _OutRange& __result,
                           const __segmented_reduce_fixed_layout<_Index> __layout, const _Acc& __init,
                           _BinaryOperation __binary_op, const bool __pairs)
    {
        if (__pairs)
            __segmented_reduce_fixed_sub_group_submitter<_Acc, __internal::__kernel_name_provider<_PairsKernelName>,
                                                         _BinaryOperation, 2>{__init, __binary_op}(
                __q, __sub_group_sizes, __input, __result, __layout, std::bool_constant<_ByVectors>{});
        else
            __segmented_reduce_fixed_sub_group_submitter<_Acc, __internal::__kernel_name_provider<_KernelName>,
                                                         _BinaryOperation, 1>{__init, __binary_op}(
                __q, __sub_group_sizes, __input, __result, __layout, std::bool_constant<_ByVectors>{});
    }

    // The kernel names include the index type, which the caller chooses by the sizes. By the length: a lane per
    // segment, a sub-group per segment, a work-group per segment, or the flat path over the computed offsets
    template <typename _CustomName, typename _InRange, typename _OutRange, typename _Index, typename _BinaryOperation>
    static void
    __reduce_on_gpu(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange& __input,
                    _OutRange& __result, const __segmented_reduce_fixed_layout<_Index> __layout, const _Acc& __init,
                    _BinaryOperation __binary_op)
    {
        using _WorkGroupTuning = __segmented_reduce_work_group_tuning;

        const std::size_t __length = std::size_t(__layout.__length);
        const std::size_t __input_size = std::size_t(__layout.__input_size);
        const std::size_t __num_segments = std::size_t(__layout.__num_segments);

        // Short segments: up to the smallest sub-group size for a small input, else up to twice the largest one
        const std::size_t __max_lane_length = __input_size <= _WorkGroupTuning::__max_input_size
                                                  ? __sub_group_sizes.first
                                                  : _Tuning::__max_lane_length_in_sub_groups * __sub_group_sizes.second;
        const std::size_t __min_sub_group_segments = __input_size <= _WorkGroupTuning::__max_input_size
                                                         ? __segmented_reduce_sub_group_tuning::__min_segments
                                                         : __segmented_reduce_sub_group_tuning::__min_guarded_segments;
        const bool __by_sub_groups =
            __length <= _Tuning::__max_sub_group_length && __num_segments >= __min_sub_group_segments;
        // A lane per segment: a work-item folds the elements of its segment from op(init, first element), the loads of
        // a step in flight; the lanes of a sub-group take consecutive segments. Not for the unaligned segments that a
        // sub-group per segment takes instead
        if (__length <= __max_lane_length &&
            !(__by_sub_groups && __unaligned_by_sub_groups(__input, __length, __num_segments)))
        {
            // Vector loads where every segment begins aligned
            if constexpr (__may_load_vectors<std::decay_t<_InRange>>())
            {
                if (__segments_aligned(__input, __length))
                {
                    using _LaneVectorKernel = __internal::__kernel_name_provider<
                        __segmented_reduce_fixed_lane_vector_kernel<_CustomName, _Index>>;
                    __segmented_reduce_fixed_lane_submitter<_Acc, _LaneVectorKernel, _BinaryOperation>{
                        __init, __binary_op}(__q, __sub_group_sizes, __input, __result, __layout, std::true_type{});
                    return;
                }
            }
            using _LaneKernel =
                __internal::__kernel_name_provider<__segmented_reduce_fixed_lane_kernel<_CustomName, _Index>>;

            __segmented_reduce_fixed_lane_submitter<_Acc, _LaneKernel, _BinaryOperation>{__init, __binary_op}(
                __q, __sub_group_sizes, __input, __result, __layout, std::false_type{});
            return;
        }

        __segmented_reduce_fixed_offsets<_Index> __offsets{__layout.__length, __layout.__num_segments,
                                                           __layout.__input_size};
        const _Index __index_input_size = __layout.__input_size;
        const _Index __index_num_segments = __layout.__num_segments;

        // A sub-group per segment: its lanes fold the elements strided by the sub-group size, lane 0 from op(init,
        // first element), then a reduction over the sub-group combines the lanes, with no local memory or barrier;
        // in vectors where every segment begins aligned
        if (__by_sub_groups)
        {
            // Two segments per sub-group where there are enough of them to keep the device busy
            const bool __pairs =
                __num_segments >= _Tuning::__min_paired_segments_per_thread *
                                      oneapi::dpl::__internal::__device_compute_units(__q).__hw_threads;
            if constexpr (__may_load_vectors<std::decay_t<_InRange>>())
            {
                using _T = std::remove_cv_t<std::remove_pointer_t<decltype(__input.begin())>>;

                if (__segments_aligned(__input, __length) &&
                    __length * sizeof(_T) <= _Tuning::__max_sub_group_vector_bytes)
                {
                    __reduce_by_sub_groups<__segmented_reduce_fixed_sub_group_vector_kernel<_CustomName, _Index>,
                                           __segmented_reduce_fixed_sub_group_vector_pairs_kernel<_CustomName, _Index>,
                                           true>(__q, __sub_group_sizes, __input, __result, __layout, __init,
                                                 __binary_op, __pairs);
                    return;
                }
            }
            __reduce_by_sub_groups<__segmented_reduce_fixed_sub_group_kernel<_CustomName, _Index>,
                                   __segmented_reduce_fixed_sub_group_pairs_kernel<_CustomName, _Index>, false>(
                __q, __sub_group_sizes, __input, __result, __layout, __init, __binary_op, __pairs);
            return;
        }

        const oneapi::dpl::__internal::__device_compute_units __compute_units(__q);
        const bool __small_input =
            __input_size <= _WorkGroupTuning::__max_input_size && __num_segments <= _WorkGroupTuning::__max_segments;
        // A work-group per segment: its work-items fold the elements strided by the work-group size, work-item 0 from
        // op(init, first element), and each sub-group combines its lanes; for a segment beyond the first sub-group, the
        // first sub-group then combines the partials of the sub-groups from local memory after a barrier
        const std::size_t __max_inputs_per_thread = __length <= _Tuning::__max_dense_work_group_length
                                                        ? _Tuning::__max_dense_work_group_inputs_per_thread
                                                        : _Tuning::__max_work_group_inputs_per_thread;
        if (__small_input || (__length <= _Tuning::__max_work_group_length &&
                              __num_segments >= _WorkGroupTuning::__min_guarded_segments &&
                              __input_size <= __max_inputs_per_thread * __compute_units.__hw_threads))
        {
            using _WorkGroupKernel =
                __internal::__kernel_name_provider<__segmented_reduce_fixed_work_group_kernel<_CustomName, _Index>>;
            using _WorkGroupCappedKernel = __internal::__kernel_name_provider<
                __segmented_reduce_fixed_work_group_capped_kernel<_CustomName, _Index>>;

            __segmented_reduce_work_group_submitter<_Acc, _WorkGroupKernel, _WorkGroupCappedKernel, _BinaryOperation,
                                                    __segmented_reduce_fixed_work_group_tuning>{__init, __binary_op}(
                __q, __sub_group_sizes, __input, __offsets, __result, __index_input_size, __index_num_segments,
                __length);
            return;
        }

        // The flat path: a sub-group reduces a piece of consecutive elements regardless of the segments, finds its
        // first segment by search and writes the segments within the piece; a second kernel combines the parts of the
        // segments that cross the pieces
        using _FlatKernel =
            __internal::__kernel_name_provider<__segmented_reduce_fixed_flat_kernel<_CustomName, _Index>>;
        using _FlatTailKernel =
            __internal::__kernel_name_provider<__segmented_reduce_fixed_flat_tail_kernel<_CustomName, _Index>>;

        __segmented_reduce_flat_submitter<_Acc, _FlatKernel, _FlatTailKernel, _BinaryOperation,
                                          __segmented_reduce_flat_tuning>{__init, __binary_op}(
            __q, __sub_group_sizes, __input, __offsets, __result, __index_input_size, __index_num_segments);
    }

    // Any device and type: a work-item per segment, or per chunk for longer segments
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OutRange, typename _Size,
              typename _BinaryOperation>
    static void
    __reduce_by_work_items(_BackendTag, _ExecutionPolicy&& __exec, const sycl::queue& __q, const bool __is_gpu,
                           _InRange& __input, _OutRange& __result,
                           const __segmented_reduce_fixed_layout<_Size> __layout, const _Acc& __init,
                           _BinaryOperation __binary_op)
    {
        const std::size_t __length = std::size_t(__layout.__length);
        // A work-item per segment folds its elements serially from the init
        if (__length <= _ChunkTuning::__short_segment_max(__is_gpu))
        {
            __parallel_for(
                _BackendTag{}, make_wrapped_policy<__segmented_reduce_fixed_segment_wrapper>(__exec),
                __segmented_reduce_fixed_short_brick<_Acc, _Size, _BinaryOperation>{__layout, __init, __binary_op},
                __layout.__num_segments, __result, __input)
                .event()
                .wait_and_throw();
            return;
        }

        // Longer segments in chunks, by the chunk path of the offsets, as every segment is longer than the short ones:
        // a scan of the chunk counts places the chunks of each segment, a work-item per chunk folds it serially, and a
        // work-item per segment combines the partials of its chunks in order
        __segmented_reduce_fixed_offsets<_Size> __offsets{__layout.__length, __layout.__num_segments,
                                                          __layout.__input_size};
        __segmented_reduce_chunk_path<_Acc, _ChunkTuning>::__reduce_in_chunks(
            _BackendTag{}, make_wrapped_policy<__segmented_reduce_fixed_chunk_wrapper>(__exec), __q, __is_gpu, __input,
            __offsets, __result, __layout.__input_size, __layout.__num_segments, /*__short_segment_max*/ _Size{0},
            __layout.__length, /*__max_long_segments*/ __layout.__num_segments, __init, __binary_op);
    }
};

} // namespace __par_backend_hetero
} // namespace dpl
} // namespace oneapi

#endif // _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_FIXED_H
