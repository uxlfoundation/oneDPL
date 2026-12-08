// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Copyright (C) Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_OFFSETS_H
#define _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_OFFSETS_H

#include <algorithm>   // std::min, std::max, std::clamp
#include <cassert>     // assert
#include <cmath>       // std::sqrt
#include <cstddef>     // std::size_t
#include <cstdint>     // std::int32_t, std::uint8_t, std::uint32_t, std::uintptr_t
#include <functional>  // std::invoke, std::less, std::plus
#include <limits>      // std::numeric_limits
#include <tuple>       // std::get
#include <type_traits> // std::integral_constant, std::conditional_t, std::enable_if_t, std::is_*_v, ...
#include <utility>     // std::move, std::forward, std::declval, std::pair

#include "sycl_defs.h"
#include "parallel_backend_sycl.h"
#include "parallel_backend_sycl_utils.h"
#include "unseq_backend_sycl.h"
#include "utils_ranges_sycl.h"

#include "../../functional_impl.h" // oneapi::dpl::identity
#include "../../utils.h"

namespace oneapi
{
namespace dpl
{
namespace __par_backend_hetero
{

// reduce_by_segment with segments defined by offsets

// A work-item per short segment; a long one only reports its length (atomic max, capped to 32 bits)
template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_short_brick
{
    static constexpr std::uint8_t __iters_per_item = 1;
    static constexpr std::uint8_t __vector_size = 1; // one segment or chunk per work-item, in a loop of its length

    _Size __input_size = {};
    _Size __short_segment_max = {}; // longest short segment length
    _Acc __init;                    // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    template <typename _IsFull, typename _Params, typename _Offsets, typename _Result, typename _Input,
              typename _LongestLengthView>
    void
    operator()(_IsFull, const std::size_t __idx, _Params, const _Offsets __offsets, const _Result __result,
               const _Input __input, const _LongestLengthView __longest_length_view) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;
        using oneapi::dpl::__internal::__serial_accumulate;
        using _LongestLength = oneapi::dpl::__internal::__value_t<_LongestLengthView>;
        using __atomic_ref_t = sycl::atomic_ref<_LongestLength, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                sycl::access::address_space::global_space>;

        const _Size __begin = __clamp_to_size_and_cast<_Size>(__offsets[__idx], __input_size);
        const _Size __end = __clamp_to_size_and_cast<_Size>(__offsets[__idx + 1], __input_size);

        // A reversed segment has a negative length: short, its reduce gives the init
        static_assert(std::is_signed_v<_Size>, "The size type must be signed");
        const _Size __length = __end - __begin;
        if (__length > __short_segment_max)
        {
            __atomic_ref_t __ref(__longest_length_view[0]);

            __ref.fetch_max(
                __clamp_to_size_and_cast<_LongestLength>(__length, std::numeric_limits<_LongestLength>::max()));
        }
        else
        {
            __result[__idx] = __serial_accumulate<_Acc>(__input, __begin, __end, __init, __binary_op);
        }
    }
};

// A zero-initialized value that kernels raise, with atomics or, for a flag, with plain stores of one value.
// _ByAtomics selects where the kernels write it:
// - true: the scratch, in device memory, as atomics on host USM may be unsupported; the host copies it out.
// - false: the result itself. In host USM the host zeroes and loads it with no device command; otherwise the
//   device zeroes it, or the host does through a SYCL buffer.
// Without USM, a SYCL buffer holds both the scratch and the result.
template <typename _ValueType, bool _ByAtomics>
struct __single_value_storage : public __combined_storage<_ValueType>
{
    sycl::event __zero_done; // the completion of the initial zero on the device, if it is not written by the host

    // The view of the scratch a brick of __parallel_for takes as a range
    struct __view
    {
        using value_type = _ValueType;
        using __acc_t = sycl::accessor<_ValueType, 1, sycl::access_mode::read_write, __dpl_sycl::__target_device>;

        _ValueType* __data = nullptr;
        __acc_t __acc;

        // Element access is only valid in device code
        _ValueType&
        operator[](std::size_t __idx) const
        {
            return __data ? __data[__idx] : __acc[__idx];
        }

        // The elements addressable through the view: __parallel_for checks its ranges are not empty in debug builds
        std::size_t
        size() const
        {
            return 1;
        }

        // ADL-discoverable call used by __ranges::__require_access in utils_ranges_sycl.h
        friend void
        __require_access_range(sycl::handler& __cgh, __view& __v)
        {
            if (__v.__acc.size() != 0)
                __cgh.require(__v.__acc);
        }
    };

    // The scratch comes first in device USM and in the SYCL buffer, the result after it
    explicit __single_value_storage(sycl::queue& __q) : __combined_storage<_ValueType>(__q, 1, 1)
    {
        // The element of the device USM or the SYCL buffer the kernels write
        const std::size_t __offset = _ByAtomics ? 0 : this->__sz;

        if (!_ByAtomics && this->__kind == sycl::usm::alloc::host)
            this->__result_buf.get()[0] = _ValueType{};
        else if (this->__usm_buf)
            __zero_done = __q.fill(this->__usm_buf.get() + __offset, _ValueType{}, 1);
        else
            this->__sycl_buf.get_host_access(sycl::write_only)[__offset] = _ValueType{};
    }

    __view
    __all_view()
    {
        static_assert(_ByAtomics, "the view is of the scratch, which only values raised by atomics use");

        // checking the buffer size is the simplest way to cover both "no device USM"
        // and _ONEDPL_SYCL2020_DEFAULT_ACCESSOR_CONSTRUCTOR_BROKEN
        if (this->__sycl_buf.size() != 0)
            return __view{this->__usm_buf.get(), {this->__sycl_buf}};
        else
            return __view{this->__usm_buf.get(), {}};
    }

    // Loads the value once the kernels that raise it have completed
    _ValueType
    __load()
    {
        _ValueType __value = {};

        // By atomics, the value is in the scratch
        if (_ByAtomics)
            this->__copy_n(&__value, nullptr, 1, /*offset*/ 0);
        else
            this->__copy_result(&__value, 1);

        return __value;
    }
};

template <typename _Name>
class __segmented_reduce_fill_wrapper;

// Short segment: one work-item; long: chunks per work-item, then combined by one work-item. Tuned on GPUs and CPUs
class __segmented_reduce_chunk_tuning
{
    // A segment up to this length is short
    static constexpr std::size_t __gpu_short_segment_max = 512;
    static constexpr std::size_t __cpu_short_segment_max = 32768;

    // GPU: about the square root of the longest segment, within these bounds; CPU: a fixed size
    static constexpr std::size_t __gpu_min_chunk_size = 64;
    static constexpr std::size_t __gpu_max_chunk_size = 16384;
    static constexpr std::size_t __cpu_chunk_size = 4096;

  public:
    static std::size_t
    __short_segment_max(bool __is_gpu)
    {
        return __is_gpu ? __gpu_short_segment_max : __cpu_short_segment_max;
    }

    static std::size_t
    __chunk_size(bool __is_gpu, std::size_t __longest_length)
    {
        // For the longest segment of length L, one work-item reduces a chunk and another combines the L / chunk
        // partials: the serial work chunk + L / chunk is the smallest at chunk = sqrt(L), rounded up to a power of two
        return __is_gpu ? std::clamp<std::size_t>(
                              oneapi::dpl::__internal::__dpl_bit_ceil(std::size_t(std::sqrt(__longest_length))),
                              __gpu_min_chunk_size, __gpu_max_chunk_size)
                        : __cpu_chunk_size;
    }
};

// The number of chunks of a segment, 0 if it is not longer than __short_segment_max; the counts are scanned into chunk
// ends
template <typename _Size>
struct __segmented_reduce_chunk_count
{
    _Size __input_size = {};
    _Size __chunk_size = {};        // chunk length
    _Size __short_segment_max = {}; // segments not longer than this (>= 0) have no chunks

    template <typename _Bounds>
    _Size
    operator()(const _Bounds& __bounds) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const _Size __begin = __clamp_to_size_and_cast<_Size>(std::get<0>(__bounds), __input_size);
        const _Size __end = __clamp_to_size_and_cast<_Size>(std::get<1>(__bounds), __input_size);

        // A reversed segment has a negative length, hence no chunks
        static_assert(std::is_signed_v<_Size>, "The size type must be signed");
        const _Size __length = __end - __begin;

        return __length > __short_segment_max ? oneapi::dpl::__internal::__dpl_ceiling_div(__length, __chunk_size)
                                              : _Size{0};
    }
};

// Reduces one chunk of a long segment. The first chunk of a segment takes the remainder of its length and
// starts from init; every other chunk has exactly __chunk_size elements and starts from the operation on its first
// two elements.
template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_chunk_brick
{
    static constexpr std::uint8_t __iters_per_item = 1;
    static constexpr std::uint8_t __vector_size = 1; // one segment or chunk per work-item, in a loop of its length

    _Size __input_size = {};
    _Size __num_segments = {};
    _Size __chunk_size = {}; // chunk length
    _Acc __init;             // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    template <typename _IsFull, typename _Params, typename _Offsets, typename _Input>
    void
    operator()(_IsFull, const std::size_t __idx, _Params, const typename __block_storage<_Size, 0>::__view __chunk_ends,
               const _Offsets __offsets, const typename __block_storage<_Acc, 0>::__view __chunk_partials,
               const _Input __input) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;
        using oneapi::dpl::__internal::__serial_accumulate;

        const _Size __chunk_idx = __idx;
        if (__chunk_idx >= __chunk_ends[__num_segments - 1])
            return;

        // The segment of the chunk: the first one whose chunks end after it, the last one if no other does
        const _Size __segment_idx = oneapi::dpl::__internal::__pstl_upper_bound(
            __chunk_ends, _Size{0}, __num_segments - 1, &__chunk_idx, std::less<>{}, oneapi::dpl::identity{},
            oneapi::dpl::identity{});
        const _Size __segment_first_chunk = __segment_idx == 0 ? _Size{0} : __chunk_ends[__segment_idx - 1];
        const _Size __segment_begin = __clamp_to_size_and_cast<_Size>(__offsets[__segment_idx], __input_size);
        const _Size __segment_end = __clamp_to_size_and_cast<_Size>(__offsets[__segment_idx + 1], __input_size);

        // First chunk length: the remainder after the full chunks, in [1, __chunk_size]
        const _Size __first_chunk_length = (__segment_end - __segment_begin) -
                                           (__chunk_ends[__segment_idx] - __segment_first_chunk - 1) * __chunk_size;

        // One loop for every chunk, so sub-group work-items do not diverge into two long loops
        const _Size __chunk_idx_in_segment = __chunk_idx - __segment_first_chunk;
        const bool __is_first_chunk = __chunk_idx_in_segment == 0;
        const _Size __chunk_begin =
            __is_first_chunk ? __segment_begin
                             : __segment_begin + __first_chunk_length + (__chunk_idx_in_segment - 1) * __chunk_size;
        const _Size __chunk_end =
            __is_first_chunk ? __segment_begin + __first_chunk_length : __chunk_begin + __chunk_size;

        // Chunks other than the first start from op(first two elements), as std::reduce does: an accumulator made from
        // a lone element may mean something else to the op. The elements are not converted to the accumulator type,
        // unlike in __reduce_pair: this path takes any types, whose accumulator may not be made from an element
        _Acc __start = __init;
        if (!__is_first_chunk)
            __start = std::invoke(__binary_op, __input[__chunk_begin], __input[__chunk_begin + 1]);

        __chunk_partials[__idx] = __serial_accumulate<_Acc>(__input, __chunk_begin + (__is_first_chunk ? 0 : 2),
                                                            __chunk_end, std::move(__start), __binary_op);
    }
};

// A work-item per segment combines its chunk partials in chunk order
template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_combine_brick
{
    static constexpr std::uint8_t __iters_per_item = 1;
    static constexpr std::uint8_t __vector_size = 1; // one segment or chunk per work-item, in a loop of its length

    _Size __max_chunks = {}; // bound of the chunks: the size of the chunk partials
    mutable _BinaryOperation __binary_op;

    template <typename _IsFull, typename _Params, typename _Result>
    void
    operator()(_IsFull, const std::size_t __idx, _Params, const typename __block_storage<_Size, 0>::__view __chunk_ends,
               const typename __block_storage<_Acc, 0>::__view __chunk_partials, const _Result __result) const
    {
        using oneapi::dpl::__internal::__serial_accumulate;

        const _Size __first_chunk = __idx == 0 ? _Size{0} : __chunk_ends[__idx - 1];

        // No chunks: the segment is short and already reduced. Unsorted offsets may give more chunks than computed; the
        // results are then unspecified
        const _Size __last_chunk = std::min(__chunk_ends[__idx], __max_chunks);
        if (__first_chunk < __last_chunk)
            __result[__idx] =
                __serial_accumulate<_Acc>(__chunk_partials, std::size_t(__first_chunk) + 1, std::size_t(__last_chunk),
                                          __chunk_partials[__first_chunk], __binary_op);
    }
};

// Whether the range begins at a pointer, so that consecutive elements can be loaded as a vector
template <typename _Range, typename = void>
inline constexpr bool __has_pointer_begin_v = false;
template <typename _Range>
inline constexpr bool __has_pointer_begin_v<
    _Range, std::enable_if_t<std::is_pointer_v<decltype(std::declval<const _Range&>().begin())>>> = true;

// The sub-group size known at compile time in a GPU kernel where the required size is honored (SPIR-V), else 0: the
// kernels then read the actual size at run time, see __get_actual_sub_group_size. Like
// __get_req_sub_group_size_device, it may only be called in device code
constexpr std::uint32_t
__segmented_reduce_known_sub_group_size()
{
#if _ONEDPL_DETECT_SPIRV_COMPILATION
    return __get_req_sub_group_size_device();
#else
    return 0;
#endif
}

struct __segmented_reduce_flat_geometry
{
    std::size_t __work_group_size = {}; // multiple of the largest sub-group size
    std::size_t __num_work_groups = {};
    std::size_t __inputs_per_item = {};
};

// The smallest (first) and the largest (second) sub-group size the device supports. As in reduce-then-scan, the
// sub-groups of a kernel may take any supported size: storage per sub-group is sized for the smallest one, and
// work-groups are multiples of the largest one
using __segmented_reduce_sub_group_sizes = std::pair<std::uint32_t, std::uint32_t>;

// GPU, arithmetic types: a sub-group reduces a piece of consecutive elements, finds its first segment by search and
// writes whole segments; a second kernel combines the partial ones. With unsorted offsets (the results are
// unspecified) a segment may stay unwritten
struct __segmented_reduce_flat_tuning
{
    // The sub-group size the tuning assumes for a hardware thread. The kernels do not use it: they require the size
    // __get_req_sub_group_size_device() where the attribute is honored, else take the one the implementation picks
    static constexpr std::size_t __sub_group_size = 32;

    // Bounds of elements per work-item; the minimum amortizes the search and the combination
    static constexpr std::size_t __min_inputs_per_item = 16;
    static constexpr std::size_t __max_inputs_per_item = 4 * __min_inputs_per_item;

    // Small and tiny inputs, up to these elements per hardware thread, take a lower minimum per work-item
    static constexpr std::size_t __small_input_size_max_per_thread = 1024;
    static constexpr std::size_t __tiny_input_size_max_per_thread = 256;
    static constexpr std::size_t __small_min_inputs_per_item = 8;
    static constexpr std::size_t __tiny_min_inputs_per_item = 4;

    // Work-group size limit of both kernels, also of the work-group per segment path
    static constexpr std::size_t __work_group_size_limit = 256;

    // The largest work-group size within that limit and the device maximum that is a multiple of the largest
    // sub-group size, so that a work-group holds whole sub-groups of any supported size
    static std::size_t
    __compute_max_work_group_size(const sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes)
    {
        const std::size_t __max_sub_group_size = __sub_group_sizes.second;
        return std::max<std::size_t>(__max_sub_group_size,
                                     oneapi::dpl::__internal::__max_work_group_size(__q, __work_group_size_limit) /
                                         __max_sub_group_size * __max_sub_group_size);
    }

    // Whole segments up to this many elements get a lane each: cheaper than a sub-group per segment
    static constexpr std::size_t __tiny_segment_max = 128;

    // Fewest whole vectors for a sub-group to use vector loads; shorter ranges load by elements, as the alignment,
    // head and tail would cost more
    static constexpr std::size_t __min_vectors = 8;

    // Above this input size a work-group combines its pieces in local memory before the second kernel
    static constexpr std::size_t __piece_store_input_size_max = std::size_t(1) << 24;

    // A piece per hardware thread for the tuned sub-group size, with elements per work-item within the bounds, and at
    // least two work-groups per GPU core. A piece is the elements per work-item times the largest supported sub-group
    // size; a work-group takes as many pieces as it holds sub-groups of that size, so the number of work-groups
    // does not depend on the sizes the sub-groups take. The caller passes the queried sub-group sizes and largest
    // work-group size
    static __segmented_reduce_flat_geometry
    __geometry(const sycl::queue& __q, const std::size_t __input_size,
               const __segmented_reduce_sub_group_sizes __sub_group_sizes, const std::size_t __max_work_group_size)
    {
        const std::size_t __max_sub_group_size = __sub_group_sizes.second;
        std::size_t __work_group_size = __max_work_group_size;
        const oneapi::dpl::__internal::__device_compute_units __compute_units(__q);
        const std::size_t __min_work_groups = 2 * __compute_units.__num_xe_cores;
        const std::size_t __hw_threads = __compute_units.__hw_threads;

        const std::size_t __min_inputs =
            __input_size <= __tiny_input_size_max_per_thread * __hw_threads    ? __tiny_min_inputs_per_item
            : __input_size <= __small_input_size_max_per_thread * __hw_threads ? __small_min_inputs_per_item
                                                                               : __min_inputs_per_item;
        const std::size_t __inputs_per_item = std::clamp<std::size_t>(
            oneapi::dpl::__internal::__dpl_ceiling_div(__input_size, __hw_threads * __sub_group_size), __min_inputs,
            __max_inputs_per_item);

        auto __num_work_groups_for = [__input_size, __inputs_per_item](const std::size_t __size) {
            return oneapi::dpl::__internal::__dpl_ceiling_div(__input_size, __inputs_per_item * __size);
        };

        while (__work_group_size > __max_sub_group_size && __num_work_groups_for(__work_group_size) < __min_work_groups)
            __work_group_size =
                std::max(__max_sub_group_size, __work_group_size / 2 / __max_sub_group_size * __max_sub_group_size);

        return {__work_group_size, __num_work_groups_for(__work_group_size), __inputs_per_item};
    }
};

template <typename... _Name>
class __segmented_reduce_flat_kernel;
template <typename... _Name>
class __segmented_reduce_flat_tail_kernel;

// The head of a piece of the flat path: the part of the segment begun before the piece
enum class __segmented_reduce_head_state : std::uint8_t
{
    __none = 0,      // the piece begins with a segment of its own
    __ends_in_piece, // the segment ends in the piece
    __goes_on        // the segment goes on past the piece
};

// The segment of a tail partial: its index (__num_segments for no tail) and its end, so that the second kernel does
// not load the offsets
template <typename _Size>
struct __segmented_reduce_flat_tail_segment
{
    _Size __index = {};
    _Size __end = {};
};

// What the first kernel keeps of a piece in local memory to combine the pieces of a work-group: one local accessor of
// these, as each accessor costs at the launch
template <typename _Acc, typename _Size>
struct __segmented_reduce_flat_piece
{
    _Acc __head;
    _Acc __tail;
    __segmented_reduce_flat_tail_segment<_Size> __tail_segment = {};
    __segmented_reduce_head_state __head_state = __segmented_reduce_head_state::__none;
};

// Op on two values converted to the accumulator type, so that it does not run in a narrower input type
template <typename _Acc, typename _T1, typename _T2, typename _BinaryOperation>
_Acc
__reduce_pair(_T1 __a, _T2 __b, _BinaryOperation __binary_op)
{
    return _Acc(std::invoke(__binary_op, _Acc(__a), _Acc(__b)));
}

// Op on four values as two accumulator pairs; by value so all four load before the op waits on any
template <typename _Acc, typename _T, typename _BinaryOperation>
_Acc
__reduce_four(_T __a, _T __b, _T __c, _T __d, _BinaryOperation __binary_op)
{
    return __reduce_pair<_Acc>(__reduce_pair<_Acc>(__a, __b, __binary_op), __reduce_pair<_Acc>(__c, __d, __binary_op),
                               __binary_op);
}

// Combines the first __active lanes of a sub-group of __sub_group_size onto lane 0: by a sub-group reduce when the
// identity is known, else by shifts, which are compile-time ones where the size is a constant, as run-time ones reach
// other lanes' registers indirectly. The result is valid on lane 0 only; every lane passes a constructed value
template <typename _Acc, typename _BinaryOperation>
_Acc
__reduce_active_lanes(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sub_group_size, _Acc __acc,
                      const std::uint32_t __active, _BinaryOperation __binary_op)
{
    const std::uint32_t __lane = __sg.get_local_linear_id();

    if constexpr (oneapi::dpl::unseq_backend::__can_use_group_reduce_scan<_BinaryOperation, _Acc>::value)
    {
        return __dpl_sycl::__reduce_over_group(
            __sg, __lane < __active ? __acc : sycl::known_identity_v<_BinaryOperation, _Acc>, __binary_op);
    }
    else
    {
        // __shift < __active is uniform, as the shift needs all lanes
#pragma unroll
        for (std::uint32_t __shift = 1; __shift < __sub_group_size; __shift *= 2)
        {
            if (__shift < __active)
            {
                const _Acc __other = sycl::shift_group_left(__sg, __acc, __shift);
                if (__lane + __shift < __active)
                    __acc = __reduce_pair<_Acc>(__acc, __other, __binary_op);
            }
        }

        return __acc;
    }
}

// Folds __load(__index) for __index below __end by __stride: by eight, four, two and one, the loads of a step at once
template <typename _Acc, typename _Load, typename _BinaryOperation>
_Acc
__fold_strided(_Acc __acc, std::uint32_t __index, const std::uint32_t __end, const std::uint32_t __stride,
               const _Load __load, _BinaryOperation __binary_op)
{
    auto __four = [&](const std::uint32_t __i) {
        return __reduce_four<_Acc>(__load(__i), __load(__i + __stride), __load(__i + 2 * __stride),
                                   __load(__i + 3 * __stride), __binary_op);
    };

    for (; __index + 7 * __stride < __end; __index += 8 * __stride)
        __acc = __reduce_pair<_Acc>(
            __acc, __reduce_pair<_Acc>(__four(__index), __four(__index + 4 * __stride), __binary_op), __binary_op);

    if (__index + 3 * __stride < __end)
    {
        __acc = __reduce_pair<_Acc>(__acc, __four(__index), __binary_op);
        __index += 4 * __stride;
    }

    if (__index + __stride < __end)
    {
        __acc = __reduce_pair<_Acc>(
            __acc, __reduce_pair<_Acc>(__load(__index), __load(__index + __stride), __binary_op), __binary_op);
        __index += 2 * __stride;
    }

    if (__index < __end)
        __acc = __reduce_pair<_Acc>(__acc, __load(__index), __binary_op);

    return __acc;
}

template <typename _Acc, typename _KernelName, typename _TailKernelName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_flat_submitter;

template <typename _Acc, typename... _Name, typename... _TailName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_flat_submitter<_Acc, __internal::__optional_kernel_name<_Name...>,
                                         __internal::__optional_kernel_name<_TailName...>, _BinaryOperation, _Tuning>
{
    _Acc __init; // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    void
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OffsetRange&& __offsets, _OutRange&& __result, const _Size __input_size,
               const _Size __num_segments) const
    {
        // Accumulators in __lazy_ctor_storage are never destroyed: arithmetic types only
        static_assert(std::is_trivially_destructible_v<_Acc>);
        // A reversed segment has a negative length, so it is tiny
        static_assert(std::is_signed_v<_Size>, "The size type must be signed");
        const std::size_t __max_work_group_size = _Tuning::__compute_max_work_group_size(__q, __sub_group_sizes);
        const __segmented_reduce_flat_geometry __geometry =
            _Tuning::__geometry(__q, __input_size, __sub_group_sizes, __max_work_group_size);
        // 32-bit values keep the kernel arguments in registers
        const std::uint32_t __work_group_size = __geometry.__work_group_size;
        const std::uint32_t __num_work_groups = __geometry.__num_work_groups;
        const std::uint32_t __inputs_per_item = __geometry.__inputs_per_item;

        // A piece is the work of a sub-group of the largest supported size. A work-group has at least that many
        // sub-groups, so piece i goes to sub-group i and the others idle. Thus the pieces do not depend on the
        // actual sub-group size
        const std::uint32_t __max_sub_group_size = __sub_group_sizes.second;
        const std::uint32_t __pieces_per_work_group = __work_group_size / __max_sub_group_size;
        const std::uint32_t __piece_size = __inputs_per_item * __max_sub_group_size;
        const std::uint32_t __num_pieces = __num_work_groups * __pieces_per_work_group;

        // Second-kernel units: work-groups when pieces are combined in local memory, else pieces
        const bool __combine_in_work_group = std::size_t(__input_size) > _Tuning::__piece_store_input_size_max;
        const std::uint32_t __num_units = __combine_in_work_group ? __num_work_groups : __num_pieces;
        const std::uint32_t __unit_size =
            __combine_in_work_group ? __piece_size * __pieces_per_work_group : __piece_size;

        // Tail segment of each unit, then head partials and tail partials, in one storage of the more aligned type
        using _TailSegment = __segmented_reduce_flat_tail_segment<_Size>;
        using _StorageWord = std::conditional_t<(alignof(_Acc) > alignof(_Size)), _Acc, _Size>;
        const std::uint32_t __segment_slots =
            oneapi::dpl::__internal::__dpl_ceiling_div(__num_units * sizeof(_TailSegment), sizeof(_StorageWord));
        const std::size_t __head_tail_slots =
            oneapi::dpl::__internal::__dpl_ceiling_div(2 * __num_units * sizeof(_Acc), sizeof(_StorageWord));
        __device_storage<_StorageWord> __units_storage(__q, __segment_slots + __head_tail_slots);

        // First kernel: for a large input its work-groups combine their pieces in local memory, else it stores the
        // parts of each piece and its local accessors are empty
        sycl::event __event = __q.submit([&](sycl::handler& __cgh) {
            oneapi::dpl::__ranges::__require_access(__cgh, __input, __offsets, __result);
            auto __units_acc = __get_accessor(sycl::write_only, __units_storage, __cgh, __dpl_sycl::__no_init{});

            __dpl_sycl::__local_accessor<__segmented_reduce_flat_piece<_Acc, _Size>> __loc_pieces_acc(
                sycl::range<1>(__combine_in_work_group ? __pieces_per_work_group : 0), __cgh);

            __cgh.parallel_for<_Name...>(
                sycl::nd_range<1>(sycl::range<1>(std::size_t(__num_work_groups) * __work_group_size),
                                  sycl::range<1>(__work_group_size)),
                [=, *this](sycl::nd_item<1> __item)
                    [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                        _TailSegment* __tail_segments = reinterpret_cast<_TailSegment*>(__units_acc.__data());
                        _Acc* __heads = reinterpret_cast<_Acc*>(__units_acc.__data() + __segment_slots);
                        _Acc* __tails = __heads + __num_units;

                        const __dpl_sycl::__sub_group __sg = __item.get_sub_group();
                        const std::uint32_t __sg_size = __get_actual_sub_group_size(__sg);
                        const std::uint32_t __lane = __sg.get_local_linear_id();
                        const std::uint32_t __sg_id = __sg.get_group_linear_id();
                        const std::uint32_t __sg_base = __get_sub_group_base(__item);
                        const std::uint32_t __group_id = __item.get_group(0);

                        // A sub-group without a piece idles, but writes empty segments and reaches the barrier
                        const bool __has_piece = __sg_id < __pieces_per_work_group;
                        const std::uint32_t __piece = __group_id * __pieces_per_work_group + __sg_id;

                        // In 64 bits: the product may exceed 32 bits before clamping to __input_size
                        const _Size __piece_begin =
                            __has_piece ? std::min(__input_size, _Size(std::size_t(__piece) * __piece_size))
                                        : __input_size;
                        const _Size __piece_end = std::min(__input_size, __piece_begin + _Size(__piece_size));

                        __piece_parts<_Size> __parts(__num_segments);

                        // All the sub-groups write empty segments, the idle ones too
                        __write_empty_segments(__sg, __sg_size, __offsets, __result, __input_size, __num_segments,
                                               __group_id * __work_group_size + __sg_base,
                                               __num_work_groups * __work_group_size);
                        if (__piece_begin < __piece_end)
                            __reduce_piece(__sg, __sg_size, __input, __offsets, __result, __input_size, __num_segments,
                                           __piece_begin, __piece_end, __parts);

                        if (__combine_in_work_group)
                            __combine_pieces_in_work_group(
                                __item, __sg_size, __sg_id, __lane, __group_id, __pieces_per_work_group, __num_segments,
                                __parts, __loc_pieces_acc, __result, __heads, __tails, __tail_segments);
                        else if (__has_piece)
                            __store_piece_parts(__lane, __piece, __num_segments, __parts, __heads, __tails,
                                                __tail_segments);
                    });
        });

        // A sub-group per unit combines the unit's tail with the following heads of its segment; none for one unit
        if (__num_units > 1)
        {
            const std::uint32_t __num_tail_sub_groups = __max_work_group_size / __max_sub_group_size;
            const std::size_t __num_tail_work_groups =
                oneapi::dpl::__internal::__dpl_ceiling_div(__num_units, __num_tail_sub_groups);

            __event = __q.submit([&](sycl::handler& __cgh) {
                oneapi::dpl::__ranges::__require_access(__cgh, __result);
                auto __units_acc = __get_accessor(sycl::read_only, __units_storage, __cgh);

                __cgh.depends_on(__event);

                __cgh.parallel_for<_TailName...>(
                    sycl::nd_range<1>(sycl::range<1>(__num_tail_work_groups * __max_work_group_size),
                                      sycl::range<1>(__max_work_group_size)),
                    [=, *this](sycl::nd_item<1> __item)
                        [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                            const __dpl_sycl::__sub_group __sg = __item.get_sub_group();
                            const std::uint32_t __sg_id = __sg.get_group_linear_id();
                            const std::uint32_t __unit = __item.get_group(0) * __num_tail_sub_groups + __sg_id;

                            // Uniform across the sub-group; the extra sub-groups and those past the last unit idle
                            if (__sg_id < __num_tail_sub_groups && __unit < __num_units)
                            {
                                const _TailSegment* __tail_segments =
                                    reinterpret_cast<const _TailSegment*>(__units_acc.__data());
                                const _Acc* __heads =
                                    reinterpret_cast<const _Acc*>(__units_acc.__data() + __segment_slots);
                                const _Acc* __tails = __heads + __num_units;
                                __combine_tail_with_heads(__sg, __get_actual_sub_group_size(__sg), __result,
                                                          __num_segments, __unit, __unit_size, __heads, __tails,
                                                          __tail_segments);
                            }
                        });
            });
        }

        // Wait: the storage is released on return
        __event.wait_and_throw();
    }

  private:
    // Whether lanes may load vectors from a pointer input: not where sycl::vec::load is broken
    static constexpr bool
    __vector_loads_supported()
    {
#if _ONEDPL_SYCL2020_VEC_LOAD_BROKEN
        return false;
#else
        return true;
#endif
    }

    // A piece's output on lane 0: head partial with its state, tail partial with its segment (index __num_segments for
    // none)
    template <typename _Size>
    struct __piece_parts
    {
        __segmented_reduce_flat_tail_segment<_Size> __tail_segment = {};
        __segmented_reduce_head_state __head_state = __segmented_reduce_head_state::__none;
        oneapi::dpl::__internal::__lazy_ctor_storage<_Acc> __head, __tail;

        explicit __piece_parts(const _Size __num_segments) : __tail_segment{__num_segments} {}
    };

    // A run of very short segments: their count and the end of the last one
    template <typename _Size>
    struct __tiny_run
    {
        std::uint32_t __count = {};
        _Size __end = {};
    };

    // A very short segment held whole by the piece
    template <typename _Size>
    static bool
    __is_tiny(const _Size __begin, const _Size __end, const _Size __piece_begin, const _Size __piece_end)
    {
        // A reversed segment has a negative length, so it is tiny
        return __begin >= __piece_begin && __end <= __piece_end &&
               __end - __begin <= _Size(_Tuning::__tiny_segment_max);
    }

    // Element at an offset from the piece start, via a pointer where the input has one
    template <typename _InRange, typename _Size>
    static decltype(auto)
    __element(const _InRange __input, const _Size __piece_begin, const std::uint32_t __index_in_piece)
    {
        if constexpr (__has_pointer_begin_v<_InRange>)
            return (__input.begin() + __piece_begin)[__index_in_piece];
        else
            return __input[__piece_begin + _Size(__index_in_piece)];
    }

    // Reduces [__first_in_piece, __last_in_piece) of the piece (non-empty) over the sub-group onto lane 0, lanes
    // interleaved for coalescing; a segment start adds the init
    template <typename _Size, typename _Input>
    _Acc
    __reduce_by_sub_group(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sub_group_size,
                          const _Size __piece_begin, const std::uint32_t __first_in_piece,
                          const std::uint32_t __last_in_piece, const bool __starts_in_piece, const _Input __input) const
    {
        const std::uint32_t __lane = __sg.get_local_linear_id();

        // At least two values per lane, so that an accumulator never starts from a lone element; idle lanes hold the
        // init, unused
        std::uint32_t __active = std::min(__sub_group_size, (__last_in_piece - __first_in_piece) / 2);
        oneapi::dpl::__internal::__lazy_ctor_storage<_Acc> __acc;

        // With a pointer input, lanes load aligned vectors; the unaligned head and tail go to lane 0
        bool __by_vectors = false;
        if constexpr (__has_pointer_begin_v<_Input> && __vector_loads_supported())
        {
            using _T = std::remove_cv_t<std::remove_pointer_t<decltype(__input.begin())>>;

            if constexpr (std::is_arithmetic_v<_T> && !std::is_same_v<_T, bool> &&
                          (sizeof(_T) == 1 || sizeof(_T) == 2 || sizeof(_T) == 4 || sizeof(_T) == 8))
            {
                const _T* __piece_data = __input.begin() + __piece_begin;

                // Four elements per vector, two for 8-byte types: at most 16 bytes
                constexpr std::uint32_t __vector_width = std::min<std::uint32_t>(4, 16 / sizeof(_T));
                using _V = sycl::vec<_T, __vector_width>;

                constexpr std::uint32_t __vector_bytes = sizeof(_V);
                const std::uint32_t __misalignment =
                    std::uint32_t(reinterpret_cast<std::uintptr_t>(__piece_data + __first_in_piece) % __vector_bytes);

                // First vector-aligned index, at most __last_in_piece
                const std::uint32_t __aligned_first =
                    std::min<std::uint32_t>(__last_in_piece, __first_in_piece + (__vector_bytes - __misalignment) %
                                                                                    __vector_bytes / sizeof(_T));
                const std::uint32_t __num_vectors = (__last_in_piece - __aligned_first) / __vector_width;
                if (__num_vectors >= _Tuning::__min_vectors)
                {
                    __by_vectors = true;
                    __active = std::min(__sub_group_size, __num_vectors);

                    auto __load_vector = [&](const std::uint32_t __vector_index) -> _Acc {
                        _V __values;
                        __values.load(0, sycl::address_space_cast<sycl::access::address_space::generic_space,
                                                                  sycl::access::decorated::no>(
                                             __piece_data + __aligned_first + __vector_width * __vector_index));
                        if constexpr (__vector_width == 2)
                            return __reduce_pair<_Acc>(_T(__values[0]), _T(__values[1]), __binary_op);
                        else
                            return __reduce_four<_Acc>(_T(__values[0]), _T(__values[1]), _T(__values[2]),
                                                       _T(__values[3]), __binary_op);
                    };

                    if (__lane < __active)
                    {
                        __acc.__setup(__fold_strided(__load_vector(__lane), __lane + __active, __num_vectors, __active,
                                                     __load_vector, __binary_op));
                    }

                    // Unaligned head and tail, at most three elements each (one for 8 bytes), to lane 0
                    if (__lane == 0)
                    {
                        for (std::uint32_t __i = __first_in_piece; __i < __aligned_first; ++__i)
                            __acc.__v = __reduce_pair<_Acc>(__acc.__v, __piece_data[__i], __binary_op);
                        for (std::uint32_t __i = __aligned_first + __vector_width * __num_vectors;
                             __i < __last_in_piece; ++__i)
                            __acc.__v = __reduce_pair<_Acc>(__acc.__v, __piece_data[__i], __binary_op);
                    }
                }
            }
        }

        if (!__by_vectors && __lane < __active)
        {
            const std::uint32_t __i = __first_in_piece + __lane;

            __acc.__setup(__fold_strided(
                __reduce_pair<_Acc>(__element(__input, __piece_begin, __i),
                                    __element(__input, __piece_begin, __i + __active), __binary_op),
                __i + 2 * __active, __last_in_piece, __active,
                [&](const std::uint32_t __j) { return __element(__input, __piece_begin, __j); }, __binary_op));
        }

        if (__lane >= __active)
            __acc.__setup(__init);

        if (__active > 0)
            __acc.__v = __reduce_active_lanes<_Acc>(__sg, __sub_group_size, __acc.__v, __active, __binary_op);

        // A range of one element (no active lane) is that element; a segment start adds the init
        const _Acc __total = __active > 0 ? __acc.__v : _Acc(__element(__input, __piece_begin, __first_in_piece));

        return __starts_in_piece ? __reduce_pair<_Acc>(__init, __total, __binary_op) : __total;
    }

    // Reduces the run of very short segments from __first_segment, a lane each, up to a longer one; empty and
    // reversed segments belong to the run, but __write_empty_segments writes them. Returns the run
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    __tiny_run<_Size>
    __reduce_tiny_run(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sub_group_size, const _InRange __input,
                      const _OffsetRange __offsets, const _OutRange __result, const _Size __input_size,
                      const _Size __num_segments, const _Size __first_segment, const _Size __first_begin,
                      const _Size __piece_begin, const _Size __piece_end) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const std::uint32_t __lane = __sg.get_local_linear_id();
        const _Size __lane_segment = __first_segment + _Size(__lane);
        _Size __lane_begin = __first_begin;
        _Size __lane_end = __first_begin;
        bool __in_run = false;

        if (__lane_segment < __num_segments)
        {
            __lane_begin = __clamp_to_size_and_cast<_Size>(__offsets[__lane_segment], __input_size);
            __lane_end = __clamp_to_size_and_cast<_Size>(__offsets[__lane_segment + 1], __input_size);
            __in_run = __is_tiny(__lane_begin, __lane_end, __piece_begin, __piece_end);
        }

        // Run length: the first lane not in the run, or the sub-group size if all are
        __tiny_run<_Size> __run;
        __run.__count =
            __dpl_sycl::__reduce_over_group(__sg, __in_run ? __sub_group_size : __lane, sycl::minimum<std::uint32_t>());

        if (__lane < __run.__count && __lane_begin < __lane_end)
        {
            // Within the piece, whose size fits in 32 bits
            const std::uint32_t __begin_in_piece = std::uint32_t(__lane_begin - __piece_begin);
            const std::uint32_t __end_in_piece = std::uint32_t(__lane_end - __piece_begin);

            // One lane per tiny segment, hence stride 1
            __result[__lane_segment] = __fold_strided(
                __reduce_pair<_Acc>(__init, __element(__input, __piece_begin, __begin_in_piece), __binary_op),
                __begin_in_piece + 1, __end_in_piece, 1,
                [&](const std::uint32_t __j) { return __element(__input, __piece_begin, __j); }, __binary_op);
        }

        __run.__end = __dpl_sycl::__select_from_group(__sg, __lane_end, __run.__count - 1);
        return __run;
    }

    // Skips the empty segments from __first_segment, all at __begin (__write_empty_segments writes them); returns
    // the last one
    template <typename _OffsetRange, typename _Size>
    static _Size
    __skip_empty_run(const __dpl_sycl::__sub_group __sg, const _OffsetRange __offsets, const _Size __input_size,
                     const _Size __num_segments, const _Size __first_segment, const _Size __begin)
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        // The first offset above __begin ends a non-empty segment, or lies past the last segment
        const _Size __after_run = __group_lower_bound<__segmented_reduce_known_sub_group_size()>(
            __sg, __first_segment, __num_segments + 1,
            [&](const _Size __i) { return __clamp_to_size_and_cast<_Size>(__offsets[__i], __input_size) <= __begin; });

        // Unsorted offsets (results unspecified) may end the search before __first_segment
        return std::max(__first_segment - 1, __after_run - 2);
    }

    // Writes the init to empty and reversed segments. Each of __num_items work-items takes the same number of
    // segments by index, so a long run of empty segments at one offset spreads over all the sub-groups. The
    // sub-group takes the share of its work-items, which begin at __first_item
    template <typename _OffsetRange, typename _OutRange, typename _Size>
    void
    __write_empty_segments(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sub_group_size,
                           const _OffsetRange __offsets, const _OutRange __result, const _Size __input_size,
                           const _Size __num_segments, const std::uint32_t __first_item,
                           const std::uint32_t __num_items) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const _Size __per_item = oneapi::dpl::__internal::__dpl_ceiling_div(__num_segments, _Size(__num_items));

        // At most __num_segments + __num_items: no overflow
        const _Size __first_segment = std::min(__num_segments, _Size(__first_item) * __per_item);
        const _Size __last_segment = std::min(__num_segments, _Size(__first_item + __sub_group_size) * __per_item);

        for (_Size __segment = __first_segment + _Size(__sg.get_local_linear_id()); __segment < __last_segment;
             __segment += _Size(__sub_group_size))
            if (__clamp_to_size_and_cast<_Size>(__offsets[__segment], __input_size) >=
                __clamp_to_size_and_cast<_Size>(__offsets[__segment + 1], __input_size))
                __result[__segment] = __init;
    }

    // Reduces the part [__begin, __end) of __segment within the piece. A segment inside the piece is written; one
    // begun before the piece gives its head, one begun inside and going on past its end gives its tail. Empty
    // segments are skipped
    template <typename _InRange, typename _OutRange, typename _Size>
    void
    __reduce_segment_part(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sub_group_size,
                          const _InRange __input, const _OutRange __result, const _Size __segment, const _Size __begin,
                          const _Size __end, const _Size __piece_begin, const _Size __piece_end,
                          __piece_parts<_Size>& __parts) const
    {
        const std::uint32_t __lane = __sg.get_local_linear_id();
        const std::uint32_t __part_first = __begin > __piece_begin ? std::uint32_t(__begin - __piece_begin) : 0;
        const std::uint32_t __part_last =
            std::uint32_t(std::max(__piece_begin, std::min(__end, __piece_end)) - __piece_begin);

        if (__part_first < __part_last)
        {
            const bool __starts_in_piece = __begin >= __piece_begin;
            const _Acc __acc = __reduce_by_sub_group(__sg, __sub_group_size, __piece_begin, __part_first, __part_last,
                                                     __starts_in_piece, __input);

            const bool __ends_in_piece = __end <= __piece_end;

            if (__starts_in_piece)
            {
                if (__ends_in_piece && __lane == 0)
                    __result[__segment] = __acc;

                if (!__ends_in_piece)
                {
                    __parts.__tail.__setup(__acc);
                    __parts.__tail_segment = {__segment, __end};
                }
            }
            else
            {
                __parts.__head.__setup(__acc);
                __parts.__head_state = __ends_in_piece ? __segmented_reduce_head_state::__ends_in_piece
                                                       : __segmented_reduce_head_state::__goes_on;
            }
        }
    }

    // Walks the piece's segments, uniformly across the lanes, from the last one beginning before it
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    void
    __reduce_piece(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sub_group_size, const _InRange __input,
                   const _OffsetRange __offsets, const _OutRange __result, const _Size __input_size,
                   const _Size __num_segments, const _Size __piece_begin, const _Size __piece_end,
                   __piece_parts<_Size>& __parts) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        // The last segment beginning before the piece, 0 for the first piece
        _Size __segment = std::max<_Size>(0, __group_lower_bound<__segmented_reduce_known_sub_group_size()>(
                                                 __sg, _Size{0}, __num_segments,
                                                 [&](const _Size __i) {
                                                     return __clamp_to_size_and_cast<_Size>(
                                                                __offsets[__i], __input_size) < __piece_begin;
                                                 }) -
                                                 1);

        // Each offset is loaded once, as a segment begins where the previous one ends; the walk ends at the piece end
        _Size __begin = __clamp_to_size_and_cast<_Size>(__offsets[__segment], __input_size);
        for (; __segment < __num_segments && __begin < __piece_end; ++__segment)
        {
            const _Size __end = __clamp_to_size_and_cast<_Size>(__offsets[__segment + 1], __input_size);
            if (__is_tiny(__begin, __end, __piece_begin, __piece_end))
            {
                const __tiny_run<_Size> __run =
                    __reduce_tiny_run(__sg, __sub_group_size, __input, __offsets, __result, __input_size,
                                      __num_segments, __segment, __begin, __piece_begin, __piece_end);

                // Continue after the run; __run.__count >= 1, as __segment is tiny
                __segment += _Size(__run.__count) - 1;

                // All lanes hold empty segments at __begin: the run may go on far, so the rest of it is skipped
                if (__run.__count == __sub_group_size && __run.__end == __begin)
                    __segment = __skip_empty_run(__sg, __offsets, __input_size, __num_segments, __segment + 1, __begin);

                __begin = __run.__end;

                continue;
            }

            __reduce_segment_part(__sg, __sub_group_size, __input, __result, __segment, __begin, __end, __piece_begin,
                                  __piece_end, __parts);
            __begin = __end;
        }
    }

    // Stores the piece parts for the second kernel, from lane 0
    template <typename _Size>
    static void
    __store_piece_parts(const std::uint32_t __lane, const std::uint32_t __piece, const _Size __num_segments,
                        const __piece_parts<_Size>& __parts, _Acc* __heads, _Acc* __tails,
                        __segmented_reduce_flat_tail_segment<_Size>* __tail_segments)
    {
        if (__lane == 0 && __parts.__head_state != __segmented_reduce_head_state::__none)
            __heads[__piece] = __parts.__head.__v;
        if (__lane == 0 && __parts.__tail_segment.__index < __num_segments)
            __tails[__piece] = __parts.__tail.__v;
        if (__lane == 0)
            __tail_segments[__piece] = __parts.__tail_segment;
    }

    // Combines the pieces of a work-group in local memory. Piece i is that of sub-group i; the sub-groups from
    // __pieces_per_work_group on have none and write nothing, but reach the barrier. Lane j of sub-group 0 joins the
    // tail of piece j (and of j + the sub-group size, and so on) with the following heads, lane 0 the head of the
    // work-group. That head and a tail going past the work-group are stored for the second kernel
    template <typename _Size, typename _OutRange>
    void
    __combine_pieces_in_work_group(
        const sycl::nd_item<1> __item, const std::uint32_t __sub_group_size, const std::uint32_t __sg_id,
        const std::uint32_t __lane, const std::uint32_t __group_id, const std::uint32_t __pieces_per_work_group,
        const _Size __num_segments, const __piece_parts<_Size>& __parts,
        const __dpl_sycl::__local_accessor<__segmented_reduce_flat_piece<_Acc, _Size>> __loc_pieces_acc,
        const _OutRange __result, _Acc* __heads, _Acc* __tails,
        __segmented_reduce_flat_tail_segment<_Size>* __tail_segments) const
    {
        if (__lane == 0 && __sg_id < __pieces_per_work_group)
        {
            if (__parts.__head_state != __segmented_reduce_head_state::__none)
                __loc_pieces_acc[__sg_id].__head = __parts.__head.__v;
            if (__parts.__tail_segment.__index < __num_segments)
                __loc_pieces_acc[__sg_id].__tail = __parts.__tail.__v;
            __loc_pieces_acc[__sg_id].__tail_segment = __parts.__tail_segment;
            __loc_pieces_acc[__sg_id].__head_state = __parts.__head_state;
        }

        // No tail unless found below; the barrier orders this before the writes after it
        if (__sg_id == 0 && __lane == 0)
            __tail_segments[__group_id].__index = __num_segments;

        sycl::group_barrier(__item.get_group());
        if (__sg_id != 0)
            return;

        // Folds the heads from __piece on into __acc while the segment goes on; returns the state it stops at
        auto __chain = [&](_Acc& __acc, __segmented_reduce_head_state __state, std::uint32_t __piece) {
            for (; __state == __segmented_reduce_head_state::__goes_on && __piece < __pieces_per_work_group; ++__piece)
            {
                __state = __loc_pieces_acc[__piece].__head_state;
                if (__state != __segmented_reduce_head_state::__none)
                    __acc = __reduce_pair<_Acc>(__acc, __loc_pieces_acc[__piece].__head, __binary_op);
            }
            return __state;
        };

        for (std::uint32_t __tail_piece = __lane; __tail_piece < __pieces_per_work_group;
             __tail_piece += __sub_group_size)
        {
            const __segmented_reduce_flat_tail_segment<_Size> __tail_segment =
                __loc_pieces_acc[__tail_piece].__tail_segment;
            if (__tail_segment.__index < __num_segments)
            {
                _Acc __acc = __loc_pieces_acc[__tail_piece].__tail;
                const __segmented_reduce_head_state __state =
                    __chain(__acc, __segmented_reduce_head_state::__goes_on, __tail_piece + 1);

                if (__state == __segmented_reduce_head_state::__ends_in_piece)
                    __result[__tail_segment.__index] = __acc;

                if (__state != __segmented_reduce_head_state::__ends_in_piece)
                {
                    __tails[__group_id] = __acc;
                    __tail_segments[__group_id] = __tail_segment;
                }
            }
        }

        if (__lane == 0 && __loc_pieces_acc[0].__head_state != __segmented_reduce_head_state::__none)
        {
            _Acc __acc = __loc_pieces_acc[0].__head;
            __chain(__acc, __loc_pieces_acc[0].__head_state, 1);
            __heads[__group_id] = __acc;
        }
    }

    // Second kernel: a sub-group combines the tail of __unit with the following heads of its segment
    template <typename _OutRange, typename _Size>
    void
    __combine_tail_with_heads(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sub_group_size,
                              const _OutRange __result, const _Size __num_segments, const std::uint32_t __unit,
                              const std::size_t __unit_size, const _Acc* __heads, const _Acc* __tails,
                              const __segmented_reduce_flat_tail_segment<_Size>* __tail_segments) const
    {
        const std::uint32_t __lane = __sg.get_local_linear_id();

        const __segmented_reduce_flat_tail_segment<_Size> __tail_segment = __tail_segments[__unit];
        if (__tail_segment.__index >= __num_segments)
            return;

        const _Acc __tail = __tails[__unit];
        // Units after this one up to the one holding the segment's last element
        const std::uint32_t __num_heads = std::uint32_t(std::size_t(__tail_segment.__end - 1) / __unit_size) - __unit;
        if (__num_heads == 0 && __lane == 0)
            __result[__tail_segment.__index] = __tail;
        if (__num_heads == 0)
            return;

        // Following heads, one per lane, then strided; a head is an accumulator, so a lane may start from it alone.
        // Idle lanes hold the tail, unused
        const _Acc* __first_head = __heads + (__unit + 1);

        _Acc __acc = __fold_strided(
            __lane < __num_heads ? __first_head[__lane] : __tail, __lane + __sub_group_size, __num_heads,
            __sub_group_size, [&](const std::uint32_t __head_index) { return __first_head[__head_index]; },
            __binary_op);

        __acc = __reduce_active_lanes<_Acc>(__sg, __sub_group_size, __acc, std::min(__num_heads, __sub_group_size),
                                            __binary_op);

        if (__lane == 0)
            __result[__tail_segment.__index] = __reduce_pair<_Acc>(__tail, __acc, __binary_op);
    }
};

// GPU, arithmetic types, small input: one kernel, a work-group per segment; empty, out-of-input or reversed
// segments get the init
struct __segmented_reduce_work_group_tuning
{
    // Up to this many elements, a single kernel with a work-group per segment (or a sub-group per segment, see
    // __segmented_reduce_sub_group_tuning) beats the flat path whatever the segment lengths; beyond them see
    // __max_guarded_input_size. Positions within a segment fit in 32 bits
    static constexpr std::size_t __max_input_size = std::size_t(1) << 16;
    static_assert(__max_input_size <= std::numeric_limits<std::uint32_t>::max());

    // Up to this many segments of such an input, also for a sub-group per segment
    static constexpr std::size_t __max_segments = std::size_t(1) << 14;

    // Up to this many elements, a work-group of a power of two about the average segment length
    static constexpr std::size_t __max_fitted_input_size = std::size_t(1) << 12;

    // Few long segments (up to this many per GPU core, of at least this average length): a larger work-group
    // keeps the device busy; with more segments the larger work-groups are slower. Also the bound of the work-group
    // size of small inputs: longer work-items of a smaller work-group cost more than the idle ones of a larger one
    static constexpr std::size_t __large_work_group_size = 1024;
    static constexpr std::size_t __min_large_average_length = 1024;
    static constexpr std::size_t __max_large_segments_per_core = 2;

    // Beyond the small inputs, up to this many elements, the rules below choose the per-segment paths, guarded: a
    // segment longer than the cap is left unreduced and the flat path then reduces the whole input. The guard is
    // needed as the kernel time follows the longest segment, which the dispatch cannot see
    static constexpr std::size_t __max_guarded_input_size = std::size_t(1) << 23;

    // The cap of a work-group, so that its time on a capped segment stays close to that of the flat path
    static constexpr std::size_t __max_guarded_segment_length = std::size_t(1) << 17;

    // Guarded inputs of at least this many segments: a work-group per segment for few elements and segments per
    // hardware thread, or for a few segments per GPU core of at most a few thousand elements on average. Longer
    // averages stay on the flat path: few long segments likely include a giant one, and the guard then costs the
    // kernel and the rerun
    static constexpr std::size_t __min_guarded_segments = 16;
    static constexpr std::size_t __max_input_size_per_thread = 4;
    static constexpr std::size_t __max_mid_input_size_per_thread = 512;
    static constexpr std::size_t __max_mid_average_length = 4096;
    static constexpr std::size_t __max_segments_per_core = 40;

    static bool
    __applies(const sycl::queue& __q, const std::size_t __input_size, const std::size_t __num_segments)
    {
        // More segments launch more work-groups than the flat path needs work-items
        if (__input_size <= __max_input_size)
            return __num_segments <= __max_segments;

        return __input_size <= __max_guarded_input_size && __applies_guarded(__q, __input_size, __num_segments);
    }

    // The longest segment that a per-segment path with the cap __cap reduces; none is longer than a small input, so it
    // needs no guard
    static std::size_t
    __capped_length(const std::size_t __input_size, const std::size_t __cap)
    {
        return __input_size <= __max_input_size ? __input_size : __cap;
    }

    // The longest segment that a work-group reduces
    static std::size_t
    __max_segment_length(const std::size_t __input_size)
    {
        return __capped_length(__input_size, __max_guarded_segment_length);
    }

    static bool
    __applies_guarded(const sycl::queue& __q, const std::size_t __input_size, const std::size_t __num_segments)
    {
        if (__num_segments < __min_guarded_segments)
            return false;

        const oneapi::dpl::__internal::__device_compute_units __compute_units(__q);
        const std::size_t __max_input_size_beyond = __max_input_size_per_thread * __compute_units.__hw_threads;
        if (__input_size <= __max_input_size_beyond && __num_segments <= __max_input_size_beyond)
            return true;

        return __input_size <= __max_mid_input_size_per_thread * __compute_units.__hw_threads &&
               __input_size <= __max_mid_average_length * __num_segments &&
               __num_segments <= __max_segments_per_core * __compute_units.__num_xe_cores;
    }

    // __large_work_group_size within the device maximum, a multiple of the largest supported sub-group size
    static std::size_t
    __compute_large_work_group_size(const sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes)
    {
        const std::size_t __max_sub_group_size = __sub_group_sizes.second;
        return std::max(__max_sub_group_size,
                        oneapi::dpl::__internal::__max_work_group_size(__q, __large_work_group_size) /
                            __max_sub_group_size * __max_sub_group_size);
    }

    // Small inputs: a power of two about the average segment length, up to the large size. Beyond them: the largest
    // size of the flat path, or the large size for few long segments
    static std::size_t
    __work_group_size(const sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes,
                      const std::size_t __input_size, const std::size_t __num_segments)
    {
        // A work-group size is a multiple of the largest supported sub-group size
        const std::size_t __max_sub_group_size = __sub_group_sizes.second;
        if (__input_size > __max_fitted_input_size && __input_size >= __min_large_average_length * __num_segments)
        {
            const oneapi::dpl::__internal::__device_compute_units __compute_units(__q);
            if (__num_segments <= __max_large_segments_per_core * __compute_units.__num_xe_cores)
                return __compute_large_work_group_size(__q, __sub_group_sizes);
        }
        if (__input_size > __max_fitted_input_size)
            return __segmented_reduce_flat_tuning::__compute_max_work_group_size(__q, __sub_group_sizes);

        const std::size_t __average = oneapi::dpl::__internal::__dpl_ceiling_div(__input_size, __num_segments);
        // Rounded up to a multiple of the largest sub-group size, as is the large size
        return std::min(__compute_large_work_group_size(__q, __sub_group_sizes),
                        oneapi::dpl::__internal::__dpl_ceiling_div(
                            std::max(__max_sub_group_size, oneapi::dpl::__internal::__dpl_bit_ceil(__average)),
                            __max_sub_group_size) *
                            __max_sub_group_size);
    }
};

// Runs a per-segment path, whose kernel __make_kernel(__cgh, __flag_acc) returns once it has set up its accessors:
// where no segment can be longer than the cap __length_cap, the uncapped kernel _Name with a null __flag_acc; else the
// capped kernel _CappedName, whose work-items raise the flag of __flag_acc for a longer segment and leave it unreduced.
// Waits for the kernel, as the algorithm has no asynchronous interface; returns false if a segment was left unreduced:
// the flat path then reduces all of them
template <typename _KernelName, typename _CappedKernelName>
struct __segmented_reduce_per_segment_runner;

template <typename... _Name, typename... _CappedName>
struct __segmented_reduce_per_segment_runner<__internal::__optional_kernel_name<_Name...>,
                                             __internal::__optional_kernel_name<_CappedName...>>
{
    // A flag that the sub-group and work-group kernels raise for a segment longer than their cap. The concurrent plain
    // stores are a benign race: every writer stores true into the same element, which the kernels never read, and the
    // host loads it after the kernel has completed. Atomics on host USM would need aspect::usm_atomic_host_allocations,
    // which some GPUs lack.
    using __long_segment_flag = __single_value_storage<bool, false>;

    template <typename _MakeKernel>
    static bool
    __run(sycl::queue& __q, const sycl::nd_range<1> __range, const std::size_t __input_size,
          const std::size_t __length_cap, const _MakeKernel __make_kernel)
    {
        if (__input_size <= __length_cap)
        {
            __q.submit(
                   [&](sycl::handler& __cgh) { __cgh.parallel_for<_Name...>(__range, __make_kernel(__cgh, nullptr)); })
                .wait_and_throw();
            return true;
        }

        __long_segment_flag __flag(__q);
        __q.submit([&](sycl::handler& __cgh) {
               __cgh.depends_on(__flag.__zero_done);
               __cgh.parallel_for<_CappedName...>(
                   __range, __make_kernel(__cgh, __get_result_accessor(sycl::write_only, __flag, __cgh)));
           })
            .wait_and_throw();
        return !__flag.__load();
    }
};

// A slot of the local memory of the work-group per segment path: the partial of a sub-group, and in slot 0 also the
// number of active sub-groups where the sub-group size is not known at compile time. Both share one accessor, as a
// second accessor slows down small inputs
template <typename _Acc>
struct __segmented_reduce_work_group_slot
{
    _Acc __partial;
    std::uint32_t __num_active_sub_groups = {};
};

template <typename... _Name>
class __segmented_reduce_work_group_kernel;
template <typename... _Name>
class __segmented_reduce_work_group_capped_kernel;

template <typename _Acc, typename _KernelName, typename _CappedKernelName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_work_group_submitter;

template <typename _Acc, typename... _Name, typename... _CappedName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_work_group_submitter<_Acc, __internal::__optional_kernel_name<_Name...>,
                                               __internal::__optional_kernel_name<_CappedName...>, _BinaryOperation,
                                               _Tuning>
{
    static_assert(std::is_arithmetic_v<_Acc>, "the work-group per segment path takes arithmetic accumulators only");

    _Acc __init; // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    // Returns false if a segment was longer than the cap and left unreduced: the flat path then reduces all of them
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    bool
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OffsetRange&& __offsets, _OutRange&& __result, const _Size __input_size,
               const _Size __num_segments) const
    {
        const std::uint32_t __work_group_size =
            _Tuning::__work_group_size(__q, __sub_group_sizes, __input_size, __num_segments);
        // One partial per sub-group; at most work-group size / smallest sub-group size of them
        const std::uint32_t __min_sub_group_size = __sub_group_sizes.first;
        const std::uint32_t __max_partials = __work_group_size / __min_sub_group_size;
        const sycl::nd_range<1> __range(sycl::range<1>(std::size_t(__num_segments) * __work_group_size),
                                        sycl::range<1>(__work_group_size));
        const std::size_t __length_cap = _Tuning::__max_segment_length(__input_size);
        // The cap of the capped kernel, which runs only for a cap below the input size
        const _Size __length_cap_size = _Size(std::min<std::size_t>(__length_cap, __input_size));

        return __segmented_reduce_per_segment_runner<__internal::__optional_kernel_name<_Name...>,
                                                     __internal::__optional_kernel_name<_CappedName...>>::
            __run(__q, __range, std::size_t(__input_size), __length_cap, [&](sycl::handler& __cgh, auto __flag_acc) {
                oneapi::dpl::__ranges::__require_access(__cgh, __input, __offsets, __result);
                __dpl_sycl::__local_accessor<__segmented_reduce_work_group_slot<_Acc>> __loc_slots_acc(
                    sycl::range<1>(__max_partials), __cgh);

                return [=, *this](sycl::nd_item<1> __item)
                           [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                               if constexpr (std::is_null_pointer_v<decltype(__flag_acc)>)
                                   __reduce_segment(__item, __work_group_size, __min_sub_group_size, __input, __offsets,
                                                    __result, __input_size, __loc_slots_acc, __input_size, [] {});
                               else
                                   __reduce_segment(__item, __work_group_size, __min_sub_group_size, __input, __offsets,
                                                    __result, __input_size, __loc_slots_acc, __length_cap_size,
                                                    [&] { __flag_acc.__data()[0] = true; });
                           };
            });
    }

  private:
    // Reduces the segment of this work-group; if it is longer than __length_cap, only work-item 0 calls __raise_flag
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size, typename _RaiseFlag>
    void
    __reduce_segment(const sycl::nd_item<1> __item, const std::uint32_t __work_group_size,
                     const std::uint32_t __min_sub_group_size, const _InRange __input, const _OffsetRange __offsets,
                     const _OutRange __result, const _Size __input_size,
                     const __dpl_sycl::__local_accessor<__segmented_reduce_work_group_slot<_Acc>> __loc_slots_acc,
                     const _Size __length_cap, const _RaiseFlag __raise_flag) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const std::uint32_t __segment = __item.get_group(0);
        const std::uint32_t __local_id = __item.get_local_id(0);

        const _Size __begin = __clamp_to_size_and_cast<_Size>(__offsets[__segment], __input_size);
        const _Size __end = __clamp_to_size_and_cast<_Size>(__offsets[__segment + 1], __input_size);

        // Uniform across the work-group, so returning here is safe before the barrier
        if (__begin >= __end)
        {
            if (__local_id == 0)
                __result[__segment] = __init;
            return;
        }

        // Also uniform; the flat path reduces this segment
        if (__end - __begin > __length_cap)
        {
            if (__local_id == 0)
                __raise_flag();
            return;
        }

        // Work-item 0 starts from op(init, first element); work-items past the length load the first element to stay
        // in bounds, and __active excludes them below
        const std::uint32_t __length = __end - __begin;
        const std::uint32_t __load_index = __local_id < __length ? __local_id : 0;
        _Acc __acc = __local_id == 0 ? __reduce_pair<_Acc>(__init, __input[__begin], __binary_op)
                                     : _Acc(__input[__begin + __load_index]);
        // Up to two work-groups long, a work-item has at most one more element; a plain step is cheaper than the fold
        if (__length > 2 * __work_group_size)
            __acc = __fold_strided(
                __acc, __local_id + __work_group_size, __length, __work_group_size,
                [&](const std::uint32_t __i) { return __input[__begin + __i]; }, __binary_op);
        else if (__local_id + __work_group_size < __length)
            __acc = __reduce_pair<_Acc>(__acc, __input[__begin + __local_id + __work_group_size], __binary_op);

        const __dpl_sycl::__sub_group __sg = __item.get_sub_group();
        const std::uint32_t __sg_size = __get_actual_sub_group_size(__sg);
        const std::uint32_t __sg_id = __sg.get_group_linear_id();
        const std::uint32_t __items = std::min(__length, __work_group_size);
        const std::uint32_t __sg_first = __get_sub_group_base(__item);
        const std::uint32_t __active = __items > __sg_first ? std::min(__sg_size, __items - __sg_first) : 0;
        __acc = __reduce_active_lanes<_Acc>(__sg, __sg_size, __acc, __active, __binary_op);

        // The condition is uniform across the work-group, as the barrier needs. This many active work-items or fewer
        // all lie in the first sub-group (its size is the known one, else at least the smallest supported), so no
        // barrier is needed
        constexpr std::uint32_t __known_sub_group_size = __segmented_reduce_known_sub_group_size();
        const std::uint32_t __first_sub_group_items =
            __known_sub_group_size != 0 ? __known_sub_group_size : __min_sub_group_size;
        if (__items > __first_sub_group_items)
        {
            if (__active > 0 && __sg.get_local_linear_id() == 0)
                __loc_slots_acc[__sg_id].__partial = __acc;

            // The active sub-groups are the first ones, up to the one holding the last active work-item. With a known
            // size their number is computed, so it needs no local memory
            if constexpr (__known_sub_group_size == 0)
            {
                if (__local_id == __items - 1)
                    __loc_slots_acc[0].__num_active_sub_groups = __sg_id + 1;
            }

            sycl::group_barrier(__item.get_group());

            if (__sg_id == 0)
            {
                const std::uint32_t __lane = __sg.get_local_linear_id();
                const std::uint32_t __num_active_sub_groups =
                    __known_sub_group_size != 0
                        ? oneapi::dpl::__internal::__dpl_ceiling_div(__items, __known_sub_group_size)
                        : __loc_slots_acc[0].__num_active_sub_groups;
                // A lane folds the partials of the sub-groups __lane, __lane + the size, ...; inactive lanes read
                // slot 0 to stay in bounds, their values are unused
                __acc = __fold_strided(
                    __loc_slots_acc[__lane < __num_active_sub_groups ? __lane : 0].__partial, __lane + __sg_size,
                    __num_active_sub_groups, __sg_size,
                    [&](const std::uint32_t __i) { return __loc_slots_acc[__i].__partial; }, __binary_op);
                __acc = __reduce_active_lanes<_Acc>(__sg, __sg_size, __acc,
                                                    std::min(__num_active_sub_groups, __sg_size), __binary_op);
            }
        }

        if (__local_id == 0)
            __result[__segment] = __acc;
    }
};

// A sub-group per segment: one kernel without local memory or barriers, for segments too short to keep a work-group
// busy. Used for the small inputs of the work-group path with many segments (at most 128 elements on average) and,
// guarded like the work-group path, for many segments of 64 to 1024 elements on average
struct __segmented_reduce_sub_group_tuning
{
    // Fewer segments leave the device underused
    static constexpr std::size_t __min_segments = 512;

    // Guarded inputs: fewer segments also underuse the device, and one long segment would hold up the kernel
    static constexpr std::size_t __min_guarded_average_length = 64;
    static constexpr std::size_t __max_guarded_average_length = 1024;
    static constexpr std::size_t __min_guarded_segments = 1024;

    // The cap of a sub-group: a longer segment would hold up the kernel for longer than the flat path takes; the rerun
    // of the flat path costs a host read of the flag
    static constexpr std::size_t __max_guarded_segment_length = std::size_t(1) << 15;

    static bool
    __applies(const std::size_t __input_size, const std::size_t __num_segments)
    {
        if (__input_size <= __segmented_reduce_work_group_tuning::__max_input_size)
            return __num_segments >= __min_segments &&
                   __num_segments <= __segmented_reduce_work_group_tuning::__max_segments;

        return __input_size <= __segmented_reduce_work_group_tuning::__max_guarded_input_size &&
               __num_segments >= __min_guarded_segments &&
               __input_size >= __min_guarded_average_length * __num_segments &&
               __input_size <= __max_guarded_average_length * __num_segments;
    }

    // The longest segment that a sub-group reduces
    static std::size_t
    __max_segment_length(const std::size_t __input_size)
    {
        return __segmented_reduce_work_group_tuning::__capped_length(__input_size, __max_guarded_segment_length);
    }
};

template <typename... _Name>
class __segmented_reduce_sub_group_kernel;
template <typename... _Name>
class __segmented_reduce_sub_group_capped_kernel;

template <typename _Acc, typename _KernelName, typename _CappedKernelName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_sub_group_submitter;

template <typename _Acc, typename... _Name, typename... _CappedName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_sub_group_submitter<_Acc, __internal::__optional_kernel_name<_Name...>,
                                              __internal::__optional_kernel_name<_CappedName...>, _BinaryOperation,
                                              _Tuning>
{
    static_assert(std::is_arithmetic_v<_Acc>, "the sub-group per segment path takes arithmetic accumulators only");

    _Acc __init; // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    // Returns false if a segment was longer than the cap and left unreduced: the flat path then reduces all of them
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    bool
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OffsetRange&& __offsets, _OutRange&& __result, const _Size __input_size,
               const _Size __num_segments) const
    {
        const std::uint32_t __work_group_size =
            __segmented_reduce_flat_tuning::__compute_max_work_group_size(__q, __sub_group_sizes);
        // A work-group takes as many segments as it has sub-groups of the largest supported size; with smaller
        // sub-groups it has more of them, and the surplus ones idle
        const std::uint32_t __max_sub_group_size = __sub_group_sizes.second;
        const std::uint32_t __segments_per_work_group = __work_group_size / __max_sub_group_size;
        const std::size_t __num_work_groups =
            oneapi::dpl::__internal::__dpl_ceiling_div(std::size_t(__num_segments), __segments_per_work_group);
        const sycl::nd_range<1> __range(sycl::range<1>(__num_work_groups * __work_group_size),
                                        sycl::range<1>(__work_group_size));
        const std::size_t __length_cap = _Tuning::__max_segment_length(__input_size);
        // The cap of the capped kernel, which runs only for a cap below the input size
        const _Size __length_cap_size = _Size(std::min<std::size_t>(__length_cap, __input_size));

        return __segmented_reduce_per_segment_runner<__internal::__optional_kernel_name<_Name...>,
                                                     __internal::__optional_kernel_name<_CappedName...>>::
            __run(__q, __range, std::size_t(__input_size), __length_cap, [&](sycl::handler& __cgh, auto __flag_acc) {
                oneapi::dpl::__ranges::__require_access(__cgh, __input, __offsets, __result);

                return [=, *this](sycl::nd_item<1> __item)
                           [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                               if constexpr (std::is_null_pointer_v<decltype(__flag_acc)>)
                                   __reduce_segment(__item, __segments_per_work_group, __input, __offsets, __result,
                                                    __input_size, __num_segments, __input_size, [] {});
                               else
                                   __reduce_segment(__item, __segments_per_work_group, __input, __offsets, __result,
                                                    __input_size, __num_segments, __length_cap_size,
                                                    [&] { __flag_acc.__data()[0] = true; });
                           };
            });
    }

  private:
    // Reduces the segment of this sub-group; if it is longer than __length_cap, only lane 0 calls __raise_flag.
    // Sub-groups beyond the segments of their work-group idle
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size, typename _RaiseFlag>
    void
    __reduce_segment(const sycl::nd_item<1> __item, const std::uint32_t __segments_per_work_group,
                     const _InRange __input, const _OffsetRange __offsets, const _OutRange __result,
                     const _Size __input_size, const _Size __num_segments, const _Size __length_cap,
                     const _RaiseFlag __raise_flag) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const __dpl_sycl::__sub_group __sg = __item.get_sub_group();
        const std::uint32_t __sg_size = __get_actual_sub_group_size(__sg);
        const std::uint32_t __lane = __sg.get_local_linear_id();
        const std::uint32_t __sg_id = __sg.get_group_linear_id();
        const std::size_t __segment = __item.get_group(0) * std::size_t(__segments_per_work_group) + __sg_id;

        // Uniform across the sub-group, which does not synchronize with the others
        if (__sg_id >= __segments_per_work_group || __segment >= std::size_t(__num_segments))
            return;

        const _Size __begin = __clamp_to_size_and_cast<_Size>(__offsets[__segment], __input_size);
        const _Size __end = __clamp_to_size_and_cast<_Size>(__offsets[__segment + 1], __input_size);
        if (__begin >= __end)
        {
            if (__lane == 0)
                __result[__segment] = __init;
            return;
        }

        // Left to the flat path
        if (__end - __begin > __length_cap)
        {
            if (__lane == 0)
                __raise_flag();
            return;
        }

        // Lane 0 starts from op(init, first element); lanes past the length load the first element to stay in bounds,
        // and the active lane count excludes them below
        const std::uint32_t __length = __end - __begin;
        const std::uint32_t __load_index = __lane < __length ? __lane : 0;
        _Acc __acc = __lane == 0 ? __reduce_pair<_Acc>(__init, __input[__begin], __binary_op)
                                 : _Acc(__input[__begin + __load_index]);
        __acc = __fold_strided(
            __acc, __lane + __sg_size, __length, __sg_size,
            [&](const std::uint32_t __i) { return __input[__begin + __i]; }, __binary_op);
        __acc = __reduce_active_lanes<_Acc>(__sg, __sg_size, __acc, std::min(__length, __sg_size), __binary_op);

        if (__lane == 0)
            __result[__segment] = __acc;
    }
};

template <typename _Name>
class __segmented_reduce_scan_wrapper;
template <typename _Name>
class __segmented_reduce_chunk_wrapper;
template <typename _Name>
class __segmented_reduce_combine_wrapper;
template <typename _Name>
class __segmented_reduce_init_wrapper;

// Writes the init into every result: the input is empty, or the offsets give no element to any segment
template <typename _BackendTag, typename _ExecutionPolicy, typename _Range, typename _Size, typename _Acc>
void
__parallel_reduce_by_segment_offsets_fill(_BackendTag, _ExecutionPolicy&& __exec, _Range&& __result,
                                          const _Size __num_segments, const _Acc& __init)
{
    using _Fill = oneapi::dpl::__internal::__brick_fill<oneapi::dpl::__internal::__hetero_tag<_BackendTag>, _Acc>;

    // Separate kernel name, as the same call also instantiates the reduction kernel
    __parallel_for(_BackendTag{},
                   make_wrapped_policy<__segmented_reduce_fill_wrapper>(std::forward<_ExecutionPolicy>(__exec)),
                   unseq_backend::walk_n_vectors_or_scalars<_Fill>(_Fill{__init}, __num_segments), __num_segments,
                   std::forward<_Range>(__result))
        .event()
        .wait_and_throw();
}

// Reduces the segments of [0, __input_size) given by __num_segments + 1 offsets into __num_segments results
template <typename _Acc, typename _ChunkTuning = __segmented_reduce_chunk_tuning,
          typename _FlatTuning = __segmented_reduce_flat_tuning,
          typename _WorkGroupTuning = __segmented_reduce_work_group_tuning,
          typename _SubGroupTuning = __segmented_reduce_sub_group_tuning>
struct __parallel_reduce_by_segment_offsets
{
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    void
    operator()(_BackendTag, _ExecutionPolicy&& __exec, _InRange&& __input, _OffsetRange&& __offsets,
               _OutRange&& __result, const _Size __input_size, const _Size __num_segments, const _Acc __init,
               _BinaryOperation __binary_op) const
    {
        // Segment lengths and index steps may go negative before they are clamped
        static_assert(std::is_signed_v<_Size>, "The size type must be signed");

        // No segments and an empty input are handled by the caller; the divisions below need both sizes positive
        assert(__num_segments > 0 && __input_size > 0);

        sycl::queue __q = __exec.queue();
        const sycl::device __device = __q.get_device();
        const bool __is_gpu = __device.is_gpu();

        if (__try_reduce_on_gpu(__exec, __q, __is_gpu, __input, __offsets, __result, __input_size, __num_segments,
                                __init, __binary_op))
            return;

        if (__try_reduce_without_atomics(_BackendTag{}, __exec, __q, __device, __is_gpu, __input, __offsets, __result,
                                         __input_size, __num_segments, __init, __binary_op))
            return;

        __reduce_short_and_long_segments(_BackendTag{}, __exec, __q, __is_gpu, __input, __offsets, __result,
                                         __input_size, __num_segments, __init, __binary_op);
    }

  private:
    // Arithmetic input and accumulator on a GPU that lists sub-group sizes: the sub-group, work-group or flat path,
    // with 32-bit indices when they fit
    template <typename _ExecutionPolicy, typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size,
              typename _BinaryOperation>
    static bool
    __try_reduce_on_gpu(_ExecutionPolicy&&, sycl::queue& __q, const bool __is_gpu, _InRange& __input,
                        _OffsetRange& __offsets, _OutRange& __result, const _Size __input_size,
                        const _Size __num_segments, const _Acc& __init, _BinaryOperation __binary_op)
    {
        if constexpr (std::is_arithmetic_v<_Acc> &&
                      std::is_arithmetic_v<oneapi::dpl::__internal::__value_t<std::decay_t<_InRange>>>)
        {
            // As in reduce-then-scan, any non-empty list of sub-group sizes works; queried once per call
            const __segmented_reduce_sub_group_sizes __sub_group_sizes =
                __is_gpu ? oneapi::dpl::__internal::__min_max_sub_group_size(__q)
                         : __segmented_reduce_sub_group_sizes(0, 0);
            const std::uint32_t __max_sub_group_size = __sub_group_sizes.second;
            if (__max_sub_group_size != 0)
            {
                using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;

                // 32-bit indices when the sizes fit, with room for sums past them: GPUs emulate 64-bit arithmetic
                using _Index32 = std::int32_t;
                if constexpr (sizeof(_Size) > sizeof(_Index32))
                {
                    constexpr _Size __index32_max = std::numeric_limits<_Index32>::max() / 2;
                    if (__input_size <= __index32_max && __num_segments <= __index32_max)
                    {
                        __reduce_on_gpu<_CustomName>(__q, __sub_group_sizes, __input, __offsets, __result,
                                                     _Index32(__input_size), _Index32(__num_segments), __init,
                                                     __binary_op);
                        return true;
                    }
                }

                __reduce_on_gpu<_CustomName>(__q, __sub_group_sizes, __input, __offsets, __result, __input_size,
                                             __num_segments, __init, __binary_op);
                return true;
            }
        }

        return false;
    }

    // Without device-scope atomics, initialize all outputs and reduce the input in chunks.
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    static bool
    __try_reduce_without_atomics(_BackendTag, _ExecutionPolicy&& __exec, const sycl::queue& __q,
                                 const sycl::device& __device, const bool __is_gpu, _InRange& __input,
                                 _OffsetRange& __offsets, _OutRange& __result, const _Size __input_size,
                                 const _Size __num_segments, const _Acc& __init, _BinaryOperation __binary_op)
    {
        if (oneapi::dpl::__internal::__has_device_scope_atomics(__device))
            return false;

        // The longest length is not available without the atomics: fill the results with init, reduce all in chunks
        __parallel_reduce_by_segment_offsets_fill(_BackendTag{},
                                                  make_wrapped_policy<__segmented_reduce_init_wrapper>(__exec),
                                                  __result, std::size_t(__num_segments), __init);
        __reduce_in_chunks(_BackendTag{}, __exec, __q, __is_gpu, __input, __offsets, __result, __input_size,
                           __num_segments, _Size{0}, __input_size, __num_segments, __init, __binary_op);

        return true;
    }

    // Reduce short segments per work-item; split longer segments into chunks and combine their partial results.
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    static void
    __reduce_short_and_long_segments(_BackendTag, _ExecutionPolicy&& __exec, sycl::queue& __q, const bool __is_gpu,
                                     _InRange& __input, _OffsetRange& __offsets, _OutRange& __result,
                                     const _Size __input_size, const _Size __num_segments, const _Acc& __init,
                                     _BinaryOperation __binary_op)
    {
        // Short segments by a work-item each, which also writes the empty ones; the longer ones in chunks
        const _Size __short_segment_max = _ChunkTuning::__short_segment_max(__is_gpu);
        const _Size __longest_length =
            __reduce_short_segments(_BackendTag{}, __exec, __q, __input, __offsets, __result, __input_size,
                                    __num_segments, __short_segment_max, __init, __binary_op);
        // At most __input_size / __short_segment_max segments are longer than __short_segment_max
        if (__longest_length > 0)
            __reduce_in_chunks(_BackendTag{}, __exec, __q, __is_gpu, __input, __offsets, __result, __input_size,
                               __num_segments, __short_segment_max, __longest_length,
                               __input_size / __short_segment_max, __init, __binary_op);
    }

    // GPU, arithmetic types: a sub-group or a work-group per segment for a small or mid-size input, else the flat path
    // (pieces of the input independent of the segments). The kernel names include the index type, which the caller
    // chooses by the sizes
    template <typename _CustomName, typename _InRange, typename _OffsetRange, typename _OutRange, typename _Index,
              typename _BinaryOperation>
    static void
    __reduce_on_gpu(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange& __input,
                    _OffsetRange& __offsets, _OutRange& __result, const _Index __input_size,
                    const _Index __num_segments, const _Acc& __init, _BinaryOperation __binary_op)
    {
        // A per-segment path returns false for a segment over its cap; the flat path then reduces all segments
        if (_SubGroupTuning::__applies(__input_size, __num_segments))
        {
            using _SubGroupKernel =
                __internal::__kernel_name_provider<__segmented_reduce_sub_group_kernel<_CustomName, _Index>>;
            using _SubGroupCappedKernel =
                __internal::__kernel_name_provider<__segmented_reduce_sub_group_capped_kernel<_CustomName, _Index>>;

            if (__segmented_reduce_sub_group_submitter<_Acc, _SubGroupKernel, _SubGroupCappedKernel, _BinaryOperation,
                                                       _SubGroupTuning>{__init, __binary_op}(
                    __q, __sub_group_sizes, __input, __offsets, __result, __input_size, __num_segments))
                return;
        }
        else if (_WorkGroupTuning::__applies(__q, __input_size, __num_segments))
        {
            using _WorkGroupKernel =
                __internal::__kernel_name_provider<__segmented_reduce_work_group_kernel<_CustomName, _Index>>;
            using _WorkGroupCappedKernel =
                __internal::__kernel_name_provider<__segmented_reduce_work_group_capped_kernel<_CustomName, _Index>>;

            if (__segmented_reduce_work_group_submitter<_Acc, _WorkGroupKernel, _WorkGroupCappedKernel,
                                                        _BinaryOperation, _WorkGroupTuning>{__init, __binary_op}(
                    __q, __sub_group_sizes, __input, __offsets, __result, __input_size, __num_segments))
                return;
        }

        using _FlatKernel = __internal::__kernel_name_provider<__segmented_reduce_flat_kernel<_CustomName, _Index>>;
        using _FlatTailKernel =
            __internal::__kernel_name_provider<__segmented_reduce_flat_tail_kernel<_CustomName, _Index>>;

        __segmented_reduce_flat_submitter<_Acc, _FlatKernel, _FlatTailKernel, _BinaryOperation, _FlatTuning>{
            __init, __binary_op}(__q, __sub_group_sizes, __input, __offsets, __result, __input_size, __num_segments);
    }

    // Short segments, a work-item each; returns the longest long-segment length, 0 if none
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    static _Size
    __reduce_short_segments(_BackendTag, _ExecutionPolicy&& __exec, sycl::queue& __q, _InRange& __input,
                            _OffsetRange& __offsets, _OutRange& __result, const _Size __input_size,
                            const _Size __num_segments, const _Size __short_segment_max, const _Acc& __init,
                            _BinaryOperation __binary_op)
    {
        // The longest segment length, raised by atomics: 32 bits, as every device has such atomics;
        // the brick caps a longer length, which the chunk size ignores
        __single_value_storage<std::uint32_t, /*_ByAtomics*/ true> __longest_length_storage(__q);
        __parallel_for(_BackendTag{}, __exec, __longest_length_storage.__zero_done,
                       __segmented_reduce_short_brick<_Acc, _Size, _BinaryOperation>{__input_size, __short_segment_max,
                                                                                     __init, __binary_op},
                       __num_segments, __offsets, __result, __input, __longest_length_storage.__all_view())
            .event()
            .wait_and_throw();

        return __longest_length_storage.__load();
    }

    // Reduces segments longer than __short_segment_max in chunks; __max_long_segments bounds their number
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    static void
    __reduce_in_chunks(_BackendTag, _ExecutionPolicy&& __exec, const sycl::queue& __q, const bool __is_gpu,
                       _InRange& __input, _OffsetRange& __offsets, _OutRange& __result, const _Size __input_size,
                       const _Size __num_segments, const _Size __short_segment_max, const _Size __longest_length,
                       const _Size __max_long_segments, const _Acc& __init, _BinaryOperation __binary_op)
    {
        const _Size __chunk_size = _ChunkTuning::__chunk_size(__is_gpu, __longest_length);

        // Chunk ends per segment: inclusive scan of chunk counts; its event keeps the temporaries alive until combining
        __block_storage<_Size, 0> __chunk_ends(__q, __num_segments);

        auto __scan = __parallel_transform_scan(
            _BackendTag{}, make_wrapped_policy<__segmented_reduce_scan_wrapper>(__exec),
            oneapi::dpl::__ranges::make_zip_view(oneapi::dpl::__ranges::take_view_simple(__offsets, __num_segments),
                                                 oneapi::dpl::__ranges::drop_view_simple(__offsets, _Size{1})),
            __chunk_ends.__all_view(), __num_segments,
            __segmented_reduce_chunk_count<_Size>{__input_size, __chunk_size, __short_segment_max},
            unseq_backend::__no_init_value<_Size>{}, std::plus<_Size>{}, /*_Inclusive=*/std::true_type{});

        // At most __input_size / __chunk_size + 1 chunks per segment, unless the offsets are not ordered
        const _Size __max_chunks = __input_size / __chunk_size + __max_long_segments + 1;
        __block_storage<_Acc, 0> __chunk_partials(__q, __max_chunks);

        auto __chunks =
            __parallel_for(_BackendTag{}, make_wrapped_policy<__segmented_reduce_chunk_wrapper>(__exec), __scan.event(),
                           __segmented_reduce_chunk_brick<_Acc, _Size, _BinaryOperation>{
                               __input_size, __num_segments, __chunk_size, __init, __binary_op},
                           __max_chunks, __chunk_ends.__all_view(), __offsets, __chunk_partials.__all_view(), __input);

        __parallel_for(_BackendTag{}, make_wrapped_policy<__segmented_reduce_combine_wrapper>(__exec), __chunks.event(),
                       __segmented_reduce_combine_brick<_Acc, _Size, _BinaryOperation>{__max_chunks, __binary_op},
                       __num_segments, __chunk_ends.__all_view(), __chunk_partials.__all_view(), __result)
            .event()
            .wait_and_throw();
    }
};

} // namespace __par_backend_hetero
} // namespace dpl
} // namespace oneapi

#endif // _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_OFFSETS_H
