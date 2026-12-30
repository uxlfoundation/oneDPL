// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Copyright (C) Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_COMMON_H
#define _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_COMMON_H

#include <algorithm>   // std::min, std::max, std::clamp
#include <cmath>       // std::sqrt
#include <cstddef>     // std::size_t
#include <cstdint>     // std::uint8_t, std::uint32_t, std::uintptr_t
#include <cstring>     // std::memcpy
#include <functional>  // std::invoke, std::less, std::plus
#include <limits>      // std::numeric_limits
#include <tuple>       // std::get
#include <type_traits> // std::conditional_t, std::enable_if_t, std::true_type, std::remove_*_t, std::is_*_v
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

// Shared reduction kernels and tuning for offset-defined and fixed-length segments.

// The GPU paths may start a partial result by converting an input element to the accumulator. For different
// arithmetic types this is only safe for known arithmetic, bitwise, logical and min/max operations.
template <typename _Acc, typename _Input, typename _BinaryOperation>
inline constexpr bool __can_use_segmented_reduce_gpu_v =
    std::is_arithmetic_v<_Acc> && std::is_arithmetic_v<_Input> &&
    (std::is_same_v<_Acc, std::remove_cv_t<_Input>> ||
     oneapi::dpl::unseq_backend::__is_one_of_ops<
         _BinaryOperation, _Acc, std::plus, sycl::plus, std::multiplies, sycl::multiplies, std::bit_and, sycl::bit_and,
         std::bit_or, sycl::bit_or, std::bit_xor, sycl::bit_xor, std::logical_and, sycl::logical_and, std::logical_or,
         sycl::logical_or, sycl::minimum, sycl::maximum>::value ||
     oneapi::dpl::unseq_backend::__is_one_of_ops<_BinaryOperation, _Input, std::logical_and, sycl::logical_and,
                                                 std::logical_or, sycl::logical_or>::value ||
     std::is_same_v<_BinaryOperation, oneapi::dpl::minimum<_Acc>> ||
     std::is_same_v<_BinaryOperation, oneapi::dpl::maximum<_Acc>>);

// Atomic updates use device scratch space because host USM may not support atomics.
// Plain stores update the result directly, avoiding device commands to clear and read host USM.
// Without USM, scratch and result share a SYCL buffer.
template <typename _ValueType, bool _ByAtomics>
struct __single_value_storage : public __combined_storage<_ValueType>
{
    sycl::event __zero_done; // Set only when the device clears the value.

    // Expose the scratch value as a range for __parallel_for.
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

        // Debug builds of __parallel_for check for empty ranges.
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

    // In device USM and SYCL buffers, the result follows the scratch value.
    explicit __single_value_storage(sycl::queue& __q) : __combined_storage<_ValueType>(__q, 1, 1)
    {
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

        // Checking the buffer size covers both missing device USM and
        // _ONEDPL_SYCL2020_DEFAULT_ACCESSOR_CONSTRUCTOR_BROKEN.
        if (this->__sycl_buf.size() != 0)
            return __view{this->__usm_buf.get(), {this->__sycl_buf}};
        else
            return __view{this->__usm_buf.get(), {}};
    }

    // Call only after all writers have finished.
    _ValueType
    __load()
    {
        _ValueType __value = {};

        if (_ByAtomics)
            this->__copy_n(&__value, nullptr, 1, /*offset*/ 0);
        else
            this->__copy_result(&__value, 1);

        return __value;
    }
};

template <typename _Name>
class __segmented_reduce_fill_wrapper;

// Assign one work-item per short segment or per chunk of a long segment.
class __segmented_reduce_chunk_tuning
{
    static constexpr std::size_t __gpu_short_segment_max = 512;
    static constexpr std::size_t __cpu_short_segment_max = 32768;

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
        // For length L and chunk size C, reducing a chunk and combining the partials costs about
        // C + L / C serial steps. The minimum is at sqrt(L), which we round up to a power of two.
        return __is_gpu ? std::clamp<std::size_t>(
                              oneapi::dpl::__internal::__dpl_bit_ceil(std::size_t(std::sqrt(__longest_length))),
                              __gpu_min_chunk_size, __gpu_max_chunk_size)
                        : __cpu_chunk_size;
    }
};

// An inclusive scan of these counts gives the exclusive end of each segment's chunk range.
template <typename _Size>
struct __segmented_reduce_chunk_count
{
    _Size __input_size = {};
    _Size __chunk_size = {};
    _Size __short_segment_max = {};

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

// Put any short chunk first so it can start from init. All subsequent chunks have full length.
template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_chunk_brick
{
    static constexpr std::uint8_t __iters_per_item = 1;
    static constexpr std::uint8_t __vector_size = 1;

    _Size __input_size = {};
    _Size __num_segments = {};
    _Size __chunk_size = {};
    _Acc __init;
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

        // Find the first segment whose exclusive chunk end exceeds this index.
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
        // a lone element may mean something else to the op. The elements are passed to the op as they are, as in the
        // GPU paths
        _Acc __start = __init;
        if (!__is_first_chunk)
            __start = oneapi::dpl::__internal::__invoke_binary_op<_Acc>(__binary_op, __input[__chunk_begin],
                                                                        __input[__chunk_begin + 1]);

        __chunk_partials[__idx] = __serial_accumulate<_Acc>(__input, __chunk_begin + (__is_first_chunk ? 0 : 2),
                                                            __chunk_end, std::move(__start), __binary_op);
    }
};

// One work-item combines each segment's partials in chunk order.
template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_combine_brick
{
    static constexpr std::uint8_t __iters_per_item = 1;
    static constexpr std::uint8_t __vector_size = 1;

    _Size __max_chunks = {}; // Capacity of the partials buffer.
    bool __write_empty = false;
    _Acc __init;
    mutable _BinaryOperation __binary_op;

    template <typename _IsFull, typename _Params, typename _Result>
    void
    operator()(_IsFull, const std::size_t __idx, _Params, const typename __block_storage<_Size, 0>::__view __chunk_ends,
               const typename __block_storage<_Acc, 0>::__view __chunk_partials, const _Result __result) const
    {
        using oneapi::dpl::__internal::__serial_accumulate;

        const _Size __first_chunk = __idx == 0 ? _Size{0} : __chunk_ends[__idx - 1];

        // Unsorted offsets can exceed the allocation bound; results are unspecified in that case.
        const _Size __last_chunk = std::min(__chunk_ends[__idx], __max_chunks);
        if (__first_chunk < __last_chunk)
            __result[__idx] =
                __serial_accumulate<_Acc>(__chunk_partials, std::size_t(__first_chunk) + 1, std::size_t(__last_chunk),
                                          __chunk_partials[__first_chunk], __binary_op);
        else if (__write_empty)
            __result[__idx] = __init;
    }
};

template <typename _Range, typename = void>
inline constexpr bool __has_pointer_begin_v = false;
template <typename _Range>
inline constexpr bool __has_pointer_begin_v<
    _Range, std::enable_if_t<std::is_pointer_v<decltype(std::declval<const _Range&>().begin())>>> = true;

// Vector loads require a pointer to arithmetic elements of a supported size.
template <typename _InRange>
constexpr bool
__may_load_vectors()
{
#if !_ONEDPL_SYCL2020_VEC_LOAD_BROKEN
    if constexpr (__has_pointer_begin_v<_InRange>)
    {
        using _T = std::remove_cv_t<std::remove_pointer_t<decltype(std::declval<const _InRange&>().begin())>>;
        return std::is_arithmetic_v<_T> && !std::is_same_v<_T, bool> &&
               (sizeof(_T) == 1 || sizeof(_T) == 2 || sizeof(_T) == 4 || sizeof(_T) == 8);
    }
#endif

    return false;
}

// Four elements per vector, two for 8-byte types: at most 16 bytes.
template <typename _T>
inline constexpr std::uint32_t __reduce_vector_width_v = std::min<std::uint32_t>(4, 16 / sizeof(_T));

// Device only. If the target does not honor the required sub-group size, return zero
// so the kernel queries the actual size at run time.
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

// first: minimum supported sub-group size, which determines the maximum number of sub-groups to store.
// second: maximum supported sub-group size, used to round work-group sizes to whole sub-groups.
using __segmented_reduce_sub_group_sizes = std::pair<std::uint32_t, std::uint32_t>;

// The largest work-group size of the device up to __limit, a multiple of the largest sub-group size
inline std::size_t
__segmented_reduce_max_work_group_size(const sycl::queue& __q,
                                       const __segmented_reduce_sub_group_sizes __sub_group_sizes,
                                       const std::size_t __limit)
{
    const std::size_t __max_sub_group_size = __sub_group_sizes.second;
    return std::max(__max_sub_group_size, oneapi::dpl::__internal::__max_work_group_size(__q, __limit) /
                                              __max_sub_group_size * __max_sub_group_size);
}

// The flat path splits the input into contiguous pieces. Each sub-group finds its first segment
// and writes complete segments. A second kernel combines partials across boundaries.
// Unsorted offsets can leave outputs unwritten; results are unspecified.
class __segmented_reduce_flat_tuning
{
    // Used only to estimate work per hardware thread, not to set the kernel's sub-group size.
    static constexpr std::size_t __sub_group_size = 32;

    // The minimum amortizes the segment search and the cost of combining partials.
    static constexpr std::size_t __min_inputs_per_item = 16;
    static constexpr std::size_t __max_inputs_per_item = 4 * __min_inputs_per_item;

    // Lower the minimum when there are few elements per hardware thread.
    static constexpr std::size_t __small_input_size_max_per_thread = 1024;
    static constexpr std::size_t __tiny_input_size_max_per_thread = 256;
    static constexpr std::size_t __small_min_inputs_per_item = 8;
    static constexpr std::size_t __tiny_min_inputs_per_item = 4;

    // Work-group size limit of both kernels, also of the work-group per segment path
    static constexpr std::size_t __work_group_size_limit = 256;

    // Assign one lane per tiny segment that fits entirely in a piece.
    static constexpr std::size_t __tiny_segment_max = 128;

    // For shorter ranges, alignment and scalar cleanup outweigh the benefit of vector loads.
    static constexpr std::size_t __min_vectors = 8;

    // Above this input size a work-group combines its pieces in local memory before the second kernel
    static constexpr std::size_t __piece_store_input_size_max = std::size_t(1) << 24;

  public:
    static constexpr bool __fixed_length = false;

    static std::size_t
    __compute_max_work_group_size(const sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes)
    {
        return __segmented_reduce_max_work_group_size(__q, __sub_group_sizes, __work_group_size_limit);
    }

    static bool
    __should_combine_pieces_in_work_group(const std::size_t __input_size)
    {
        return __input_size > __piece_store_input_size_max;
    }

    template <typename _Size>
    static bool
    __is_tiny_segment(const _Size __begin, const _Size __end, const _Size __piece_begin, const _Size __piece_end)
    {
        return __begin >= __piece_begin && __end <= __piece_end && __end - __begin <= _Size(__tiny_segment_max);
    }

    static bool
    __should_use_vector_loads(const std::uint32_t __num_vectors)
    {
        return __num_vectors >= __min_vectors;
    }

    // Target one piece per hardware thread and at least two work-groups per GPU core.
    // Use the largest supported sub-group size so the partition is independent of the runtime size.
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

// A head continues a segment that started in an earlier piece.
enum class __segmented_reduce_head_state : std::uint8_t
{
    __none = 0,      // no incoming segment
    __ends_in_piece, // the segment ends in the piece
    __goes_on        // the segment continues into the next piece
};

// Cache the segment end so the second kernel need not read offsets. Index __num_segments means no tail.
template <typename _Size>
struct __segmented_reduce_flat_tail_segment
{
    _Size __index = {};
    _Size __end = {};
};

// Pack each piece's partials into one local accessor to reduce launch overhead.
template <typename _Acc, typename _Size>
struct __segmented_reduce_flat_piece
{
    _Acc __head;
    _Acc __tail;
    __segmented_reduce_flat_tail_segment<_Size> __tail_segment = {};
    __segmented_reduce_head_state __head_state = __segmented_reduce_head_state::__none;
};

// Preserve operand types for overload resolution. Convert only the result to the accumulator type.
template <typename _Acc, typename _T1, typename _T2, typename _BinaryOperation>
_Acc
__reduce_pair(_T1&& __a, _T2&& __b, _BinaryOperation __binary_op)
{
    return oneapi::dpl::__internal::__invoke_binary_op<_Acc>(__binary_op, std::forward<_T1>(__a),
                                                             std::forward<_T2>(__b));
}

// Pass all four values as arguments so their loads can overlap before either pair is reduced.
template <typename _Acc, typename _T1, typename _T2, typename _T3, typename _T4, typename _BinaryOperation>
_Acc
__reduce_four(_T1&& __a, _T2&& __b, _T3&& __c, _T4&& __d, _BinaryOperation __binary_op)
{
    return __reduce_pair<_Acc>(__reduce_pair<_Acc>(std::forward<_T1>(__a), std::forward<_T2>(__b), __binary_op),
                               __reduce_pair<_Acc>(std::forward<_T3>(__c), std::forward<_T4>(__d), __binary_op),
                               __binary_op);
}

// __data must be vector-aligned. The index selects a complete vector, not an element.
template <typename _Acc, typename _T, typename _BinaryOperation>
struct __reduce_vector_loader
{
    const _T* __data;
    _BinaryOperation& __binary_op;

    _Acc
    operator()(const std::uint32_t __vector_index) const
    {
        constexpr std::uint32_t __vector_width = __reduce_vector_width_v<_T>;
        sycl::vec<_T, __vector_width> __values;
        static_assert(std::is_trivially_copyable_v<_T> && std::is_trivially_copyable_v<decltype(__values)>);
        // Not sycl::vec::load: it may read the elements one by one, and the compiler does not always merge the reads
        std::memcpy(&__values, __builtin_assume_aligned(__data + __vector_width * __vector_index, sizeof(__values)),
                    sizeof(__values));
        if constexpr (__vector_width == 2)
            return __reduce_pair<_Acc>(_T(__values[0]), _T(__values[1]), __binary_op);
        else
            return __reduce_four<_Acc>(_T(__values[0]), _T(__values[1]), _T(__values[2]), _T(__values[3]), __binary_op);
    }
};

// Only lane 0 applies init. Keep the explicit branch: in debug builds some GPU drivers
// lose the loaded value when other lanes call the operation in a conditional expression.
template <typename _Acc, typename _Value, typename _BinaryOperation>
_Acc
__reduce_init_lane(const std::uint32_t __lane, const _Acc& __init, _Value&& __value, _BinaryOperation __binary_op)
{
    if (__lane == 0)
        return __reduce_pair<_Acc>(__init, std::forward<_Value>(__value), __binary_op);

    return _Acc(std::forward<_Value>(__value));
}

// Every lane supplies a valid value, but only the first __active lanes contribute and only lane 0
// receives the final result. Without a known identity, prefer constant shifts when possible
// to avoid indirect register access.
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
                _Acc __other = sycl::shift_group_left(__sg, __acc, __shift);
                if (__lane + __shift < __active)
                    __acc = __reduce_pair<_Acc>(std::move(__acc), std::move(__other), __binary_op);
            }
        }

        return __acc;
    }
}

// Batch strided loads in groups of eight, then handle the remainder in groups of four, two and one.
template <typename _Acc, typename _Load, typename _BinaryOperation>
_Acc
__fold_strided(_Acc __acc, std::uint32_t __index, const std::uint32_t __end, const std::uint32_t __stride,
               const _Load __load, _BinaryOperation __binary_op)
{
    auto __four = [&](const std::uint32_t __i) -> _Acc {
        return __reduce_four<_Acc>(__load(__i), __load(__i + __stride), __load(__i + 2 * __stride),
                                   __load(__i + 3 * __stride), __binary_op);
    };

    for (; __index + 7 * __stride < __end; __index += 8 * __stride)
        __acc = __reduce_pair<_Acc>(std::move(__acc),
                                    __reduce_pair<_Acc>(__four(__index), __four(__index + 4 * __stride), __binary_op),
                                    __binary_op);

    if (__index + 3 * __stride < __end)
    {
        __acc = __reduce_pair<_Acc>(std::move(__acc), __four(__index), __binary_op);
        __index += 4 * __stride;
    }

    if (__index + __stride < __end)
    {
        __acc = __reduce_pair<_Acc>(std::move(__acc),
                                    __reduce_pair<_Acc>(__load(__index), __load(__index + __stride), __binary_op),
                                    __binary_op);
        __index += 2 * __stride;
    }

    if (__index < __end)
        __acc = __reduce_pair<_Acc>(std::move(__acc), __load(__index), __binary_op);

    return __acc;
}

// Fold each lane's strided values into its initial accumulator, then combine active lanes on lane 0.
template <typename _Acc, typename _Load, typename _BinaryOperation>
_Acc
__fold_reduce_active_lanes(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sub_group_size, _Acc __acc,
                           const std::uint32_t __units, const std::uint32_t __active, const _Load __load,
                           _BinaryOperation __binary_op)
{
    __acc = __fold_strided(__acc, __sg.get_local_linear_id() + __sub_group_size, __units, __sub_group_size, __load,
                           __binary_op);
    return __reduce_active_lanes<_Acc>(__sg, __sub_group_size, __acc, __active, __binary_op);
}

template <typename _Acc, typename _BinaryOperation>
struct __segmented_reduce_sub_group_base
{
    __segmented_reduce_sub_group_base(const _Acc& __value, const _BinaryOperation& __op)
        : __init(__value), __binary_op(__op)
    {
    }

  protected:
    _Acc __init;
    mutable _BinaryOperation __binary_op;

    // Only lane 0 includes init. Inactive lanes load unit 0 to stay in bounds but do not contribute.
    template <typename _Load>
    _Acc
    __reduce_segment_units(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sg_size,
                           const std::uint32_t __units, const _Load __load) const
    {
        const std::uint32_t __lane = __sg.get_local_linear_id();
        _Acc __acc = __reduce_init_lane(__lane, __init, __load(__lane < __units ? __lane : 0), __binary_op);
        return __fold_reduce_active_lanes(__sg, __sg_size, __acc, __units, std::min(__units, __sg_size), __load,
                                          __binary_op);
    }
};

template <typename _Acc, typename _KernelName, typename _TailKernelName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_flat_submitter;

template <typename _Acc, typename... _Name, typename... _TailName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_flat_submitter<_Acc, __internal::__optional_kernel_name<_Name...>,
                                         __internal::__optional_kernel_name<_TailName...>, _BinaryOperation, _Tuning>
{
    _Acc __init;
    mutable _BinaryOperation __binary_op;

    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    void
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OffsetRange&& __offsets, _OutRange&& __result, const _Size __input_size,
               const _Size __num_segments) const
    {
        // Accumulators in __lazy_ctor_storage are never destroyed: arithmetic types only
        static_assert(std::is_trivially_destructible_v<_Acc>);
        static_assert(std::is_signed_v<_Size>, "The size type must be signed");
        const std::size_t __max_work_group_size = _Tuning::__compute_max_work_group_size(__q, __sub_group_sizes);
        const __segmented_reduce_flat_geometry __geometry =
            _Tuning::__geometry(__q, __input_size, __sub_group_sizes, __max_work_group_size);
        // 32-bit values keep the kernel arguments in registers
        const std::uint32_t __work_group_size = __geometry.__work_group_size;
        const std::uint32_t __num_work_groups = __geometry.__num_work_groups;
        const std::uint32_t __inputs_per_item = __geometry.__inputs_per_item;

        // Smaller runtime sub-groups leave some sub-groups without a piece.
        const std::uint32_t __max_sub_group_size = __sub_group_sizes.second;
        const std::uint32_t __pieces_per_work_group = __work_group_size / __max_sub_group_size;
        const std::uint32_t __piece_size = __inputs_per_item * __max_sub_group_size;
        const std::uint32_t __num_pieces = __num_work_groups * __pieces_per_work_group;

        // Second-kernel units: work-groups when pieces are combined in local memory, else pieces
        const bool __combine_in_work_group =
            _Tuning::__should_combine_pieces_in_work_group(std::size_t(__input_size));
        const std::uint32_t __num_units = __combine_in_work_group ? __num_work_groups : __num_pieces;
        const std::uint32_t __unit_size =
            __combine_in_work_group ? __piece_size * __pieces_per_work_group : __piece_size;

        // Store tail metadata, heads and tails in one allocation with the stricter alignment.
        using _TailSegment = __segmented_reduce_flat_tail_segment<_Size>;
        using _StorageWord = std::conditional_t<(alignof(_Acc) > alignof(_Size)), _Acc, _Size>;
        const std::uint32_t __segment_slots =
            oneapi::dpl::__internal::__dpl_ceiling_div(__num_units * sizeof(_TailSegment), sizeof(_StorageWord));
        const std::size_t __head_tail_slots =
            oneapi::dpl::__internal::__dpl_ceiling_div(2 * __num_units * sizeof(_Acc), sizeof(_StorageWord));
        __device_storage<_StorageWord> __units_storage(__q, __segment_slots + __head_tail_slots);

        // Only large inputs use local memory to combine pieces before the second kernel.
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

                        // Even sub-groups with no input piece must write their share of empty segments.
                        if constexpr (!_Tuning::__fixed_length)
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

        // A single unit has no boundaries to merge.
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
    // Only lane 0 holds the piece's partial results.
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

    // Interleave lanes for coalesced loads. Apply init only if this range starts the segment.
    template <typename _Size, typename _Input>
    _Acc
    __reduce_by_sub_group(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sub_group_size,
                          const _Size __piece_begin, const std::uint32_t __first_in_piece,
                          const std::uint32_t __last_in_piece, const bool __starts_in_piece, const _Input __input) const
    {
        const std::uint32_t __lane = __sg.get_local_linear_id();

        // Give each active scalar lane at least two inputs to seed its accumulator.
        std::uint32_t __active = std::min(__sub_group_size, (__last_in_piece - __first_in_piece) / 2);
        oneapi::dpl::__internal::__lazy_ctor_storage<_Acc> __acc;

        // With a pointer input, lanes load aligned vectors; the unaligned head and tail go to lane 0
        bool __by_vectors = false;
        if constexpr (__may_load_vectors<_Input>())
        {
            using _T = std::remove_cv_t<std::remove_pointer_t<decltype(__input.begin())>>;
            const _T* __piece_data = __input.begin() + __piece_begin;

            constexpr std::uint32_t __vector_width = __reduce_vector_width_v<_T>;
            using _V = sycl::vec<_T, __vector_width>;

            constexpr std::uint32_t __vector_bytes = sizeof(_V);
            const std::uint32_t __misalignment =
                std::uint32_t(reinterpret_cast<std::uintptr_t>(__piece_data + __first_in_piece) % __vector_bytes);

            // First vector-aligned index, at most __last_in_piece
            const std::uint32_t __aligned_first = std::min<std::uint32_t>(
                __last_in_piece, __first_in_piece + (__vector_bytes - __misalignment) % __vector_bytes / sizeof(_T));
            const std::uint32_t __num_vectors = (__last_in_piece - __aligned_first) / __vector_width;
            if (_Tuning::__should_use_vector_loads(__num_vectors))
            {
                __by_vectors = true;
                __active = std::min(__sub_group_size, __num_vectors);

                const __reduce_vector_loader<_Acc, _T, _BinaryOperation> __load_vector{__piece_data + __aligned_first,
                                                                                       __binary_op};

                if (__lane < __active)
                {
                    __acc.__setup(__fold_strided(__load_vector(__lane), __lane + __active, __num_vectors, __active,
                                                 __load_vector, __binary_op));
                }

                if (__lane == 0)
                {
                    for (std::uint32_t __i = __first_in_piece; __i < __aligned_first; ++__i)
                        __acc.__v = __reduce_pair<_Acc>(std::move(__acc.__v), __piece_data[__i], __binary_op);
                    for (std::uint32_t __i = __aligned_first + __vector_width * __num_vectors; __i < __last_in_piece;
                         ++__i)
                        __acc.__v = __reduce_pair<_Acc>(std::move(__acc.__v), __piece_data[__i], __binary_op);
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
                [&](const std::uint32_t __j) -> decltype(auto) { return __element(__input, __piece_begin, __j); },
                __binary_op));
        }

        if (__lane >= __active)
            __acc.__setup(__init);

        if (__active > 0)
            __acc.__v = __reduce_active_lanes<_Acc>(__sg, __sub_group_size, __acc.__v, __active, __binary_op);

        // A singleton has no active lanes. Apply init only at the segment start.
        const _Acc __total = __active > 0 ? __acc.__v : _Acc(__element(__input, __piece_begin, __first_in_piece));

        return __starts_in_piece ? __reduce_pair<_Acc>(__init, __total, __binary_op) : __total;
    }

    // Process a run of tiny segments, one per lane. Count empty and reversed segments in the run
    // but leave their output to __write_empty_segments.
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
            __in_run = _Tuning::__is_tiny_segment(__lane_begin, __lane_end, __piece_begin, __piece_end);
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

            __result[__lane_segment] = __fold_strided(
                __reduce_pair<_Acc>(__init, __element(__input, __piece_begin, __begin_in_piece), __binary_op),
                __begin_in_piece + 1, __end_in_piece, 1,
                [&](const std::uint32_t __j) -> decltype(auto) { return __element(__input, __piece_begin, __j); },
                __binary_op);
        }

        __run.__end = __dpl_sycl::__select_from_group(__sg, __lane_end, __run.__count - 1);
        return __run;
    }

    // Return the last segment in the run of empty segments at __begin.
    template <typename _OffsetRange, typename _Size>
    static _Size
    __skip_empty_run(const __dpl_sycl::__sub_group __sg, const _OffsetRange __offsets, const _Size __input_size,
                     const _Size __num_segments, const _Size __first_segment, const _Size __begin)
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        // Most runs are short. Search 32 offsets, then 1024, then the rest to avoid touching distant
        // cache lines and pages. The first greater offset ends the next non-empty segment.
        const auto __in_run = [&](const _Size __i) -> bool {
            return __clamp_to_size_and_cast<_Size>(__offsets[__i], __input_size) <= __begin;
        };
        _Size __window_begin = __first_segment;
        _Size __after_run = __first_segment;
        for (_Size __window = 32;; __window *= 32)
        {
            const _Size __window_end =
                __window > 1024 ? __num_segments + 1 : std::min(__num_segments + 1, __window_begin + __window);
            __after_run = __group_lower_bound<__segmented_reduce_known_sub_group_size()>(__sg, __window_begin,
                                                                                         __window_end, __in_run);
            if (__after_run < __window_end || __window_end == __num_segments + 1)
                break;
            __window_begin = __window_end;
        }

        // Unsorted offsets (results unspecified) may end the search before __first_segment
        return std::max(__first_segment - 1, __after_run - 2);
    }

    // Distribute empty and reversed segments by segment index rather than input position.
    // This spreads long runs at a single offset across sub-groups.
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

    // Write complete segments directly. A segment that starts before the piece contributes a head;
    // one that starts inside and extends beyond the piece contributes a tail.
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

    // All lanes walk the same sequence of segments.
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    void
    __reduce_piece(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sub_group_size, const _InRange __input,
                   const _OffsetRange __offsets, const _OutRange __result, const _Size __input_size,
                   const _Size __num_segments, const _Size __piece_begin, const _Size __piece_end,
                   __piece_parts<_Size>& __parts) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        // The last segment beginning before the piece, 0 for the first piece
        _Size __segment = 0;
        if constexpr (_Tuning::__fixed_length)
            __segment = __piece_begin == 0 ? 0 : (__piece_begin - 1) / __offsets.__length;
        else
            __segment = std::max<_Size>(0, __group_lower_bound<__segmented_reduce_known_sub_group_size()>(
                                               __sg, _Size{0}, __num_segments,
                                               [&](const _Size __i) -> bool {
                                                   return __clamp_to_size_and_cast<_Size>(__offsets[__i],
                                                                                          __input_size) < __piece_begin;
                                               }) -
                                               1);

        // Reuse each segment's end as the next segment's start.
        _Size __begin = __clamp_to_size_and_cast<_Size>(__offsets[__segment], __input_size);
        for (; __segment < __num_segments && __begin < __piece_end; ++__segment)
        {
            const _Size __end = __clamp_to_size_and_cast<_Size>(__offsets[__segment + 1], __input_size);
            if (_Tuning::__is_tiny_segment(__begin, __end, __piece_begin, __piece_end))
            {
                const __tiny_run<_Size> __run =
                    __reduce_tiny_run(__sg, __sub_group_size, __input, __offsets, __result, __input_size,
                                      __num_segments, __segment, __begin, __piece_begin, __piece_end);

                // Continue after the run; __run.__count >= 1, as __segment is tiny
                __segment += _Size(__run.__count) - 1;

                // A full sub-group of empty segments may signal a long run. Skip the rest by search.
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

    // Every sub-group reaches the barrier, even without a piece. Sub-group 0 then merges each tail
    // with the following heads, distributing tails across lanes. Save only partials that cross
    // work-group boundaries for the second kernel.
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

        // Fold consecutive heads until the segment or work-group ends.
        auto __chain = [&](_Acc& __acc, __segmented_reduce_head_state __state,
                           std::uint32_t __piece) -> __segmented_reduce_head_state {
            for (; __state == __segmented_reduce_head_state::__goes_on && __piece < __pieces_per_work_group; ++__piece)
            {
                __state = __loc_pieces_acc[__piece].__head_state;
                if (__state != __segmented_reduce_head_state::__none)
                    __acc = __reduce_pair<_Acc>(std::move(__acc), __loc_pieces_acc[__piece].__head, __binary_op);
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

        // Each head is already an accumulator, so one suffices to seed a lane.
        const _Acc* __first_head = __heads + (__unit + 1);

        _Acc __acc = __fold_reduce_active_lanes(
            __sg, __sub_group_size, __lane < __num_heads ? __first_head[__lane] : __tail, __num_heads,
            std::min(__num_heads, __sub_group_size),
            [&](const std::uint32_t __head_index) -> _Acc { return __first_head[__head_index]; }, __binary_op);

        if (__lane == 0)
            __result[__tail_segment.__index] = __reduce_pair<_Acc>(__tail, __acc, __binary_op);
    }
};

// A work-group reduces one segment. Empty or reversed ranges after clamping yield init.
class __segmented_reduce_work_group_tuning
{
  private:
    // Small inputs need no length guard. Positions within each segment fit in 32 bits.
    static constexpr std::size_t __max_input_size = std::size_t(1) << 16;
    static_assert(__max_input_size <= std::numeric_limits<std::uint32_t>::max());

    static constexpr std::size_t __max_segments = std::size_t(1) << 14;

    // For larger inputs, guard against a single long segment dominating runtime.
    // Dispatch knows the average length but not the maximum.
    static constexpr std::size_t __max_guarded_input_size = std::size_t(1) << 23;

    static constexpr std::size_t __min_guarded_segments = 16;

  public:
    static bool
    __is_small_input(const std::size_t __input_size)
    {
        return __input_size <= __max_input_size;
    }

    static bool
    __is_within_small_input_segment_limit(const std::size_t __num_segments)
    {
        return __num_segments <= __max_segments;
    }

    static bool
    __has_enough_guarded_segments(const std::size_t __num_segments)
    {
        return __num_segments >= __min_guarded_segments;
    }

    static bool
    __is_within_guarded_input_size(const std::size_t __input_size)
    {
        return __input_size <= __max_guarded_input_size;
    }

    static bool
    __applies(const sycl::queue& __q, const std::size_t __input_size, const std::size_t __num_segments)
    {
        // More segments launch more work-groups than the flat path needs work-items
        if (__is_small_input(__input_size))
            return __is_within_small_input_segment_limit(__num_segments);

        return __is_within_guarded_input_size(__input_size) &&
               __applies_guarded(__q, __input_size, __num_segments);
    }

    static std::size_t
    __capped_length(const std::size_t __input_size, const std::size_t __cap)
    {
        return __input_size <= __max_input_size ? __input_size : __cap;
    }

    static std::size_t
    __max_segment_length(const std::size_t __input_size)
    {
        return __capped_length(__input_size, __max_guarded_segment_length);
    }

    // Fit the work-group to the average segment length for small inputs. Otherwise use the flat
    // path's limit unless a few long segments warrant larger work-groups.
    static std::size_t
    __work_group_size(const sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes,
                      const std::size_t __input_size, const std::size_t __num_segments)
    {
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

  protected:
    // Limit the time spent on one segment to roughly the cost of the flat path.
    static constexpr std::size_t __max_guarded_segment_length = std::size_t(1) << 17;

    // Up to this many elements, a work-group of a power of two about the average segment length
    static constexpr std::size_t __max_fitted_input_size = std::size_t(1) << 12;

  private:
    // Larger work-groups help keep the GPU busy when there are few long segments per core.
    // For small inputs, some idle lanes are cheaper than extra iterations per lane.
    static constexpr std::size_t __large_work_group_size = 1024;
    static constexpr std::size_t __min_large_average_length = 1024;
    static constexpr std::size_t __max_large_segments_per_core = 2;

    // With at least __min_guarded_segments, use one work-group per segment if both the input size and
    // segment count fit the per-thread limit. Otherwise require a bounded input size per hardware thread,
    // average segment length and segment count per GPU core. A high average increases the risk of exceeding
    // the cap and having to rerun the entire reduction on the flat path.
    static constexpr std::size_t __max_input_size_per_thread = 4;
    static constexpr std::size_t __max_mid_input_size_per_thread = 512;
    static constexpr std::size_t __max_mid_average_length = 4096;
    static constexpr std::size_t __max_segments_per_core = 40;

    static bool
    __applies_guarded(const sycl::queue& __q, const std::size_t __input_size, const std::size_t __num_segments)
    {
        if (!__has_enough_guarded_segments(__num_segments))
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
        return __segmented_reduce_max_work_group_size(__q, __sub_group_sizes, __large_work_group_size);
    }
};

// Flag segments that exceed the length cap. A null accessor disables the guard.
template <typename _Size, typename _FlagAccessor>
struct __segmented_reduce_length_guard
{
    _Size __length_cap;
    _FlagAccessor __flag_acc;

    bool
    __exceeded_by(const _Size __length) const
    {
        if constexpr (std::is_null_pointer_v<_FlagAccessor>)
            return false;
        else
            return __length > __length_cap;
    }

    void
    operator()() const
    {
        if constexpr (!std::is_null_pointer_v<_FlagAccessor>)
            __flag_acc.__data()[0] = true;
    }
};

// __longest_length bounds every segment. Use the input size if no tighter bound is known.
// If the bound fits the cap, launch the kernel without a flag. Otherwise, the kernel skips segments
// above the cap and sets a flag. In that case, return false so the flat path recomputes all results.
template <typename _KernelName, typename _CappedKernelName>
struct __segmented_reduce_per_segment_runner;

template <typename... _Name, typename... _CappedName>
struct __segmented_reduce_per_segment_runner<__internal::__optional_kernel_name<_Name...>,
                                             __internal::__optional_kernel_name<_CappedName...>>
{
    // Plain stores can race, but all writers store true and only the host reads the flag after completion.
    // Some GPUs lack aspect::usm_atomic_host_allocations, which host USM atomics require.
    using __long_segment_flag = __single_value_storage<bool, /*_ByAtomics=*/false>;

    template <typename _Size, typename _MakeKernel>
    static bool
    __run(sycl::queue& __q, const sycl::nd_range<1> __range, const _Size __longest_length,
          const std::size_t __length_cap, const _MakeKernel __make_kernel)
    {
        if (std::size_t(__longest_length) <= __length_cap)
        {
            __q.submit([&](sycl::handler& __cgh) {
                   __cgh.parallel_for<_Name...>(
                       __range, __make_kernel(__cgh, __segmented_reduce_length_guard<_Size, std::nullptr_t>{
                                                         __longest_length, nullptr}));
               })
                .wait_and_throw();
            return true;
        }

        __long_segment_flag __flag(__q);
        __q.submit([&](sycl::handler& __cgh) {
               __cgh.depends_on(__flag.__zero_done);
               auto __flag_acc = __get_result_accessor(sycl::write_only, __flag, __cgh);
               __cgh.parallel_for<_CappedName...>(
                   __range,
                   // The cap is smaller than __longest_length, so it fits in _Size.
                   __make_kernel(__cgh, __segmented_reduce_length_guard<_Size, decltype(__flag_acc)>{
                                            _Size(__length_cap), __flag_acc}));
           })
            .wait_and_throw();
        return !__flag.__load();
    }
};

// Slot 0 also holds the active sub-group count when the sub-group size is determined at run time.
// Sharing the partials accessor avoids extra launch overhead on small inputs.
template <typename _Acc>
struct __segmented_reduce_work_group_slot
{
    _Acc __partial;
    std::uint32_t __num_active_sub_groups = {};
};

template <typename _Acc, typename _KernelName, typename _CappedKernelName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_work_group_submitter;

template <typename _Acc, typename... _Name, typename... _CappedName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_work_group_submitter<_Acc, __internal::__optional_kernel_name<_Name...>,
                                               __internal::__optional_kernel_name<_CappedName...>, _BinaryOperation,
                                               _Tuning>
{
    static_assert(std::is_arithmetic_v<_Acc>, "the work-group per segment path takes arithmetic accumulators only");

    _Acc __init;
    mutable _BinaryOperation __binary_op;

    // Returns false if any segment exceeded the cap and was skipped.
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    bool
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OffsetRange&& __offsets, _OutRange&& __result, const _Size __input_size, const _Size __num_segments,
               const _Size __longest_length) const
    {
        const std::uint32_t __work_group_size =
            _Tuning::__work_group_size(__q, __sub_group_sizes, __input_size, __num_segments);
        // One partial per sub-group; at most work-group size / smallest sub-group size of them
        const std::uint32_t __min_sub_group_size = __sub_group_sizes.first;
        const std::uint32_t __max_partials = __work_group_size / __min_sub_group_size;
        const sycl::nd_range<1> __range(sycl::range<1>(std::size_t(__num_segments) * __work_group_size),
                                        sycl::range<1>(__work_group_size));
        const std::size_t __length_cap = _Tuning::__max_segment_length(__input_size);

        return __segmented_reduce_per_segment_runner<__internal::__optional_kernel_name<_Name...>,
                                                     __internal::__optional_kernel_name<_CappedName...>>::
            __run(__q, __range, __longest_length, __length_cap,
                  [&](sycl::handler& __cgh, auto __raise_flag) {
                      oneapi::dpl::__ranges::__require_access(__cgh, __input, __offsets, __result);
                      __dpl_sycl::__local_accessor<__segmented_reduce_work_group_slot<_Acc>> __loc_slots_acc(
                          sycl::range<1>(__max_partials), __cgh);

                      return [=, *this](sycl::nd_item<1> __item)
                                 [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                                     __reduce_segment(__item, __work_group_size, __min_sub_group_size, __input,
                                                      __offsets, __result, __input_size, __loc_slots_acc, __raise_flag);
                                 };
                  });
    }

  private:
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size, typename _LengthGuard>
    void
    __reduce_segment(const sycl::nd_item<1> __item, const std::uint32_t __work_group_size,
                     const std::uint32_t __min_sub_group_size, const _InRange __input, const _OffsetRange __offsets,
                     const _OutRange __result, const _Size __input_size,
                     const __dpl_sycl::__local_accessor<__segmented_reduce_work_group_slot<_Acc>> __loc_slots_acc,
                     const _LengthGuard __raise_flag) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const std::uint32_t __segment = __item.get_group(0);
        const std::uint32_t __local_id = __item.get_local_id(0);

        const _Size __begin = __clamp_to_size_and_cast<_Size>(__offsets[__segment], __input_size);
        const _Size __end = __clamp_to_size_and_cast<_Size>(__offsets[__segment + 1], __input_size);

        // Both early exits are uniform across the work-group, so no lane misses the barrier.
        if (__begin >= __end)
        {
            if (__local_id == 0)
                __result[__segment] = __init;
            return;
        }

        if (__raise_flag.__exceeded_by(__end - __begin))
        {
            if (__local_id == 0)
                __raise_flag();
            return;
        }

        // Inactive work-items load the first element to stay in bounds.
        const std::uint32_t __length = __end - __begin;
        const std::uint32_t __load_index = __local_id < __length ? __local_id : 0;
        _Acc __acc = __reduce_init_lane(__local_id, __init, __input[__begin + __load_index], __binary_op);
        if (__length > 2 * __work_group_size)
            __acc = __fold_strided(
                __acc, __local_id + __work_group_size, __length, __work_group_size,
                [&](const std::uint32_t __i) -> decltype(auto) { return __input[__begin + __i]; }, __binary_op);
        // Up to twice the work-group size, one extra step per work-item suffices and is cheaper than a fold.
        else if (__local_id + __work_group_size < __length)
            __acc =
                __reduce_pair<_Acc>(std::move(__acc), __input[__begin + __local_id + __work_group_size], __binary_op);

        const __dpl_sycl::__sub_group __sg = __item.get_sub_group();
        const std::uint32_t __sg_size = __get_actual_sub_group_size(__sg);
        const std::uint32_t __sg_id = __sg.get_group_linear_id();
        const std::uint32_t __items = std::min(__length, __work_group_size);
        const std::uint32_t __sg_first = __get_sub_group_base(__item);
        const std::uint32_t __active = __items > __sg_first ? std::min(__sg_size, __items - __sg_first) : 0;
        __acc = __reduce_active_lanes<_Acc>(__sg, __sg_size, __acc, __active, __binary_op);

        // Skip the barrier if all active work-items fit in the first sub-group. Use the minimum
        // supported size when the actual size is unknown so every work-item makes the same decision.
        constexpr std::uint32_t __known_sub_group_size = __segmented_reduce_known_sub_group_size();
        const std::uint32_t __first_sub_group_items =
            __known_sub_group_size != 0 ? __known_sub_group_size : __min_sub_group_size;
        if (__items > __first_sub_group_items)
        {
            if (__active > 0 && __sg.get_local_linear_id() == 0)
                __loc_slots_acc[__sg_id].__partial = __acc;

            // The last active work-item reports the sub-group count unless it can be computed directly.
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
                // Fold partials in strides of the sub-group size. Inactive lanes safely read slot 0.
                __acc = __fold_reduce_active_lanes(
                    __sg, __sg_size, __loc_slots_acc[__lane < __num_active_sub_groups ? __lane : 0].__partial,
                    __num_active_sub_groups, std::min(__num_active_sub_groups, __sg_size),
                    [&](const std::uint32_t __i) -> _Acc { return __loc_slots_acc[__i].__partial; }, __binary_op);
            }
        }

        if (__local_id == 0)
            __result[__segment] = __acc;
    }
};

// For segments too short to occupy a work-group, use one sub-group per segment to avoid
// local memory and work-group barriers.
class __segmented_reduce_sub_group_tuning
{
  private:
    // Fewer segments leave the device underused
    static constexpr std::size_t __min_segments = 512;

    // Guarded inputs: fewer segments also underuse the device, and one long segment would hold up the kernel
    static constexpr std::size_t __min_guarded_segments = 1024;

  public:
    static bool
    __has_enough_segments(const bool __small_input, const std::size_t __num_segments)
    {
        return __num_segments >= (__small_input ? __min_segments : __min_guarded_segments);
    }

    static bool
    __applies(const std::size_t __input_size, const std::size_t __num_segments)
    {
        const bool __small_input = __segmented_reduce_work_group_tuning::__is_small_input(__input_size);
        if (!__has_enough_segments(__small_input, __num_segments))
            return false;
        if (__small_input)
            return __segmented_reduce_work_group_tuning::__is_within_small_input_segment_limit(__num_segments);

        return __segmented_reduce_work_group_tuning::__is_within_guarded_input_size(__input_size) &&
               __input_size >= __min_guarded_average_length * __num_segments &&
               __input_size <= __max_guarded_average_length * __num_segments;
    }

    static std::size_t
    __max_segment_length(const std::size_t __input_size)
    {
        return __segmented_reduce_work_group_tuning::__capped_length(__input_size, __max_guarded_segment_length);
    }

  protected:
    // The average segment lengths of guarded inputs
    static constexpr std::size_t __min_guarded_average_length = 64;
    static constexpr std::size_t __max_guarded_average_length = 1024;

    // Longer segments can stall a sub-group for longer than the entire flat reduction.
    static constexpr std::size_t __max_guarded_segment_length = std::size_t(1) << 15;
};

template <typename _Name>
class __segmented_reduce_scan_wrapper;
template <typename _Name>
class __segmented_reduce_chunk_wrapper;
template <typename _Name>
class __segmented_reduce_combine_wrapper;

// Fill all results with __init for empty input or zero segment length, or just the trailing results
// for fixed-length segments that start at or beyond the end of the input.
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

class __segmented_reduce_base
{
  protected:
    template <typename _Acc, typename _InRange, typename _BinaryOperation, typename _Size, typename _Submit>
    static bool
    __try_reduce_on_gpu(sycl::queue& __q, bool __is_gpu, _Size __input_size, _Size __num_segments, _Submit __submit)
    {
        using _Input = oneapi::dpl::__internal::__value_t<std::decay_t<_InRange>>;
        if constexpr (__can_use_segmented_reduce_gpu_v<_Acc, _Input, _BinaryOperation>)
        {
            if (!__is_gpu)
                return false;
            const auto __sizes = oneapi::dpl::__internal::__min_max_sub_group_size(__q);
            if (__sizes.second == 0)
                return false;

            // Leave room for sums of two indices. Empty segments can outnumber input elements.
            using _Index32 = std::int32_t;
            constexpr auto __limit = std::numeric_limits<_Index32>::max() / 2;
            if (sizeof(_Size) > sizeof(_Index32) && __input_size <= __limit && __num_segments <= __limit)
                __submit(__sizes, _Index32(__input_size), _Index32(__num_segments));
            else
                __submit(__sizes, __input_size, __num_segments);
            return true;
        }
        return false;
    }

    // Reduces segments longer than __short_segment_max in chunks; __max_long_segments bounds their number.
    template <typename _ChunkTuning, typename _BackendTag, typename _ExecutionPolicy, typename _InRange,
              typename _OffsetRange, typename _OutRange, typename _Size, typename _Acc, typename _BinaryOperation>
    static void
    __reduce_in_chunks(_BackendTag, _ExecutionPolicy&& __exec, const sycl::queue& __q, const bool __is_gpu,
                       _InRange& __input, _OffsetRange& __offsets, _OutRange& __result, const _Size __input_size,
                       const _Size __num_segments, const _Size __short_segment_max, const _Size __longest_length,
                       const _Size __max_long_segments, const _Acc& __init, _BinaryOperation __binary_op)
    {
        const _Size __chunk_size = _ChunkTuning::__chunk_size(__is_gpu, __longest_length);

        // Keep the scan event alive until the partials are combined so its temporaries remain valid.
        __block_storage<_Size, 0> __chunk_ends(__q, __num_segments);

        auto __scan = __parallel_transform_scan(
            _BackendTag{}, make_wrapped_policy<__segmented_reduce_scan_wrapper>(__exec),
            oneapi::dpl::__ranges::make_zip_view(oneapi::dpl::__ranges::take_view_simple(__offsets, __num_segments),
                                                 oneapi::dpl::__ranges::drop_view_simple(__offsets, _Size{1})),
            __chunk_ends.__all_view(), __num_segments,
            __segmented_reduce_chunk_count<_Size>{__input_size, __chunk_size, __short_segment_max},
            unseq_backend::__no_init_value<_Size>{}, std::plus<_Size>{}, /*_Inclusive=*/std::true_type{});

        // For ordered offsets, this bounds the total partials: at most __input_size / __chunk_size plus one per long segment
        const _Size __max_chunks = __input_size / __chunk_size + __max_long_segments + 1;
        __block_storage<_Acc, 0> __chunk_partials(__q, __max_chunks);

        auto __chunks =
            __parallel_for(_BackendTag{}, make_wrapped_policy<__segmented_reduce_chunk_wrapper>(__exec), __scan.event(),
                           __segmented_reduce_chunk_brick<_Acc, _Size, _BinaryOperation>{
                               __input_size, __num_segments, __chunk_size, __init, __binary_op},
                           __max_chunks, __chunk_ends.__all_view(), __offsets, __chunk_partials.__all_view(), __input);

        // With a positive threshold, the short-segment kernel already wrote every segment without chunks.
        __parallel_for(_BackendTag{}, make_wrapped_policy<__segmented_reduce_combine_wrapper>(__exec), __chunks.event(),
                       __segmented_reduce_combine_brick<_Acc, _Size, _BinaryOperation>{
                           __max_chunks, __short_segment_max == 0, __init, __binary_op},
                       __num_segments, __chunk_ends.__all_view(), __chunk_partials.__all_view(), __result)
            .event()
            .wait_and_throw();
    }
};

} // namespace __par_backend_hetero
} // namespace dpl
} // namespace oneapi

#endif // _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_COMMON_H
