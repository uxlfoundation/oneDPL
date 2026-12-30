// -*- C++ -*-
//===-- reduce_by_segment_offsets_paths.pass.cpp --------------------------===//
//
// Copyright (C) Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Test GPU dispatch for reduce_by_segment with offsets. Counting tunings preserve the default rules;
// forced tunings isolate individual paths. A segment longer than the configured cap triggers a second
// reduction of the entire input on the flat path. A zero cap disables the limit in the forced tunings.

// On SPIR-V, build device code with -O0 to test the smaller fixed sub-group size or with
// -D_ONEDPL_DETECT_SPIRV_COMPILATION=0 to exercise the runtime sub-group size query.

#include "support/test_config.h"

#include "oneapi/dpl/execution"
#include "oneapi/dpl/numeric"

#include "support/reduce_serial_impl.h"
#include "support/utils.h"

#if TEST_DPCPP_BACKEND_PRESENT
#    include "support/sycl_alloc_utils.h"
#    include "support/utils_sycl.h"
#endif

#include <algorithm>  // std::min
#include <cstddef>    // std::size_t
#include <cstdint>    // std::int64_t, std::uint32_t, std::uint64_t
#include <functional> // std::plus
#include <string>     // std::string
#include <tuple>      // std::tuple
#include <type_traits> // std::conditional_t, std::is_same_v
#include <utility>    // std::make_pair, std::move, std::pair
#include <vector>     // std::vector

#if TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
namespace h = oneapi::dpl::__par_backend_hetero;

struct path_calls
{
    inline static int flat = 0;
    inline static int sub_group = 0;
    inline static int work_group = 0;
    inline static int lane = 0;
};

struct counting_flat_tuning : h::__segmented_reduce_flat_tuning
{
    static h::__segmented_reduce_flat_geometry
    __geometry(const sycl::queue& q, std::size_t input_size, h::__segmented_reduce_sub_group_sizes sub_group_sizes,
               std::size_t max_work_group_size)
    {
        ++path_calls::flat;
        return h::__segmented_reduce_flat_tuning::__geometry(q, input_size, sub_group_sizes, max_work_group_size);
    }
};

struct counting_sub_group_tuning : h::__segmented_reduce_sub_group_tuning
{
    static std::size_t
    __max_segment_length(std::size_t input_size)
    {
        ++path_calls::sub_group;
        return h::__segmented_reduce_sub_group_tuning::__max_segment_length(input_size);
    }
};

struct forced_sub_group_tuning : h::__segmented_reduce_sub_group_tuning
{
    inline static std::size_t cap = 0;

    static bool
    __applies(std::size_t, std::size_t)
    {
        return true;
    }
    static std::size_t
    __max_segment_length(std::size_t input_size)
    {
        ++path_calls::sub_group;
        return cap == 0 ? input_size : cap;
    }
};

struct no_sub_group_tuning : h::__segmented_reduce_sub_group_tuning
{
    static bool
    __applies(std::size_t, std::size_t)
    {
        return false;
    }
};

struct counting_work_group_tuning : h::__segmented_reduce_work_group_tuning
{
    static std::size_t
    __max_segment_length(std::size_t input_size)
    {
        ++path_calls::work_group;
        return h::__segmented_reduce_work_group_tuning::__max_segment_length(input_size);
    }
};

struct forced_work_group_tuning : h::__segmented_reduce_work_group_tuning
{
    inline static std::size_t cap = 0;

    static bool
    __applies(const sycl::queue&, std::size_t, std::size_t)
    {
        return true;
    }
    static std::size_t
    __max_segment_length(std::size_t input_size)
    {
        ++path_calls::work_group;
        return cap == 0 ? input_size : cap;
    }
};

struct no_work_group_tuning : h::__segmented_reduce_work_group_tuning
{
    static bool
    __applies(const sycl::queue&, std::size_t, std::size_t)
    {
        return false;
    }
};

struct counting_lane_tuning : h::__segmented_reduce_lane_tuning
{
    static std::size_t
    __max_segment_length(std::size_t input_size)
    {
        ++path_calls::lane;
        return h::__segmented_reduce_lane_tuning::__max_segment_length(input_size);
    }
};

struct forced_lane_tuning : h::__segmented_reduce_lane_tuning
{
    inline static std::size_t cap = 0;

    static bool
    __applies(std::size_t, std::size_t)
    {
        return true;
    }

    static std::size_t
    __max_segment_length(std::size_t input_size)
    {
        ++path_calls::lane;
        return cap == 0 ? input_size : cap;
    }
};

// Exercise a segment shorter than the actual sub-group even on devices whose sub-groups have fewer than 64 lanes.
struct short_lane_tuning : forced_lane_tuning
{
    template <typename _Size>
    static constexpr bool
    __is_short_enough_for_lane(_Size __length)
    {
        return __length <= _Size(1);
    }
};

struct no_lane_tuning : h::__segmented_reduce_lane_tuning
{
    static bool
    __applies(std::size_t, std::size_t)
    {
        return false;
    }
};

bool
gpu_paths()
{
    const sycl::queue q = TestUtils::get_dpcpp_test_policy().queue();
    return q.get_device().is_gpu() && oneapi::dpl::__internal::__min_max_sub_group_size(q).second != 0;
}

// The flat path sizes each piece using the largest supported sub-group size, not the runtime size.
// Use 32 to construct test inputs on devices that report no sizes and skip the GPU paths.
std::pair<h::__segmented_reduce_flat_geometry, std::int64_t>
flat_geometry(std::size_t n)
{
    const sycl::queue q = TestUtils::get_dpcpp_test_policy().queue();
    h::__segmented_reduce_sub_group_sizes sub_group_sizes = oneapi::dpl::__internal::__min_max_sub_group_size(q);
    if (sub_group_sizes.second == 0)
        sub_group_sizes = std::make_pair(std::uint32_t(32), std::uint32_t(32));
    const std::size_t max_work_group_size =
        h::__segmented_reduce_flat_tuning::__compute_max_work_group_size(q, sub_group_sizes);
    return std::make_pair(h::__segmented_reduce_flat_tuning::__geometry(q, n, sub_group_sizes, max_work_group_size),
                          std::int64_t(sub_group_sizes.second));
}

std::vector<std::int64_t>
offsets_of(std::int64_t first, const std::vector<std::int64_t>& lengths)
{
    std::vector<std::int64_t> offsets{first};
    for (std::int64_t length : lengths)
        offsets.push_back(offsets.back() + length);
    return offsets;
}

std::vector<std::int64_t>
repeated_lengths(const std::vector<std::int64_t>& pattern, std::size_t count)
{
    std::vector<std::int64_t> lengths;
    for (std::size_t i = 0; i < count; ++i)
        lengths.push_back(pattern[i % pattern.size()]);
    return lengths;
}

// Keep the total at n by splitting the remainder after the optional long segment into units.
std::vector<std::int64_t>
unit_lengths(std::int64_t n, std::int64_t unit, std::int64_t long_length)
{
    std::vector<std::int64_t> lengths;
    std::int64_t rest = n;
    if (long_length > 0)
    {
        lengths.push_back(long_length);
        rest -= long_length;
    }
    for (; rest >= unit; rest -= unit)
        lengths.push_back(unit);
    if (rest > 0)
        lengths.push_back(rest);
    return lengths;
}

// Exercise the fallback for devices without atomic maximum even when the test device supports it.
struct chunks_only_tuning : h::__segmented_reduce_chunk_tuning
{
    static std::size_t
    __short_segment_max(bool)
    {
        return 0;
    }
};

// Use a distinct CallNumber for each tuning combination to keep kernel names unique.
// Disable the lane path by default so it cannot intercept inputs intended for other paths.
// Pass vectors by value because usm_data_transfer requires mutable iterators.
template <std::size_t CallNumber, typename WorkGroupTuning, typename SubGroupTuning, typename LaneTuning = no_lane_tuning,
          typename ChunkTuning = h::__segmented_reduce_chunk_tuning, typename T, typename Offset, typename Acc,
          typename BinaryOp>
void
check_reduce(std::vector<T> in, std::vector<Offset> offsets, Acc init, BinaryOp op, const std::string& message)
{
    auto policy = TestUtils::get_dpcpp_test_policy<CallNumber, std::tuple<T, Offset, Acc, BinaryOp>>();
    sycl::queue q = policy.queue();
    const std::size_t num_segments = offsets.size() - 1;
    using Out = std::conditional_t<std::is_same_v<Acc, bool>, std::uint8_t, Acc>;
    std::vector<Out> expected(num_segments);
    reduce_by_segment_offsets_serial(in.begin(), in.end(), offsets.begin(), num_segments, init, op, expected.begin());

    TestUtils::usm_data_transfer<sycl::usm::alloc::device, T> in_usm(q, in.begin(), in.end());
    TestUtils::usm_data_transfer<sycl::usm::alloc::device, Offset> offsets_usm(q, offsets.begin(), offsets.end());
    TestUtils::usm_data_transfer<sycl::usm::alloc::device, Out> out_usm(q, num_segments);
    // Reused USM may already contain init at empty segments, masking missing writes.
    if constexpr (std::is_same_v<ChunkTuning, chunks_only_tuning>)
        q.fill(out_usm.get_data(), init == Out{0} ? Out{1} : Out{0}, num_segments).wait_and_throw();
    {
        auto in_keep = oneapi::dpl::__ranges::__get_sycl_range<h::access_mode::read>();
        auto in_rng = in_keep(in_usm.get_data(), in_usm.get_data() + in.size());
        auto offsets_keep = oneapi::dpl::__ranges::__get_sycl_range<h::access_mode::read>();
        auto offsets_rng = offsets_keep(offsets_usm.get_data(), offsets_usm.get_data() + offsets.size());
        auto out_keep = oneapi::dpl::__ranges::__get_sycl_range<h::access_mode::write>();
        auto out_rng = out_keep(out_usm.get_data(), out_usm.get_data() + num_segments);
        h::__parallel_reduce_by_segment_offsets<Acc, ChunkTuning, counting_flat_tuning, WorkGroupTuning, SubGroupTuning,
                                               LaneTuning>{}(
            oneapi::dpl::__internal::__device_backend_tag{}, policy, in_rng.all_view(), offsets_rng.all_view(),
            out_rng.all_view(), std::int64_t(in.size()), std::int64_t(num_segments), init, op);
    }
    std::vector<Out> result(num_segments);
    out_usm.retrieve_data(result.begin());
    EXPECT_EQ_N(expected.begin(), result.begin(), num_segments, ("wrong result from " + message).c_str());
}

// Check both the sums and the path counts. Devices without GPU dispatch must leave all counters at zero.
template <std::size_t CallNumber, typename WorkGroupTuning, typename SubGroupTuning, typename LaneTuning = no_lane_tuning>
void
check_paths(const std::vector<std::int64_t>& offsets, std::int64_t tail, int flat, int sub_group, int work_group,
            int lane, const std::string& message)
{
    std::vector<int> in(std::size_t(offsets.back() + tail));
    for (std::size_t i = 0; i < in.size(); ++i)
        in[i] = int(i % 101) - 50;

    path_calls::flat = 0;
    path_calls::sub_group = 0;
    path_calls::work_group = 0;
    path_calls::lane = 0;
    check_reduce<CallNumber, WorkGroupTuning, SubGroupTuning, LaneTuning>(std::move(in), offsets, std::int64_t{5},
                                                                          std::plus<std::int64_t>{}, message);
    const bool gpu = gpu_paths();
    EXPECT_TRUE(path_calls::flat == (gpu ? flat : 0) && path_calls::sub_group == (gpu ? sub_group : 0) &&
                    path_calls::work_group == (gpu ? work_group : 0) && path_calls::lane == (gpu ? lane : 0),
                (message + " takes other GPU paths").c_str());
}

struct gpu_rules : h::__segmented_reduce_base
{
    using h::__segmented_reduce_base::__can_use_gpu_v;
};

// Expose protected dispatch thresholds for boundary checks.
struct work_group_rules : h::__segmented_reduce_work_group_tuning
{
    using h::__segmented_reduce_work_group_tuning::__max_guarded_segment_length;
};

struct sub_group_rules : h::__segmented_reduce_sub_group_tuning
{
    using h::__segmented_reduce_sub_group_tuning::__max_guarded_average_length;
    using h::__segmented_reduce_sub_group_tuning::__max_guarded_segment_length;
    using h::__segmented_reduce_sub_group_tuning::__min_guarded_average_length;
};

struct lane_rules : h::__segmented_reduce_lane_tuning
{
    using h::__segmented_reduce_lane_tuning::__max_average_length;
    using h::__segmented_reduce_lane_tuning::__min_segments;
};

// Test each eligibility rule independently, including cases where several paths qualify.
void
test_dispatch_rules()
{
    using sub_group = sub_group_rules;
    using work_group = work_group_rules;

    const sycl::queue q = TestUtils::get_dpcpp_test_policy().queue();
    constexpr std::size_t small = std::size_t(1) << 16;
    constexpr std::size_t max_segments = std::size_t(1) << 14;
    constexpr std::size_t min_sub_group_segments = 512;
    EXPECT_TRUE(sub_group::__applies(small, min_sub_group_segments) && sub_group::__applies(small, max_segments) &&
                    !sub_group::__applies(small, min_sub_group_segments - 1) &&
                    !sub_group::__applies(small, max_segments + 1),
                "wrong rule of a sub-group per segment for small inputs");
    EXPECT_TRUE(work_group::__applies(q, small, 1) && work_group::__applies(q, small, max_segments) &&
                    !work_group::__applies(q, small, max_segments + 1),
                "wrong rule of a work-group per segment for small inputs");

    constexpr std::size_t guarded = std::size_t(1) << 23;
    constexpr std::size_t min_guarded_sub_group_segments = 1024;
    constexpr std::size_t min_guarded_work_group_segments = 16;
    const std::size_t min_average = sub_group::__min_guarded_average_length;
    const std::size_t max_average = sub_group::__max_guarded_average_length;
    EXPECT_TRUE(sub_group::__applies(guarded, guarded / min_average) &&
                    sub_group::__applies(guarded, guarded / max_average) &&
                    !sub_group::__applies(guarded, guarded / min_average + 1) &&
                    !sub_group::__applies(guarded, guarded / max_average - 1) &&
                    !sub_group::__applies(guarded + 1, (guarded + 1) / min_average) &&
                    !sub_group::__applies(small + 1, min_guarded_sub_group_segments - 1),
                "wrong rule of a sub-group per segment beyond small inputs");
    EXPECT_TRUE(!work_group::__applies(q, small + 1, min_guarded_work_group_segments - 1) &&
                    !work_group::__applies(q, guarded + 1, max_segments),
                "wrong rule of a work-group per segment beyond small inputs");

    using lane = lane_rules;
    const std::size_t max_lane_average = lane::__max_average_length;
    const std::size_t min_lane_segments = lane::__min_segments;
    EXPECT_TRUE(lane::__applies(max_lane_average * min_lane_segments - 1, min_lane_segments) &&
                    !lane::__applies(max_lane_average * min_lane_segments, min_lane_segments) &&
                    !lane::__applies(min_lane_segments - 1, min_lane_segments - 1) && lane::__applies(small, small),
                "wrong rule of a work-item per segment");
    EXPECT_TRUE(lane::__max_segment_length(small) == small &&
                    lane::__max_segment_length(small + 1) == sub_group::__max_guarded_segment_length,
                "wrong cap of a work-item per segment");

    EXPECT_TRUE(sub_group::__max_segment_length(small) == small &&
                    sub_group::__max_segment_length(small + 1) == sub_group::__max_guarded_segment_length &&
                    work_group::__max_segment_length(small) == small &&
                    work_group::__max_segment_length(small + 1) == work_group::__max_guarded_segment_length,
                "wrong caps of the per-segment paths");
}

// Check which path actually runs under the default rules, including fallback when a segment exceeds the cap.
void
test_dispatch()
{
    const std::vector<std::int64_t> pattern{0, 1, 2, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 255, 300, 0, 17};
    std::vector<std::int64_t> many = repeated_lengths(pattern, 600);
    many.push_back(5000);
    check_paths<1, counting_work_group_tuning, counting_sub_group_tuning, counting_lane_tuning>(
        offsets_of(11, many), 23, 0, 1, 0, 0, "many segments of a small input");
    check_paths<1, counting_work_group_tuning, counting_sub_group_tuning, counting_lane_tuning>(
        offsets_of(0, {20000, 0, 7, 13001}), 0, 0, 0, 1, 0, "few segments of a small input");
    constexpr std::int64_t small_input_bound = std::int64_t{1} << 16;
    check_paths<1, counting_work_group_tuning, counting_sub_group_tuning, counting_lane_tuning>(
        offsets_of(0, {small_input_bound + 1}), 0, 1, 0, 0, 0, "a single segment beyond the small inputs");

    constexpr std::int64_t bound = std::int64_t{1} << 23;
    check_paths<1, counting_work_group_tuning, counting_sub_group_tuning, counting_lane_tuning>(
        offsets_of(0, unit_lengths(bound, 256, 0)), 0, 0, 1, 0, 0, "segments of 256 elements at the bound");
    check_paths<1, counting_work_group_tuning, counting_sub_group_tuning, counting_lane_tuning>(
        offsets_of(0, unit_lengths(bound, 256, 40000)), 0, 1, 1, 0, 0,
        "segments of 256 elements at the bound with one above the cap");
    check_paths<1, counting_work_group_tuning, counting_sub_group_tuning, counting_lane_tuning>(
        offsets_of(0, unit_lengths(bound + 1, 256, 0)), 0, 1, 0, 0, 0, "segments of 256 elements beyond the bound");

    const std::vector<std::int64_t> short_pattern{0, 1, 2, 3, 1, 9, 33}; // 7 elements on average
    check_paths<1, counting_work_group_tuning, counting_sub_group_tuning, counting_lane_tuning>(
        offsets_of(0, repeated_lengths(short_pattern, 60000)), 0, 0, 0, 0, 1, "short segments");
    std::vector<std::int64_t> short_with_long = repeated_lengths(short_pattern, 60000);
    short_with_long.push_back(40000);
    check_paths<1, counting_work_group_tuning, counting_sub_group_tuning, counting_lane_tuning>(
        offsets_of(0, short_with_long), 0, 1, 0, 0, 1, "short segments with one above the cap");
}

// Fix the input size before computing the device geometry so segment ends coincide with the flat
// kernel's work-item, piece and work-group boundaries. Leave unused input at both ends.
void
test_flat_pieces()
{
    const std::int64_t n = 1016000;          // above the last offset for any work-group of up to 16384 elements, below 2^20
    const std::int64_t num_segments = 16108; // 16000 + 7 + 1 + 100 below

    const auto [geometry, max_sub_group_size] = flat_geometry(std::size_t(n));
    const std::int64_t lane = geometry.__inputs_per_item;
    const std::int64_t piece = lane * max_sub_group_size;
    const std::int64_t group = lane * geometry.__work_group_size;

    std::vector<std::int64_t> offsets{37};
    auto add = [&offsets](std::int64_t length) { offsets.push_back(offsets.back() + length); };
    // Advance a full unit if the current offset is already aligned.
    auto to_boundary = [&offsets](std::int64_t unit) { return unit - offsets.back() % unit; };
    auto add_tiny = [&add](std::int64_t count) {
        for (std::int64_t i = 0; i < count; ++i)
            add(i % 4);
    };
    add_tiny(16000);
    add(to_boundary(lane));
    add(to_boundary(piece));
    // Span many work-groups and end exactly on a work-group boundary.
    add(to_boundary(group) + 950000 / group * group);
    add(0);
    add(0);
    add(0);
    add(7);
    add(3 * piece + to_boundary(piece));
    add_tiny(100);
    EXPECT_EQ(num_segments, std::int64_t(offsets.size() - 1), "wrong number of segments in test_flat_pieces");
    EXPECT_TRUE(offsets.back() < n, "the last offset of test_flat_pieces is not below the end of the input");

    check_paths<2, no_work_group_tuning, no_sub_group_tuning>(offsets, n - offsets.back(), 1, 0, 0, 0,
                                                              "the flat path at its pieces");

    // One element in each boundary piece, then a full sub-group of empty segments before the unused suffix.
    offsets = {piece - 1, 2 * piece + 1};
    offsets.resize(2 + max_sub_group_size, 2 * piece + 1);
    check_paths<2, no_work_group_tuning, no_sub_group_tuning>(offsets, n - offsets.back(), 1, 0, 0, 0,
                                                              "singleton piece boundaries and trailing empty segments");
    check_paths<2, no_work_group_tuning, no_sub_group_tuning>({37, n - 1}, 1, 1, 0, 0, 0,
                                                              "one segment spanning multiple flat pieces");
}

// Exercise the flat path's search for the end of a run of equal offsets, both inside pieces and at boundaries.
void
test_flat_empty_runs()
{
#if PSTL_USE_DEBUG
    const std::int64_t n = 300000;
    const std::vector<std::int64_t> runs{32, 65};
#else
    const std::int64_t n = 1016000;
    const std::vector<std::int64_t> runs{31, 32, 33, 64, 65, 1000, 100000};
#endif
    const auto [geometry, max_sub_group_size] = flat_geometry(std::size_t(n));
    const std::int64_t piece = geometry.__inputs_per_item * max_sub_group_size;
    const std::int64_t group = geometry.__inputs_per_item * geometry.__work_group_size;

    for (std::int64_t run : runs)
    {
        for (std::int64_t at : {std::int64_t{0}, piece * 7, piece * 7 + 5, group, group + 1, n})
        {
            for (bool tiny_before : {false, true})
            {
                if (tiny_before && at < 3)
                    continue;

                std::vector<std::int64_t> offsets{0};
                auto add = [&offsets](std::int64_t length) { offsets.push_back(offsets.back() + length); };
                add(at - (tiny_before ? 3 : 0));
                if (tiny_before)
                {
                    add(1);
                    add(2);
                }
                for (std::int64_t i = 0; i < run; ++i)
                    add(0);
                if (at < n)
                {
                    add(3);
                    add(n - offsets.back());
                }
                EXPECT_EQ(n, offsets.back(), "the last offset of test_flat_empty_runs is not the end of the input");

                check_paths<2, no_work_group_tuning, no_sub_group_tuning>(offsets, 0, 1, 0, 0, 0,
                                                                          "the flat path at runs of empty segments");
            }
        }
    }
}

// Check the inclusive cap at both ends of the input.
template <typename Tuning, typename Check>
void
check_capped_segments(const std::vector<std::int64_t>& lengths, std::int64_t cap, Check check)
{
    Tuning::cap = cap;
    for (bool at_start : {true, false})
        for (std::int64_t length : {cap, cap + 1})
        {
            auto capped = lengths;
            capped.insert(at_start ? capped.begin() : capped.end(), length);
            check(offsets_of(11, capped), length > cap ? 1 : 0);
        }
    Tuning::cap = 0;
}

// Test lengths around multiples of 32.
void
test_sub_group_path()
{
    const std::vector<std::int64_t> pattern{0, 1, 2, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 255, 300, 0, 17};
    const std::vector<std::int64_t> lengths = repeated_lengths(pattern, 600);
    std::vector<std::int64_t> with_long = lengths;
    with_long.push_back(5000);
    forced_sub_group_tuning::cap = 0;
    check_paths<3, no_work_group_tuning, forced_sub_group_tuning>(offsets_of(11, with_long), 23, 0, 1, 0, 0,
                                                                  "a sub-group per segment");

    check_capped_segments<forced_sub_group_tuning>(lengths, 1000, [](const auto& offsets, int flat) {
        check_paths<3, no_work_group_tuning, forced_sub_group_tuning>(offsets, 23, flat, 1, 0, 0,
                                                                      "a capped sub-group per segment");
    });
}

// Exercise cooperative reduction of consecutive long segments and a final group with idle lanes.
void
test_lane_path()
{
    check_paths<16, no_work_group_tuning, no_sub_group_tuning, short_lane_tuning>(
        offsets_of(0, {1, 2, 1, 3}), 0, 0, 0, 0, 1, "segments shorter than their sub-group in the lane path");
    std::vector<std::int64_t> short_lengths(8192, 1);
    short_lengths.back() = 33;
    check_paths<11, no_work_group_tuning, no_sub_group_tuning, forced_lane_tuning>(
        offsets_of(0, short_lengths), 0, 0, 0, 0, 1, "a final segment of 33 elements in the lane path");

    const std::vector<std::int64_t> pattern{0, 1, 2, 7, 31, 32, 33, 0, 64, 65, 100, 1, 300, 0, 17, 3};
    std::vector<std::int64_t> lengths = repeated_lengths(pattern, 601);
    for (std::int64_t length = 33; length < 33 + 70; ++length)
        lengths.push_back(length);
    forced_lane_tuning::cap = 0;
    check_paths<11, no_work_group_tuning, no_sub_group_tuning, forced_lane_tuning>(offsets_of(11, lengths), 23, 0, 0, 0,
                                                                                   1, "a work-item per segment");

    check_capped_segments<forced_lane_tuning>(lengths, 1000, [](const auto& offsets, int flat) {
        check_paths<11, no_work_group_tuning, no_sub_group_tuning, forced_lane_tuning>(
            offsets, 23, flat, 0, 0, 1, "a capped work-item per segment");
    });
}

// Force one work-group per segment for a single long segment and uneven lengths including an empty segment.
// At either end of the input, a segment at the cap stays on this path; one element more triggers a flat rerun.
void
test_work_group_path()
{
    forced_work_group_tuning::cap = 0;
    for (const std::vector<std::int64_t>& lengths : {std::vector<std::int64_t>{65536},
                                                     std::vector<std::int64_t>{20000, 0, 7, 13001},
                                                     std::vector<std::int64_t>{5000, 6000, 7000, 8000, 9001}})
    {
        check_paths<4, forced_work_group_tuning, no_sub_group_tuning>(offsets_of(0, lengths), 0, 0, 0, 1, 0,
                                                                      "a work-group per segment");
    }

    const std::vector<std::int64_t> lengths = repeated_lengths({1000, 1500, 0, 800, 1200, 999, 1001}, 300);
    check_capped_segments<forced_work_group_tuning>(lengths, 5000, [](const auto& offsets, int flat) {
        check_paths<4, forced_work_group_tuning, no_sub_group_tuning>(offsets, 23, flat, 0, 1, 0,
                                                                      "a capped work-group per segment");
    });
}

// std::plus<Acc> must add even the first pair of input elements in Acc. Adding them in T instead
// would wrap the unsigned sum or lose the smaller floating-point term.
// Reserve CallNumber through CallNumber + 2 for distinct work-group, flat and lane kernel names.
template <std::size_t CallNumber, typename T, typename Acc>
void
test_accumulator_type_first(Acc init, T big, T small)
{
    const sycl::device device = TestUtils::get_dpcpp_test_policy().queue().get_device();
    if (!gpu_paths() || !TestUtils::has_type_support<Acc>(device))
        return;

    // Include the eight-elements-per-lane boundary for sub-groups of 16 and 32 lanes.
    for (std::size_t n : {std::size_t(128), std::size_t(129), std::size_t(256), std::size_t(257),
                         std::size_t(10000), std::size_t(1) << 20})
    {
        std::vector<T> in(n);
        for (std::size_t i = 0; i < n; ++i)
            in[i] = (i * 7919) % 3 == 0 ? small : big;
        for (int length : {int(n), int(n / 10 + 1), 7})
        {
            std::vector<int> offsets{0};
            while (offsets.back() < int(n))
                offsets.push_back(std::min(offsets.back() + length, int(n)));
            check_reduce<CallNumber, forced_work_group_tuning, no_sub_group_tuning>(
                in, offsets, init, std::plus<Acc>{}, "a work-group per segment with a wider accumulator");
            check_reduce<CallNumber + 1, no_work_group_tuning, no_sub_group_tuning>(
                in, offsets, init, std::plus<Acc>{}, "the flat path with a wider accumulator");
            check_reduce<CallNumber + 2, no_work_group_tuning, no_sub_group_tuning, forced_lane_tuning>(
                in, offsets, init, std::plus<Acc>{}, "a work-item per segment with a wider accumulator");
        }
    }
}

template <typename T, typename Acc, typename BinaryOp>
void
test_standard_arithmetic_operation(Acc init, BinaryOp op, const std::vector<T>& pattern)
{
    static_assert(gpu_rules::__can_use_gpu_v<Acc, T, BinaryOp>);
    std::vector<T> in(4103);
    for (std::size_t i = 0; i < in.size(); ++i)
        in[i] = pattern[i % pattern.size()];
    const std::vector<int> offsets{0, 0, 1, 3, 10, 43, 108, 621, 1027, 4103, 4110};
    path_calls::flat = path_calls::sub_group = path_calls::work_group = path_calls::lane = 0;
    check_reduce<17, forced_work_group_tuning, no_sub_group_tuning>(in, offsets, init, op,
                                                                    "standard mixed-type work-group reduction");
    check_reduce<18, no_work_group_tuning, forced_sub_group_tuning>(in, offsets, init, op,
                                                                    "standard mixed-type sub-group reduction");
    check_reduce<19, no_work_group_tuning, no_sub_group_tuning, forced_lane_tuning>(
        in, offsets, init, op, "standard mixed-type lane reduction");
    check_reduce<20, no_work_group_tuning, no_sub_group_tuning>(in, offsets, init, op,
                                                                "standard mixed-type flat reduction");
    const int calls = gpu_paths() ? 1 : 0;
    EXPECT_TRUE(path_calls::flat == calls && path_calls::sub_group == calls && path_calls::work_group == calls &&
                    path_calls::lane == calls,
                "a standard mixed-type operation must retain the GPU paths");
}

template <template <typename> class Operation, typename T, typename Acc>
void
test_standard_operation_forms(Acc init, const std::vector<T>& pattern)
{
    test_standard_arithmetic_operation(init, Operation<Acc>{}, pattern);
    test_standard_arithmetic_operation(init, Operation<void>{}, pattern);
}

void
test_standard_arithmetic_operations()
{
    const std::vector<std::uint32_t> bits{0x80000001u, 0xaaaaaaaau, 0xffffffffu, 0x55555555u};
    const std::uint64_t high_bit = std::uint64_t{1} << 40;
    const std::vector<std::uint32_t> summands{1'900'000'000u, 1'800'000'000u, 3, 5};
    test_standard_operation_forms<std::plus>(high_bit, summands);
    test_standard_operation_forms<sycl::plus>(high_bit, summands);
    const std::vector<std::uint32_t> factors{1, 1, 1, 1, 1, 1, 1, 2};
    test_standard_operation_forms<std::multiplies>(std::uint64_t{3}, factors);
    test_standard_operation_forms<sycl::multiplies>(std::uint64_t{3}, factors);
    test_standard_operation_forms<std::bit_and>(high_bit | 0xffffffffu, bits);
    test_standard_operation_forms<sycl::bit_and>(high_bit | 0xffffffffu, bits);
    test_standard_operation_forms<std::bit_or>(high_bit, bits);
    test_standard_operation_forms<sycl::bit_or>(high_bit, bits);
    test_standard_operation_forms<std::bit_xor>(high_bit, bits);
    test_standard_operation_forms<sycl::bit_xor>(high_bit, bits);
    const std::vector<int> logical{0, -3, 5, 1};
    test_standard_operation_forms<std::logical_and>(true, logical);
    test_standard_operation_forms<sycl::logical_and>(true, logical);
    test_standard_operation_forms<std::logical_or>(false, logical);
    test_standard_operation_forms<sycl::logical_or>(false, logical);
    test_standard_arithmetic_operation(true, std::logical_and<int>{}, logical);
    test_standard_arithmetic_operation(true, sycl::logical_and<int>{}, logical);
    test_standard_arithmetic_operation(false, std::logical_or<int>{}, logical);
    test_standard_arithmetic_operation(false, sycl::logical_or<int>{}, logical);
    const std::vector<int> extrema{-12, 7, 0, 21, -1};
    test_standard_operation_forms<sycl::minimum>(std::int64_t{5}, extrema);
    test_standard_operation_forms<sycl::maximum>(std::int64_t{-5}, extrema);
    test_standard_arithmetic_operation(std::int64_t{5}, oneapi::dpl::minimum<std::int64_t>{}, extrema);
    test_standard_arithmetic_operation(std::int64_t{-5}, oneapi::dpl::maximum<std::int64_t>{}, extrema);
}

void
test_chunk_boundaries()
{
    const bool gpu = TestUtils::get_dpcpp_test_policy().queue().get_device().is_gpu();
    const std::int64_t chunk = chunks_only_tuning::__chunk_size(gpu, 1);
    auto offsets = offsets_of(0, {0, chunk - 1, 0, chunk, 0, chunk + 1, 0, 2 * chunk + 1, 0});
    std::vector<int> in(static_cast<std::size_t>(offsets.back()));
    EXPECT_EQ(std::size_t(chunk), chunks_only_tuning::__chunk_size(gpu, in.size()), "unexpected chunk size");
    for (std::size_t i = 0; i < in.size(); ++i)
        in[i] = int(i + 1);

    // A mixed-type user operation bypasses GPU dispatch, including the flat path.
    auto sum = [](std::int64_t a, std::int64_t b) { return a + b; };
    static_assert(!gpu_rules::__can_use_gpu_v<std::int64_t, int, decltype(sum)>);
    check_reduce<22, no_work_group_tuning, no_sub_group_tuning, no_lane_tuning, chunks_only_tuning>(
        std::move(in), std::move(offsets), std::int64_t{5}, sum, "chunk boundaries separated by empty segments");
}

void
test_mixed_arithmetic_operation()
{
    path_calls::flat = path_calls::sub_group = path_calls::work_group = path_calls::lane = 0;
    const bit_set_union<std::uint64_t> op;
    const int limit = h::__segmented_reduce_chunk_tuning::__short_segment_max(
        TestUtils::get_dpcpp_test_policy().queue().get_device().is_gpu());
    for (int n : {limit - 1, limit, limit + 1})
    {
        // Give each endpoint a unique bit so the union detects either endpoint being skipped.
        std::vector<int> in(n, 40);
        in.front() = 39;
        in.back() = 41;
        const std::vector<int> offsets{0, 0, n + 1, n + 1};
        check_reduce<15, no_work_group_tuning, no_sub_group_tuning>(in, offsets, std::uint64_t{1}, op,
                                                                    "clamped offsets at the short input limit");
    }
    for (int length : {2, 65, 513, 32769})
    {
        std::vector<int> in(3 * length + 1, 40);
        std::vector<int> offsets{0, 0, 1, length + 1, 2 * length + 1, 3 * length + 1, 3 * length + 5};
        check_reduce<12, forced_work_group_tuning, no_sub_group_tuning>(in, offsets, std::uint64_t{1}, op,
                                                                        "mixed-type operation with work-group tuning");
        check_reduce<13, no_work_group_tuning, forced_sub_group_tuning>(in, offsets, std::uint64_t{1}, op,
                                                                        "mixed-type operation with sub-group tuning");
        check_reduce<14, no_work_group_tuning, no_sub_group_tuning, forced_lane_tuning>(
            in, offsets, std::uint64_t{1}, op, "mixed-type operation with lane tuning");
        check_reduce<15, no_work_group_tuning, no_sub_group_tuning>(in, offsets, std::uint64_t{1}, op,
                                                                    "mixed-type operation with flat tuning");
        check_reduce<21, no_work_group_tuning, no_sub_group_tuning, no_lane_tuning, chunks_only_tuning>(
            in, offsets, std::uint64_t{1}, op, "chunk-only reduction with empty segments");
    }
    EXPECT_TRUE(path_calls::flat == 0 && path_calls::sub_group == 0 && path_calls::work_group == 0 &&
                    path_calls::lane == 0,
                "a mixed-type user operation must not take a path that converts input elements to partials");
}
#endif // TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE

int
main()
{
    bool processed = false;
#if TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
    test_dispatch_rules();
    test_dispatch();
    test_flat_pieces();
    test_flat_empty_runs();
    test_sub_group_path();
    test_work_group_path();
    test_lane_path();
    test_chunk_boundaries();
    test_mixed_arithmetic_operation();
    test_standard_arithmetic_operations();

    // The sum of two values exceeds 32 bits; 2^24 + 1 is not exact in float
    test_accumulator_type_first<5>(std::uint64_t{1}, std::uint32_t{4'000'000'000u}, std::uint32_t{3'000'000'000u});
    test_accumulator_type_first<8>(0.5, 16777216.f, 1.f);
    processed = true;
#endif // TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE

    return TestUtils::done(processed);
}
