// -*- C++ -*-
//===-- reduce_by_segment_offsets.pass.cpp --------------------------------===//
//
// Copyright (C) Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// reduce_by_segment with variable-length segments defined by offsets,
// see rfcs/proposed/segmented_reduce/README.md

#include "support/test_config.h"

#include "oneapi/dpl/execution"
#include "oneapi/dpl/functional"
#include "oneapi/dpl/iterator"
#include "oneapi/dpl/numeric"

#include "support/reduce_serial_impl.h"
#include "support/utils.h"
#include "support/utils_device_copyable.h"

#if TEST_DPCPP_BACKEND_PRESENT
#    include "support/sycl_alloc_utils.h"
#    include "support/utils_sycl.h"
#endif

#include <algorithm>   // std::copy_n, std::fill, std::min, std::max
#include <cstddef>     // std::size_t, std::nullptr_t
#include <cstdint>     // std::int16_t, std::int64_t, std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t
#include <functional>  // std::plus, std::multiplies, std::bit_xor, std::logical_and
#include <iterator>    // std::back_inserter, std::distance, std::iterator_traits, std::random_access_iterator_tag
#include <limits>      // std::numeric_limits
#include <numeric>     // std::iota
#include <random>      // std::mt19937, std::uniform_int_distribution
#include <type_traits> // std::enable_if_t, std::is_same_v, std::is_signed_v
#include <utility>     // std::forward
#include <vector>      // std::vector

static_assert(ONEDPL_HAS_SEGMENTED_ALGORITHMS >= 202611L);

using namespace TestUtils;

// The ways to split the input [0, n) into segments
enum class segments
{
    one,           // a single segment over the whole input
    unit,          // every element is a segment
    equal,         // segments of the same length, the last one crosses the end of the input
    mixed,         // segments of random lengths, an empty one, one of one element and a long one
    all_empty,     // only empty segments
    inner,         // the segments cover only the middle of the input
    out_of_bounds, // the segments cross the ends of the input or lie beyond them
};

// Returns the num_segments + 1 non-decreasing offsets of the segments
template <typename Offset>
std::vector<Offset>
make_offsets(segments kind, std::size_t size, std::mt19937& gen)
{
    const Offset n = size;
    std::vector<Offset> bounds{0};
    auto add = [&bounds](Offset length) { bounds.push_back(bounds.back() + length); };
    switch (kind)
    {
    case segments::one:
        add(n);
        break;
    case segments::unit:
        for (Offset i = 0; i < n; ++i)
            add(Offset{1});
        break;
    case segments::equal:
        while (bounds.back() < n)
            add(1 + n / 10);
        break;
    case segments::mixed:
    {
        // The long segment has three quarters of the input: every operation reduces a long segment
        std::uniform_int_distribution<std::int64_t> length(0, 2 + n / 32);
        auto add_random = [&](Offset end) {
            while (bounds.back() < end)
                add(std::min<Offset>(length(gen), end - bounds.back()));
        };
        add(Offset{0});
        add(std::min<Offset>(1, n));
        add_random(n / 8);
        add(std::min<Offset>(n * 3 / 4, n - bounds.back()));
        add_random(n);
        add(Offset{0});
        break;
    }
    case segments::all_empty:
        bounds.assign(5, n / 2);
        break;
    case segments::inner:
        bounds.assign(1, n / 4);
        while (bounds.back() < n - n / 4)
            add(std::min<Offset>(1 + n / 8, n - n / 4 - bounds.back()));
        break;
    case segments::out_of_bounds:
        // A negative first offset, if representable; the last offset is the largest representable one
        bounds = {std::is_signed_v<Offset> ? Offset(-3) : Offset(n / 4), Offset(n / 3), Offset(n / 2), Offset(n + 2),
                  Offset(n + 5), std::numeric_limits<Offset>::max()};
        break;
    }
    return bounds;
}

// The operation of the overload without a binary operation: the test calls that overload for it, and the reference
// takes it as std::plus<>, the default of the RFC
struct default_operation : std::plus<>
{
};

// The algorithm requires random access iterators, as the RFC does: the forward and bidirectional iterators that the
// test framework makes for the host policies are skipped
struct test_reduce_by_segment_offsets
{
    template <typename Policy, typename InputIt, typename... Args>
    std::enable_if_t<!is_base_of_iterator_category_v<std::random_access_iterator_tag, InputIt>>
    operator()(Policy&&, InputIt, Args&&...)
    {
    }

    template <typename Policy, typename InputIt, typename OutputIt, typename OffsetIt, typename SegmentNum,
              typename Init, typename BinaryOp, typename Out>
    std::enable_if_t<is_base_of_iterator_category_v<std::random_access_iterator_tag, InputIt>>
    operator()(Policy&& exec, InputIt first, InputIt last, OutputIt out_first, OutputIt out_last, OffsetIt offsets,
               SegmentNum num_segments, Init init, BinaryOp op, Out unwritten)
    {
        // The reference runs on copies of the input and the offsets
        const std::vector<typename std::iterator_traits<InputIt>::value_type> input(first, last);
        std::vector<typename std::iterator_traits<OffsetIt>::value_type> offsets_copy;
        if (num_segments > 0)
            std::copy_n(offsets, num_segments + 1, std::back_inserter(offsets_copy));
        std::vector<Out> expected(std::distance(out_first, out_last), unwritten);
        reduce_by_segment_offsets_serial(input.begin(), input.end(), offsets_copy.begin(), num_segments, init, op,
                                         expected.begin());

        auto res = [&] {
            if constexpr (std::is_same_v<BinaryOp, default_operation>)
                return oneapi::dpl::experimental::reduce_by_segment(std::forward<Policy>(exec), first, last, out_first,
                                                                    num_segments, offsets, init);
            else
                return oneapi::dpl::experimental::reduce_by_segment(std::forward<Policy>(exec), first, last, out_first,
                                                                    num_segments, offsets, init, op);
        }();
        EXPECT_EQ_N(expected.begin(), out_first, expected.size(), "wrong result from reduce_by_segment with offsets");
        // The end of the results, which a non-positive number of segments leaves at the start
        EXPECT_EQ(num_segments > 0 ? out_first + num_segments : out_first, res,
                  "wrong iterator returned by reduce_by_segment with offsets");

        std::fill(out_first, out_last, unwritten);
    }
};

// Offsets which are not sorted give negatively sized segments: the results are unspecified, but the input
// must not be accessed out of its bounds
struct test_unordered_offsets
{
    template <typename Policy, typename InputIt, typename... Args>
    std::enable_if_t<!is_base_of_iterator_category_v<std::random_access_iterator_tag, InputIt>>
    operator()(Policy&&, InputIt, Args&&...)
    {
    }

    template <typename Policy, typename InputIt, typename OutputIt, typename OffsetIt, typename SegmentNum,
              typename Init, typename BinaryOp>
    std::enable_if_t<is_base_of_iterator_category_v<std::random_access_iterator_tag, InputIt>>
    operator()(Policy&& exec, InputIt first, InputIt last, OutputIt out_first, OutputIt /*out_last*/,
               OffsetIt offsets, SegmentNum num_segments, Init init, BinaryOp op)
    {
        auto res = oneapi::dpl::experimental::reduce_by_segment(std::forward<Policy>(exec), first, last, out_first, num_segments,
                                                                offsets, init, op);
        EXPECT_EQ(num_segments > 0 ? out_first + num_segments : out_first, res,
                  "wrong iterator returned by reduce_by_segment with unordered offsets");
    }
};

// The offsets of fixed-length segments computed on the fly, which emulates fixed-length segments as the RFC suggests
struct segment_begin
{
    std::int64_t length;

    std::int64_t
    operator()(std::int64_t segment) const
    {
        return segment * length;
    }
};

// An accumulator which only the operation makes from the input elements: the RFC requires the operation for every
// combination of the accumulator, the initial value and the input, but no conversion of an element
struct sum_acc
{
    std::int64_t value;

    sum_acc() = default;
    sum_acc(std::int64_t v, std::nullptr_t) : value(v) {}
    operator std::int64_t() const { return value; }
};

struct sum_acc_plus
{
    sum_acc
    operator()(sum_acc a, int b) const
    {
        return sum_acc(a.value + b, nullptr);
    }
    sum_acc
    operator()(int a, sum_acc b) const
    {
        return sum_acc(a + b.value, nullptr);
    }
    sum_acc
    operator()(int a, int b) const
    {
        return sum_acc(std::int64_t(a) + b, nullptr);
    }
    sum_acc
    operator()(sum_acc a, sum_acc b) const
    {
        return sum_acc(a.value + b.value, nullptr);
    }
};

// An accumulator which can be made from an input element, but with another meaning: bit_set(b) holds the bit pattern
// b, while the operation adds an element i as the bit i. As in std::reduce, a partial result must not start from an
// element converted to the accumulator type
struct bit_set
{
    std::uint64_t bits;

    bit_set() = default;
    bit_set(std::uint64_t b) : bits(b) {}
    operator std::uint64_t() const { return bits; }
};

struct reference_minimum : oneapi::dpl::minimum<std::int64_t>
{
};

struct bit_set_union
{
    static std::uint64_t
    bit(int i)
    {
        return std::uint64_t{1} << i;
    }
    bit_set
    operator()(bit_set a, int b) const
    {
        return bit_set(a.bits | bit(b));
    }
    bit_set
    operator()(int a, bit_set b) const
    {
        return bit_set(bit(a) | b.bits);
    }
    bit_set
    operator()(int a, int b) const
    {
        return bit_set(bit(a) | bit(b));
    }
    bit_set
    operator()(bit_set a, bit_set b) const
    {
        return bit_set(a.bits | b.bits);
    }
};

// An integer accumulator made from a floating-point initial value: an empty segment gets the initial value converted
// to the accumulator, so without its fraction
struct int_sum
{
    std::int64_t value;

    int_sum() = default;
    explicit int_sum(std::int64_t v) : value(v) {}
    int_sum(float f) : value(std::int64_t(f)) {}
    operator float() const { return float(value); }
};

struct int_sum_plus
{
    static std::int64_t
    get(int_sum a)
    {
        return a.value;
    }
    static std::int64_t
    get(float a)
    {
        return std::int64_t(a);
    }
    static std::int64_t
    get(int a)
    {
        return a;
    }
    template <typename A, typename B>
    int_sum
    operator()(A a, B b) const
    {
        return int_sum(get(a) + get(b));
    }
};

template <std::size_t CallNumber, typename T, typename Out, typename Offset, typename SegmentNum, typename Init,
          typename BinaryOp, typename Generator>
void
test_segments(Init init, BinaryOp op, Generator generator, Out unwritten)
{
    std::mt19937 gen(42);
    for (std::size_t n = 0; n <= max_n; n = n <= 16 ? n + 1 : std::size_t(3.1415 * n))
    {
        Sequence<T> in(n, generator);
        const std::vector<Offset> offsets = make_offsets<Offset>(segments::mixed, n, gen);
        const SegmentNum num_segments = offsets.size() - 1;
        Sequence<Out> out(num_segments, [unwritten](std::size_t) { return unwritten; });
        invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                             out.end(), offsets.begin(), num_segments, init, op, unwritten);

        // A non-positive number of segments: the output is not written
        invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                             out.end(), offsets.begin(), SegmentNum(0), init, op, unwritten);
        if constexpr (std::is_signed_v<SegmentNum>)
        {
            invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(),
                                                 out.begin(), out.end(), offsets.begin(), SegmentNum(-1), init,
                                                 op, unwritten);
        }
    }

    // Read-only input; on a device, the kernels are those of the writable input above
    const std::size_t n = 1000;
    Sequence<T> in(n, generator);
    const std::vector<Offset> offsets = make_offsets<Offset>(segments::mixed, n, gen);
    const SegmentNum num_segments = offsets.size() - 1;
    Sequence<Out> out(num_segments, [unwritten](std::size_t) { return unwritten; });
    invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.cbegin(), in.cend(),
                                         out.begin(), out.end(), offsets.begin(), num_segments, init, op,
                                         unwritten);
}

// The segment distributions at the edges, with one operation and one type
template <std::size_t CallNumber>
void
test_edge_segment_distributions()
{
    std::mt19937 gen(42);
    for (std::size_t n = 0; n <= max_n; n = n <= 16 ? n + 1 : std::size_t(3.1415 * n))
    {
        Sequence<int> in(n, [](std::size_t i) { return int(i % 101) - 50; });
        for (segments kind : {segments::one, segments::unit, segments::equal, segments::all_empty})
        {
            const std::vector<int> offsets = make_offsets<int>(kind, n, gen);
            const int num_segments = offsets.size() - 1;
            Sequence<int> out(std::max(num_segments, 1), [](std::size_t) { return -1; });
            invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                                 out.end(), offsets.begin(), num_segments, 5, std::plus<int>{}, -1);
        }
    }
}

// Fixed-length segments, by offsets computed on the fly, which users can write themselves; the last two segments
// cross or lie beyond the end of the input
template <std::size_t CallNumber>
void
test_fixed_length_segments()
{
    for (std::size_t n = 0; n <= max_n; n = n <= 16 ? n + 1 : std::size_t(3.1415 * n))
    {
        Sequence<int> in(n, [](std::size_t i) { return int(i % 101) - 50; });
        for (std::int64_t length : {1, 7, 1000})
        {
            auto offsets = oneapi::dpl::make_transform_iterator(oneapi::dpl::counting_iterator<std::int64_t>(0),
                                                                segment_begin{length});
            const std::int64_t num_segments = n / length + 2;
            Sequence<int> out(num_segments, [](std::size_t) { return -1; });
            invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                                 out.end(), offsets, num_segments, 5, std::plus<int>{}, -1);
        }
    }
}

template <std::size_t CallNumber>
void
test_unordered()
{
    const std::size_t n = 100;
    Sequence<int> in(n, [](std::size_t i) { return int(i % 7); });
    const std::vector<int> offsets{50, 0, 200, -5, 30, 110, 1, 1, 99};
    Sequence<int> out(offsets.size() - 1);
    invoke_on_all_policies<CallNumber>()(test_unordered_offsets(), in.begin(), in.end(), out.begin(), out.end(),
                                         offsets.begin(), int(offsets.size() - 1), 0, std::plus<int>{});
}

// The segment length boundaries are based on the thresholds when the implementation selects different paths
template <std::size_t CallNumber>
void
test_boundaries()
{
    const std::int64_t lengths[] = {511, 512, 513, 4096, 4097, 16384, 16385, 32767, 32768, 32769, 49152, 49153};
    for (std::int64_t short_ones : {0, 42})
    {
        std::vector<std::int64_t> offsets{0};
        for (std::int64_t length : lengths)
        {
            offsets.push_back(offsets.back() + length);
            for (std::int64_t i = 0; i < short_ones; ++i)
                offsets.push_back(offsets.back() + 1);
        }
        const std::int64_t num_segments = offsets.size() - 1;
        Sequence<int> in(offsets.back(), [](std::size_t i) { return int(i % 101) - 50; });
        Sequence<std::int64_t> out(num_segments, [](std::size_t) { return -1; });
        invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                             out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                             std::plus<std::int64_t>{}, std::int64_t{-1});
    }
}

// Segments at the boundaries of the pieces that a sub-group takes on GPUs and of the ranges of their work-groups, each
// of which gives the second kernel one head and one tail: many tiny and empty ones, ones ending exactly at the end of a
// work-item and of a piece, one of hundreds of thousands of elements that crosses many work-groups and ends exactly at
// the end of one, empty segments between, one crossing several pieces up to the end of a piece, the first offset above
// zero and the last one below the end of the input. The boundaries are those of GPUs with sub-groups of 32 and
// work-groups of 256 work-items; the test of the implementation details takes those of the device
template <std::size_t CallNumber>
void
test_pieces()
{
    const std::int64_t n = 1016000;      // above the last offset for any work-group of up to 16384 elements, below 2^20
    const std::int64_t num_segments = 16108; // 16000 + 7 + 1 + 100 below: an average length below 64

    // The elements of a work-item, of a piece and of a work-group
    const std::int64_t lane = 16;
    const std::int64_t piece = 512;
    const std::int64_t group = 4096;

    std::vector<std::int64_t> offsets{37};
    auto add = [&offsets](std::int64_t length) { offsets.push_back(offsets.back() + length); };
    // The length up to the next multiple of unit; a whole unit if the last offset is a multiple already, so never zero
    auto to_boundary = [&offsets](std::int64_t unit) { return unit - offsets.back() % unit; };
    auto add_tiny = [&add](std::int64_t count) {
        for (std::int64_t i = 0; i < count; ++i)
            add(i % 4);
    };
    add_tiny(16000);
    add(to_boundary(lane));
    add(to_boundary(piece));
    // Crosses many work-groups and ends exactly at the end of one
    add(to_boundary(group) + 950000 / group * group);
    add(0);
    add(0);
    add(0);
    add(7);
    add(3 * piece + to_boundary(piece));
    add_tiny(100);
    EXPECT_EQ(num_segments, std::int64_t(offsets.size() - 1), "wrong number of segments in test_pieces");
    EXPECT_TRUE(offsets.back() < n, "the last offset of test_pieces is not below the end of the input");

    Sequence<int> in(n, [](std::size_t i) { return int(i % 101) - 50; });
    Sequence<std::int64_t> out(num_segments, [](std::size_t) { return -1; });
    invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                         out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                         std::plus<std::int64_t>{}, std::int64_t{-1});
}

// Long runs of empty segments, which the flat path on GPUs skips by a search once a sub-group of them begins at one
// element: runs about the sub-group size and far longer, at the start of the input, of a piece and of a work-group,
// inside a piece and at the end of the input, after a long segment or after tiny ones, and before a short segment
template <std::size_t CallNumber>
void
test_empty_runs()
{
#if PSTL_USE_DEBUG
    // Debug builds take a smaller input and fewer run lengths, to keep the test fast
    const std::int64_t n = 300000; // above the path of a work-group per segment
    const std::vector<std::int64_t> runs{32, 65};
#else
    const std::int64_t n = 1016000;
    const std::vector<std::int64_t> runs{31, 32, 33, 64, 65, 1000, 100000};
#endif
    // The elements of a piece and of a work-group on GPUs with sub-groups of 32 and work-groups of 256 work-items
    const std::int64_t piece = 512;
    const std::int64_t group = 4096;

    Sequence<int> in(n, [](std::size_t i) { return int(i % 101) - 50; });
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
                EXPECT_EQ(n, offsets.back(), "the last offset of test_empty_runs is not the end of the input");

                const std::int64_t num_segments = std::int64_t(offsets.size() - 1);
                Sequence<std::int64_t> out(num_segments, [](std::size_t) { return -1; });
                invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                                     out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                                     std::plus<std::int64_t>{}, std::int64_t{-1});
            }
        }
    }
}

// Short segments on average, which the lane per segment path on GPUs takes, with longer ones among them: a work-item
// reduces a short segment and its sub-group the longer ones, a run of long ones fills whole sub-groups, and above 2^16
// elements one longer than 2^15 sends the input to the flat path
template <std::size_t CallNumber>
void
test_short_segments_with_long_ones()
{
    std::mt19937 gen(42);
    std::uniform_int_distribution<std::int64_t> tiny_length(0, 3);
    for (std::int64_t n : {std::int64_t{65536}, std::int64_t{300000}})
    {
        for (std::int64_t longest : {std::int64_t{33}, std::int64_t{1000}, n / 8})
        {
            std::vector<std::int64_t> offsets{0};
            auto add = [&offsets](std::int64_t length) { offsets.push_back(offsets.back() + length); };
            auto add_tiny = [&](std::int64_t end) {
                while (offsets.back() < end)
                    add(std::min(tiny_length(gen), end - offsets.back()));
            };
            add_tiny(n / 4);
            add(32);
            add(33);
            add(longest);
            add_tiny(n / 2);
            for (std::int64_t length = 40; length < 80; ++length)
                add(length);
            add_tiny(n);
            const std::int64_t num_segments = offsets.size() - 1;
            EXPECT_TRUE(n < 2 * num_segments, "the segments of test_short_segments_with_long_ones are not short on average");

            Sequence<int> in(n, [](std::size_t i) { return int(i % 101) - 50; });
            Sequence<std::int64_t> out(num_segments, [](std::size_t) { return -1; });
            invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                                 out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                                 std::plus<std::int64_t>{}, std::int64_t{-1});
        }
    }
}

// Many segments of a small input, which the GPU path of a sub-group per segment takes: lengths up to 300 around
// multiples of the sub-group size, empty segments among them, one segment longer than the others, the first offset
// above zero and the last one below the end of the input
template <std::size_t CallNumber>
void
test_sub_group_per_segment()
{
    const std::vector<std::int64_t> lengths{0, 1, 2, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 255, 300, 0, 17};
    std::vector<std::int64_t> offsets{11};
    for (std::size_t i = 0; i < 600; ++i)
        offsets.push_back(offsets.back() + lengths[i % lengths.size()]);
    offsets.push_back(offsets.back() + 5000);
    const std::int64_t num_segments = std::int64_t(offsets.size() - 1);
    const std::int64_t n = offsets.back() + 23;

    Sequence<int> in(std::size_t(n), [](std::size_t i) { return int(i % 101) - 50; });
    Sequence<std::int64_t> out(std::size_t(num_segments), [](std::size_t) { return -1; });
    invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                         out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                         std::plus<std::int64_t>{}, std::int64_t{-1});
}

// Few long segments, which the GPU path of a work-group per segment takes in its large work-groups: one segment up to
// the bound of that path, a few uneven ones with an empty one among them; lengths are not multiples of the
// work-group size
template <std::size_t CallNumber>
void
test_few_long_segments()
{
    const std::vector<std::vector<std::int64_t>> cases{{65536}, {20000, 0, 7, 13001}, {5000, 6000, 7000, 8000, 9001}};
    for (const std::vector<std::int64_t>& lengths : cases)
    {
        std::vector<std::int64_t> offsets{0};
        for (std::int64_t length : lengths)
            offsets.push_back(offsets.back() + length);
        const std::int64_t num_segments = std::int64_t(offsets.size() - 1);
        const std::int64_t n = offsets.back();

        Sequence<int> in(std::size_t(n), [](std::size_t i) { return int(i % 101) - 50; });
        Sequence<std::int64_t> out(std::size_t(num_segments), [](std::size_t) { return -1; });
        invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                             out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                             std::plus<std::int64_t>{}, std::int64_t{-1});
    }
}

// Segments of the given lengths, the first offset at first_offset, tail elements after the last segment
template <std::size_t CallNumber>
void
test_segment_lengths(const std::vector<std::int64_t>& lengths, std::int64_t first_offset, std::int64_t tail)
{
    std::vector<std::int64_t> offsets{first_offset};
    for (std::int64_t length : lengths)
        offsets.push_back(offsets.back() + length);
    const std::int64_t num_segments = std::int64_t(offsets.size() - 1);
    const std::int64_t n = offsets.back() + tail;

    Sequence<int> in(std::size_t(n), [](std::size_t i) { return int(i % 101) - 50; });
    Sequence<std::int64_t> out(std::size_t(num_segments), [](std::size_t) { return -1; });
    invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), in.begin(), in.end(), out.begin(),
                                         out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                         std::plus<std::int64_t>{}, std::int64_t{-1});
}

// Segments of one length (unit) up to a total of n elements, the last one shorter; if long_length is not zero, the
// first segment has that length and takes the elements of the units after it
std::vector<std::int64_t>
make_unit_lengths(std::int64_t n, std::int64_t unit, std::int64_t long_length)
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

template <typename T>
void
add_segment(std::vector<T>& lengths, T length, bool at_start)
{
    if (at_start)
        lengths.insert(lengths.begin(), length);
    else
        lengths.push_back(length);
}

// Inputs above the small ones, which the GPU paths of a sub-group and of a work-group per segment take only with a
// guard: a segment longer than the cap of the path is left to the flat path, which then reduces all segments. The
// other segments are short, empty ones among them. A long segment is at the cap of its path, just above it and far
// above it, at the start and at the end of the input
template <std::size_t CallNumber>
void
test_guarded_per_segment()
{
    // 2000 segments of up to a thousand elements, some 440000 elements in all
    const std::vector<std::int64_t> short_lengths{0, 1, 63, 64, 100, 200, 500, 1000, 33};
    std::vector<std::int64_t> sub_group_lengths;
    for (std::size_t i = 0; i < 2000; ++i)
        sub_group_lengths.push_back(short_lengths[i % short_lengths.size()]);

    // 300 segments of about a thousand elements, some 280000 elements in all: few enough and short enough for the
    // path of a work-group per segment to take them also with one long segment added
    const std::vector<std::int64_t> long_lengths{1000, 1500, 0, 800, 1200, 999, 1001};
    std::vector<std::int64_t> work_group_lengths;
    for (std::size_t i = 0; i < 300; ++i)
        work_group_lengths.push_back(long_lengths[i % long_lengths.size()]);

    // All segments below the caps
    test_segment_lengths<CallNumber>(sub_group_lengths, 11, 23);
    test_segment_lengths<CallNumber>(work_group_lengths, 11, 23);

    // One long segment at the cap, just above it and far above it; the cap is 2^15 elements for a sub-group, 2^17 for a
    // work-group
    for (bool at_start : {true, false})
    {
        for (std::int64_t length : {std::int64_t(1) << 15, (std::int64_t(1) << 15) + 1, std::int64_t(100000)})
        {
            std::vector<std::int64_t> lengths = sub_group_lengths;
            // Not insert(at_start ? begin() : end(), length): GCC 15 reports a false -Warray-bounds for it
            add_segment(lengths, length, at_start);
            test_segment_lengths<CallNumber>(lengths, 11, 23);
        }
        for (std::int64_t length : {std::int64_t(1) << 17, (std::int64_t(1) << 17) + 1, std::int64_t(300000)})
        {
            std::vector<std::int64_t> lengths = work_group_lengths;
            // Not insert(at_start ? begin() : end(), length): GCC 15 reports a false -Warray-bounds for it
            add_segment(lengths, length, at_start);
            test_segment_lengths<CallNumber>(lengths, 11, 23);
        }
    }
}

// The upper bound of the guarded inputs, 2^23 elements, and one element above it, which the flat path takes: segments of
// 256 elements for the sub-group path, also with a segment above its cap
template <std::size_t CallNumber>
void
test_guarded_input_bound()
{
    const std::int64_t bound = std::int64_t(1) << 23;
    for (std::int64_t n : {bound, bound + 1})
    {
        for (std::int64_t long_length : {std::int64_t(0), std::int64_t(40000)})
            test_segment_lengths<CallNumber>(make_unit_lengths(n, 256, long_length), 0, 0);
    }
}

// The input is the middle of a larger sequence, whose other elements are poison: a read out of the bounds of the input
// changes a result
constexpr std::size_t guard_length = 1000;
constexpr int poison = 1000000;

template <std::size_t CallNumber>
void
test_input_bounds()
{
    std::mt19937 gen(42);
    for (std::size_t n : {1, 1000, 50000})
    {
        Sequence<int> guarded(n + 2 * guard_length, [n](std::size_t i) {
            return i < guard_length || i >= guard_length + n ? poison : int(i % 101) - 50;
        });
        for (segments kind : {segments::mixed, segments::inner, segments::out_of_bounds})
        {
            // Not const: the iterators of the other tests of the paths, whose kernels it shares
            std::vector<std::int64_t> offsets = make_offsets<std::int64_t>(kind, n, gen);
            const std::int64_t num_segments = offsets.size() - 1;
            Sequence<std::int64_t> out(std::max<std::size_t>(num_segments, 1), [](std::size_t) { return -1; });
            invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_offsets(), guarded.begin() + guard_length,
                                                 guarded.begin() + guard_length + n, out.begin(), out.end(),
                                                 offsets.begin(), num_segments, std::int64_t{5},
                                                 std::plus<std::int64_t>{}, std::int64_t{-1});
        }
    }
}

#if TEST_DPCPP_BACKEND_PRESENT
// USM pointers and sycl::buffer iterators: the tests with host iterators above do not reach them
template <sycl::usm::alloc alloc_type, std::size_t CallNumber>
void
test_usm()
{
    auto policy = TestUtils::get_dpcpp_test_policy<CallNumber>();
    sycl::queue q = policy.queue();
    const std::size_t n = 20000; // some segments are long, beyond the chunk length of the device implementation
    std::mt19937 gen(42);
    // The input is guarded by poison on both sides, as in test_input_bounds
    std::vector<int> in(n + 2 * guard_length, poison);
    std::iota(in.begin() + guard_length, in.begin() + guard_length + n, -500);
    for (segments kind : {segments::mixed, segments::all_empty})
    {
        std::vector<int> offsets = make_offsets<int>(kind, n, gen);
        const int num_segments = offsets.size() - 1;
        std::vector<int> expected(num_segments), result(num_segments);
        reduce_by_segment_offsets_serial(in.begin() + guard_length, in.begin() + guard_length + n, offsets.begin(),
                                         num_segments, 5, std::plus<int>{}, expected.begin());

        TestUtils::usm_data_transfer<alloc_type, int> in_usm(q, in.begin(), in.end());
        TestUtils::usm_data_transfer<alloc_type, int> offsets_usm(q, offsets.begin(), offsets.end());
        TestUtils::usm_data_transfer<alloc_type, int> out_usm(q, num_segments);
        auto res = oneapi::dpl::experimental::reduce_by_segment(policy,
                                                                in_usm.get_data() + guard_length,
                                                                in_usm.get_data() + guard_length + n, out_usm.get_data(),
                                                                num_segments, offsets_usm.get_data(), 5, std::plus<int>{});
        EXPECT_EQ(out_usm.get_data() + num_segments, res, "wrong iterator returned by reduce_by_segment with USM");
        out_usm.retrieve_data(result.begin());
        EXPECT_EQ_N(expected.begin(), result.begin(), num_segments, "wrong result from reduce_by_segment with USM");
    }
}

// USM pointers, which the device implementation loads by vectors: segments of lengths 0..7, 31..33, 35..40, 63..65,
// 127..129 and 250..257 from unaligned positions (the first offset is odd), to reach the head and the tail of the
// vectors; for elements of 4 and of 8 bytes, whose vectors differ
template <sycl::usm::alloc alloc_type, typename T, std::size_t CallNumber>
void
test_usm_vector_edges()
{
    auto policy = TestUtils::get_dpcpp_test_policy<CallNumber>();
    sycl::queue q = policy.queue();
    const std::vector<int> lengths{0,  1,  2,  3,  4,   5,   6,   7,   31,  32,  33,  35,  36,  37,  38,  39, 40,
                                   63, 64, 65, 127, 128, 129, 250, 251, 252, 253, 254, 255, 256, 257};
    std::vector<int> offsets{3};
    for (int round = 0; round < 3; ++round)
        for (int length : lengths)
            offsets.push_back(offsets.back() + length + round);
    const int num_segments = offsets.size() - 1;
    const std::size_t n = offsets.back() + 5;
    std::vector<T> in(n + 2 * guard_length, poison);
    for (std::size_t i = 0; i < n; ++i)
        in[guard_length + i] = int(i % 13) - 6;
    std::vector<T> expected(num_segments), result(num_segments);
    reduce_by_segment_offsets_serial(in.begin() + guard_length, in.begin() + guard_length + n, offsets.begin(),
                                     num_segments, T(5), std::plus<T>{}, expected.begin());

    TestUtils::usm_data_transfer<alloc_type, T> in_usm(q, in.begin(), in.end());
    TestUtils::usm_data_transfer<alloc_type, int> offsets_usm(q, offsets.begin(), offsets.end());
    TestUtils::usm_data_transfer<alloc_type, T> out_usm(q, num_segments);
    auto res = oneapi::dpl::experimental::reduce_by_segment(policy,
                                                            in_usm.get_data() + guard_length, in_usm.get_data() + guard_length + n,
                                                            out_usm.get_data(), num_segments, offsets_usm.get_data(), T(5),
                                                            std::plus<T>{});
    EXPECT_EQ(out_usm.get_data() + num_segments, res,
              "wrong iterator returned by reduce_by_segment with USM at the vector edges");
    out_usm.retrieve_data(result.begin());
    EXPECT_EQ_N(expected.begin(), result.begin(), num_segments,
                "wrong result from reduce_by_segment with USM at the vector edges");
}

template <std::size_t CallNumber>
void
test_buffer()
{
    auto policy = TestUtils::get_dpcpp_test_policy<CallNumber>();
    const std::size_t n = 20000; // some segments are long, beyond the chunk length of the device implementation
    std::mt19937 gen(42);
    // The input is guarded by poison on both sides, as in test_input_bounds
    std::vector<int> in(n + 2 * guard_length, poison);
    std::iota(in.begin() + guard_length, in.begin() + guard_length + n, -500);
    for (segments kind : {segments::mixed, segments::all_empty})
    {
        std::vector<int> offsets = make_offsets<int>(kind, n, gen);
        const int num_segments = offsets.size() - 1;
        std::vector<int> expected(num_segments), result(num_segments, -1);
        reduce_by_segment_offsets_serial(in.begin() + guard_length, in.begin() + guard_length + n, offsets.begin(),
                                         num_segments, 5, std::plus<int>{}, expected.begin());
        {
            sycl::buffer<int> in_buf(in.data(), in.size());
            sycl::buffer<int> offsets_buf(offsets.data(), offsets.size());
            sycl::buffer<int> out_buf(result.data(), result.size());
            auto res = oneapi::dpl::experimental::reduce_by_segment(policy,
                                                                    oneapi::dpl::begin(in_buf) + guard_length,
                                                                    oneapi::dpl::begin(in_buf) + guard_length + n,
                                                                    oneapi::dpl::begin(out_buf), num_segments,
                                                                    oneapi::dpl::begin(offsets_buf), 5, std::plus<int>{});
            EXPECT_EQ(oneapi::dpl::begin(out_buf) + num_segments, res,
                      "wrong iterator returned by reduce_by_segment with sycl::buffer");
        }
        EXPECT_EQ_N(expected.begin(), result.begin(), num_segments,
                    "wrong result from reduce_by_segment with sycl::buffer");
    }
}

#endif // TEST_DPCPP_BACKEND_PRESENT

// Counting iterators help cover input with specific difference types.
template <std::size_t CallNumber>
void
test_counting_input()
{
    std::vector<int> offsets{0};
    for (int length : {100000, 70000})
    {
        offsets.push_back(offsets.back() + length);
        for (int i = 0; i < 500; ++i)
            offsets.push_back(offsets.back() + 1 + i % 3);
    }
    const int num_segments = offsets.size() - 1;
    const oneapi::dpl::counting_iterator<int> first(0);
    std::vector<std::int64_t> out(num_segments, -1);
    test_reduce_by_segment_offsets()(oneapi::dpl::execution::par_unseq, first, first + offsets.back(), out.begin(),
                                     out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                     std::plus<std::int64_t>{}, std::int64_t{-1});
#if TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
    std::fill(out.begin(), out.end(), -1);
    auto policy = TestUtils::get_dpcpp_test_policy<CallNumber>();
    test_reduce_by_segment_offsets()(policy,
                                     first, first + offsets.back(), out.begin(), out.end(), offsets.begin(),
                                     num_segments, std::int64_t{5}, std::plus<std::int64_t>{}, std::int64_t{-1});
#endif // TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
}

// More segments than a 16-bit difference type can count
template <std::size_t CallNumber>
void
test_narrow_counting_input()
{
    const int n = 1000, num_segments = 40000;
    std::vector<int> offsets(num_segments + 1, n);
    offsets[0] = 0;
    const oneapi::dpl::counting_iterator<std::int16_t> first(0);
    std::vector<std::int64_t> out(num_segments, -1);
    test_reduce_by_segment_offsets()(oneapi::dpl::execution::par_unseq, first, first + n, out.begin(), out.end(),
                                     offsets.begin(), num_segments, std::int64_t{5}, std::plus<std::int64_t>{},
                                     std::int64_t{-1});
#if TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
    std::fill(out.begin(), out.end(), -1);
    auto policy = TestUtils::get_dpcpp_test_policy<CallNumber>();
    test_reduce_by_segment_offsets()(policy, first, first + n,
                                     out.begin(), out.end(), offsets.begin(), num_segments, std::int64_t{5},
                                     std::plus<std::int64_t>{}, std::int64_t{-1});
#endif // TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
}

// 8-bit values, accumulator and results, and enough segments for the kernels of __parallel_for which would vectorize
// over 8-bit values: the bricks of a device reduce whole segments or chunks and must not be vectorized
template <std::size_t CallNumber>
void
test_small_types()
{
    // Short segments, so that they are reduced one per work-item, and one long segment, so that the partial results of
    // its chunks are combined, one work-item per segment again; it is at an odd index, which a vectorized combination
    // would skip
    const std::size_t num_segments = 1 << 19;
    std::mt19937 gen(42);
    std::uniform_int_distribution<std::int64_t> length(0, 16);
    std::vector<std::int64_t> offsets(num_segments + 1, 0);
    for (std::size_t i = 0; i < num_segments; ++i)
        offsets[i + 1] = offsets[i] + (i == num_segments / 2 + 1 ? 100000 : length(gen));
    std::vector<std::uint8_t> in(offsets.back());
    for (std::size_t i = 0; i < in.size(); ++i)
        in[i] = i * 7919 % 251;
    std::vector<std::uint8_t> out(num_segments, 0xFF);
    // The number of segments of the signed difference type of the offsets, as a size_t one is converted to index them
    const std::int64_t m = num_segments;
    test_reduce_by_segment_offsets()(oneapi::dpl::execution::par_unseq, in.begin(), in.end(), out.begin(), out.end(),
                                     offsets.begin(), m, std::uint8_t{5}, std::bit_xor<std::uint8_t>{},
                                     std::uint8_t{0xFF});
#if TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
    auto policy = TestUtils::get_dpcpp_test_policy<CallNumber>();
    test_reduce_by_segment_offsets()(policy, in.begin(), in.end(),
                                     out.begin(), out.end(), offsets.begin(), m, std::uint8_t{5},
                                     std::bit_xor<std::uint8_t>{}, std::uint8_t{0xFF});
#endif // TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
}

int
main()
{
#if ONEDPL_FPGA_DEVICE
    // reduce_by_segment with offsets does not support FPGA policies
    return done(0);
#else
    // The operations: the ones of the RFC (sum, min, max, product, logical), the accumulator types of its
    // examples, and the ones of the other reduction tests (a user-defined type, an accumulator which is not
    // default-constructible, bitwise operations)

    // Sum; the initial value is not the identity
    test_segments<0, int, int, int, int>(5, std::plus<int>{}, [](std::size_t i) { return int(i % 101) - 50; }, -1);

    // Sum of 32-bit values by the overload without a binary operation: its std::plus<> deduces the 64-bit accumulator
    // from the initial value, where std::plus<std::uint32_t> would wrap around. A partial result may start from the
    // operation on two elements, which adds them in 32 bits as in std::reduce, so two elements fit in 32 bits
    test_segments<1, std::uint32_t, std::uint64_t, std::int64_t, std::size_t>(
        std::uint64_t{1}, default_operation{}, [](std::size_t i) { return std::uint32_t(2'000'000'000u + i % 1000); },
        std::uint64_t{0});

    // Sum of a user-defined type
    test_segments<2, MatrixPoint<float>, MatrixPoint<float>, std::uint32_t, std::int64_t>(
        MatrixPoint<float>(1, 2), std::plus<>{},
        [](std::size_t i) { return MatrixPoint<float>(i % 7, i % 3); }, MatrixPoint<float>(-1, -1));

    // Sum with an accumulator which is not default-constructible
    test_segments<3, int, int, int, std::int64_t>(
        NoDefaultCtorWrapper<int>(5), std::plus<NoDefaultCtorWrapper<int>>{},
        [](std::size_t i) { return int(i % 101) - 50; }, -1);

    // Sum into an accumulator which cannot be made from an input element
    test_segments<4, int, std::int64_t, std::int64_t, int>(
        sum_acc(5, nullptr), sum_acc_plus{}, [](std::size_t i) { return int(i % 101) - 50; }, std::int64_t{-1});

    // Results of 1 byte, which the writes of the initial value for an empty input take in vectors
    test_segments<5, std::uint8_t, std::uint8_t, int, int>(
        std::uint8_t{3}, std::plus<std::uint8_t>{}, [](std::size_t i) { return std::uint8_t(i % 7); },
        std::uint8_t{255});

#if !PSTL_USE_DEBUG
    // Debug builds skip the other operations and types, and further below the vector edges of 64-bit values: with the
    // debug information of every kernel, the binary of the whole test would exceed 2 GB

    // Minimum; the initial value is the identity for the input (not the infinity, which EXPECT_EQ_N cannot compare)
    test_segments<6, float, float, std::uint64_t, int>(
        std::numeric_limits<float>::max(), oneapi::dpl::minimum<float>{},
        [](std::size_t i) { return float((i * 7919) % 1000) - 500.f; }, -1.f);

    // Maximum with a lambda, as in the example of the RFC
    test_segments<7, int, int, std::int64_t, std::uint32_t>(
        std::numeric_limits<int>::lowest(), [](int a, int b) { return std::max(a, b); },
        [](std::size_t i) { return int((i * 7919) % 1000) - 500; }, 0);

    // Product, wrapping around in 32 bits
    test_segments<8, std::uint32_t, std::uint32_t, int, std::int64_t>(
        std::uint32_t{1}, std::multiplies<>{}, [](std::size_t i) { return std::uint32_t(i % 13 + 1); },
        std::uint32_t{0});

    // Logical and with the bool accumulator
    test_segments<9, int, int, int, int>(
        true, std::logical_and<>{}, [](std::size_t i) { return int(i % 97 != 0); }, -1);

    // Bitwise exclusive or
    test_segments<10, std::uint64_t, std::uint64_t, std::uint32_t, std::size_t>(
        std::uint64_t{0}, std::bit_xor<std::uint64_t>{},
        [](std::size_t i) { return std::uint64_t(i) * 0x9E3779B97F4A7C15ull; }, std::uint64_t{1});

    // Set union into an accumulator which can be made from an input element, but with another meaning
    test_segments<11, int, std::uint64_t, std::uint32_t, std::int64_t>(
        bit_set(1), bit_set_union{}, [](std::size_t i) { return int(32 + (i * 7) % 32); }, std::uint64_t{0});

    // An accumulator which cannot keep the fraction of the initial value: an empty segment gets the initial value
    // converted to the accumulator type (2), not the initial value itself (2.5)
    test_segments<12, int, float, std::int64_t, int>(
        2.5f, int_sum_plus{}, [](std::size_t i) { return int(i % 101) - 50; }, -1.f);

    // Results of 2 bytes, as above
    test_segments<13, std::uint16_t, std::uint16_t, std::int64_t, int>(
        std::uint16_t{3}, std::plus<std::uint16_t>{}, [](std::size_t i) { return std::uint16_t(i % 1000); },
        std::uint16_t{65535});

    // Sum of float values with an int initial value, by the overload without a binary operation: its std::plus<> adds
    // in float, where std::plus<int> would drop the fractions. The sums are exact in any order
    test_segments<14, float, float, int, int>(
        1, default_operation{}, [](std::size_t i) { return float(i % 7) * 0.25f; }, -1.f);
#endif // !PSTL_USE_DEBUG

    test_unordered<15>();
    test_edge_segment_distributions<16>();
    test_fixed_length_segments<17>();
    test_counting_input<18>();
    test_narrow_counting_input<19>();
    test_small_types<20>();

    test_segments<27, int, std::int64_t, int, int>(
        std::int64_t{5}, oneapi::dpl::minimum<std::int64_t>{}, [](std::size_t i) { return int(i % 101) - 50; },
        std::int64_t{-100});
    test_segments<28, int, std::int64_t, int, int>(
        std::int64_t{-5}, oneapi::dpl::maximum<std::int64_t>{}, [](std::size_t i) { return int(i % 101) - 50; },
        std::int64_t{-100});
    test_segments<29, int, std::int64_t, int, int>(
        std::int64_t{5}, reference_minimum{}, [](std::size_t i) { return int(i % 101) - 50; }, std::int64_t{-100});

    // The tests of the paths call the algorithm with the same types: one call number lets them share its kernels
    test_boundaries<21>();
    test_input_bounds<21>();
    test_pieces<21>();
    test_empty_runs<21>();
    test_short_segments_with_long_ones<21>();
    test_sub_group_per_segment<21>();
    test_few_long_segments<21>();
    test_guarded_per_segment<21>();
    test_guarded_input_bound<21>();

#if TEST_DPCPP_BACKEND_PRESENT
    // Shared and device USM give the same pointer types: one call number lets them share the kernels
    test_usm<sycl::usm::alloc::shared, 22>();
    test_usm<sycl::usm::alloc::device, 22>();
    test_usm_vector_edges<sycl::usm::alloc::device, int, 23>();
    test_buffer<24>();
#if !PSTL_USE_DEBUG
    // Not in debug builds (see above)
    test_usm_vector_edges<sycl::usm::alloc::device, std::int64_t, 25>();
#endif // !PSTL_USE_DEBUG
#endif

    return done();
#endif // ONEDPL_FPGA_DEVICE
}
