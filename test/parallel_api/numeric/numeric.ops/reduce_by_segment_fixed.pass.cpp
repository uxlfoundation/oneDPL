// -*- C++ -*-
//===-- reduce_by_segment_fixed.pass.cpp ----------------------------------===//
//
// Copyright (C) UXL Foundation Contributors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// reduce_by_segment with segments of a fixed length, see rfcs/proposed/segmented_reduce/README.md

#include "support/test_config.h"

#include "oneapi/dpl/execution"
#include "oneapi/dpl/functional"
#include "oneapi/dpl/iterator"
#include "oneapi/dpl/numeric"

#include "support/reduce_serial_impl.h"
#include "support/utils.h"
#include "support/utils_device_copyable.h"

#if TEST_DPCPP_BACKEND_PRESENT
#    include "support/utils_sycl.h"
#endif

#include <algorithm>   // std::fill, std::max, std::min
#include <cstddef>     // std::size_t
#include <cstdint>     // std::int8_t, std::int16_t, std::int64_t, std::uint8_t, std::uint32_t, std::uint64_t
#include <functional>  // std::plus, std::bit_xor
#include <iterator>    // std::distance, std::iterator_traits, std::random_access_iterator_tag
#include <limits>      // std::numeric_limits
#include <string>      // std::string, std::to_string
#include <type_traits> // std::decay_t, std::enable_if_t, std::invoke_result_t, std::is_same_v, std::is_signed_v
#include <utility>     // std::forward, std::move, std::pair
#include <vector>      // std::vector

using namespace TestUtils;

#if TEST_DPCPP_BACKEND_PRESENT
struct device_copyable_plus
{
    device_copyable_plus() = default;
    device_copyable_plus(const device_copyable_plus&) {}
    int
    operator()(int a, int b) const
    {
        return a + b;
    }
};

template <>
struct sycl::is_device_copyable<device_copyable_plus> : std::true_type
{
};
#endif

template <typename T>
bool
is_negative(T value)
{
    if constexpr (std::is_signed_v<T>)
        return value < 0;
    else
        return false;
}

// The reference, from the definition of the RFC: segment s is [s * length, (s + 1) * length) intersected with the
// input; no segments or a negative length write nothing
template <typename InputIt, typename SegmentNum, typename SegmentLength, typename Init, typename BinaryOp,
          typename OutputIt>
void
reduce_by_segment_fixed_serial(InputIt first, InputIt last, SegmentNum num_segments, SegmentLength segment_length,
                               Init init, BinaryOp op, OutputIt result)
{
    using Acc = std::decay_t<std::invoke_result_t<BinaryOp&, Init, typename std::iterator_traits<InputIt>::reference>>;
    if (num_segments <= 0 || is_negative(segment_length))
        return;

    const std::uint64_t n = last - first;
    const std::uint64_t length = std::uint64_t(segment_length);
    for (std::uint64_t s = 0; s < std::uint64_t(num_segments); ++s)
    {
        Acc acc = init;
        // The segments from n / length on start at or past the end of the input (for a non-zero length)
        if (length != 0 && s <= n / length)
        {
            const std::uint64_t begin = s * length;
            const std::uint64_t end = std::min(n, begin + std::min(length, n));
            for (std::uint64_t i = begin; i < end; ++i)
                acc = op(std::move(acc), first[i]);
        }
        result[s] = std::move(acc);
    }
}

// The operation of the overload without a binary operation: the test calls that overload for it, and the reference
// takes it as std::plus<>, the default of the RFC
struct default_operation : std::plus<>
{
};

// The algorithm requires random access iterators: the forward and bidirectional iterators that the test framework
// makes for the host policies are skipped
struct test_reduce_by_segment_fixed
{
    template <typename Policy, typename InputIt, typename... Args>
    std::enable_if_t<!is_base_of_iterator_category_v<std::random_access_iterator_tag, InputIt>>
    operator()(Policy&&, InputIt, Args&&...)
    {
    }

    template <typename Policy, typename InputIt, typename OutputIt, typename SegmentNum, typename SegmentLength,
              typename Init, typename BinaryOp, typename Out>
    std::enable_if_t<is_base_of_iterator_category_v<std::random_access_iterator_tag, InputIt>>
    operator()(Policy&& exec, InputIt first, InputIt last, OutputIt out_first, OutputIt out_last,
               SegmentNum num_segments, SegmentLength segment_length, Init init, BinaryOp op, Out unwritten)
    {
        // The reference runs on a copy of the input
        const std::vector<typename std::iterator_traits<InputIt>::value_type> input(first, last);
        std::vector<Out> expected(std::distance(out_first, out_last), unwritten);
        reduce_by_segment_fixed_serial(input.begin(), input.end(), num_segments, segment_length, init, op,
                                       expected.begin());

        auto res = [&] {
            if constexpr (std::is_same_v<BinaryOp, default_operation>)
                return oneapi::dpl::experimental::reduce_by_segment(std::forward<Policy>(exec), first, last, out_first,
                                                                    num_segments, segment_length, init);
            else
                return oneapi::dpl::experimental::reduce_by_segment(std::forward<Policy>(exec), first, last, out_first,
                                                                    num_segments, segment_length, init, op);
        }();
        const std::string where = " (n = " + std::to_string(input.size()) + ", num_segments = " +
                                  std::to_string(std::int64_t(num_segments)) + ", segment_length = " +
                                  std::to_string(std::int64_t(segment_length)) + ")";
        EXPECT_EQ_N(expected.begin(), out_first, expected.size(),
                    ("wrong result from reduce_by_segment with fixed-length segments" + where).c_str());
        // The end of the results; no segments or a negative length leave it at the start
        const bool writes = num_segments > 0 && !is_negative(segment_length);
        EXPECT_EQ(writes ? out_first + num_segments : out_first, res,
                  ("wrong iterator returned by reduce_by_segment with fixed-length segments" + where).c_str());

        std::fill(out_first, out_last, unwritten);
    }
};

// An accumulator which only the operation makes from the input elements, so that a device takes the path for any type
struct sum_acc
{
    std::int64_t value;

    sum_acc() = default;
    sum_acc(std::int64_t v, std::nullptr_t) : value(v) {}
    operator std::int64_t() const { return value; }
};

struct sum_acc_plus
{
    sum_acc operator()(sum_acc a, int b) const { return sum_acc(a.value + b, nullptr); }
    sum_acc operator()(int a, sum_acc b) const { return sum_acc(a + b.value, nullptr); }
    sum_acc operator()(int a, int b) const { return sum_acc(std::int64_t(a) + b, nullptr); }
    sum_acc operator()(sum_acc a, sum_acc b) const { return sum_acc(a.value + b.value, nullptr); }
};

// The lengths reach every path of the device implementation and their bounds: one element, at most a sub-group
// (8, 16 or 32 elements), at most a work-group (some hundreds to some thousands of elements), several work-groups,
// the short segments of the path for any type (512 or 32768 elements on a GPU or a CPU), and the input size
std::vector<std::int64_t>
lengths_for(std::size_t n)
{
    std::vector<std::int64_t> lengths{0,   1,   2,   3,   7,   8,   9,    15,   16,   17,   31,    32,
                                      33,  64,  100, 255, 256, 257, 512,  513,  1000, 4096, 4097,  20000,
                                      32768, 32769};
    lengths.push_back(std::int64_t(n));
    lengths.push_back(std::int64_t(n) + 1);
    return lengths;
}

template <std::size_t CallNumber, typename T, typename Out, typename SegmentNum, typename SegmentLength, typename Init,
          typename BinaryOp, typename Generator>
void
test_segments(Init init, BinaryOp op, Generator generator, Out unwritten)
{
    for (std::size_t n = 0; n <= max_n; n = n <= 16 ? n + 1 : std::size_t(3.1415 * n))
    {
        Sequence<T> in(n, generator);
        for (std::int64_t length : lengths_for(n))
        {
            if (std::uint64_t(length) > std::uint64_t(std::numeric_limits<SegmentLength>::max()))
                continue;
            // The segments that have elements, then fewer (the end of the input is not reduced) and more (the
            // segments past the input are empty)
            const std::int64_t with_elements =
                length == 0 ? 3 : (std::int64_t(n) + length - 1) / std::max<std::int64_t>(length, 1);
            for (std::int64_t m : {with_elements, with_elements - 1, with_elements + 2})
            {
                if (m <= 0 || std::uint64_t(m) > std::uint64_t(std::numeric_limits<SegmentNum>::max()))
                    continue;
                Sequence<Out> out(m, [unwritten](std::size_t) { return unwritten; });
                invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_fixed(), in.begin(), in.end(),
                                                     out.begin(), out.end(), SegmentNum(m), SegmentLength(length),
                                                     init, op, unwritten);
            }
        }

        // No segments or a negative length: the output is not written
        Sequence<Out> out(3, [unwritten](std::size_t) { return unwritten; });
        invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_fixed(), in.begin(), in.end(), out.begin(),
                                             out.end(), SegmentNum(0), SegmentLength(2), init, op, unwritten);
        if constexpr (std::is_signed_v<SegmentNum>)
            invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_fixed(), in.begin(), in.end(), out.begin(),
                                                 out.end(), SegmentNum(-1), SegmentLength(2), init, op, unwritten);
        if constexpr (std::is_signed_v<SegmentLength>)
            invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_fixed(), in.begin(), in.end(), out.begin(),
                                                 out.end(), SegmentNum(3), SegmentLength(-1), init, op, unwritten);
    }

    // Read-only input; on a device, the kernels are those of the writable input above
    const std::size_t n = 1000;
    Sequence<T> in(n, generator);
    Sequence<Out> out(40, [unwritten](std::size_t) { return unwritten; });
    invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_fixed(), in.cbegin(), in.cend(), out.begin(),
                                         out.end(), SegmentNum(40), SegmentLength(30), init, op, unwritten);
}

// Larger inputs for the paths of the device implementation that need many segments or many elements: a sub-group per
// segment (from 1024 segments), a work-group per segment (at most some thousand elements per hardware thread), and the
// flat path over pieces of the input beyond them. With the types of test_segments<0>, whose kernels they share
template <std::size_t CallNumber>
void
test_paths()
{
    const std::vector<std::pair<std::size_t, std::vector<int>>> cases{
        {(std::size_t(1) << 20) + 3, {65, 100, 257, 1000, 1024, 1025, 4097, 32768, 32769}},
        {(std::size_t(1) << 23) + 5, {64, 65, 4096, 20000}}};
    for (const auto& [n, lengths] : cases)
    {
        Sequence<int> in(n, [](std::size_t i) { return int(i % 101) - 50; });
        for (int length : lengths)
        {
            const int m = int((n + length - 1) / length);
            Sequence<int> out(m + 1, [](std::size_t) { return -1; });
            invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_fixed(), in.begin(), in.end(), out.begin(),
                                                 out.end(), m + 1, length, 5, std::plus<int>{}, -1);
        }
    }
}

// Narrow and unsigned types of the number of segments and of the length, with lengths beyond the input
template <std::size_t CallNumber>
void
test_argument_types()
{
    const std::size_t n = 300;
    Sequence<int> in(n, [](std::size_t i) { return int(i % 101) - 50; });
    Sequence<std::int64_t> out(260, [](std::size_t) { return -1; });
    auto run = [&](auto num_segments, auto segment_length) {
        invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_fixed(), in.begin(), in.end(), out.begin(),
                                             out.end(), num_segments, segment_length, std::int64_t{5},
                                             std::plus<std::int64_t>{}, std::int64_t{-1});
    };
    run(std::int8_t(100), std::int8_t(3));
    run(std::uint8_t(255), std::uint8_t(2));
    run(std::int16_t(7), std::uint64_t(50));
    run(std::uint32_t(4), std::numeric_limits<std::uint64_t>::max());
    run(std::size_t(3), std::numeric_limits<std::int64_t>::max());
    run(short(5), char(64));
    run(std::int64_t(260), std::int8_t(0));
}

#if TEST_DPCPP_BACKEND_PRESENT
template <std::size_t CallNumber, typename T, typename Acc, typename BinaryOp>
void
test_standard_fixed_operation(Acc init, BinaryOp op, const std::vector<T>& pattern)
{
    using Out = std::conditional_t<std::is_same_v<Acc, bool>, std::uint8_t, Acc>;
    for (const auto& [length, m] : {std::pair<int, int>{3, 2}, {65, 1024}, {65, 65536}, {513, 65}, {32769, 33}})
    {
        Sequence<T> in(std::size_t(length) * m - 1, [&](std::size_t i) { return pattern[i % pattern.size()]; });
        Sequence<Out> out(m + 1, [](std::size_t) { return Out{42}; });
        invoke_on_all_policies<CallNumber>()(test_reduce_by_segment_fixed(), in.begin(), in.end(), out.begin(),
                                             out.end(), m + 1, length, init, op, Out{42});
    }
}

void
test_standard_fixed_operations()
{
    const std::vector<std::uint32_t> factors{1, 1, 1, 1, 1, 1, 1, 2};
    test_standard_fixed_operation<14>(std::uint64_t{3}, std::multiplies<std::uint64_t>{}, factors);
    test_standard_fixed_operation<15>(std::uint64_t{3}, sycl::multiplies<>{}, factors);
    const std::vector<std::uint32_t> bits{0x80000001u, 0xaaaaaaaau, 0xffffffffu, 0x55555555u};
    const std::uint64_t high_bit = std::uint64_t{1} << 40;
    test_standard_fixed_operation<16>(high_bit | 0xffffffffu, std::bit_and<std::uint64_t>{}, bits);
    test_standard_fixed_operation<17>(high_bit, sycl::bit_or<>{}, bits);
    test_standard_fixed_operation<18>(high_bit, std::bit_xor<std::uint64_t>{}, bits);
    const std::vector<int> logical{0, -3, 5, 1};
    test_standard_fixed_operation<19>(true, std::logical_and<int>{}, logical);
    test_standard_fixed_operation<20>(false, sycl::logical_or<>{}, logical);
    const std::vector<int> extrema{-12, 7, 0, 21, -1};
    test_standard_fixed_operation<21>(std::int64_t{5}, sycl::minimum<std::int64_t>{}, extrema);
    test_standard_fixed_operation<22>(std::int64_t{-5}, sycl::maximum<>{}, extrema);
    test_standard_fixed_operation<23>(std::int64_t{5}, oneapi::dpl::minimum<std::int64_t>{}, extrema);
    test_standard_fixed_operation<24>(std::int64_t{-5}, oneapi::dpl::maximum<std::int64_t>{}, extrema);
}

void
test_device_copyable_operation()
{
    for (int m : {1, 1024, 65536})
    {
        Sequence<int> in(std::size_t(m) * 65 - 2, [](std::size_t) { return 1; });
        Sequence<int> out(m + 1, [](std::size_t) { return -1; });
        invoke_on_all_policies<13>()(test_reduce_by_segment_fixed(), in.begin(), in.end(), out.begin(), out.end(),
                                     m + 1, 65, 5, device_copyable_plus{}, -1);
    }
}

// The input is the middle of a larger USM allocation, whose other elements are poison: a read out of the bounds of the
// input changes a result
constexpr std::size_t guard_length = 1000;
constexpr int poison = 1000000;

template <sycl::usm::alloc alloc_type, std::size_t CallNumber>
void
test_usm()
{
    auto policy = TestUtils::get_dpcpp_test_policy<CallNumber>();
    sycl::queue q = policy.queue();
    for (std::size_t n : {1, 1000, 50001})
    {
        std::vector<int> in(n + 2 * guard_length, poison);
        for (std::size_t i = 0; i < n; ++i)
            in[guard_length + i] = int(i % 101) - 50;
        TestUtils::usm_data_transfer<alloc_type, int> in_usm(q, in.begin(), in.end());

        for (std::int64_t length : lengths_for(n))
        {
            const std::int64_t with_elements =
                length == 0 ? 3 : (std::int64_t(n) + length - 1) / std::max<std::int64_t>(length, 1);
            for (std::int64_t m : {with_elements, with_elements + 2})
            {
                std::vector<std::int64_t> expected(m), result(m);
                reduce_by_segment_fixed_serial(in.begin() + guard_length, in.begin() + guard_length + n, m, length,
                                               std::int64_t{5}, std::plus<std::int64_t>{}, expected.begin());

                TestUtils::usm_data_transfer<alloc_type, std::int64_t> out_usm(q, m);
                auto res = oneapi::dpl::experimental::reduce_by_segment(
                    policy, in_usm.get_data() + guard_length, in_usm.get_data() + guard_length + n, out_usm.get_data(),
                    m, length, std::int64_t{5}, std::plus<std::int64_t>{});
                EXPECT_EQ(out_usm.get_data() + m, res, "wrong iterator returned by reduce_by_segment with USM");
                out_usm.retrieve_data(result.begin());
                EXPECT_EQ_N(expected.begin(), result.begin(), m, "wrong result from reduce_by_segment with USM");
            }
        }
    }
}

// USM pointers beyond the small inputs, where the device implementation picks the path of the short segments also by
// their number and by whether they begin at aligned addresses: lengths around 35 and up to 64 for numbers of segments
// around 65536; the input begins where an allocation usually is aligned or one element after that, and ends with the
// last segment or two elements before its end. With the types of test_usm, whose kernels it shares
template <sycl::usm::alloc alloc_type, std::size_t CallNumber>
void
test_usm_short_segments()
{
    auto policy = TestUtils::get_dpcpp_test_policy<CallNumber>();
    sycl::queue q = policy.queue();
    const std::int64_t max_m = 65537;
    const std::int64_t max_length = 64;
    const std::size_t max_n = std::size_t(max_m * max_length) + 1;
    std::vector<int> in(max_n + 2 * guard_length, poison);
    for (std::size_t i = 0; i < max_n; ++i)
        in[guard_length + i] = int(i % 101) - 50;
    TestUtils::usm_data_transfer<alloc_type, int> in_usm(q, in.begin(), in.end());

    for (std::int64_t m : {max_m - 2, max_m - 1, max_m})
    {
        std::vector<std::int64_t> expected(m), result(m);
        TestUtils::usm_data_transfer<alloc_type, std::int64_t> out_usm(q, m);
        for (std::int64_t length : {34, 35, 36, 48, 63, 64})
        {
            for (std::size_t shift : {0, 1})
            {
                for (std::size_t cut : {0, 2})
                {
                    const std::size_t first = guard_length + shift;
                    const std::size_t n = std::size_t(m * length) - cut;
                    reduce_by_segment_fixed_serial(in.begin() + first, in.begin() + first + n, m, length,
                                                   std::int64_t{5}, std::plus<std::int64_t>{}, expected.begin());

                    auto res = oneapi::dpl::experimental::reduce_by_segment(
                        policy, in_usm.get_data() + first, in_usm.get_data() + first + n, out_usm.get_data(), m,
                        length, std::int64_t{5}, std::plus<std::int64_t>{});
                    EXPECT_EQ(out_usm.get_data() + m, res,
                              "wrong iterator returned by reduce_by_segment with USM for short segments");
                    out_usm.retrieve_data(result.begin());
                    EXPECT_EQ_N(expected.begin(), result.begin(), m,
                                "wrong result from reduce_by_segment with USM for short segments");
                }
            }
        }
    }
}

template <std::size_t CallNumber>
void
test_buffer()
{
    auto policy = TestUtils::get_dpcpp_test_policy<CallNumber>();
    for (std::size_t n : {1, 1000, 50001})
    {
        std::vector<int> in(n);
        for (std::size_t i = 0; i < n; ++i)
            in[i] = int(i % 101) - 50;
        for (std::int64_t length : {1, 5, 100, 5000})
        {
            const std::int64_t m = std::int64_t(n) / length + 2;
            std::vector<std::int64_t> expected(m), result(m, -1);
            reduce_by_segment_fixed_serial(in.begin(), in.end(), m, length, std::int64_t{5}, std::plus<std::int64_t>{},
                                           expected.begin());
            {
                sycl::buffer<int> in_buf(in.data(), sycl::range<1>(n));
                sycl::buffer<std::int64_t> out_buf(result.data(), sycl::range<1>(m));
                auto res = oneapi::dpl::experimental::reduce_by_segment(
                    policy, oneapi::dpl::begin(in_buf), oneapi::dpl::end(in_buf), oneapi::dpl::begin(out_buf), m,
                    length, std::int64_t{5}, std::plus<std::int64_t>{});
                EXPECT_EQ(m, res - oneapi::dpl::begin(out_buf),
                          "wrong iterator returned by reduce_by_segment with a sycl::buffer");
            }
            EXPECT_EQ_N(expected.begin(), result.begin(), m, "wrong result from reduce_by_segment with a sycl::buffer");
        }
    }
}
#endif // TEST_DPCPP_BACKEND_PRESENT

int
main()
{
#if ONEDPL_FPGA_DEVICE
    // reduce_by_segment with fixed-length segments does not support FPGA policies
    return done(0);
#else
    // Sum; the initial value is not the identity
    test_segments<0, int, int, int, int>(5, std::plus<int>{}, [](std::size_t i) { return int(i % 101) - 50; }, -1);

    // Sum of 32-bit values by the overload without a binary operation: its std::plus<> deduces the 64-bit accumulator
    // from the initial value, where std::plus<std::uint32_t> would wrap around
    test_segments<1, std::uint32_t, std::uint64_t, std::size_t, std::int64_t>(
        std::uint64_t{1}, default_operation{}, [](std::size_t i) { return std::uint32_t(2'000'000'000u + i % 1000); },
        std::uint64_t{0});

    // An accumulator which cannot be made from an input element
    test_segments<2, int, std::int64_t, std::int64_t, std::uint32_t>(
        sum_acc(5, nullptr), sum_acc_plus{}, [](std::size_t i) { return int(i % 101) - 50; }, std::int64_t{-1});

#if !PSTL_USE_DEBUG
    // Debug builds skip the other operations and types: with the debug information of every kernel, the binary would
    // grow too large

    // Sum of a user-defined type
    test_segments<3, MatrixPoint<float>, MatrixPoint<float>, std::uint32_t, std::int64_t>(
        MatrixPoint<float>(1, 2), std::plus<>{}, [](std::size_t i) { return MatrixPoint<float>(i % 7, i % 3); },
        MatrixPoint<float>(-1, -1));

    // Sum with an accumulator which is not default-constructible
    test_segments<4, int, int, int, std::int64_t>(NoDefaultCtorWrapper<int>(5), std::plus<NoDefaultCtorWrapper<int>>{},
                                                  [](std::size_t i) { return int(i % 101) - 50; }, -1);

    // Minimum; the initial value is the identity for the input
    test_segments<5, float, float, std::uint64_t, int>(
        std::numeric_limits<float>::max(), oneapi::dpl::minimum<float>{},
        [](std::size_t i) { return float((i * 7919) % 1000) - 500.f; }, -1.f);

    // Maximum with a lambda, as in the example of the RFC
    test_segments<6, int, int, int, std::int64_t>(
        std::numeric_limits<int>::lowest(), [](int a, int b) { return std::max(a, b); },
        [](std::size_t i) { return int((i * 7919) % 1000) - 500; }, 0);

    // Bitwise exclusive or
    test_segments<7, std::uint64_t, std::uint64_t, std::uint32_t, std::size_t>(
        std::uint64_t{0}, std::bit_xor<std::uint64_t>{},
        [](std::size_t i) { return std::uint64_t(i) * 0x9E3779B97F4A7C15ull; }, std::uint64_t{1});

    // Sum of float values with an int initial value, by the overload without a binary operation: its std::plus<> adds
    // in float, where std::plus<int> would drop the fractions. The sums are exact in any order
    test_segments<8, float, float, int, int>(
        1, default_operation{}, [](std::size_t i) { return float(i % 7) * 0.25f; }, -1.f);
#endif // !PSTL_USE_DEBUG

    test_paths<0>();
    test_argument_types<9>();

    test_segments<12, int, std::uint64_t, int, int>(
        std::uint64_t{1}, bit_set_union<std::uint64_t>{}, [](std::size_t i) { return int(32 + (i * 7) % 32); },
        std::uint64_t{0});

    test_segments<25, int, std::int64_t, int, int>(
        std::int64_t{5}, oneapi::dpl::minimum<std::int64_t>{}, [](std::size_t i) { return int(i % 101) - 50; },
        std::int64_t{-100});
    test_segments<26, int, std::int64_t, int, int>(
        std::int64_t{-5}, oneapi::dpl::maximum<std::int64_t>{}, [](std::size_t i) { return int(i % 101) - 50; },
        std::int64_t{-100});

#if TEST_DPCPP_BACKEND_PRESENT
    test_device_copyable_operation();
    test_standard_fixed_operations();

    // Shared and device USM give the same pointer types: one call number lets them share the kernels
    test_usm<sycl::usm::alloc::shared, 10>();
    test_usm<sycl::usm::alloc::device, 10>();
    test_usm_short_segments<sycl::usm::alloc::device, 10>();
    test_buffer<11>();
#endif

    return done();
#endif // ONEDPL_FPGA_DEVICE
}
