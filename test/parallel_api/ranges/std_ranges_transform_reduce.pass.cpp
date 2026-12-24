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

#include <oneapi/dpl/execution>
#include <oneapi/dpl/numeric>
#include <oneapi/dpl/functional>
#include <oneapi/dpl/ranges>

#include "std_ranges_test.h"

#if _ENABLE_STD_RANGES_TESTING
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <list>
#include <numeric>
#include <ranges>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

// A type whose member function serves as the transformation of the binary transform_reduce
struct P4 : test_std_ranges::P2
{
    using P2::P2;
    int mul(const P4& other) const { return (x % 100) * (other.x % 100); }
};

// The sum and the number of the reduced elements
struct Stats
{
    std::int64_t sum = 0;
    std::int64_t count = 0;

    friend bool operator==(const Stats&, const Stats&) = default;
};

// A reduction that accepts a partial result and a transformed element in either order, and two partial results, but
// not two transformed elements; a transformed element is not convertible to the type of the result either.
// With the identity of the operation (P3732R2, section 3.2) transform_reduce needs no more than that.
struct AddToStats
{
    Stats operator()(Stats s, int v) const { return {s.sum + v, s.count + 1}; }
    Stats operator()(int v, Stats s) const { return {v + s.sum, 1 + s.count}; }
    Stats operator()(Stats a, Stats b) const { return {a.sum + b.sum, a.count + b.count}; }
    Stats operator()(int, int) const = delete;
};
static_assert(!std::is_convertible_v<int, Stats>);

// The same reduction with a compile-time identity (P3732R2, section 3.2) instead of the one of binary_operation
struct AddToStatsWithCompileIdentity : AddToStats
{
    template <typename T>
    static constexpr T operation_identity = T{};
};

// A type whose member function serves as the reduction
struct P5 : test_std_ranges::P2
{
    using P2::P2;
    P5 add(const P5& other) const { return P5((x + other.x) % 1000); }
};

// test_range_algo expects a result of a class type to consist of iterators, which dangle for an rvalue range; Stats
// holds no iterators, so there is nothing to dangle
namespace test_std_ranges
{
template <>
struct all_dangling_in_result<Stats> : std::true_type
{
};
} // namespace test_std_ranges

void
test_result_and_init_types()
{
    namespace dpl_ranges = oneapi::dpl::experimental::ranges;

    std::vector<int> v = {1, 2, 3, 4};
    std::vector<int> w = {5, 6, 7};
    auto half = [](int x) { return x * 0.5; };

    // The type of the result is deduced as by std::ranges::fold_left: double, where std::transform_reduce returns int
    auto res1 = dpl_ranges::transform_reduce(oneapi::dpl::execution::seq, v, 0, std::plus{}, half);
    static_assert(std::is_same_v<decltype(res1), double>);
    EXPECT_EQ(5.0, res1, "wrong result of unary transform_reduce with an int initial value and double elements");

    // A braced initial value gets the value type of the transformed elements
    auto res2 = dpl_ranges::transform_reduce(oneapi::dpl::execution::par, v, {}, std::plus{}, half);
    static_assert(std::is_same_v<decltype(res2), double>);
    EXPECT_EQ(5.0, res2, "wrong result of unary transform_reduce with a braced initial value");

    auto res3 = dpl_ranges::transform_reduce(oneapi::dpl::execution::seq, v, w, {}, std::plus{}, std::multiplies{});
    static_assert(std::is_same_v<decltype(res3), int>);
    EXPECT_EQ(1 * 5 + 2 * 6 + 3 * 7, res3, "wrong result of binary transform_reduce with a braced initial value");

    // A reduction wrapped into oneapi::dpl::binary_operation together with its identity: the type of the result is
    // still deduced from the result of the wrapped operation, not from the type of the identity
    auto res4 = dpl_ranges::transform_reduce(oneapi::dpl::execution::seq, v, 0,
                                             oneapi::dpl::binary_operation{std::plus{}, 0}, half);
    static_assert(std::is_same_v<decltype(res4), double>);
    EXPECT_EQ(5.0, res4, "wrong result of unary transform_reduce with a reduction wrapped into binary_operation");

    // The constraints
    using policy_t = decltype(oneapi::dpl::execution::seq);
    static_assert(std::is_invocable_v<decltype(dpl_ranges::transform_reduce), policy_t, std::vector<int>&, int,
                                      std::plus<>, std::identity>);
    static_assert(!std::is_invocable_v<decltype(dpl_ranges::transform_reduce), std::vector<int>&, std::vector<int>&, int,
                                       std::plus<>, std::identity>, "an execution policy is required");
#if !TEST_DPCPP_BACKEND_PRESENT
    // With the SYCL backend the original unconstrained overloads accept what the constrained ones reject
    static_assert(!std::is_invocable_v<decltype(dpl_ranges::transform_reduce), policy_t, std::list<int>&, int,
                                       std::plus<>, std::identity>, "a random access range is required");
    static_assert(!std::is_invocable_v<decltype(dpl_ranges::transform_reduce), policy_t, std::vector<int>&, int,
                                       std::plus<>, decltype([](int) { return test_std_ranges::P2{}; })>,
                  "the reduction must accept the results of the transformation");
    static_assert(!std::is_invocable_v<decltype(dpl_ranges::transform_reduce), policy_t, std::vector<int>&,
                                       std::list<int>&, int, std::plus<>, std::multiplies<>>,
                  "random access ranges are required");
    using string_op_t = decltype([](const std::string& a, const std::string&) { return a; });
    static_assert(!std::is_invocable_v<decltype(dpl_ranges::transform_reduce), policy_t, std::vector<int>&, int,
                                       oneapi::dpl::binary_operation<string_op_t, std::string>, std::identity>,
                  "binary_operation keeps the constraints seeing whether the wrapped operation is invocable");
#endif // !TEST_DPCPP_BACKEND_PRESENT
}

// A pointer to a member function as the reduction, wrapped into binary_operation together with its identity; the host
// policies only, as a SYCL kernel cannot call through a pointer to a function
void
test_member_function_reduction()
{
    namespace dpl_ranges = oneapi::dpl::experimental::ranges;

    std::vector<P5> v;
    for (int i = 0; i < 1000; ++i)
        v.emplace_back(i * 7);
    const P5 expected = std::accumulate(v.begin(), v.end(), P5(3), [](const P5& a, const P5& b) { return a.add(b); });

    oneapi::dpl::binary_operation add_with_id{&P5::add, P5(0)};
    auto check = [&](auto&& policy, const char* name) {
        P5 res = dpl_ranges::transform_reduce(policy, v, P5(3), add_with_id, std::identity{});
        EXPECT_EQ(expected, res, (std::string("wrong result of a reduction by a member function, ") + name).c_str());
    };
    check(oneapi::dpl::execution::seq, "seq");
    check(oneapi::dpl::execution::unseq, "unseq");
    check(oneapi::dpl::execution::par, "par");
    check(oneapi::dpl::execution::par_unseq, "par_unseq");
}

struct NegativeZeroTest;

// The identity given with binary_operation is taken: -0.0, the identity of IEEE 754 addition, keeps a sum of negative
// zeros negative; the vectorized reductions of std::plus start from +0.0 (TEST_SIMD_PLUS_NEGATIVE_ZERO_BROKEN), and so
// do the SYCL group reductions (TEST_SYCL_GROUP_REDUCE_PLUS_NEGATIVE_ZERO_BROKEN)
void
test_negative_zero_identity()
{
    namespace dpl_ranges = oneapi::dpl::experimental::ranges;

    std::vector<float> v(1000, -0.0f);
    oneapi::dpl::binary_operation plus_negative_zero{std::plus{}, -0.0f};
    auto check = [&](auto&& policy, const char* name) {
        float res = dpl_ranges::transform_reduce(policy, v, -0.0f, plus_negative_zero, std::identity{});
        EXPECT_TRUE(std::signbit(res), (std::string("a sum of negative zeros is not -0.0 with ") + name).c_str());
    };
    check(oneapi::dpl::execution::seq, "seq");
    check(oneapi::dpl::execution::par, "par");
#if !TEST_SIMD_PLUS_NEGATIVE_ZERO_BROKEN
    check(oneapi::dpl::execution::unseq, "unseq");
    check(oneapi::dpl::execution::par_unseq, "par_unseq");
#endif

#if TEST_DPCPP_BACKEND_PRESENT
    auto policy = TestUtils::get_dpcpp_test_policy<0, NegativeZeroTest>();
    sycl::queue q = policy.queue();
    float* usm = sycl::malloc_shared<float>(v.size(), q);
    std::fill(usm, usm + v.size(), -0.0f);
    std::ranges::subrange r(usm, usm + v.size());

    // An operation without a known identity: the device code does not use the SYCL group algorithms for it
    auto plus_lambda = [](float a, float b) { return a + b; };
    float res = dpl_ranges::transform_reduce(TestUtils::get_dpcpp_test_policy<1, NegativeZeroTest>(), r, -0.0f,
                                             oneapi::dpl::binary_operation{plus_lambda, -0.0f}, std::identity{});
    EXPECT_TRUE(std::signbit(res), "a sum of negative zeros is not -0.0 with a device policy and a lambda");
#    if !TEST_SYCL_GROUP_REDUCE_PLUS_NEGATIVE_ZERO_BROKEN
    res = dpl_ranges::transform_reduce(policy, r, -0.0f, plus_negative_zero, std::identity{});
    EXPECT_TRUE(std::signbit(res), "a sum of negative zeros is not -0.0 with a device policy and std::plus");
#    endif
    sycl::free(usm, q);
#endif // TEST_DPCPP_BACKEND_PRESENT
}

struct TransformViewTest;

// The function of std::ranges::transform_view; it has a state, which has to get to the device together with the view
struct MultiplyBy
{
    int factor;
    int operator()(int x) const { return x * factor; }
};

// The iterators of std::ranges::transform_view point to the view object, so the binary transform_reduce has to pass the
// views themselves to a device, also when it reduces only a part of the longer one
void
test_binary_with_transform_views()
{
    namespace dpl_ranges = oneapi::dpl::experimental::ranges;

    constexpr int n = 1000;
    auto check = [](auto&& policy, int* data, const char* name) {
        auto whole = std::views::transform(std::span(data, n), MultiplyBy{2});
        auto half = std::views::transform(std::span(data, n / 2), MultiplyBy{3});
        // The sum of (2 * i) * (3 * i) for i in [0, n / 2)
        constexpr std::int64_t m = n / 2;
        constexpr std::int64_t expected = 6 * ((m - 1) * m * (2 * m - 1) / 6);

        const std::string msg = std::string("wrong result of binary transform_reduce with transform_view, ") + name;
        EXPECT_EQ(expected, dpl_ranges::transform_reduce(CLONE_TEST_POLICY_IDX(policy, 0), whole, half, std::int64_t(0),
                                                         std::plus{}, std::multiplies{}), msg.c_str());
        EXPECT_EQ(expected, dpl_ranges::transform_reduce(CLONE_TEST_POLICY_IDX(policy, 1), half, whole, std::int64_t(0),
                                                         std::plus{}, std::multiplies{}), msg.c_str());
    };

    std::vector<int> v(n);
    std::iota(v.begin(), v.end(), 0);
    check(oneapi::dpl::execution::seq, v.data(), "seq");
    check(oneapi::dpl::execution::unseq, v.data(), "unseq");
    check(oneapi::dpl::execution::par, v.data(), "par");
    check(oneapi::dpl::execution::par_unseq, v.data(), "par_unseq");

#if TEST_DPCPP_BACKEND_PRESENT
    auto policy = TestUtils::get_dpcpp_test_policy<0, TransformViewTest>();
    sycl::queue q = policy.queue();
    int* usm = sycl::malloc_shared<int>(n, q);
    std::iota(usm, usm + n, 0);
    check(policy, usm, "device policy");
    sycl::free(usm, q);
#endif // TEST_DPCPP_BACKEND_PRESENT
}

struct OneDPLViewsTest;

// The oneDPL adaptors and factories are C++20 ranges, but not C++20 views
void
test_binary_with_onedpl_views()
{
    namespace dpl_ranges = oneapi::dpl::experimental::ranges;

    constexpr int n = 1000;
    auto whole = dpl_ranges::views::iota(0, n) | dpl_ranges::views::transform(MultiplyBy{2});
    auto half = dpl_ranges::views::iota(0, n / 2) | dpl_ranges::views::transform(MultiplyBy{3});

    // The sum of (2 * i) * (3 * i) for i in [0, n / 2)
    constexpr std::int64_t m = n / 2;
    constexpr std::int64_t expected = 6 * ((m - 1) * m * (2 * m - 1) / 6);
    auto check = [&](auto&& policy, const char* name) {
        const std::string msg = std::string("wrong result of binary transform_reduce with oneDPL views, ") + name;
        EXPECT_EQ(expected, dpl_ranges::transform_reduce(CLONE_TEST_POLICY_IDX(policy, 0), whole, half, std::int64_t(0),
                                                         std::plus{}, std::multiplies{}), msg.c_str());
    };
    check(oneapi::dpl::execution::seq, "seq");
    check(oneapi::dpl::execution::unseq, "unseq");
    check(oneapi::dpl::execution::par, "par");
    check(oneapi::dpl::execution::par_unseq, "par_unseq");
#if TEST_DPCPP_BACKEND_PRESENT
    check(TestUtils::get_dpcpp_test_policy<0, OneDPLViewsTest>(), "device policy");
#endif // TEST_DPCPP_BACKEND_PRESENT
}
#endif //_ENABLE_STD_RANGES_TESTING

std::int32_t
main()
{
#if _ENABLE_STD_RANGES_TESTING
    using namespace test_std_ranges;
    namespace dpl_ranges = oneapi::dpl::experimental::ranges;

    // Serial references: there is no std::ranges::transform_reduce, so std::accumulate and std::inner_product, which
    // reduce in order as std::ranges::fold_left does; the initial value is converted to the type of the result, which
    // ranges::transform_reduce deduces as std::ranges::fold_left does
    auto transform_reduce_unary_checker = [](std::ranges::random_access_range auto&& r, auto init, auto reduce_op,
                                             auto transform_op)
    {
        auto transformed = std::views::transform(r, transform_op);
        using result_t = std::decay_t<std::invoke_result_t<decltype(reduce_op)&, decltype(init),
                                                           std::ranges::range_reference_t<decltype(transformed)>>>;
        return std::accumulate(transformed.begin(), transformed.end(), static_cast<result_t>(std::move(init)),
                               reduce_op);
    };
    auto transform_reduce_binary_checker = [](std::ranges::random_access_range auto&& r1,
                                              std::ranges::random_access_range auto&& r2, auto init, auto reduce_op,
                                              auto transform_op)
    {
        using ref_t = std::invoke_result_t<decltype(transform_op)&, std::ranges::range_reference_t<decltype(r1)>,
                                           std::ranges::range_reference_t<decltype(r2)>>;
        using result_t = std::decay_t<std::invoke_result_t<decltype(reduce_op)&, decltype(init), ref_t>>;

        // std::inner_product calls the transformation directly, so a pointer to a member function needs std::invoke
        auto transform = [&transform_op](auto&& a, auto&& b) -> decltype(auto) {
            return std::invoke(transform_op, std::forward<decltype(a)>(a), std::forward<decltype(b)>(b));
        };
        const auto size = std::ranges::min(std::ranges::distance(r1), std::ranges::distance(r2));
        return std::inner_product(std::ranges::begin(r1), std::ranges::begin(r1) + size, std::ranges::begin(r2),
                                  static_cast<result_t>(std::move(init)), reduce_op, transform);
    };

    // Reductions without a known identity; the sums of the small integers are exact in float
    auto plus_lambda = [](auto a, auto b) { return a + b; };
    auto mod10 = [](auto v) { return v % 10; };
    auto mul_mod100 = [](auto a, auto b) { return (a % 100) * (b % 100); };
    auto plus_mod10 = [](auto a, auto b) { return (a + b) % 10; };

    // TODO: add the cases that fail with a device policy now: a transformation with a non-const operator() and
    // a transformation returning a reference into a prvalue element (e.g. std::identity over std::views::iota);
    // add transform_reduce to range_minimal_type_requirements.pass.cpp as well.

    // Unary transform_reduce
    test_range_algo<0>{big_sz}(dpl_ranges::transform_reduce, transform_reduce_unary_checker, std::int64_t(3), std::plus{}, proj);
    test_range_algo<1>{}(dpl_ranges::transform_reduce, transform_reduce_unary_checker, 1.5f, plus_lambda, mod10);
    test_range_algo<2, P2>{}(dpl_ranges::transform_reduce, transform_reduce_unary_checker, std::int64_t(0), std::plus{}, &P2::x);
#if !TEST_ICX_WINDOWS_PAR_UNSEQ_MEMBER_FUNCTION_POINTER_BROKEN
    test_range_algo<3, P2>{}(dpl_ranges::transform_reduce, transform_reduce_unary_checker, std::int64_t(0), std::plus{}, &P2::proj);
#endif

    // Binary transform_reduce
    test_range_algo<4, int, data_in_in>{big_sz}(dpl_ranges::transform_reduce, transform_reduce_binary_checker, std::int64_t(3), std::plus{}, mul_mod100);
    test_range_algo<5, int, data_in_in>{}(dpl_ranges::transform_reduce, transform_reduce_binary_checker, 0, std::bit_xor{}, std::plus{});
    test_range_algo<6, int, data_in_in>{}(dpl_ranges::transform_reduce, transform_reduce_binary_checker, 1.5f, plus_lambda, plus_mod10);
#if !TEST_ICX_WINDOWS_PAR_UNSEQ_MEMBER_FUNCTION_POINTER_BROKEN
    test_range_algo<7, P4, data_in_in>{}(dpl_ranges::transform_reduce, transform_reduce_binary_checker, std::int64_t(0), std::plus{}, &P4::mul);
#endif

    // Reductions wrapped into oneapi::dpl::binary_operation together with their identity (P3732R2, section 3.2):
    // transform_reduce starts the partial results from the identity, so it calls the operation only with a partial
    // result and a transformed element, and with two partial results (see AddToStats).
    // The call ids start from 50: test_range_algo also names the device kernels with call_id + 10 ... call_id + 40,
    // so the ids of one test must not differ by 10, 20, 30 or 40.
    oneapi::dpl::binary_operation plus_with_id{std::plus{}, std::int64_t(0)};
    oneapi::dpl::binary_operation plus_lambda_with_id{plus_lambda, 0.0f};
    test_range_algo<50>{big_sz}(dpl_ranges::transform_reduce, transform_reduce_unary_checker, std::int64_t(3), plus_with_id, proj);
    test_range_algo<51>{}(dpl_ranges::transform_reduce, transform_reduce_unary_checker, 1.5f, plus_lambda_with_id, mod10);
    test_range_algo<52, int, data_in_in>{big_sz}(dpl_ranges::transform_reduce, transform_reduce_binary_checker, std::int64_t(3), plus_with_id, mul_mod100);

    oneapi::dpl::binary_operation add_to_stats{AddToStats{}, Stats{}};
    test_range_algo<53>{big_sz}(dpl_ranges::transform_reduce, transform_reduce_unary_checker, Stats{3, 1}, add_to_stats, mod10);
    test_range_algo<54, int, data_in_in>{big_sz}(dpl_ranges::transform_reduce, transform_reduce_binary_checker, Stats{}, add_to_stats, mul_mod100);

    // A compile-time identity; the identity of an operation without a known identity
    auto max_lambda = [](auto a, auto b) { return a < b ? b : a; };
    oneapi::dpl::binary_operation max_with_id{max_lambda, std::numeric_limits<std::int64_t>::lowest()};
    test_range_algo<55>{big_sz}(dpl_ranges::transform_reduce, transform_reduce_unary_checker, Stats{}, AddToStatsWithCompileIdentity{}, mod10);
    test_range_algo<56>{big_sz}(dpl_ranges::transform_reduce, transform_reduce_unary_checker, std::int64_t(3), max_with_id, proj);

    test_result_and_init_types();
    test_negative_zero_identity();
    test_member_function_reduction();
    test_binary_with_transform_views();
    test_binary_with_onedpl_views();
#endif //_ENABLE_STD_RANGES_TESTING

    return TestUtils::done(_ENABLE_STD_RANGES_TESTING);
}
