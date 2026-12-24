// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Copyright (C) Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// oneapi::dpl::binary_operation with the C++17 algorithms, whose backends take the operation it wraps (the SIMD
// reductions and scans, the SYCL group reductions and scans), but not the identity given with it, which only the range
// algorithms of P3732R2 take: with a wrong identity the results are still the ones of the wrapped operation, with every
// policy.

#include "support/test_config.h"

#include _PSTL_TEST_HEADER(execution)
#include _PSTL_TEST_HEADER(algorithm)
#include _PSTL_TEST_HEADER(numeric)
#include _PSTL_TEST_HEADER(functional)

#include <cstddef>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

#include "support/utils.h"

#if TEST_DPCPP_BACKEND_PRESENT
#    include "support/utils_sycl.h"
#endif

// binary_operation is available with the numeric range algorithms
#if _ONEDPL_CPP20_NUMERIC_RANGE_ALGORITHMS_PRESENT
struct BinaryOperationTest;

// A policy with a kernel name of its own for every call of an algorithm with a device policy
template <int CallId, typename Policy>
decltype(auto)
named(Policy&& exec)
{
#if TEST_DPCPP_BACKEND_PRESENT
    return TestUtils::make_new_policy<TestUtils::new_kernel_name<BinaryOperationTest, CallId>>(
        std::forward<Policy>(exec));
#else
    return std::forward<Policy>(exec);
#endif
}

// The arrays are accessible with the policy: host memory or USM shared memory
template <int CallId, typename Policy, typename BinaryOp>
void
test_algorithms(Policy&& exec, const std::string& name, BinaryOp op, int* in, int* keys, int* out, int* out_keys,
                std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        in[i] = int(i % 7) - 3; // small values, so that the sums are exact
        keys[i] = int(i / 3);   // segments of 3 elements
    }
    const std::string where = " with " + name + " for " + std::to_string(n) + " elements";
    const int init = 5;

    const int expected_sum = std::accumulate(in, in + n, init);
    EXPECT_EQ(expected_sum, oneapi::dpl::reduce(named<CallId>(exec), in, in + n, init, op),
              ("wrong result of reduce" + where).c_str());

    int expected_transformed_sum = init;
    for (std::size_t i = 0; i < n; ++i)
        expected_transformed_sum += 2 * in[i];
    EXPECT_EQ(expected_transformed_sum,
              oneapi::dpl::transform_reduce(named<CallId + 1>(exec), in, in + n, init, op, [](int x) { return 2 * x; }),
              ("wrong result of transform_reduce" + where).c_str());

    std::vector<int> expected(n);
    std::partial_sum(in, in + n, expected.begin());
    oneapi::dpl::inclusive_scan(named<CallId + 2>(exec), in, in + n, out, op);
    EXPECT_EQ_N(expected.begin(), out, n, ("wrong result of inclusive_scan" + where).c_str());

#if !TEST_GCC10_EXCLUSIVE_SCAN_BROKEN
    int sum = init;
    for (std::size_t i = 0; i < n; ++i)
    {
        expected[i] = sum;
        sum += in[i];
    }
    oneapi::dpl::exclusive_scan(named<CallId + 3>(exec), in, in + n, out, init, op);
    EXPECT_EQ_N(expected.begin(), out, n, ("wrong result of exclusive_scan" + where).c_str());
#endif

    std::vector<int> expected_keys;
    std::vector<int> expected_values;
    for (std::size_t i = 0; i < n; ++i)
    {
        if (i == 0 || keys[i] != keys[i - 1])
        {
            expected_keys.push_back(keys[i]);
            expected_values.push_back(in[i]);
        }
        else
            expected_values.back() += in[i];
    }
    auto ends = oneapi::dpl::reduce_by_segment(named<CallId + 4>(exec), keys, keys + n, in, out_keys, out,
                                               std::equal_to<int>{}, op);
    EXPECT_EQ(std::ptrdiff_t(expected_keys.size()), ends.first - out_keys,
              ("wrong number of segments of reduce_by_segment" + where).c_str());
    EXPECT_EQ_N(expected_keys.begin(), out_keys, expected_keys.size(),
                ("wrong keys of reduce_by_segment" + where).c_str());
    EXPECT_EQ_N(expected_values.begin(), out, expected_values.size(),
                ("wrong values of reduce_by_segment" + where).c_str());
}

template <int CallId, typename BinaryOp>
void
test_operation(BinaryOp op, const std::string& name)
{
    for (std::size_t n : {std::size_t(1000), std::size_t(100000)})
    {
        std::vector<int> in(n), keys(n), out(n), out_keys(n);
        test_algorithms<CallId>(oneapi::dpl::execution::seq, "seq and " + name, op, in.data(), keys.data(), out.data(),
                                out_keys.data(), n);
        test_algorithms<CallId>(oneapi::dpl::execution::unseq, "unseq and " + name, op, in.data(), keys.data(),
                                out.data(), out_keys.data(), n);
        test_algorithms<CallId>(oneapi::dpl::execution::par, "par and " + name, op, in.data(), keys.data(), out.data(),
                                out_keys.data(), n);
        test_algorithms<CallId>(oneapi::dpl::execution::par_unseq, "par_unseq and " + name, op, in.data(), keys.data(),
                                out.data(), out_keys.data(), n);
#if TEST_DPCPP_BACKEND_PRESENT
        auto policy = TestUtils::get_dpcpp_test_policy();
        sycl::queue q = policy.queue();
        int* usm = sycl::malloc_shared<int>(4 * n, q);
        test_algorithms<CallId>(policy, "a device policy and " + name, op, usm, usm + n, usm + 2 * n, usm + 3 * n, n);
        sycl::free(usm, q);
#endif
    }
}

#endif // _ONEDPL_CPP20_NUMERIC_RANGE_ALGORITHMS_PRESENT

int
main()
{
    bool bProcessed = false;

#if _ONEDPL_CPP20_NUMERIC_RANGE_ALGORITHMS_PRESENT
    // 1000 is not an identity of the addition: a C++17 algorithm must not take it

    // std::plus, which the backends have dedicated code paths for, e.g. the SYCL group algorithms
    test_operation<0>(oneapi::dpl::binary_operation<std::plus<>, int>{std::plus<>{}, 1000},
                      "binary_operation{std::plus, 1000}");

    // An operation without a known identity
    auto plus_lambda = [](int a, int b) { return a + b; };
    test_operation<10>(oneapi::dpl::binary_operation<decltype(plus_lambda), int>{plus_lambda, 1000},
                       "binary_operation{lambda, 1000}");
    bProcessed = true;
#endif // _ONEDPL_CPP20_NUMERIC_RANGE_ALGORITHMS_PRESENT

    return TestUtils::done(bProcessed);
}
