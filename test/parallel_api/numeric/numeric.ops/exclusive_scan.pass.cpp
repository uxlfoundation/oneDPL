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

#include "support/test_config.h"

#include _PSTL_TEST_HEADER(execution)
#include _PSTL_TEST_HEADER(algorithm)
#include _PSTL_TEST_HEADER(numeric)

#include "support/utils.h"
#include "support/scan_serial_impl.h"

#include <iostream>
#include <complex>
#include <cstdint>
#include <vector>

using namespace TestUtils;

template <typename In, typename Init, typename Out>
struct test_exclusive_scan_with_plus
{
    template <typename Policy, typename Iterator1, typename Iterator2, typename Iterator3, typename Size, typename T>
    void
    operator()(Policy&& exec, Iterator1 in_first, Iterator1 in_last, Iterator2 out_first, Iterator2 out_last,
               Iterator3 expected_first, Iterator3 /* expected_last */, Size n, T init, T trash)
    {
        using namespace std;

        // exclusive_scan with reverse_iterator between different iterator types results in a compilation error even if
        // the call should be valid. Please see: https://github.com/uxlfoundation/oneDPL/issues/2296
        if constexpr (!TestUtils::is_reverse_v<Iterator1> || std::is_same_v<Iterator1, Iterator2>)
        {
            exclusive_scan_serial(in_first, in_last, expected_first, init);
            auto orr = exclusive_scan(std::forward<Policy>(exec), in_first, in_last, out_first, init);
            EXPECT_TRUE(out_last == orr, "exclusive_scan returned wrong iterator");
            EXPECT_EQ_N(expected_first, out_first, n, "wrong result from exclusive_scan");
            std::fill_n(out_first, n, trash);
        }
    }
};

template <typename In, typename Init, typename Out, typename Convert>
void
test_with_plus(Init init, Out trash, Convert convert)
{
    for (size_t n = 0; n <= TestUtils::get_scan_test_max_n(); n = n <= 16 ? n + 1 : size_t(3.1415 * n))
    {
        Sequence<In> in(n, convert);
        Sequence<Out> expected(n);
        Sequence<Out> out(n, [&](std::int32_t) { return trash; });

        invoke_on_all_policies<2>()(test_exclusive_scan_with_plus<In, Init, Out>(), in.begin(), in.end(), out.begin(),
                                    out.end(), expected.begin(), expected.end(), in.size(), init, trash);
        invoke_on_all_policies<3>()(test_exclusive_scan_with_plus<In, Init, Out>(), in.cbegin(), in.cend(), out.begin(),
                                    out.end(), expected.begin(), expected.end(), in.size(), init, trash);
    }

#if TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
    // testing of large number of items may take too much time in debug mode
    std::size_t n = TestUtils::test_queue_is_cpu() ? TestUtils::get_scan_test_max_n() :
#    if PSTL_USE_DEBUG
                                                     1000000;
#    else
                                                     100000000;
#    endif

    Sequence<In> in(n, convert);
    Sequence<Out> expected(n);
    Sequence<Out> out(n, [&](std::int32_t) { return trash; });
    invoke_on_all_hetero_policies<5>()(test_exclusive_scan_with_plus<In, Init, Out>(), in.begin(), in.end(),
                                       out.begin(), out.end(), expected.begin(), expected.end(), in.size(), init,
                                       trash);
#endif // TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
}

#if TEST_DPCPP_BACKEND_PRESENT

#include "support/sycl_alloc_utils.h"

class TagCopy;

template <sycl::usm::alloc alloc_type, typename Policy>
void
test_with_usm(Policy&& exec, const std::size_t count)
{
    // Prepare source data
    std::vector<int> h_idx(count);
    for (int i = 0; i < count; i++)
        h_idx[i] = i + 1;

    // Copy source data to USM shared/device memory
    TestUtils::usm_data_transfer<alloc_type, int> dt_helper_h_idx(exec, std::begin(h_idx), std::end(h_idx));
    auto d_idx = dt_helper_h_idx.get_data();

    TestUtils::usm_data_transfer<alloc_type, int> dt_helper_h_val(exec, count);
    auto d_val = dt_helper_h_val.get_data();

    // Run dpl::exclusive_scan algorithm on USM shared-device memory
    using newKernelName = TestUtils::unique_kernel_name<TagCopy, TestUtils::uniq_kernel_index<alloc_type>()>;
    oneapi::dpl::exclusive_scan(CLONE_TEST_POLICY_NAME(exec, newKernelName), d_idx, d_idx + count, d_val, 0);

    // Copy results from USM shared/device memory to host
    std::vector<int> h_val(count);
    dt_helper_h_val.retrieve_data(h_val.begin());

    // Check results
    std::vector<int> h_sval_expected(count);
    exclusive_scan_serial(h_idx.begin(), h_idx.begin() + count, h_sval_expected.begin(), 0);

    EXPECT_EQ_N(h_sval_expected.begin(), h_val.begin(), count, "wrong effect from exclusive_scan");
}

template <sycl::usm::alloc alloc_type, typename Policy>
void
test_with_usm(Policy&& exec)
{
    for (std::size_t n = 0; n <= TestUtils::max_n; n = n <= 16 ? n + 1 : size_t(3.1415 * n))
    {
        test_with_usm<alloc_type>(CLONE_TEST_POLICY(exec), n);
    }
}

template <typename Policy>
void
test_diff_iterators(Policy&& exec)
{
    constexpr std::size_t N = 6;

    sycl::queue q = exec.queue();

    // Allocate USM shared memory for input (bool type) and output (int type)
    bool* input = sycl::malloc_shared<bool>(N, q);
    int* result = sycl::malloc_shared<int>(N, q);

    // Initialize input data
    input[0] = true;
    input[1] = false;
    input[2] = true;
    input[3] = true;
    input[4] = false;
    input[5] = true;

    // Create reverse iterators to test exclusive_scan's behavior when scanning from right to left.
    // This verifies that exclusive_scan correctly handles reverse iterator ranges and produces expected results.
    auto input_rbegin = std::reverse_iterator<bool*>(input + N);
    auto input_rend = std::reverse_iterator<bool*>(input);

    constexpr int initial_value = 0;

    // Use exclusive_scan with reverse iterators to convert bool to int
    // This will scan from right to left (due to reverse iterators)
    // The use of reverse iterators causes exclusive_scan to process elements in reverse order,
    // but the algorithm's semantics remain unchanged. The initial value (0) will appear at the rightmost position.
    auto result_rbegin = std::reverse_iterator<int*>(result + N);
    oneapi::dpl::exclusive_scan(
        std::forward<Policy>(exec),         // Parallel execution policy
        input_rbegin,                       // Start of reversed input range
        input_rend,                         // End of reversed input range
        result_rbegin,                      // Start of reversed output range
        initial_value                       // Initial value
    );

    // Calculate expected result using serial exclusive_scan
    std::vector<int> result_expected(N);
    auto result_rbegin_expected = result_expected.rbegin();
    exclusive_scan_serial(
        input_rbegin,                       // Start of reversed input range
        input_rend,                         // End of reversed input range
        result_rbegin_expected,             // Start of reversed output range
        initial_value                       // Initial value
    );

    EXPECT_EQ_N(result_expected.data(), result, N, "wrong effect from exclusive_scan with reverse iterators");

    sycl::free(result, q);
    sycl::free(input, q);
}

template <typename Policy>
void
test_usm_impl(Policy&& exec)
{
    // Run tests for USM shared/device memory
    test_with_usm<sycl::usm::alloc::shared>(CLONE_TEST_POLICY(exec));
    test_with_usm<sycl::usm::alloc::device>(CLONE_TEST_POLICY(exec));

    test_diff_iterators(CLONE_TEST_POLICY(exec));
}
#endif // TEST_DPCPP_BACKEND_PRESENT

void
test_with_complex(std::size_t n)
{
    using T = std::complex<float>;
    std::vector<T> in(n), out_seq(n), out_unseq(n), out_par(n), out_parunseq(n), expected(n);

    for (std::size_t i = 0; i < n; ++i)
        in[i] = T(float(i % 5 + 1), float(i % 3 + 1));

    exclusive_scan_serial(in.begin(), in.end(), expected.begin(), T(0, 0), std::plus<T>());

    oneapi::dpl::exclusive_scan(oneapi::dpl::execution::seq, in.begin(), in.end(), out_seq.begin(), T(0, 0),
                                std::plus<T>());
    EXPECT_EQ_N(expected.begin(), out_seq.begin(), n, "wrong effect with seq, std::complex<float> and std::plus");

    oneapi::dpl::exclusive_scan(oneapi::dpl::execution::unseq, in.begin(), in.end(), out_unseq.begin(), T(0, 0),
                                std::plus<T>());
    EXPECT_EQ_N(expected.begin(), out_unseq.begin(), n, "wrong effect with unseq, std::complex<float> and std::plus");

    oneapi::dpl::exclusive_scan(oneapi::dpl::execution::par, in.begin(), in.end(), out_par.begin(), T(0, 0),
                                std::plus<T>());
    EXPECT_EQ_N(expected.begin(), out_par.begin(), n, "wrong effect with par, std::complex<float> and std::plus");

    oneapi::dpl::exclusive_scan(oneapi::dpl::execution::par_unseq, in.begin(), in.end(), out_parunseq.begin(), T(0, 0),
                                std::plus<T>());
    EXPECT_EQ_N(expected.begin(), out_parunseq.begin(), n, "wrong effect with par_unseq, std::complex<float> and std::plus");

#if TEST_DPCPP_BACKEND_PRESENT && defined(SYCL_EXT_ONEAPI_COMPLEX_ALGORITHMS)
    auto q = TestUtils::get_test_queue();
    T* in_d = sycl::malloc_shared<T>(n, q);
    T* out_d = sycl::malloc_shared<T>(n, q);
    std::copy(in.begin(), in.end(), in_d);

    auto policy = oneapi::dpl::execution::make_device_policy(q);
    oneapi::dpl::exclusive_scan(policy, in_d, in_d + n, out_d, T(0, 0), std::plus<T>());

    EXPECT_EQ_N(expected.begin(), out_d, n, "wrong effect with device, std::complex<float> and std::plus");
    sycl::free(in_d, q);
    sycl::free(out_d, q);
#endif // TEST_DPCPP_BACKEND_PRESENT && defined(SYCL_EXT_ONEAPI_COMPLEX_ALGORITHMS)
}

// exclusive_scan without an operation uses std::plus<> ([exclusive.scan]): an element is added to the partial sum as
// it is, not converted to the type of init first; with std::plus<std::int32_t>, -0.5 would become 0 before the addition
// and the third result would be 1 instead of 0
void
test_default_operation()
{
    const std::vector<double> in{1.0, -0.5, 2.25, -1.75};
    const std::vector<std::int32_t> expected{0, 1, 0, 2};
    std::vector<std::int32_t> out(in.size(), -666);

    auto res = oneapi::dpl::exclusive_scan(oneapi::dpl::execution::seq, in.begin(), in.end(), out.begin(), std::int32_t{0});
    EXPECT_TRUE(res == out.end(), "exclusive_scan without an operation returned wrong iterator");
    EXPECT_EQ_N(expected.begin(), out.begin(), in.size(), "wrong result from exclusive_scan without an operation");
}

// An input element whose conversion to the type of init loses the quantity, which the sum of the elements takes into
// account: a scan that converts the elements before the operation gives wrong results
struct LossyItem
{
    std::int32_t price;
    std::int32_t qty;
    operator std::int64_t() const { return price; }
};

std::int64_t
operator+(std::int64_t a, const LossyItem& b)
{
    return a + std::int64_t(b.price) * b.qty;
}

std::int64_t
operator+(const LossyItem& a, std::int64_t b)
{
    return std::int64_t(a.price) * a.qty + b;
}

std::int64_t
operator+(const LossyItem& a, const LossyItem& b)
{
    return std::int64_t(a.price) * a.qty + std::int64_t(b.price) * b.qty;
}

template <typename In, typename Init, typename Out, typename Convert>
void
test_with_plus_on_host_policies(Init init, Out trash, Convert convert)
{
    for (size_t n = 0; n <= TestUtils::get_scan_test_max_n(); n = n <= 16 ? n + 1 : size_t(3.1415 * n))
    {
        Sequence<In> in(n, convert);
        Sequence<Out> expected(n);
        Sequence<Out> out(n, [&](std::int32_t) { return trash; });

        invoke_on_all_host_policies()(test_exclusive_scan_with_plus<In, Init, Out>(), in.begin(), in.end(), out.begin(), out.end(),
                                      expected.begin(), expected.end(), in.size(), init, trash);
        invoke_on_all_host_policies()(test_exclusive_scan_with_plus<In, Init, Out>(), in.cbegin(), in.cend(), out.begin(), out.end(),
                                      expected.begin(), expected.end(), in.size(), init, trash);
    }
}

int
main()
{
    // Since the implicit "+" forms of the scan delegate to the generic forms,
    // there's little point in using a highly restricted type, so just use double.
    test_with_plus<float64_t, float64_t, float64_t>(
        0.0, -666.0, [](std::uint32_t k) { return float64_t((k % 991 + 1) ^ (k % 997 + 2)); });
    test_with_plus<std::int32_t, std::int32_t, std::int32_t>(
        0.0, -666.0, [](std::uint32_t k) { return std::int32_t((k % 991 + 1) ^ (k % 997 + 2)); });

    // When testing from bool to uint32_t, we must give a uint32_t init type to scan over integers
    test_with_plus<bool, std::uint32_t, std::uint32_t>(0, 123456,
                                                       [](std::uint32_t k) { return std::uint32_t{k % 2 == 0}; });

    test_default_operation();

    // The elements are added to init as they are, not converted to its type
    test_with_plus_on_host_policies<LossyItem, std::int64_t, std::int64_t>(
        5, -666, [](std::uint32_t k) { return LossyItem{std::int32_t(k % 7 + 1), std::int32_t(k % 3 + 2)}; });

    test_with_complex(1000);
    test_with_complex(35000);

#if TEST_DPCPP_BACKEND_PRESENT
    auto policy = TestUtils::get_dpcpp_test_policy();
    test_usm_impl(policy);

#    if TEST_CHECK_COMPILATION_WITH_DIFF_POLICY_VAL_CATEGORY
    TestUtils::check_compilation(policy, [](auto&& policy) { test_usm_impl(std::forward<decltype(policy)>(policy)); });
#    endif
#endif // TEST_DPCPP_BACKEND_PRESENT

    return done();
}
