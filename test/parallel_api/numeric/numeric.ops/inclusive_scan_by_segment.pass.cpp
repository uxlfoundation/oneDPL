// -*- C++ -*-
//===-- inclusive_scan_by_segment.pass.cpp ------------------------------------===//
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

#include "oneapi/dpl/execution"
#include "oneapi/dpl/numeric"
#include "oneapi/dpl/iterator"

#include "support/utils.h"
#include "support/utils_invoke.h" // CLONE_TEST_POLICY_IDX
#include "support/scan_serial_impl.h"

#if TEST_DPCPP_BACKEND_PRESENT
#include "support/utils_sycl_defs.h"
#include "support/sycl_alloc_utils.h"

using namespace oneapi::dpl::execution;
#endif // TEST_DPCPP_BACKEND_PRESENT
using namespace TestUtils;

// This macro may be used to analyze source data and test results in test_inclusive_scan_by_segment
// WARNING: in the case of using this macro debug output is very large.
//#define DUMP_CHECK_RESULTS

DEFINE_TEST_2(test_inclusive_scan_by_segment, BinaryPredicate, BinaryOperation)
{
    DEFINE_TEST_CONSTRUCTOR(test_inclusive_scan_by_segment, 1.0f, 1.0f)

    template <typename Iterator1, typename Iterator2, typename Iterator3, typename Size>
    void initialize_data(Iterator1 host_keys, Iterator2 host_vals, Iterator3 host_val_res, Size n)
    {
        //T keys[n] = { 1, 2, 3, 4, 1, 1, 2, 2, 3, 3, 4, 4, 1, 1, 1, ...};
        //T vals[n] = { n random numbers between 0 and 4 };

        ::std::srand(42);
        Size segment_length = 1;
        Size j = 0;
        for (Size i = 0; i != n; ++i)
        {
            host_keys[i] = j / segment_length + 1;
            host_vals[i] = rand() % 5;
            host_val_res[i] = 0;
            ++j;
            if (j == 4 * segment_length)
            {
                ++segment_length;
                j = 0;
            }
        }
    }

#ifdef DUMP_CHECK_RESULTS
    template <typename Iterator, typename Size>
    void display_param(const char* msg, Iterator it, Size n)
    {
        ::std::cout << msg;
        for (Size i = 0; i < n; ++i)
        {
            if (i > 0)
                ::std::cout << ", ";
            ::std::cout << it[i];
        }
        ::std::cout << ::std::endl;
    }
#endif // DUMP_CHECK_RESULTS

    template <typename Iterator1, typename Iterator2, typename Iterator3, typename Size,
              typename BinaryPredicateCheck = std::equal_to<>, typename BinaryOperationCheck = std::plus<>>
    void
    check_values(Iterator1 host_keys, Iterator2 host_vals, Iterator3 val_res, Size n,
                 BinaryPredicateCheck pred = BinaryPredicateCheck(), BinaryOperationCheck op = BinaryOperationCheck())
    {
        // https://docs.oneapi.io/versions/latest/onedpl/extension_api.html
        // keys:   [ 0, 0, 0, 1, 1, 1 ]
        // values: [ 1, 2, 3, 4, 5, 6 ]
        // result: [ 1, 1 + 2 = 3, 1 + 2 + 3 = 6, 4, 4 + 5 = 9, 4 + 5 + 6 = 15 ]

        if (n < 1)
            return;

        using ValT = typename std::iterator_traits<Iterator2>::value_type;

        std::vector<ValT> expected_val_res(n);
        inclusive_scan_by_segment_serial(host_keys, host_vals, std::begin(expected_val_res), n, pred, op);

#ifdef DUMP_CHECK_RESULTS
        std::cout << "check_values(n = " << n << ") : " << std::endl;
        display_param("           keys:   ", host_keys, n);
        display_param("         values: ", host_vals, n);
        display_param("         result: ", val_res, n);
        display_param("expected result: ", expected_val_res.data(), n);
#endif // DUMP_CHECK_RESULTS

        EXPECT_EQ_N(expected_val_res.data(), val_res, n, "Wrong effect from inclusive_scan_by_segment");
    }

#if TEST_DPCPP_BACKEND_PRESENT
    // specialization for hetero policy
    template <typename Policy, typename Iterator1, typename Iterator2, typename Iterator3, typename Size>
    ::std::enable_if_t<oneapi::dpl::__internal::__is_hetero_execution_policy_v<::std::decay_t<Policy>> &&
                       is_base_of_iterator_category_v<::std::random_access_iterator_tag, Iterator3>>
    operator()(Policy&& exec, Iterator1 keys_first, Iterator1 keys_last, Iterator2 vals_first, Iterator2 /*vals_last*/,
               Iterator3 val_res_first, Iterator3 /*val_res_last*/, Size n)
    {
        TestDataTransfer<UDTKind::eKeys, Size> host_keys(*this, n);
        TestDataTransfer<UDTKind::eVals, Size> host_vals(*this, n);
        TestDataTransfer<UDTKind::eRes, Size> host_res(*this, n);

        // call algorithm with no optional arguments
        initialize_data(host_keys.get(), host_vals.get(), host_res.get(), n);
        update_data(host_keys, host_vals, host_res);

        auto res1 =
            oneapi::dpl::inclusive_scan_by_segment(CLONE_TEST_POLICY_IDX(exec, 0), keys_first, keys_last, vals_first, val_res_first);
        exec.queue().wait_and_throw();

        EXPECT_EQ(n, std::distance(val_res_first, res1), "wrong return value, device policy");
        retrieve_data(host_keys, host_vals, host_res);
        check_values(host_keys.get(), host_vals.get(), host_res.get(), n);

        // call algorithm with predicate
        initialize_data(host_keys.get(), host_vals.get(), host_res.get(), n);
        update_data(host_keys, host_vals, host_res);

        auto res2 = oneapi::dpl::inclusive_scan_by_segment(CLONE_TEST_POLICY_IDX(exec, 1), keys_first, keys_last, vals_first,
                                                           val_res_first, BinaryPredicate());
        exec.queue().wait_and_throw();

        EXPECT_EQ(n, std::distance(val_res_first, res2), "wrong return value, with predicate, device policy");
        retrieve_data(host_keys, host_vals, host_res);
        check_values(host_keys.get(), host_vals.get(), host_res.get(), n, BinaryPredicate());

        // call algorithm with predicate and operator
        initialize_data(host_keys.get(), host_vals.get(), host_res.get(), n);
        update_data(host_keys, host_vals, host_res);

        auto res3 = oneapi::dpl::inclusive_scan_by_segment(CLONE_TEST_POLICY_IDX(exec, 2), keys_first, keys_last, vals_first,
                                                           val_res_first, BinaryPredicate(), BinaryOperation());
        exec.queue().wait_and_throw();

        EXPECT_EQ(n, std::distance(val_res_first, res3), "wrong return value, with predicate and operator, device policy");
        retrieve_data(host_keys, host_vals, host_res);
        check_values(host_keys.get(), host_vals.get(), host_res.get(), n, BinaryPredicate(), BinaryOperation());
    }
#endif

    // specialization for host execution policies
    template <typename Policy, typename Iterator1, typename Iterator2, typename Iterator3, typename Size>
    ::std::enable_if_t<
#if TEST_DPCPP_BACKEND_PRESENT
        !oneapi::dpl::__internal::__is_hetero_execution_policy_v<::std::decay_t<Policy>> &&
#endif
            is_base_of_iterator_category_v<::std::random_access_iterator_tag, Iterator3>>
    operator()(Policy&& exec, Iterator1 keys_first, Iterator1 keys_last, Iterator2 vals_first, Iterator2 /*vals_last*/,
               Iterator3 val_res_first, Iterator3 /*val_res_last*/, Size n)
    {
        // call algorithm with no optional arguments
        initialize_data(keys_first, vals_first, val_res_first, n);
        auto res1 = oneapi::dpl::inclusive_scan_by_segment(CLONE_TEST_POLICY(exec), keys_first, keys_last, vals_first, val_res_first);
        EXPECT_EQ(n, std::distance(val_res_first, res1), "wrong return value, no predicate, host policy");
        check_values(keys_first, vals_first, val_res_first, n);

        // call algorithm with predicate
        initialize_data(keys_first, vals_first, val_res_first, n);
        auto res2 = oneapi::dpl::inclusive_scan_by_segment(CLONE_TEST_POLICY(exec), keys_first, keys_last, vals_first, val_res_first,
                                                           BinaryPredicate());
        EXPECT_EQ(n, std::distance(val_res_first, res2), "wrong return value, with predicate, host policy");
        check_values(keys_first, vals_first, val_res_first, n, BinaryPredicate());

        // call algorithm with predicate and operator
        initialize_data(keys_first, vals_first, val_res_first, n);
        auto res3 = oneapi::dpl::inclusive_scan_by_segment(CLONE_TEST_POLICY(exec), keys_first, keys_last, vals_first, val_res_first,
                                                           BinaryPredicate(), BinaryOperation());
        EXPECT_EQ(n, std::distance(val_res_first, res3), "wrong return value, with predicate and operator, host policy");
        check_values(keys_first, vals_first, val_res_first, n, BinaryPredicate(), BinaryOperation());
    }

    // specialization for non-random_access iterators
    template <typename Policy, typename Iterator1, typename Iterator2, typename Iterator3, typename Size>
    ::std::enable_if_t<!is_base_of_iterator_category_v<::std::random_access_iterator_tag, Iterator3>>
    operator()(Policy&&, Iterator1, Iterator1, Iterator2, Iterator2, Iterator3, Iterator3, Size)
    {
    }
};

#if TEST_DPCPP_BACKEND_PRESENT && defined(SYCL_IMPLEMENTATION_INTEL)
void test_with_bfloat16(std::size_t n)
{
    using T = sycl::ext::oneapi::bfloat16;
    // Truncate n to be a multiple of num_segments for simplicity
    const std::size_t num_segments = n / 100;
    const std::size_t row_n = n / num_segments;
    const std::size_t total_n = row_n * num_segments;

    auto q = TestUtils::get_test_queue();

    std::vector<T> expected(total_n);
    T* in = sycl::malloc_shared<T>(total_n, q);
    T* out = sycl::malloc_shared<T>(total_n, q);

    // Initialize and compute expected results
    for (std::size_t seg = 0; seg < num_segments; ++seg)
    {
        T prefix = 0;
        for (std::size_t i = 0; i < row_n; ++i)
        {
            T value = static_cast<T>(i % 3 + 1); // 1, 2, 3, 1, 2, 3, ...
            in[seg * row_n + i] = value;
            prefix += value;
            expected[seg * row_n + i] = prefix;
        }
    }

    auto policy = oneapi::dpl::execution::make_device_policy(q);
    auto idx_iter = oneapi::dpl::counting_iterator<std::size_t>(0);
    auto col_iter = oneapi::dpl::make_transform_iterator(
        idx_iter, [row_n](std::size_t i) { return i / row_n; }
    );
    oneapi::dpl::inclusive_scan_by_segment(
        policy, col_iter, col_iter + total_n, in, out, std::equal_to<std::size_t>(), std::plus<T>()
    );

    // Validation
    // EXPECT* utilities cannot be used because their precision requirements are too strict for bfloat16
    // 2% relative tolerance, 0.02 absolute tolerance for values near zero
    auto approx_equal = [](float act, float exp) {return std::fabs(act - exp) <= std::max(0.02f * std::fabs(exp), 0.02f); };
    for (std::size_t i = 0; i < total_n; ++i)
    {
        if (!approx_equal(static_cast<float>(out[i]), static_cast<float>(expected[i])))
        {
            std::string message = "inclusive_scan_by_segment failed for bfloat16 at index " + std::to_string(i) +
                                  ": expected " + std::to_string(static_cast<float>(expected[i])) +
                                  ", got " + std::to_string(static_cast<float>(out[i]));
            EXPECT_TRUE(false, message.c_str());
        }
    }
    sycl::free(in, q);
    sycl::free(out, q);
}
#endif // TEST_DPCPP_BACKEND_PRESENT && defined(SYCL_IMPLEMENTATION_INTEL)

#if TEST_DPCPP_BACKEND_PRESENT
class InclusiveScanBySegmentDoubleResults;
#endif // TEST_DPCPP_BACKEND_PRESENT

// Values of int and results of double
template <typename Policy>
void
check_int_values_double_results(Policy&& exec, const std::vector<int>& keys, const std::vector<int>& vals,
                                const std::vector<double>& expected)
{
    std::vector<double> res(keys.size());
    auto res_last = oneapi::dpl::inclusive_scan_by_segment(std::forward<Policy>(exec), keys.begin(), keys.end(),
                                                           vals.begin(), res.begin(), std::equal_to<>(), std::plus<>());
    EXPECT_EQ(std::distance(keys.begin(), keys.end()), std::distance(res.begin(), res_last),
              "wrong return value from inclusive_scan_by_segment with double results, host policy");
    EXPECT_EQ_N(expected.begin(), res.begin(), res.size(),
                "wrong effect from inclusive_scan_by_segment with double results, host policy");
}

void
test_int_values_double_results()
{
    constexpr int n = 1000;
    std::vector<int> keys(n), vals(n);
    for (int i = 0; i < n; ++i)
    {
        keys[i] = i / 7;
        vals[i] = i % 5;
    }
    std::vector<double> expected(n);
    inclusive_scan_by_segment_serial(keys.begin(), vals.begin(), expected.begin(), n, std::equal_to<>(),
                                     std::plus<>());

    check_int_values_double_results(oneapi::dpl::execution::seq, keys, vals, expected);
    check_int_values_double_results(oneapi::dpl::execution::unseq, keys, vals, expected);
    check_int_values_double_results(oneapi::dpl::execution::par, keys, vals, expected);
    check_int_values_double_results(oneapi::dpl::execution::par_unseq, keys, vals, expected);

#if TEST_DPCPP_BACKEND_PRESENT
    auto policy = TestUtils::get_dpcpp_test_policy();
    if (TestUtils::has_type_support<double>(policy.queue().get_device()))
    {
        TestUtils::usm_data_transfer<sycl::usm::alloc::device, int> dt_helper_keys(policy, keys.begin(), n);
        TestUtils::usm_data_transfer<sycl::usm::alloc::device, int> dt_helper_vals(policy, vals.begin(), n);
        TestUtils::usm_data_transfer<sycl::usm::alloc::device, double> dt_helper_res(policy, n);
        auto res_last = oneapi::dpl::inclusive_scan_by_segment(
            CLONE_TEST_POLICY_NAME(policy, InclusiveScanBySegmentDoubleResults), dt_helper_keys.get_data(),
            dt_helper_keys.get_data() + n, dt_helper_vals.get_data(), dt_helper_res.get_data(),
            std::equal_to<>(), std::plus<>());

        std::vector<double> res(n);
        dt_helper_res.retrieve_data(res.begin());
        EXPECT_EQ(n, std::distance(dt_helper_res.get_data(), res_last),
                  "wrong return value from inclusive_scan_by_segment with double results, device policy");
        EXPECT_EQ_N(expected.begin(), res.begin(), n,
                    "wrong effect from inclusive_scan_by_segment with double results, device policy");
    }
#endif // TEST_DPCPP_BACKEND_PRESENT
}

int
main()
{
    {
        using ValueType = ::std::uint64_t;
        using BinaryPredicate = UserBinaryPredicate<ValueType>;
        using BinaryOperation = MaxFunctor<ValueType>;

#if TEST_DPCPP_BACKEND_PRESENT
        // Run tests for USM shared memory
        test3buffers<sycl::usm::alloc::shared,
                     test_inclusive_scan_by_segment<ValueType, BinaryPredicate, BinaryOperation>>();
        // Run tests for USM device memory
        test3buffers<sycl::usm::alloc::device,
                     test_inclusive_scan_by_segment<ValueType, BinaryPredicate, BinaryOperation>>();
#endif // TEST_DPCPP_BACKEND_PRESENT

#if TEST_DPCPP_BACKEND_PRESENT
        test_algo_three_sequences<test_inclusive_scan_by_segment<ValueType, BinaryPredicate, BinaryOperation>>();
#else
        test_algo_three_sequences<ValueType, test_inclusive_scan_by_segment<BinaryPredicate, BinaryOperation>>();
#endif // TEST_DPCPP_BACKEND_PRESENT
    }

    {
        using ValueType = MatrixPoint<float>;
        using BinaryPredicate = UserBinaryPredicate<ValueType>;
        using BinaryOperation = MaxFunctor<ValueType>;

#if TEST_DPCPP_BACKEND_PRESENT
        // Run tests for USM shared memory
        test3buffers<sycl::usm::alloc::shared,
                     test_inclusive_scan_by_segment<ValueType, BinaryPredicate, BinaryOperation>>();
        // Run tests for USM device memory
        test3buffers<sycl::usm::alloc::device,
                     test_inclusive_scan_by_segment<ValueType, BinaryPredicate, BinaryOperation>>();
#endif // TEST_DPCPP_BACKEND_PRESENT

#if TEST_DPCPP_BACKEND_PRESENT
        test_algo_three_sequences<test_inclusive_scan_by_segment<ValueType, BinaryPredicate, BinaryOperation>>();
#else
        test_algo_three_sequences<ValueType, test_inclusive_scan_by_segment<BinaryPredicate, BinaryOperation>>();
#endif // TEST_DPCPP_BACKEND_PRESENT
    }

#if TEST_DPCPP_BACKEND_PRESENT && defined(SYCL_IMPLEMENTATION_INTEL)
    test_with_bfloat16(1000);
    test_with_bfloat16(35000);
#endif

    test_int_values_double_results();

    return TestUtils::done();
}
