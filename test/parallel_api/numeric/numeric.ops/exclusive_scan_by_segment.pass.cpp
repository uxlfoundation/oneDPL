// -*- C++ -*-
//===-- exclusive_scan_by_segment.pass.cpp ------------------------------------===//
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

#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

#if TEST_DPCPP_BACKEND_PRESENT
#include "support/utils_sycl.h"
#include "support/sycl_alloc_utils.h"

using namespace oneapi::dpl::execution;
#endif // TEST_DPCPP_BACKEND_PRESENT
using namespace TestUtils;

// This macro may be used to analyze source data and test results in test_exclusive_scan_by_segment
// WARNING: in the case of using this macro debug output is very large.
// #define DUMP_CHECK_RESULTS

DEFINE_TEST_2(test_exclusive_scan_by_segment, BinaryPredicate, BinaryOperation)
{
    DEFINE_TEST_CONSTRUCTOR(test_exclusive_scan_by_segment, 1.0f, 1.0f)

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

    template <typename Iterator1, typename Iterator2, typename Iterator3, typename Size, typename T,
              typename BinaryPredicateCheck = std::equal_to<>, typename BinaryOperationCheck = std::plus<>>
    void
    check_values(Iterator1 host_keys, Iterator2 host_vals, Iterator3 val_res, Size n, T init,
                 BinaryPredicateCheck pred = BinaryPredicateCheck(), BinaryOperationCheck op = BinaryOperationCheck())
    {
        // https://docs.oneapi.io/versions/latest/onedpl/extension_api.html
        // keys:   [ 0, 0, 0, 1, 1, 1 ]
        // values: [ 1, 2, 3, 4, 5, 6 ]
        // result: [ 0, 0 + 1 = 1, 0 + 1 + 2 = 3, 0, 0 + 4 = 4, 0 + 4 + 5 = 9 ]

        if (n < 1)
            return;

        using value_type = std::decay_t<decltype(val_res[0])>;

        std::vector<value_type> expected_val_res(n);
        exclusive_scan_by_segment_serial(host_keys, host_vals, std::begin(expected_val_res), n, init, pred, op);

#ifdef DUMP_CHECK_RESULTS
        std::cout << "check_values(n = " << n << "), init = " << init << ":" << std::endl;
        display_param("         keys:   ", host_keys, n);
        display_param("         values: ", host_vals, n);
        display_param("         result: ", val_res, n);
        display_param("expected result: ", expected_val_res.data(), n);
#endif // DUMP_CHECK_RESULTS

        EXPECT_EQ_N(expected_val_res.data(), val_res, n, "Wrong effect from exclusive_scan_by_segment");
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
        TestDataTransfer<UDTKind::eRes, Size> host_val_res(*this, n);

        using ValT = typename std::iterator_traits<Iterator2>::value_type;

        const ValT zero = 0;
        const ValT init = 1;

        // call algorithm with no optional arguments
        initialize_data(host_keys.get(), host_vals.get(), host_val_res.get(), n);
        update_data(host_keys, host_vals, host_val_res);

        auto res1 =
            oneapi::dpl::exclusive_scan_by_segment(CLONE_TEST_POLICY_IDX(exec, 0), keys_first, keys_last, vals_first, val_res_first);
        exec.queue().wait_and_throw();

        EXPECT_EQ(n, std::distance(val_res_first, res1), "wrong return value, device policy");
        retrieve_data(host_vals, host_val_res);
        check_values(host_keys.get(), host_vals.get(), host_val_res.get(), n, zero);

        // call algorithm with init
        initialize_data(host_keys.get(), host_vals.get(), host_val_res.get(), n);
        update_data(host_keys, host_vals, host_val_res);

        auto res2 =
            oneapi::dpl::exclusive_scan_by_segment(CLONE_TEST_POLICY_IDX(exec, 1), keys_first, keys_last, vals_first, val_res_first, init);
        exec.queue().wait_and_throw();

        EXPECT_EQ(n, std::distance(val_res_first, res2), "wrong return value, init, device policy");
        retrieve_data(host_vals, host_val_res);
        check_values(host_keys.get(), host_vals.get(), host_val_res.get(), n, init);

        // call algorithm with init and predicate
        initialize_data(host_keys.get(), host_vals.get(), host_val_res.get(), n);
        update_data(host_keys, host_vals, host_val_res);

        auto res3 = oneapi::dpl::exclusive_scan_by_segment(CLONE_TEST_POLICY_IDX(exec, 2), keys_first, keys_last, vals_first,
                                                           val_res_first, init, BinaryPredicate());
        exec.queue().wait_and_throw();

        EXPECT_EQ(n, std::distance(val_res_first, res3), "wrong return value, init and predicate, device policy");
        retrieve_data(host_vals, host_val_res);
        check_values(host_keys.get(), host_vals.get(), host_val_res.get(), n, init, BinaryPredicate());

        // call algorithm with init, predicate, and operator
        initialize_data(host_keys.get(), host_vals.get(), host_val_res.get(), n);
        update_data(host_keys, host_vals, host_val_res);

        auto res4 = oneapi::dpl::exclusive_scan_by_segment(CLONE_TEST_POLICY_IDX(exec, 3), keys_first, keys_last, vals_first,
                                                           val_res_first, init, BinaryPredicate(), BinaryOperation());
        exec.queue().wait_and_throw();

        EXPECT_EQ(n, std::distance(val_res_first, res4), "wrong return value, init and predicate and operator, device policy");
        retrieve_data(host_vals, host_val_res);
        check_values(host_keys.get(), host_vals.get(), host_val_res.get(), n, init, BinaryPredicate(),
                     BinaryOperation());
    }
#endif // TEST_DPCPP_BACKEND_PRESENT

    // specialization for host execution policies
    template <typename Policy, typename Iterator1, typename Iterator2, typename Iterator3, typename Size>
    ::std::enable_if_t<
#if TEST_DPCPP_BACKEND_PRESENT
        !oneapi::dpl::__internal::__is_hetero_execution_policy_v<::std::decay_t<Policy>> &&
#endif // TEST_DPCPP_BACKEND_PRESENT
            is_base_of_iterator_category_v<::std::random_access_iterator_tag, Iterator3>>
    operator()(Policy&& exec, Iterator1 keys_first, Iterator1 keys_last, Iterator2 vals_first, Iterator2 /*vals_last*/,
               Iterator3 val_res_first, Iterator3 /*val_res_last*/, Size n)
    {
        using ValT = typename std::iterator_traits<Iterator2>::value_type;

        const ValT zero = 0;
        const ValT init = 1;

        // call algorithm with no optional arguments
        initialize_data(keys_first, vals_first, val_res_first, n);
        auto res1 = oneapi::dpl::exclusive_scan_by_segment(CLONE_TEST_POLICY(exec), keys_first, keys_last, vals_first, val_res_first);
        EXPECT_EQ(n, std::distance(val_res_first, res1), "wrong return value, host policy");
        check_values(keys_first, vals_first, val_res_first, n, zero);

        // call algorithm with init
        initialize_data(keys_first, vals_first, val_res_first, n);
        auto res2 =
            oneapi::dpl::exclusive_scan_by_segment(CLONE_TEST_POLICY(exec), keys_first, keys_last, vals_first, val_res_first, init);
        EXPECT_EQ(n, std::distance(val_res_first, res2), "wrong return value, init, host policy");
        check_values(keys_first, vals_first, val_res_first, n, init);

        // call algorithm with init and predicate
        initialize_data(keys_first, vals_first, val_res_first, n);
        auto res3 = oneapi::dpl::exclusive_scan_by_segment(CLONE_TEST_POLICY(exec), keys_first, keys_last, vals_first, val_res_first, init,
                                                           BinaryPredicate());
        EXPECT_EQ(n, std::distance(val_res_first, res3), "wrong return value, init and predicate, host policy");
        check_values(keys_first, vals_first, val_res_first, n, init, BinaryPredicate());

        // call algorithm with init, predicate, and operator
        initialize_data(keys_first, vals_first, val_res_first, n);
        auto res4 = oneapi::dpl::exclusive_scan_by_segment(CLONE_TEST_POLICY(exec), keys_first, keys_last, vals_first, val_res_first, init,
                                                           BinaryPredicate(), BinaryOperation());
        EXPECT_EQ(n, std::distance(val_res_first, res4), "wrong return value, init and predicate and operator, host policy");
        check_values(keys_first, vals_first, val_res_first, n, init, BinaryPredicate(), BinaryOperation());
    }

    // specialization for non-random_access iterators
    template <typename Policy, typename Iterator1, typename Iterator2, typename Iterator3, typename Size>
    ::std::enable_if_t<!is_base_of_iterator_category_v<::std::random_access_iterator_tag, Iterator3>>
    operator()(Policy&&, Iterator1, Iterator1, Iterator2, Iterator2, Iterator3, Iterator3, Size)
    {
    }
};

#if TEST_DPCPP_BACKEND_PRESENT
class ExclusiveScanBySegmentDoubleResults;
#endif // TEST_DPCPP_BACKEND_PRESENT

// Values of int and results of double with an init of double: the partial sums keep the fraction of init
template <typename Policy>
void
check_int_values_double_results(Policy&& exec, const std::vector<int>& keys, const std::vector<int>& vals,
                                const std::vector<double>& expected)
{
    std::vector<double> res(keys.size());
    auto res_last = oneapi::dpl::exclusive_scan_by_segment(std::forward<Policy>(exec), keys.begin(), keys.end(),
                                                           vals.begin(), res.begin(), 0.5,
                                                           std::equal_to<>(), std::plus<>());
    EXPECT_EQ(std::distance(keys.begin(), keys.end()), std::distance(res.begin(), res_last),
              "wrong return value from exclusive_scan_by_segment with double results, host policy");
    EXPECT_EQ_N(expected.begin(), res.begin(), res.size(),
                "wrong effect from exclusive_scan_by_segment with double results, host policy");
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
    exclusive_scan_by_segment_serial(keys.begin(), vals.begin(), expected.begin(), n, 0.5, std::equal_to<>(),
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
        auto res_last = oneapi::dpl::exclusive_scan_by_segment(
            CLONE_TEST_POLICY_NAME(policy, ExclusiveScanBySegmentDoubleResults), dt_helper_keys.get_data(),
            dt_helper_keys.get_data() + n, dt_helper_vals.get_data(), dt_helper_res.get_data(), 0.5,
            std::equal_to<>(), std::plus<>());

        std::vector<double> res(n);
        dt_helper_res.retrieve_data(res.begin());
        EXPECT_EQ(n, std::distance(dt_helper_res.get_data(), res_last),
                  "wrong return value from exclusive_scan_by_segment with double results, device policy");
        EXPECT_EQ_N(expected.begin(), res.begin(), n,
                    "wrong effect from exclusive_scan_by_segment with double results, device policy");
    }
#endif // TEST_DPCPP_BACKEND_PRESENT
}

// A value whose conversion to the type of init loses the quantity that its operator+ takes into account
struct LossyValue
{
    std::int32_t price;
    std::int32_t qty;
    operator std::int64_t() const { return price; }
};

std::int64_t
operator+(std::int64_t a, const LossyValue& b)
{
    return a + std::int64_t(b.price) * b.qty;
}

std::int64_t
operator+(const LossyValue& a, std::int64_t b)
{
    return std::int64_t(a.price) * a.qty + b;
}

std::int64_t
operator+(const LossyValue& a, const LossyValue& b)
{
    return std::int64_t(a.price) * a.qty + std::int64_t(b.price) * b.qty;
}

// exclusive_scan_by_segment with a host policy accumulates in the type of init and passes the values to the operation
// as they are, as exclusive_scan does
template <typename Out, typename Policy, typename Value, typename T, typename BinaryOp>
void
check_init_type(Policy&& exec, const std::vector<int>& keys, const std::vector<Value>& vals, T init, BinaryOp binary_op,
                const char* msg)
{
    const std::size_t n = keys.size();
    std::vector<Out> expected(n);
    T sum = init;
    for (std::size_t i = 0; i < n; ++i)
    {
        if (i > 0 && keys[i] != keys[i - 1])
            sum = init;
        expected[i] = sum;
        sum = binary_op(sum, vals[i]);
    }

    std::vector<Out> out(n);
    oneapi::dpl::exclusive_scan_by_segment(std::forward<Policy>(exec), keys.begin(), keys.end(), vals.begin(), out.begin(),
                                           init, std::equal_to<>(), binary_op);
    EXPECT_EQ_N(expected.begin(), out.begin(), n, msg);
}

template <typename Policy>
void
test_init_type(Policy&& exec)
{
    for (std::size_t n : {1, 2, 3, 10, 100, 1000, 100000})
    {
        // segments of 1, 3, 5, ... elements
        std::vector<int> keys(n);
        for (std::size_t i = 0; i < n; ++i)
            keys[i] = int(std::sqrt(double(i)));

        std::vector<LossyValue> items(n);
        for (std::size_t i = 0; i < n; ++i)
            items[i] = LossyValue{std::int32_t(i % 7 + 1), std::int32_t(i % 3 + 2)};
        check_init_type<std::int64_t>(exec, keys, items, std::int64_t{5}, std::plus<>(),
                                      "wrong result from exclusive_scan_by_segment with values of a class type");

        // the partial sums are of double, the type of init, not of the output type
        std::vector<double> halves(n, 0.5);
        check_init_type<int>(exec, keys, halves, 0.25, std::plus<>(),
                             "wrong result from exclusive_scan_by_segment with init of a wider type than the output");
    }
}

int
main()
{
    {
        using ValueType = std::uint64_t;
        using BinaryPredicate = UserBinaryPredicate<ValueType>;
        using BinaryOperation = MaxFunctor<ValueType>;

#if TEST_DPCPP_BACKEND_PRESENT
        // Run tests for USM shared memory
        test3buffers<sycl::usm::alloc::shared,
                     test_exclusive_scan_by_segment<ValueType, BinaryPredicate, BinaryOperation>>();
        // Run tests for USM device memory
        test3buffers<sycl::usm::alloc::device,
                     test_exclusive_scan_by_segment<ValueType, BinaryPredicate, BinaryOperation>>();
#endif // TEST_DPCPP_BACKEND_PRESENT

#if TEST_DPCPP_BACKEND_PRESENT
        test_algo_three_sequences<test_exclusive_scan_by_segment<ValueType, BinaryPredicate, BinaryOperation>>();
#else
        test_algo_three_sequences<ValueType, test_exclusive_scan_by_segment<BinaryPredicate, BinaryOperation>>();
#endif // TEST_DPCPP_BACKEND_PRESENT
    }

    {
        using ValueType = MatrixPoint<float>;
        using BinaryPredicate = UserBinaryPredicate<ValueType>;
        using BinaryOperation = MaxFunctor<ValueType>;

#if TEST_DPCPP_BACKEND_PRESENT
        // Run tests for USM shared memory
        test3buffers<sycl::usm::alloc::shared,
                     test_exclusive_scan_by_segment<ValueType, BinaryPredicate, BinaryOperation>>();
        // Run tests for USM device memory
        test3buffers<sycl::usm::alloc::device,
                     test_exclusive_scan_by_segment<ValueType, BinaryPredicate, BinaryOperation>>();
#endif // TEST_DPCPP_BACKEND_PRESENT

#if TEST_DPCPP_BACKEND_PRESENT
        test_algo_three_sequences<test_exclusive_scan_by_segment<ValueType, BinaryPredicate, BinaryOperation>>();
#else
        test_algo_three_sequences<ValueType, test_exclusive_scan_by_segment<BinaryPredicate, BinaryOperation>>();
#endif // TEST_DPCPP_BACKEND_PRESENT
    }

    test_int_values_double_results();

    test_init_type(oneapi::dpl::execution::seq);
    test_init_type(oneapi::dpl::execution::unseq);
    test_init_type(oneapi::dpl::execution::par);
    test_init_type(oneapi::dpl::execution::par_unseq);

    return TestUtils::done();
}
