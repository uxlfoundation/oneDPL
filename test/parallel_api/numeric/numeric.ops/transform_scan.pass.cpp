// -*- C++ -*-
//===-- transform_scan.pass.cpp -------------------------------------------===//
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
#include _PSTL_TEST_HEADER(numeric)
#include _PSTL_TEST_HEADER(algorithm)

#include "support/utils.h"

#if  !defined(_PSTL_TEST_TRANSFORM_INCLUSIVE_SCAN) && !defined(_PSTL_TEST_TRANSFORM_EXCLUSIVE_SCAN)
#define _PSTL_TEST_TRANSFORM_INCLUSIVE_SCAN
#define _PSTL_TEST_TRANSFORM_EXCLUSIVE_SCAN
#endif

using namespace TestUtils;

// Most of the framework required for testing inclusive and exclusive transform-scans is identical,
// so the tests for both are in this file.  Which is being tested is controlled by the global
// flag inclusive, which is set to each alternative by main().

template <typename Iterator, typename Size, typename T>
void
check_and_reset(Iterator expected_first, Iterator out_first, Size n, T trash)
{
    EXPECT_EQ_N(expected_first, out_first, n, "wrong result from transform_..._scan");
    ::std::fill_n(out_first, n, trash);
}

template <typename Type>
struct test_transform_exclusive_scan
{
    template <typename Policy, typename InputIterator, typename OutputIterator, typename Size, typename UnaryOp,
              typename T, typename BinaryOp>
    void
    operator()(Policy&& exec, InputIterator first, InputIterator last, OutputIterator out_first,
               OutputIterator out_last, OutputIterator expected_first, OutputIterator /* expected_last */, Size n,
               UnaryOp unary_op, T init, BinaryOp binary_op, T trash)
    {
        using namespace std;

        if constexpr (!TestUtils::is_reverse_v<InputIterator>)
        {
            auto orr2 = transform_exclusive_scan(std::forward<Policy>(exec), first, last, out_first, init, binary_op, unary_op);
            EXPECT_TRUE(out_last == orr2, "transform_exclusive_scan returned wrong iterator");
            EXPECT_EQ_N(expected_first, out_first, n, "wrong result from transform_exclusive_scan");
            std::fill_n(out_first, n, trash);
        }
    }
};

// The scan overwrites its input, so the input is restored from in_first before every policy
template <typename Type>
struct test_transform_exclusive_scan_in_place
{
    template <typename Policy, typename InputIterator, typename Iterator, typename Size, typename UnaryOp, typename T,
              typename BinaryOp>
    void
    operator()(Policy&& exec, InputIterator in_first, InputIterator in_last, Iterator first, Iterator last,
               Iterator expected_first, Iterator /* expected_last */, Size n, UnaryOp unary_op, T init, BinaryOp binary_op,
               T /* trash */)
    {
        if constexpr (!TestUtils::is_reverse_v<Iterator>)
        {
            std::copy(in_first, in_last, first);
            auto orr = oneapi::dpl::transform_exclusive_scan(std::forward<Policy>(exec), first, last, first, init, binary_op, unary_op);
            EXPECT_TRUE(last == orr, "in-place transform_exclusive_scan returned wrong iterator");
            EXPECT_EQ_N(expected_first, first, n, "wrong result from in-place transform_exclusive_scan");
        }
    }
};

template <typename Type>
struct test_transform_inclusive_scan_init
{
    template <typename Policy, typename InputIterator, typename OutputIterator, typename Size, typename UnaryOp,
              typename T, typename BinaryOp>
    void
    operator()(Policy&& exec, InputIterator first, InputIterator last, OutputIterator out_first,
               OutputIterator out_last, OutputIterator expected_first, OutputIterator /* expected_last */, Size n,
               UnaryOp unary_op, T init, BinaryOp binary_op, T trash)
    {
        using namespace std;

        if constexpr (!TestUtils::is_reverse_v<InputIterator>)
        {
            auto orr2 = transform_inclusive_scan(std::forward<Policy>(exec), first, last, out_first, binary_op, unary_op, init);
            EXPECT_TRUE(out_last == orr2, "transform_inclusive_scan returned wrong iterator");
            EXPECT_EQ_N(expected_first, out_first, n, "wrong result from transform_inclusive_scan");
            std::fill_n(out_first, n, trash);
        }
    }
};

template <typename Type>
struct test_transform_inclusive_scan
{
    template <typename Policy, typename InputIterator, typename OutputIterator, typename Size, typename UnaryOp,
              typename T, typename BinaryOp>
    void
    operator()(Policy&& exec, InputIterator first, InputIterator last, OutputIterator out_first,
               OutputIterator out_last, OutputIterator expected_first, OutputIterator /* expected_last */, Size n,
               UnaryOp unary_op, T /* init */, BinaryOp binary_op, T trash)
    {
        using namespace std;

        if constexpr (!TestUtils::is_reverse_v<InputIterator>)
        {
            if (n > 0)
            {
                auto orr2 = transform_inclusive_scan(std::forward<Policy>(exec), first, last, out_first, binary_op, unary_op);
                EXPECT_TRUE(out_last == orr2, "transform_inclusive_scan returned wrong iterator");
                EXPECT_EQ_N(expected_first, out_first, n, "wrong result from transform_inclusive_scan");
                std::fill_n(out_first, n, trash);
            }
        }
    }
};

const std::uint32_t encryption_mask = 0x314;

template <typename InputIterator, typename OutputIterator, typename UnaryOperation, typename T,
          typename BinaryOperation>
::std::pair<OutputIterator, T>
transform_inclusive_scan_serial(InputIterator first, InputIterator last, OutputIterator result, UnaryOperation unary_op,
                                T init, BinaryOperation binary_op) noexcept
{
    for (; first != last; ++first, (void) ++result)
    {
        init = binary_op(init, unary_op(*first));
        *result = init;
    }
    return ::std::make_pair(result, init);
}

template <typename InputIterator, typename OutputIterator, typename UnaryOperation, typename T,
          typename BinaryOperation>
::std::pair<OutputIterator, T>
transform_exclusive_scan_serial(InputIterator first, InputIterator last, OutputIterator result, UnaryOperation unary_op,
                                T init, BinaryOperation binary_op) noexcept
{
    for (; first != last; ++first, (void) ++result)
    {
        *result = init;
        init = binary_op(init, unary_op(*first));
    }
    return ::std::make_pair(result, init);
}

template <typename In, typename Out, typename UnaryOp, typename BinaryOp>
void
test(UnaryOp unary_op, Out init, BinaryOp binary_op, Out trash)
{
    for (size_t n = 1; n <= TestUtils::get_scan_test_max_n(); n = n <= 16 ? n + 1 : size_t(3.1415 * n))
    {
        Sequence<In> in(n, [](size_t k) { return In(k ^ encryption_mask); });

        Out tmp = init;
        Sequence<Out> expected1(n, [&](size_t k) -> Out {
            Out val = tmp;
            tmp = binary_op(tmp, unary_op(in[k]));
            return val;
        });

        tmp = init;
        Sequence<Out> expected2(n, [&](size_t k) -> Out {
            tmp = binary_op(tmp, unary_op(in[k]));
            return tmp;
        });

        // Inclusive scan without init
        Sequence<Out> expected3(n, [&](size_t k) -> Out {
            tmp = k == 0 ? unary_op(in[k]) : binary_op(tmp, unary_op(in[k]));
            return tmp;
        });

        Sequence<Out> out(n, [&](size_t) { return trash; });

#ifdef _PSTL_TEST_TRANSFORM_INCLUSIVE_SCAN
        transform_inclusive_scan_serial(in.cbegin(), in.cend(), out.fbegin(), unary_op, init, binary_op);
        check_and_reset(expected2.begin(), out.begin(), out.size(), trash);
        invoke_on_all_policies<1>()(test_transform_inclusive_scan_init<In>(), in.begin(), in.end(), out.begin(),
                                    out.end(), expected2.begin(), expected2.end(), in.size(), unary_op, init,
                                    binary_op, trash);
        invoke_on_all_policies<2>()(test_transform_inclusive_scan<In>(), in.begin(), in.end(), out.begin(), out.end(),
                                    expected3.begin(), expected3.end(), in.size(), unary_op, init, binary_op, trash);
#if !ONEDPL_FPGA_DEVICE
        invoke_on_all_policies<3>()(test_transform_inclusive_scan_init<In>(), in.cbegin(), in.cend(), out.begin(),
                                    out.end(), expected2.begin(), expected2.end(), in.size(), unary_op, init,
                                    binary_op, trash);
        invoke_on_all_policies<4>()(test_transform_inclusive_scan<In>(), in.cbegin(), in.cend(), out.begin(),
                                    out.end(), expected3.begin(), expected3.end(), in.size(), unary_op, init,
                                    binary_op, trash);
#endif
#endif // _PSTL_TEST_TRANSFORM_INCLUSIVE_SCAN
#ifdef _PSTL_TEST_TRANSFORM_EXCLUSIVE_SCAN
        transform_exclusive_scan_serial(in.cbegin(), in.cend(), out.fbegin(), unary_op, init, binary_op);
        check_and_reset(expected1.begin(), out.begin(), out.size(), trash);
        invoke_on_all_policies<5>()(test_transform_exclusive_scan<In>(), in.begin(), in.end(), out.begin(), out.end(),
                                    expected1.begin(), expected1.end(), in.size(), unary_op, init, binary_op, trash);
#if !ONEDPL_FPGA_DEVICE
        invoke_on_all_policies<6>()(test_transform_exclusive_scan<In>(), in.cbegin(), in.cend(), out.begin(),
                                    out.end(), expected1.begin(), expected1.end(), in.size(), unary_op, init,
                                    binary_op, trash);
#endif
        invoke_on_all_policies<13>()(test_transform_exclusive_scan_in_place<In>(), in.begin(), in.end(), out.begin(), out.end(),
                                     expected1.begin(), expected1.end(), in.size(), unary_op, init, binary_op, trash);
#endif // _PSTL_TEST_TRANSFORM_EXCLUSIVE_SCAN
    }
}

template <typename In, typename Out, typename UnaryOp, typename BinaryOp>
void
test_matrix(UnaryOp unary_op, Out init, BinaryOp binary_op, Out trash)
{
    for (size_t n = 0; n <= TestUtils::get_scan_test_max_n(); n = n <= 16 ? n + 1 : size_t(3.1415 * n))
    {
        Sequence<In> in(n, [](size_t k) { return In(k, k + 1); });

        Out tmp = init;
        Sequence<Out> expected1(n, [&](size_t k) -> Out {
            Out val = tmp;
            tmp = binary_op(tmp, unary_op(in[k]));
            return val;
        });

        tmp = init;
        Sequence<Out> expected2(n, [&](size_t k) -> Out {
            tmp = binary_op(tmp, unary_op(in[k]));
            return tmp;
        });

        // Inclusive scan without init
        Sequence<Out> expected3(n, [&](size_t k) -> Out {
            tmp = k == 0 ? unary_op(in[k]) : binary_op(tmp, unary_op(in[k]));
            return tmp;
        });

        Sequence<Out> out(n, [&](size_t) { return trash; });

#ifdef _PSTL_TEST_TRANSFORM_INCLUSIVE_SCAN
        invoke_on_all_policies<7>()(test_transform_inclusive_scan_init<In>(), in.begin(), in.end(), out.begin(),
                                    out.end(), expected2.begin(), expected2.end(), in.size(), unary_op, init, binary_op,
                                    trash);
        invoke_on_all_policies<8>()(test_transform_inclusive_scan_init<In>(), in.cbegin(), in.cend(), out.begin(),
                                    out.end(), expected2.begin(), expected2.end(), in.size(), unary_op, init, binary_op,
                                    trash);
        invoke_on_all_policies<9>()(test_transform_inclusive_scan<In>(), in.begin(), in.end(), out.begin(), out.end(),
                                     expected3.begin(), expected3.end(), in.size(), unary_op, init, binary_op, trash);
        invoke_on_all_policies<10>()(test_transform_inclusive_scan<In>(), in.cbegin(), in.cend(), out.begin(),
                                     out.end(), expected3.begin(), expected3.end(), in.size(), unary_op, init, binary_op,
                                     trash);
#endif
#ifdef _PSTL_TEST_TRANSFORM_EXCLUSIVE_SCAN
#if !TEST_GCC10_EXCLUSIVE_SCAN_BROKEN
        invoke_on_all_policies<11>()(test_transform_exclusive_scan<In>(), in.begin(), in.end(), out.begin(), out.end(),
                                    expected1.begin(), expected1.end(), in.size(), unary_op, init, binary_op, trash);
        invoke_on_all_policies<12>()(test_transform_exclusive_scan<In>(), in.cbegin(), in.cend(), out.begin(),
                                    out.end(), expected1.begin(), expected1.end(), in.size(), unary_op, init, binary_op,
                                    trash);
#endif
#endif
    }
}

struct InputItem
{
    std::int32_t price;
    std::int32_t qty;
};

// The unary operation of transform_exclusive_scan takes the input elements as they are,
// not converted to the type of init (https://github.com/uxlfoundation/oneDPL/issues/2961)
template <std::size_t CallNumber, typename In, typename Generator, typename UnaryOp>
void
test_unary_op_input(Generator generator, UnaryOp unary_op)
{
    using Out = std::int32_t;

    const Out init = 0;
    const Out trash = -1;
    for (size_t n = 1; n <= TestUtils::get_scan_test_max_n(); n = n <= 16 ? n + 1 : size_t(3.1415 * n))
    {
        Sequence<In> in(n, generator);

        Out tmp = init;
        Sequence<Out> expected(n, [&](size_t k) -> Out {
            Out val = tmp;
            tmp += unary_op(in[k]);
            return val;
        });

        Sequence<Out> out(n, [&](size_t) { return trash; });

        invoke_on_all_policies<CallNumber>()(test_transform_exclusive_scan<In>(), in.begin(), in.end(), out.begin(), out.end(),
                                             expected.begin(), expected.end(), in.size(), unary_op, init, std::plus<Out>(), trash);
    }
}

// An element that converts to std::int64_t with a loss: "+=" with a partial sum of std::int64_t would convert it,
// while std::plus<> calls the operator below
struct LossyElement
{
    std::int32_t price;
    std::int32_t qty;
    operator std::int64_t() const { return price; }
};

std::int64_t
operator+(std::int64_t a, const LossyElement& b)
{
    return a + std::int64_t(b.price) * b.qty;
}

template <typename Policy, typename In, typename T, typename BinaryOp>
void
check_scans_with_element_type(Policy&& exec, const std::vector<In>& in, T init, BinaryOp binary_op)
{
    const auto unary_op = [](const In& x) { return x; };
    const std::size_t n = in.size();

    std::vector<T> expected_exclusive(n);
    std::vector<T> expected_inclusive(n);
    T sum = init;
    for (std::size_t k = 0; k < n; ++k)
    {
        expected_exclusive[k] = sum;
        sum = binary_op(sum, unary_op(in[k]));
        expected_inclusive[k] = sum;
    }

    std::vector<T> out(n);
    oneapi::dpl::transform_exclusive_scan(exec, in.begin(), in.end(), out.begin(), init, binary_op, unary_op);
    EXPECT_EQ_N(expected_exclusive.begin(), out.begin(), n, "wrong result from transform_exclusive_scan with an element of another type");
    oneapi::dpl::transform_inclusive_scan(exec, in.begin(), in.end(), out.begin(), binary_op, unary_op, init);
    EXPECT_EQ_N(expected_inclusive.begin(), out.begin(), n, "wrong result from transform_inclusive_scan with an element of another type");
}

// The SIMD scan of "+" must not add an element with "+=" when the operation would convert it to the type of init
// first (std::plus<T> with an element of another type), or when "+=" would convert it (std::plus<> with an element
// of a class type)
template <typename Policy>
void
test_scans_with_element_type(Policy&& exec)
{
    for (std::size_t n : {1, 2, 7, 64, 1000, 100000})
    {
        std::vector<double> values(n);
        for (std::size_t k = 0; k < n; ++k)
            values[k] = double(k % 4) * 0.25 - 0.375;
        check_scans_with_element_type(exec, values, std::int32_t{1}, std::plus<std::int32_t>());

        std::vector<LossyElement> items(n);
        for (std::size_t k = 0; k < n; ++k)
            items[k] = LossyElement{std::int32_t(k % 7 + 1), std::int32_t(k % 3 + 2)};
        check_scans_with_element_type(exec, items, std::int64_t{5}, std::plus<>());
    }
}

int
main()
{
#if !_PSTL_ICC_19_TEST_SIMD_UDS_WINDOWS_RELEASE_BROKEN
    test_matrix<Matrix2x2<std::int32_t>, Matrix2x2<std::int32_t>>([](const Matrix2x2<std::int32_t> x) { return x; },
                                                        Matrix2x2<std::int32_t>(), multiply_matrix<std::int32_t>(),
                                                        Matrix2x2<std::int32_t>(-666, 666));
#endif
    test<std::int32_t, std::uint32_t>([](std::int32_t x) { return x++; }, -123, [](std::int32_t x, std::int32_t y) { return x + y; }, 666);
#ifdef _PSTL_TEST_TRANSFORM_EXCLUSIVE_SCAN
    // The input values do not survive the conversion to the type of init
    test_unary_op_input<14, float>([](size_t k) { return float(k % 4) * 0.25f + 0.125f; }, [](float x) { return x > 0.5f ? 1 : 0; });
    // The input type does not convert to the type of init
    test_unary_op_input<15, InputItem>([](size_t k) { return InputItem{std::int32_t(k % 5), std::int32_t(k % 3 + 1)}; },
                                       [](const InputItem& i) { return i.price * i.qty; });
#endif

    test_scans_with_element_type(oneapi::dpl::execution::seq);
    test_scans_with_element_type(oneapi::dpl::execution::unseq);

    return done();
}
