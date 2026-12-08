// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Copyright (C) UXL Foundation Contributors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "support/test_config.h"

#include "oneapi/dpl/execution"
#include "oneapi/dpl/numeric"
#include "oneapi/dpl/iterator"

#include "support/utils.h"
#include "scan_bfloat16_common.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#if TEST_DPCPP_BACKEND_PRESENT && defined(SYCL_IMPLEMENTATION_INTEL)
void
test_with_bfloat16(sycl::queue& q, std::size_t n)
{
    using T = sycl::ext::oneapi::bfloat16;
    // Truncate n to be a multiple of num_segments for simplicity
    const std::size_t num_segments = n / 100;
    const std::size_t row_n = n / num_segments;
    const std::size_t total_n = row_n * num_segments;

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
    auto col_iter = oneapi::dpl::make_transform_iterator(idx_iter, [row_n](std::size_t i) { return i / row_n; });
    oneapi::dpl::inclusive_scan_by_segment(policy, col_iter, col_iter + total_n, in, out, std::equal_to<std::size_t>(),
                                           std::plus<T>());

    // Validation
    // EXPECT* utilities cannot be used because their precision requirements are too strict for bfloat16
    // 2% relative tolerance, 0.02 absolute tolerance for values near zero
    auto approx_equal = [](float act, float exp) {
        return std::fabs(act - exp) <= std::max(0.02f * std::fabs(exp), 0.02f);
    };
    for (std::size_t i = 0; i < total_n; ++i)
    {
        if (!approx_equal(static_cast<float>(out[i]), static_cast<float>(expected[i])))
        {
            std::string message = "inclusive_scan_by_segment failed for bfloat16 at index " + std::to_string(i) +
                                  ": expected " + std::to_string(static_cast<float>(expected[i])) + ", got " +
                                  std::to_string(static_cast<float>(out[i]));
            EXPECT_TRUE(false, message.c_str());
        }
    }
    sycl::free(in, q);
    sycl::free(out, q);
}
#endif // TEST_DPCPP_BACKEND_PRESENT && defined(SYCL_IMPLEMENTATION_INTEL)

int
main()
{
    bool executed = false;
#if TEST_DPCPP_BACKEND_PRESENT && defined(SYCL_IMPLEMENTATION_INTEL)
    try
    {
        auto q = TestUtils::get_test_queue();
        if (has_bfloat16_conversion_support(q.get_device()))
        {
            test_with_bfloat16(q, 1000);
            test_with_bfloat16(q, 35000);
            executed = true;
        }
    }
    catch (const sycl::exception& exc)
    {
        std::cerr << "Exception: " << exc.what() << " (error code: " << exc.code().value() << ")" << std::endl;
        return EXIT_FAILURE;
    }
#endif // TEST_DPCPP_BACKEND_PRESENT && defined(SYCL_IMPLEMENTATION_INTEL)

    return TestUtils::done(executed);
}
