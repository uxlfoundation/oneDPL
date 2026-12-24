// -*- C++ -*-
//===-- header_inclusion_order_numeric_1.pass.cpp -------------------------===//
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

#include _PSTL_TEST_HEADER(numeric)
#include _PSTL_TEST_HEADER(execution)

#include "support/utils.h"

// TODO: check ONEDPL_HAS_RANGE_ALGORITHMS instead once its value is bumped for transform_reduce
#if _ONEDPL_CPP20_RANGES_PRESENT
#include <functional> // std::plus, std::identity
#include <vector>
#endif

int
main()
{
#if _ONEDPL_CPP20_RANGES_PRESENT
    std::vector<int> v = {1, 2, 3, 4};
    const int res = oneapi::dpl::experimental::ranges::transform_reduce(oneapi::dpl::execution::seq, v, 0, std::plus{}, std::identity{});
    EXPECT_TRUE(res == 10, "wrong result in transform_reduce");
#endif
    return TestUtils::done();
}
