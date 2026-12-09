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
#include "support/scan_serial_impl.h"
#include "support/utils_scan.h"

using namespace TestUtils;

#if TEST_DPCPP_BACKEND_PRESENT
static const char kMsgInclusiveScanNormal [] = "Wrong effect from inclusive scan (non-inplace)";
static const char kMsgInclusiveScanInplace[] = "Wrong effect from inclusive scan (inplace)";

struct TestingAlgoritmInclusiveScan
{
    template <typename... TArgs>
    void
    call_onedpl(TArgs&&... args)
    {
        oneapi::dpl::inclusive_scan(std::forward<TArgs>(args)...);
    }

    template <typename... TArgs>
    void
    call_serial(TArgs&&... args)
    {
        inclusive_scan_serial(std::forward<TArgs>(args)...);
    }

    const char*
    getMsg(bool bInplace) const
    {
        return bInplace ? kMsgInclusiveScanInplace : kMsgInclusiveScanNormal;
    }
};

template <typename BinaryOp, int InitValue, typename InitT = int>
struct TestingAlgoritmInclusiveScanExt
{
    template <typename... TArgs>
    void
    call_onedpl(TArgs&&... args)
    {
        oneapi::dpl::inclusive_scan(std::forward<TArgs>(args)..., BinaryOp(), InitT(InitValue));
    }

    template <typename... TArgs>
    void
    call_serial(TArgs&&... args)
    {
        inclusive_scan_serial(std::forward<TArgs>(args)..., BinaryOp(), InitT(InitValue));
    }

    const char*
    getMsg(bool bInplace) const
    {
        return bInplace ? kMsgInclusiveScanInplace : kMsgInclusiveScanNormal;
    }
};

template <sycl::usm::alloc alloc_type, typename ValueType, typename BinaryOperation>
void
run_test()
{
    // Non inplace
    test2buffers<alloc_type, test_scan_non_inplace<ValueType, TestingAlgoritmInclusiveScan>>();
    test2buffers<alloc_type,
                 test_scan_non_inplace<ValueType, TestingAlgoritmInclusiveScanExt<BinaryOperation, 2, ValueType>>>();

    // Inplace
    test1buffer<alloc_type, test_scan_inplace<ValueType, TestingAlgoritmInclusiveScan>>();
    test1buffer<alloc_type,
                test_scan_inplace<ValueType, TestingAlgoritmInclusiveScanExt<BinaryOperation, 2, ValueType>>>();
}

// Only the forms with a binary operation, e.g. for an operation that needs many registers
template <sycl::usm::alloc alloc_type, typename ValueType, typename BinaryOperation>
void
run_test_with_binary_op()
{
    test2buffers<alloc_type, test_scan_non_inplace<ValueType, TestingAlgoritmInclusiveScanExt<BinaryOperation, 2, ValueType>>>();
    test1buffer<alloc_type, test_scan_inplace<ValueType, TestingAlgoritmInclusiveScanExt<BinaryOperation, 2, ValueType>>>();
}
#endif // TEST_DPCPP_BACKEND_PRESENT

int
main()
{
#if TEST_DPCPP_BACKEND_PRESENT

    using ValueType = int;
    using BinaryOperation = std::plus<ValueType>;

    // Run tests for USM shared memory
    run_test<sycl::usm::alloc::shared, ValueType, BinaryOperation>();
    // Run tests for USM device memory
    run_test<sycl::usm::alloc::device, ValueType, BinaryOperation>();

    // Run tests with a non-trivially-copyable but device-copyable value type
    using NonTrivialValueType = arith_device_copyable;
    using NonTrivialBinaryOperation = std::plus<NonTrivialValueType>;
    run_test<sycl::usm::alloc::shared, NonTrivialValueType, NonTrivialBinaryOperation>();
    run_test<sycl::usm::alloc::device, NonTrivialValueType, NonTrivialBinaryOperation>();

    // Run tests with non-trivially-copyable value types large enough to make the local memory a limit of the
    // work-group size (USM shared memory and sycl::buffer)
    using SizedValueType160 = sized_arith_device_copyable<160>;
    run_test<sycl::usm::alloc::shared, SizedValueType160, std::plus<SizedValueType160>>();
    using SizedValueType256 = sized_arith_device_copyable<256>;
    run_test<sycl::usm::alloc::shared, SizedValueType256, std::plus<SizedValueType256>>();

    // Run tests with a binary operation that needs many registers, which may not fit a work-group of the largest
    // size of the device (USM shared memory and sycl::buffer)
    run_test_with_binary_op<sycl::usm::alloc::shared, ValueType, register_heavy<BinaryOperation>>();

#endif // TEST_DPCPP_BACKEND_PRESENT

    return TestUtils::done(TEST_DPCPP_BACKEND_PRESENT);
}
