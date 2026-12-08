// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Copyright (C) UXL Foundation Contributors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _SCAN_BFLOAT16_COMMON_H
#define _SCAN_BFLOAT16_COMMON_H

#include "support/test_config.h"

#if TEST_DPCPP_BACKEND_PRESENT
#    include "support/utils_sycl_defs.h"
#endif

#if TEST_DPCPP_BACKEND_PRESENT && defined(SYCL_IMPLEMENTATION_INTEL)
inline bool
has_bfloat16_conversion_support(const sycl::device& device)
{
    if (device.is_gpu() && device.get_info<sycl::info::device::vendor_id>() == 0x8086)
    {
#if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE) && TEST_LIBSYCL_VERSION >= 80000
        namespace syclex = sycl::ext::oneapi::experimental;
        try
        {
            const auto arch = device.get_info<syclex::info::device::architecture>();
            switch (arch)
            {
                // Intel GPUs without native HW bfloat16 conversion (pre-XE_HPG and MTL/ARL-S/ARL-U).
                // Expected to be fixed in drivers incorporating the following IGC commits:
                //   - https://github.com/intel/intel-graphics-compiler/commit/dc3cdef0a96a1a32c2ffdc06c949eb6c6d824837
                //     (Emulate bfloat16 conversions on platforms without native HW: pre-XE_HPG and MTL)
                //   - https://github.com/intel/intel-graphics-compiler/commit/2078b7e012ce5c465ea9b2b707372d2b5b804d41
                //     (Officially enable SPV_INTEL_bfloat16_conversion extension for all platforms)
                //   - https://github.com/intel/intel-graphics-compiler/commit/e89c1fd0730f4219b3be2c0e29229936db9f34e2
                //     (Emulate bfloat16 conversions on ARL-S and ARL-U)
                case syclex::architecture::intel_gpu_tgllp:
                case syclex::architecture::intel_gpu_rkl:
                case syclex::architecture::intel_gpu_adl_s:
                case syclex::architecture::intel_gpu_adl_p:
                case syclex::architecture::intel_gpu_adl_n:
                case syclex::architecture::intel_gpu_dg1:
                case syclex::architecture::intel_gpu_mtl_u: // also aliases intel_gpu_mtl_s, intel_gpu_arl_u, intel_gpu_arl_s
                case syclex::architecture::intel_gpu_mtl_h:
                    return false;
                default:
                    break;
            }
        }
        catch (const sycl::exception&)
        {
            // Cannot query architecture info at runtime; skip conservatively on Intel GPUs.
            return false;
        }
#else
        // Without architecture info (e.g. libsycl < 8.0 / oneAPI 2024.x), we cannot distinguish
        // affected Intel GPUs, so skip conservatively on Intel GPUs.
        return false;
#endif // defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE) && TEST_LIBSYCL_VERSION >= 80000
    }
    return true;
}
#endif // TEST_DPCPP_BACKEND_PRESENT && defined(SYCL_IMPLEMENTATION_INTEL)

#endif // _SCAN_BFLOAT16_COMMON_H
