// -*- C++ -*-
//===-- reduce_by_segment_fixed_paths.pass.cpp ----------------------------===//
//
// Copyright (C) Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "support/test_config.h"

#include "oneapi/dpl/execution"
#include "oneapi/dpl/numeric"

#include "support/utils.h"

#if TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
#    include "support/sycl_alloc_utils.h"
#    include "support/utils_sycl.h"

#    include <algorithm>
#    include <cstddef>
#    include <cstdint>
#    include <functional>
#    include <type_traits>
#    include <utility>
#    include <vector>

// Only this operation selects the recording submitters. Forward to the original kernels with ordinary addition.
struct traced_plus : std::plus<int>
{
};

enum class path
{
    lane,
    vector_lane,
    single,
    vector_single,
    paired,
    vector_paired,
    work_group,
    flat
};

static std::vector<path> submissions;

template <typename Submitter, path Scalar, path Vector>
struct record_vector_mode : Submitter
{
    using Submitter::Submitter;

    template <typename Sizes, typename Input, typename Output, typename Layout, bool ByVectors>
    void
    operator()(sycl::queue& q, Sizes sizes, Input& input, Output& output, Layout layout,
               std::bool_constant<ByVectors> by_vectors) const
    {
        submissions.push_back(ByVectors ? Vector : Scalar);
        Submitter::operator()(q, sizes, input, output, layout, by_vectors);
    }
};

template <typename Submitter, path Path>
struct record_submission : Submitter
{
    using Submitter::Submitter;

    template <typename... Args>
    decltype(auto)
    operator()(Args&&... args) const
    {
        submissions.push_back(Path);
        return Submitter::operator()(std::forward<Args>(args)...);
    }
};

namespace oneapi::dpl::__par_backend_hetero
{
template <typename... Names>
struct __segmented_reduce_fixed_lane_submitter<int, __internal::__optional_kernel_name<Names...>, traced_plus>
    : record_vector_mode<
          __segmented_reduce_fixed_lane_submitter<int, __internal::__optional_kernel_name<Names...>, std::plus<int>>,
          path::lane, path::vector_lane>
{
    using __segmented_reduce_fixed_lane_submitter::record_vector_mode::record_vector_mode;
};

template <std::uint32_t Count, typename... Names>
struct __segmented_reduce_fixed_sub_group_submitter<int, __internal::__optional_kernel_name<Names...>, traced_plus,
                                                    Count>
    : record_vector_mode<__segmented_reduce_fixed_sub_group_submitter<int, __internal::__optional_kernel_name<Names...>,
                                                                      std::plus<int>, Count>,
                         Count == 1 ? path::single : path::paired,
                         Count == 1 ? path::vector_single : path::vector_paired>
{
    using __segmented_reduce_fixed_sub_group_submitter::record_vector_mode::record_vector_mode;
};

// The default cap exceeds all lengths eligible for fixed work-group dispatch. Lower it to exercise the retry.
struct capped_tuning : __segmented_reduce_fixed_work_group_tuning
{
    static std::size_t
    __max_segment_length(std::size_t)
    {
        return 2048;
    }
};

template <typename... Names, typename... CappedNames>
struct __segmented_reduce_work_group_submitter<int, __internal::__optional_kernel_name<Names...>,
                                               __internal::__optional_kernel_name<CappedNames...>, traced_plus,
                                               __segmented_reduce_fixed_work_group_tuning>
    : record_submission<__segmented_reduce_work_group_submitter<int, __internal::__optional_kernel_name<Names...>,
                                                                __internal::__optional_kernel_name<CappedNames...>,
                                                                std::plus<int>, capped_tuning>,
                        path::work_group>
{
    using __segmented_reduce_work_group_submitter::record_submission::record_submission;
};

template <typename... Names, typename... TailNames>
struct __segmented_reduce_flat_submitter<int, __internal::__optional_kernel_name<Names...>,
                                         __internal::__optional_kernel_name<TailNames...>, traced_plus,
                                         __segmented_reduce_fixed_flat_tuning>
    : record_submission<__segmented_reduce_flat_submitter<int, __internal::__optional_kernel_name<Names...>,
                                                          __internal::__optional_kernel_name<TailNames...>,
                                                          std::plus<int>, __segmented_reduce_fixed_flat_tuning>,
                        path::flat>
{
    using __segmented_reduce_flat_submitter::record_submission::record_submission;
};
} // namespace oneapi::dpl::__par_backend_hetero

void
check_paths(std::size_t length, std::size_t segments, std::size_t shift, const std::vector<path>& expected_paths,
            const char* message, std::size_t cut = 1)
{
    auto policy = TestUtils::get_dpcpp_test_policy<0, traced_plus>();
    sycl::queue q = policy.queue();
    const std::size_t n = length * segments - cut;
    const std::size_t count = segments + 1;
    constexpr int init = 5;
    constexpr int poison = -1;
    std::vector<int> expected(count + 2, poison), result(count + 2, poison);
    std::fill_n(expected.begin() + 1, count, init);
    std::vector<int> input(n + 5, poison);
    using transfer = TestUtils::usm_data_transfer<sycl::usm::alloc::device, int>;
    transfer in(q, input.size());
    transfer out(q, result.begin(), result.end());
    // Align explicitly rather than relying on the allocator's preferred alignment.
    const auto address = reinterpret_cast<std::uintptr_t>(in.get_data());
    const std::size_t first = (16 - address % 16) % 16 / sizeof(int) + shift;
    for (std::size_t i = 0; i < n; ++i)
    {
        input[first + i] = 1 + int(i % 101);
        expected[1 + i / length] += input[first + i];
    }
    in.update_data(input.begin());
    submissions.clear();
    auto end = oneapi::dpl::experimental::reduce_by_segment(policy, in.get_data() + first, in.get_data() + first + n,
                                                            out.get_data() + 1, count, length, init, traced_plus{});
    EXPECT_TRUE(submissions == expected_paths, message);
    EXPECT_EQ(out.get_data() + 1 + count, end, message);
    out.retrieve_data(result.begin());
    EXPECT_EQ_N(expected.begin(), result.begin(), result.size(), message);
}

void
test_fixed_paths(const sycl::queue& q, std::size_t min_width, std::size_t max_width)
{
#    if _ONEDPL_SYCL2020_VEC_LOAD_BROKEN
    constexpr bool vectors = false;
#    else
    constexpr bool vectors = true;
#    endif
    if (min_width >= 4)
    {
        check_paths(4, 17, 0, {vectors ? path::vector_lane : path::lane}, "aligned lane");
        check_paths(4, 17, 1, {path::lane}, "shifted lane");
    }

    const std::size_t pair_threshold = 4 * oneapi::dpl::__internal::__device_hw_threads(q);
    // 512 segments of length 128 fit the small-input limit. Some GPUs pair even the smallest eligible batch.
    if (min_width < 128 && pair_threshold > 512)
    {
        check_paths(128, 512, 0, {vectors ? path::vector_single : path::single}, "aligned single sub-group");
        check_paths(128, 512, 1, {path::single}, "shifted single sub-group");
    }
    if (max_width < 128)
    {
        const std::size_t even_count = std::max<std::size_t>(1024, pair_threshold);
        const path aligned = vectors ? path::vector_paired : path::paired;
        check_paths(256, even_count + 1, 0, {aligned}, "aligned paired sub-group");
        check_paths(256, even_count + 1, 1, {path::paired}, "shifted paired sub-group");
        check_paths(256, even_count, 0, {aligned}, "aligned pair with singleton second segment", /*cut=*/255);
        check_paths(256, even_count, 1, {path::paired}, "shifted pair with singleton second segment", /*cut=*/255);
    }

    // At cap + 1 only the first segment exceeds the cap; the truncated second segment still fits.
    check_paths(2048, 2, 0, {path::work_group}, "work-group at cap");
    check_paths(2049, 2, 0, {path::work_group, path::flat}, "work-group retry above cap");
    check_paths(65537, 2, 0, {path::flat}, "direct flat");
}
#endif

int
main()
{
    bool processed = false;
#if TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
    const auto q = TestUtils::get_dpcpp_test_policy<0, traced_plus>().queue();
    if (q.get_device().is_gpu() && q.get_device().has(sycl::aspect::usm_device_allocations))
    {
        const auto sizes = oneapi::dpl::__internal::__min_max_sub_group_size(q);
        if (sizes.second != 0)
        {
            test_fixed_paths(q, sizes.first, sizes.second);
            processed = true;
        }
    }
#endif
    return TestUtils::done(processed);
}
