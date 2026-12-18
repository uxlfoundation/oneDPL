//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <utility>
#include <vector>
#include <sycl/sycl.hpp>
#include <oneapi/dpl/dynamic_selection>
#include <oneapi/dpl/functional>

#include "Img.hpp"
#include "ImgFormat.hpp"

using namespace std;
using namespace sycl;
namespace ex = oneapi::dpl::experimental;

using Image = Img<ImgFormat::BMP>;

int g_num_images = 4;

const char* g_fnames[3] = {"input/silver512.bmp", "input/silver512.bmp", "input/silverfalls1.bmp"};

void
fillVectors(int mix, std::vector<Image>& input_images, std::vector<Image>& output_images,
            std::vector<sycl::buffer<ImgPixel>>& input_buffers, std::vector<sycl::buffer<ImgPixel>>& output_buffers)
{

    if (mix > 3)
        g_num_images = 3;
    else
        g_num_images = 4;

    for (int i = 0; i < g_num_images; ++i)
    {
        int index = 0;
        switch (mix)
        {
        case 1:
            // 1 - Small images only
            index = i % 2;
            break;
        case 2:
            // 2 - Large images only
            index = 2;
            break;
        case 3:
            // 3 - 2 small : 2 large
            index = std::min(i % 4, 2);
            break;
        case 4:
            // 4 - 2 small : 1 large
            index = i % 3;
            break;
        case 5:
            // 5 - 1 small : 2 large
            index = std::min(i % 3 + 1, 2);
            break;
        }

        Image image{0, 0};
        if (!image.read(g_fnames[index]))
            exit(1);
        output_images.emplace_back(image.width(), image.height());
        input_images.push_back(std::move(image));
    }

    // Buffers are created after the image vectors are complete so that their host pointers stay valid.
    for (int i = 0; i < g_num_images; ++i)
    {
        const Image& in = input_images[i];
        sycl::range<1> num_pixels(size_t(in.width()) * in.height());
        input_buffers.emplace_back(in.data(), num_pixels);
        output_buffers.emplace_back(output_images[i].data(), num_pixels);
    }
}

void
writeImages(const std::vector<Image>& output_images)
{
    const char* out_names[4] = {"out0.bmp", "out1.bmp", "out2.bmp", "out3.bmp"};
    for (int i = 0; i < g_num_images; ++i)
        output_images[i].write(out_names[i]);
}

static ImgPixel
ApplyFilter(ImgPixel src)
{
    auto clamp = [](float v) { return static_cast<uint8_t>(v > 255.f ? 255.f : v); };
    ImgPixel dst;
    dst.set(clamp(0.272f * src.r + 0.534f * src.g + 0.131f * src.b), // blue
            clamp(0.349f * src.r + 0.686f * src.g + 0.168f * src.b), // green
            clamp(0.393f * src.r + 0.769f * src.g + 0.189f * src.b), // red
            src.a);
    return dst;
}

template <typename T>
int
invokeDS(int num_offloads, std::vector<sycl::queue>& resources, std::vector<sycl::buffer<ImgPixel>>& input_buffers,
         std::vector<sycl::buffer<ImgPixel>>& output_buffers)
{

    T p(resources);

    auto t_begin = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < num_offloads; ++i)
    {
        try
        {
            sycl::buffer<ImgPixel>& in = input_buffers[i % g_num_images];
            sycl::buffer<ImgPixel>& out = output_buffers[i % g_num_images];
            size_t num_pixels = in.size();

            auto f1 = [&](sycl::queue q, size_t n) {
                // See what device was actually selected for this queue.
                cout << "Lambda running on " << q.get_device().get_info<info::device::name>() << "\n";

                // Submit a command group for execution. Returns immediately, not waiting
                // for command group completion.
                return q.submit([&](auto& h) {
                    // This lambda defines a "command group" - a set of commands for the
                    // device sharing some state and executed in-order - i.e. creation of
                    // accessors may lead to on-device memory allocation, only after that
                    // the kernel will be enqueued.
                    // A command group can contain at most one parallel_for, single_task or
                    // parallel_for_workgroup construct.
                    accessor image_acc(in, h, read_only);
                    accessor image_exp_acc(out, h, write_only);

                    // This is the simplest form sycl::handler::parallel_for -
                    // - it specifies "flat" 1D ND range(num_pixels), runtime will select
                    //   local size
                    // - kernel lambda accepts single sycl::id argument, which has very
                    //   limited API; see the spec for more complex forms
                    // the lambda parameter of the parallel_for is the kernel, which
                    // actually executes on device
                    h.parallel_for(range<1>(num_pixels),
                                   [=](sycl::id<1> i) { image_exp_acc[i] = ApplyFilter(image_acc[i]); });
                });
            };
            ex::submit_and_wait(p, f1, num_pixels);
        }
        catch (const sycl::exception& e)
        {
            // This catches only synchronous exceptions that happened in current thread
            // during execution. The asynchronous exceptions caused by execution of the
            // command group are caught by the asynchronous exception handler
            // registered. Synchronous exceptions are usually those which are thrown
            // from the SYCL runtime code, such as on invalid constructor arguments. An
            // example of asynchronous exceptions is error occurred during execution of
            // a kernel. Make sure sycl::exception is caught, not std::exception.
            cout << "SYCL exception caught: " << e.what() << "\n";
            return 1;
        }
    }
    auto t_end = std::chrono::high_resolution_clock::now();
    auto total_time = std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_begin).count();

    cout << "Total time == " << total_time << " us\n";
    return 0;
}

void
printUsage(char* exe_name)
{
    std::cout << "Application requires arguments. Usage: " << exe_name << " <num_images> <mix> <policy>" << std::endl
              << "Mix:" << std::endl
              << "1 - Small images only" << std::endl
              << "2 - Large images only" << std::endl
              << "3 - 2 small : 2 large" << std::endl
              << "4 - 2 small : 1 large" << std::endl
              << "5 - 1 small : 2 large" << std::endl
              << std::endl
              << "Policy:" << std::endl
              << "1 - Fixed Resource Policy (CPU)" << std::endl
              << "2 - Fixed Resource Policy (GPU)" << std::endl
              << "3 - Round Robin Policy" << std::endl
              << "4 - Dynamic Load Policy" << std::endl
              << "5 - Auto Tune Policy" << std::endl;
}

void
displayConfig(int mix, int policy, int num_offloads)
{
    std::cout << "Processing " << num_offloads << " images\n";
    switch (mix)
    {
    case 1:
        // 1 - Small images only
        std::cout << "Only small images\n";
        break;
    case 2:
        // 2 - Large images only
        std::cout << "Only large images\n";
        break;
    case 3:
        // 3 - 2 small : 2 large
        std::cout << "50/50 small images and large images\n";
        break;
    case 4:
        // 4 - 2 small : 1 large
        std::cout << "2 small images for each large image\n";
        break;
    case 5:
        // 5 - 1 small : 2 large
        std::cout << "2 large images for each small image\n";
        break;
    }
    switch (policy)
    {
    case 1:
        std::cout << "Using fixed_resource_policy to always select the CPU\n";
        break;
    case 2:
        std::cout << "Using fixed_resource_policy to always select the GPU\n";
        break;
    case 3:
        std::cout << "Using round_robin_policy to alternate between CPU and GPU\n";
        break;
    case 4:
        std::cout << "Using dynamic_load_policy to select least loaded device\n";
        break;
    case 5:
        std::cout << "Using auto_tune_policy to select best device for each image size\n";
        break;
    }
    std::cout << "\n";
}

int
main(int argc, char* argv[])
{
    int num_offloads{100}, mix{2}, policy{2};
    std::vector<sycl::queue> resources;

    std::vector<Image> input_images;
    std::vector<Image> output_images;
    std::vector<sycl::buffer<ImgPixel>> input_buffers;
    std::vector<sycl::buffer<ImgPixel>> output_buffers;

    if (argc < 4)
    {
        printUsage(argv[0]);
        return -1;
    }
    else
    {
        int n = std::atoi(argv[1]);
        if (n <= 0)
        {
            std::cout << "num offloads must be a positive integer." << std::endl;
            return -1;
        }
        else
        {
            num_offloads = n;
        }
        int m = std::atoi(argv[2]);
        if (m <= 0 || m > 5)
        {
            std::cout << "Improper mix choice.\n";
            printUsage(argv[0]);
            return -1;
        }
        else
        {
            mix = m;
        }
        policy = std::atoi(argv[3]);
    }

    displayConfig(mix, policy, num_offloads);
    fillVectors(mix, input_images, output_images, input_buffers, output_buffers);

    switch (policy)
    {
    case 1:
        try
        {
            // Add CPUs to the universe of devices.
            resources.push_back(sycl::queue{sycl::cpu_selector_v});
        }
        catch (...)
        {
            std::cout << "Unable to create CPU queue\n";
        }
        invokeDS<ex::fixed_resource_policy<sycl::queue>>(num_offloads, resources, input_buffers, output_buffers);
        break;
    case 2:
        try
        {
            // Add GPUs to the universe of devices.
            resources.push_back(sycl::queue{sycl::gpu_selector_v});
        }
        catch (...)
        {
            std::cout << "Unable to create GPU queue\n";
        }
        invokeDS<ex::fixed_resource_policy<sycl::queue>>(num_offloads, resources, input_buffers, output_buffers);
        break;
    case 3:
        try
        {
            // Add CPUs and GPUs to the universe of devices.
            resources.push_back(sycl::queue{sycl::cpu_selector_v});
            resources.push_back(sycl::queue{sycl::gpu_selector_v});
        }
        catch (...)
        {
            std::cout << "Unable to create queues\n";
        }
        invokeDS<ex::round_robin_policy<sycl::queue>>(num_offloads, resources, input_buffers, output_buffers);
        break;
    case 4:
        try
        {
            resources.push_back(sycl::queue{sycl::gpu_selector_v});
            resources.push_back(sycl::queue{sycl::cpu_selector_v});
        }
        catch (...)
        {
            std::cout << "Unable to create queues\n";
        }
        invokeDS<ex::dynamic_load_policy<sycl::queue>>(num_offloads, resources, input_buffers, output_buffers);
        break;
    case 5:
        try
        {
            auto prop_list = sycl::property_list{sycl::property::queue::enable_profiling()};
            resources.push_back(sycl::queue{sycl::gpu_selector_v, prop_list});
            resources.push_back(sycl::queue{sycl::cpu_selector_v, prop_list});
        }
        catch (...)
        {
            std::cout << "Unable to create queues\n";
        }
        invokeDS<ex::auto_tune_policy<sycl::queue, oneapi::dpl::identity, ex::sycl_backend, std::size_t>>(
            num_offloads, resources, input_buffers, output_buffers);
        break;
    default:
        std::cout << "Invalid policy." << std::endl;
        printUsage(argv[0]);
        return -1;
        break;
    }

    // Destroying the buffers writes the results back to output_images.
    input_buffers.clear();
    output_buffers.clear();
    writeImages(output_images);

    return 0;
}
