// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Same cudaMemcpyPeerAsync/destination stream/content pattern as the existing
// transfer profiler. Record host AND CUDA-event latency under matched clocks.
#include "nvml_clock_controller.cuh"
#include <cuda_runtime.h>
#include <nvml.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using clock_type = std::chrono::steady_clock;
void check(cudaError_t result)
{
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
void check_nvml(nvmlReturn_t result)
{
  if (result != NVML_SUCCESS) throw std::runtime_error(nvmlErrorString(result));
}

int main(int argc, char** argv)
{
  try
  {
    if (argc != 6) throw std::invalid_argument("usage: probe SRC DST BYTES CLOCK_MHZ_OR_0 NEW_CSV");
    const int src = std::stoi(argv[1]), dst = std::stoi(argv[2]);
    const std::size_t bytes = std::stoull(argv[3]);
    const unsigned int frequency = std::stoul(argv[4]);
    const std::filesystem::path output(argv[5]);
    if (src == dst || bytes == 0 || std::filesystem::exists(output)) throw std::invalid_argument("invalid pair/size or existing output");
    region_validation::nvml_clock_controller controller;
    std::array<nvmlDevice_t, 2> nvml_devices{};
    for (int index = 0; index < 2; ++index)
    {
      const int gpu = index == 0 ? src : dst;
      std::array<char, 32> pci{};
      check(cudaDeviceGetPCIBusId(pci.data(), pci.size(), gpu));
      check_nvml(nvmlDeviceGetHandleByPciBusId_v2(pci.data(), &nvml_devices[index]));
      if (frequency) controller.set_core_clock_mhz(gpu, frequency);
    }
    const auto energy = [&]() {
      std::array<unsigned long long, 2> values{};
      for (int i = 0; i < 2; ++i) check_nvml(nvmlDeviceGetTotalEnergyConsumption(nvml_devices[i], &values[i]));
      return values;
    };
    void* source = nullptr;
    void* destination = nullptr;
    check(cudaSetDevice(src)); check(cudaMalloc(&source, bytes)); check(cudaMemset(source, 0x5a, bytes));
    check(cudaSetDevice(dst)); check(cudaMalloc(&destination, bytes));
    int peer = 0; check(cudaDeviceCanAccessPeer(&peer, dst, src));
    if (!peer) throw std::runtime_error("direct P2P unavailable");
    const cudaError_t enabled = cudaDeviceEnablePeerAccess(src, 0);
    if (enabled != cudaErrorPeerAccessAlreadyEnabled) check(enabled);
    else static_cast<void>(cudaGetLastError());
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
    struct timing { double host_ms; float gpu_ms; };
    const auto copy = [&](std::size_t count) {
      const auto host_start = clock_type::now();
      check(cudaEventRecord(start, stream));
      for (std::size_t i = 0; i < count; ++i)
        check(cudaMemcpyPeerAsync(destination, dst, source, src, bytes, stream));
      check(cudaEventRecord(stop, stream)); check(cudaEventSynchronize(stop));
      const double host_ms = std::chrono::duration<double, std::milli>(clock_type::now() - host_start).count();
      float gpu_ms = 0; check(cudaEventElapsedTime(&gpu_ms, start, stop));
      return timing{host_ms, gpu_ms};
    };
    for (int i = 0; i < 5; ++i) copy(1);
    std::vector<unsigned char> content(bytes);
    check(cudaMemcpy(content.data(), destination, bytes, cudaMemcpyDeviceToHost));
    if (!std::all_of(content.begin(), content.end(), [](unsigned char x) { return x == 0x5a; }))
      throw std::runtime_error("content mismatch");
    std::ofstream file(output);
    file << "kind,src_gpu,dst_gpu,bytes,requested_clock_mhz,sample,replays,host_ms,event_ms,src_energy_before_mj,src_energy_after_mj,dst_energy_before_mj,dst_energy_after_mj,src_achieved_mhz,dst_achieved_mhz,status\n";
    double pilot = 0;
    const auto record = [&](const std::string& kind, int sample, std::size_t count, timing t,
                            const auto& before, const auto& after, const std::string& status) {
      file << kind << ',' << src << ',' << dst << ',' << bytes << ',' << frequency << ',' << sample << ',' << count
           << ',' << std::setprecision(17) << t.host_ms << ',' << t.gpu_ms << ',' << before[0] << ',' << after[0]
           << ',' << before[1] << ',' << after[1] << ',' << controller.observed_core_clock_mhz(src).value_or(0)
           << ',' << controller.observed_core_clock_mhz(dst).value_or(0) << ',' << status << '\n';
    };
    const std::array<unsigned long long, 2> empty{};
    for (int sample = 0; sample < 25; ++sample)
    {
      const auto t = copy(1); pilot += t.host_ms / 25;
      record("latency", sample, 1, t, empty, empty, "CONTENT_VERIFIED");
    }
    std::size_t count = std::max<std::size_t>(10, static_cast<std::size_t>(1100 / pilot));
    for (int sample = 0; sample < 5; ++sample)
    {
      for (int attempt = 0; attempt < 4; ++attempt)
      {
        const auto before = energy();
        const auto t = copy(count);
        const auto after = energy();
        const bool valid = t.host_ms >= 1000 && after[0] > before[0] && after[1] > before[1];
        record(valid || attempt == 3 ? "energy" : "energy_attempt", sample, count, t, before, after,
               valid ? "RESOLVED" : "UNRESOLVED");
        if (valid) break;
        count = std::max(count * 2, static_cast<std::size_t>(count * 1200 / t.host_ms));
      }
    }
    controller.reset_core_clock(src); controller.reset_core_clock(dst);
    check(cudaEventDestroy(start)); check(cudaEventDestroy(stop)); check(cudaStreamDestroy(stream));
    check(cudaFree(destination)); check(cudaSetDevice(src)); check(cudaFree(source));
    std::cout << "content_verified=true clocks_reset=" << controller.all_clocks_reset() << '\n';
    return 0;
  }
  catch (const std::exception& error)
  {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
