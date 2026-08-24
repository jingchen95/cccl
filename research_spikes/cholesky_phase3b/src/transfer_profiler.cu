//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <cuda_runtime.h>
#include <nvml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{
void check_cuda(const cudaError_t status, const char* const expression)
{
  if (status != cudaSuccess)
  {
    throw std::runtime_error(std::string(expression) + ": " + cudaGetErrorString(status));
  }
}

void check_nvml(const nvmlReturn_t status, const char* const expression)
{
  if (status != NVML_SUCCESS)
  {
    throw std::runtime_error(std::string(expression) + ": " + nvmlErrorString(status));
  }
}

#define TRANSFER_CUDA_CHECK(call) check_cuda((call), #call)
#define TRANSFER_NVML_CHECK(call) check_nvml((call), #call)

struct options
{
  int source = 0;
  int destination = 1;
  std::size_t bytes = 8 * 1024 * 1024;
  std::size_t latency_samples = 30;
  std::size_t energy_batches = 5;
  double target_batch_ms = 500.0;
  bool direct = false;
  std::filesystem::path output;
};

options parse_options(const int argc, char** argv)
{
  options result;
  for (int index = 1; index < argc; ++index)
  {
    const std::string argument = argv[index];
    if (argument == "--source" && index + 1 < argc)
    {
      result.source = std::stoi(argv[++index]);
    }
    else if (argument == "--destination" && index + 1 < argc)
    {
      result.destination = std::stoi(argv[++index]);
    }
    else if (argument == "--bytes" && index + 1 < argc)
    {
      result.bytes = std::stoull(argv[++index]);
    }
    else if (argument == "--latency-samples" && index + 1 < argc)
    {
      result.latency_samples = std::stoul(argv[++index]);
    }
    else if (argument == "--energy-batches" && index + 1 < argc)
    {
      result.energy_batches = std::stoul(argv[++index]);
    }
    else if (argument == "--target-batch-ms" && index + 1 < argc)
    {
      result.target_batch_ms = std::stod(argv[++index]);
    }
    else if (argument == "--transport" && index + 1 < argc)
    {
      const std::string transport = argv[++index];
      if (transport == "direct")
      {
        result.direct = true;
      }
      else if (transport != "staged")
      {
        throw std::invalid_argument("--transport must be direct or staged");
      }
    }
    else if (argument == "--output" && index + 1 < argc)
    {
      result.output = argv[++index];
    }
    else
    {
      throw std::invalid_argument("unknown or incomplete argument: " + argument);
    }
  }
  if (result.output.empty() || result.source == result.destination || result.bytes == 0)
  {
    throw std::invalid_argument("non-equal --source/--destination, positive --bytes, and --output are required");
  }
  return result;
}

class energy_devices
{
public:
  energy_devices(const int source, const int destination)
  {
    TRANSFER_NVML_CHECK(nvmlInit_v2());
    initialized_ = true;
    for (const int cuda_device : {source, destination})
    {
      std::array<char, 32> pci{};
      TRANSFER_CUDA_CHECK(cudaDeviceGetPCIBusId(pci.data(), pci.size(), cuda_device));
      nvmlDevice_t handle = nullptr;
      TRANSFER_NVML_CHECK(nvmlDeviceGetHandleByPciBusId_v2(pci.data(), &handle));
      handles_.push_back(handle);
      pci_bus_ids_.emplace_back(pci.data());
      std::array<char, NVML_DEVICE_UUID_BUFFER_SIZE> uuid{};
      TRANSFER_NVML_CHECK(nvmlDeviceGetUUID(handle, uuid.data(), uuid.size()));
      uuids_.emplace_back(uuid.data());
    }
  }

  ~energy_devices()
  {
    if (initialized_)
    {
      static_cast<void>(nvmlShutdown());
    }
  }

  unsigned long long total_energy_mj() const
  {
    unsigned long long result = 0;
    for (const nvmlDevice_t handle : handles_)
    {
      unsigned long long value = 0;
      TRANSFER_NVML_CHECK(nvmlDeviceGetTotalEnergyConsumption(handle, &value));
      result += value;
    }
    return result;
  }

  const std::vector<std::string>& uuids() const noexcept
  {
    return uuids_;
  }

  const std::vector<std::string>& pci_bus_ids() const noexcept
  {
    return pci_bus_ids_;
  }

private:
  std::vector<nvmlDevice_t> handles_;
  std::vector<std::string> uuids_;
  std::vector<std::string> pci_bus_ids_;
  bool initialized_ = false;
};

class copy_transport
{
public:
  virtual ~copy_transport() = default;
  virtual double time_copies(std::size_t repetitions) = 0;
  virtual void verify() const = 0;
};

class staged_copy_transport final : public copy_transport
{
public:
  staged_copy_transport(
    void* const destination,
    const int destination_device,
    const void* const source,
    const int source_device,
    const std::size_t bytes)
      : destination_(destination)
      , source_(source)
      , destination_device_(destination_device)
      , source_device_(source_device)
      , bytes_(bytes)
  {
    TRANSFER_CUDA_CHECK(cudaHostAlloc(&staging_, bytes_, cudaHostAllocPortable));
    TRANSFER_CUDA_CHECK(cudaSetDevice(source_device_));
    TRANSFER_CUDA_CHECK(cudaStreamCreateWithFlags(&source_stream_, cudaStreamNonBlocking));
    TRANSFER_CUDA_CHECK(cudaEventCreateWithFlags(&source_complete_, cudaEventDisableTiming));
    TRANSFER_CUDA_CHECK(cudaSetDevice(destination_device_));
    TRANSFER_CUDA_CHECK(cudaStreamCreateWithFlags(&destination_stream_, cudaStreamNonBlocking));
    TRANSFER_CUDA_CHECK(cudaEventCreateWithFlags(&destination_complete_, cudaEventDisableTiming));
  }

  ~staged_copy_transport()
  {
    static_cast<void>(cudaSetDevice(source_device_));
    static_cast<void>(cudaStreamDestroy(source_stream_));
    static_cast<void>(cudaEventDestroy(source_complete_));
    static_cast<void>(cudaSetDevice(destination_device_));
    static_cast<void>(cudaStreamDestroy(destination_stream_));
    static_cast<void>(cudaEventDestroy(destination_complete_));
    static_cast<void>(cudaFreeHost(staging_));
  }

  double time_copies(const std::size_t repetitions) override
  {
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t repetition = 0; repetition < repetitions; ++repetition)
    {
      TRANSFER_CUDA_CHECK(cudaSetDevice(source_device_));
      if (repetition != 0)
      {
        TRANSFER_CUDA_CHECK(cudaStreamWaitEvent(source_stream_, destination_complete_, 0));
      }
      TRANSFER_CUDA_CHECK(
        cudaMemcpyAsync(staging_, source_, bytes_, cudaMemcpyDeviceToHost, source_stream_));
      TRANSFER_CUDA_CHECK(cudaEventRecord(source_complete_, source_stream_));

      TRANSFER_CUDA_CHECK(cudaSetDevice(destination_device_));
      TRANSFER_CUDA_CHECK(cudaStreamWaitEvent(destination_stream_, source_complete_, 0));
      TRANSFER_CUDA_CHECK(
        cudaMemcpyAsync(destination_, staging_, bytes_, cudaMemcpyHostToDevice, destination_stream_));
      TRANSFER_CUDA_CHECK(cudaEventRecord(destination_complete_, destination_stream_));
    }
    TRANSFER_CUDA_CHECK(cudaEventSynchronize(destination_complete_));
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  }

  void verify() const override
  {
    std::vector<unsigned char> values(bytes_);
    TRANSFER_CUDA_CHECK(cudaSetDevice(destination_device_));
    TRANSFER_CUDA_CHECK(cudaMemcpy(values.data(), destination_, bytes_, cudaMemcpyDeviceToHost));
    if (!std::all_of(values.begin(), values.end(), [](const unsigned char value) { return value == 0x5a; }))
    {
      throw std::runtime_error("cross-device transfer content verification failed");
    }
  }

private:
  void* destination_       = nullptr;
  const void* source_      = nullptr;
  int destination_device_  = -1;
  int source_device_       = -1;
  std::size_t bytes_       = 0;
  void* staging_           = nullptr;
  cudaStream_t source_stream_      = nullptr;
  cudaStream_t destination_stream_ = nullptr;
  cudaEvent_t source_complete_      = nullptr;
  cudaEvent_t destination_complete_ = nullptr;
};

class direct_copy_transport final : public copy_transport
{
public:
  direct_copy_transport(
    void* const destination,
    const int destination_device,
    const void* const source,
    const int source_device,
    const std::size_t bytes)
      : destination_(destination)
      , source_(source)
      , destination_device_(destination_device)
      , source_device_(source_device)
      , bytes_(bytes)
  {
    TRANSFER_CUDA_CHECK(cudaSetDevice(destination_device_));
    int can_access = 0;
    TRANSFER_CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, destination_device_, source_device_));
    if (can_access == 0)
    {
      throw std::runtime_error("direct peer access is unavailable for the requested direction");
    }
    const cudaError_t enable_status = cudaDeviceEnablePeerAccess(source_device_, 0);
    if (enable_status == cudaErrorPeerAccessAlreadyEnabled)
    {
      static_cast<void>(cudaGetLastError());
    }
    else
    {
      TRANSFER_CUDA_CHECK(enable_status);
      enabled_here_ = true;
    }
    TRANSFER_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    TRANSFER_CUDA_CHECK(cudaEventCreateWithFlags(&complete_, cudaEventDisableTiming));
  }

  ~direct_copy_transport() override
  {
    static_cast<void>(cudaSetDevice(destination_device_));
    static_cast<void>(cudaStreamDestroy(stream_));
    static_cast<void>(cudaEventDestroy(complete_));
    if (enabled_here_)
    {
      static_cast<void>(cudaDeviceDisablePeerAccess(source_device_));
    }
  }

  double time_copies(const std::size_t repetitions) override
  {
    TRANSFER_CUDA_CHECK(cudaSetDevice(destination_device_));
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t repetition = 0; repetition < repetitions; ++repetition)
    {
      TRANSFER_CUDA_CHECK(cudaMemcpyPeerAsync(
        destination_, destination_device_, source_, source_device_, bytes_, stream_));
    }
    TRANSFER_CUDA_CHECK(cudaEventRecord(complete_, stream_));
    TRANSFER_CUDA_CHECK(cudaEventSynchronize(complete_));
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  }

  void verify() const override
  {
    std::vector<unsigned char> values(bytes_);
    TRANSFER_CUDA_CHECK(cudaSetDevice(destination_device_));
    TRANSFER_CUDA_CHECK(cudaMemcpy(values.data(), destination_, bytes_, cudaMemcpyDeviceToHost));
    if (!std::all_of(values.begin(), values.end(), [](const unsigned char value) { return value == 0x5a; }))
    {
      throw std::runtime_error("direct peer transfer content verification failed");
    }
  }

private:
  void* destination_      = nullptr;
  const void* source_     = nullptr;
  int destination_device_ = -1;
  int source_device_      = -1;
  std::size_t bytes_      = 0;
  cudaStream_t stream_    = nullptr;
  cudaEvent_t complete_   = nullptr;
  bool enabled_here_      = false;
};
}

int main(int argc, char** argv)
{
  try
  {
    const options parsed = parse_options(argc, argv);
    int peer_access = 0;
    TRANSFER_CUDA_CHECK(cudaDeviceCanAccessPeer(&peer_access, parsed.destination, parsed.source));
    TRANSFER_CUDA_CHECK(cudaSetDevice(parsed.source));
    void* source = nullptr;
    TRANSFER_CUDA_CHECK(cudaMalloc(&source, parsed.bytes));
    TRANSFER_CUDA_CHECK(cudaMemset(source, 0x5a, parsed.bytes));
    TRANSFER_CUDA_CHECK(cudaSetDevice(parsed.destination));
    void* destination = nullptr;
    TRANSFER_CUDA_CHECK(cudaMalloc(&destination, parsed.bytes));
    TRANSFER_CUDA_CHECK(cudaMemset(destination, 0xa5, parsed.bytes));
    std::unique_ptr<copy_transport> transport;
    const char* method = nullptr;
    if (parsed.direct)
    {
      transport = std::make_unique<direct_copy_transport>(
        destination, parsed.destination, source, parsed.source, parsed.bytes);
      method = "CUDA_MEMCPY_PEER_ASYNC_CONTENT_VERIFIED";
    }
    else
    {
      transport = std::make_unique<staged_copy_transport>(
        destination, parsed.destination, source, parsed.source, parsed.bytes);
      method = "PINNED_STAGED_D2H_H2D_CONTENT_VERIFIED";
    }
    energy_devices energy(parsed.source, parsed.destination);

    for (int warmup = 0; warmup < 5; ++warmup)
    {
      static_cast<void>(transport->time_copies(1));
    }
    transport->verify();
    std::vector<double> latencies_ms;
    for (std::size_t sample = 0; sample < parsed.latency_samples; ++sample)
    {
      latencies_ms.push_back(transport->time_copies(1));
    }
    std::vector<double> sorted = latencies_ms;
    std::sort(sorted.begin(), sorted.end());
    const double median_ms = sorted[sorted.size() / 2];
    const std::size_t batch_repetitions = static_cast<std::size_t>(std::clamp(
      std::ceil(parsed.target_batch_ms / std::max(1.0e-6, median_ms)), 1.0, 100000.0));

    std::filesystem::create_directories(parsed.output.parent_path());
    std::ofstream output(parsed.output);
    output << "record_kind,source_gpu,destination_gpu,bytes,peer_access,source_uuid,destination_uuid,"
              "source_pci_bus_id,destination_pci_bus_id,sample_or_batch,repetitions,latency_ms,"
              "total_energy_mj,per_transfer_energy_mj,method\n";
    for (std::size_t sample = 0; sample < latencies_ms.size(); ++sample)
    {
      output << "latency," << parsed.source << ',' << parsed.destination << ',' << parsed.bytes << ','
             << peer_access << ',' << energy.uuids()[0] << ',' << energy.uuids()[1] << ','
             << energy.pci_bus_ids()[0] << ',' << energy.pci_bus_ids()[1] << ',' << sample << ",1,"
             << std::setprecision(17) << latencies_ms[sample] << ",,," << method << '\n';
    }
    for (std::size_t batch = 0; batch < parsed.energy_batches; ++batch)
    {
      const unsigned long long before = energy.total_energy_mj();
      const double elapsed_ms = transport->time_copies(batch_repetitions);
      const unsigned long long after = energy.total_energy_mj();
      const double delta_mj = static_cast<double>(after - before);
      output << "energy," << parsed.source << ',' << parsed.destination << ',' << parsed.bytes << ','
             << peer_access << ',' << energy.uuids()[0] << ',' << energy.uuids()[1] << ','
             << energy.pci_bus_ids()[0] << ',' << energy.pci_bus_ids()[1] << ',' << batch << ','
             << batch_repetitions << ',' << std::setprecision(17) << elapsed_ms / batch_repetitions << ','
             << delta_mj << ',' << delta_mj / batch_repetitions << ',' << method << '\n';
    }
    transport->verify();
    transport.reset();

    TRANSFER_CUDA_CHECK(cudaFree(destination));
    TRANSFER_CUDA_CHECK(cudaSetDevice(parsed.source));
    TRANSFER_CUDA_CHECK(cudaFree(source));
    std::cout << "TRANSFER_PROFILE_PASS source=" << parsed.source << " destination=" << parsed.destination
              << " bytes=" << parsed.bytes << " batch_repetitions=" << batch_repetitions
              << " peer_access=" << peer_access << " content_verified=true method=" << method << '\n';
    return 0;
  }
  catch (const std::exception& error)
  {
    std::cerr << "TRANSFER_PROFILE_FAIL: " << error.what() << '\n';
    return 1;
  }
}
