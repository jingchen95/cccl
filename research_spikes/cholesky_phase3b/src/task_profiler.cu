//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <cuda_runtime.h>
#include <nvml.h>

#include <cublas_v2.h>
#include <cusolverDn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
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

void check_cublas(const cublasStatus_t status, const char* const expression)
{
  if (status != CUBLAS_STATUS_SUCCESS)
  {
    throw std::runtime_error(std::string(expression) + ": cuBLAS status " + std::to_string(status));
  }
}

void check_cusolver(const cusolverStatus_t status, const char* const expression)
{
  if (status != CUSOLVER_STATUS_SUCCESS)
  {
    throw std::runtime_error(std::string(expression) + ": cuSOLVER status " + std::to_string(status));
  }
}

class nvml_clock_unavailable : public std::runtime_error
{
  using std::runtime_error::runtime_error;
};

void check_nvml(const nvmlReturn_t status, const char* const expression)
{
  if (status == NVML_ERROR_NO_PERMISSION || status == NVML_ERROR_NOT_SUPPORTED)
  {
    throw nvml_clock_unavailable(std::string(expression) + ": " + nvmlErrorString(status));
  }
  if (status != NVML_SUCCESS)
  {
    throw std::runtime_error(std::string(expression) + ": " + nvmlErrorString(status));
  }
}

#define PROFILE_CUDA_CHECK(call) check_cuda((call), #call)
#define PROFILE_CUBLAS_CHECK(call) check_cublas((call), #call)
#define PROFILE_CUSOLVER_CHECK(call) check_cusolver((call), #call)
#define PROFILE_NVML_CHECK(call) check_nvml((call), #call)

enum class task_type
{
  potrf,
  trsm,
  syrk,
  gemm
};

const char* to_string(const task_type task) noexcept
{
  switch (task)
  {
    case task_type::potrf:
      return "POTRF";
    case task_type::trsm:
      return "TRSM";
    case task_type::syrk:
      return "SYRK";
    case task_type::gemm:
      return "GEMM";
  }
  return "UNKNOWN";
}

task_type parse_task(const std::string& value)
{
  if (value == "POTRF")
  {
    return task_type::potrf;
  }
  if (value == "TRSM")
  {
    return task_type::trsm;
  }
  if (value == "SYRK")
  {
    return task_type::syrk;
  }
  if (value == "GEMM")
  {
    return task_type::gemm;
  }
  throw std::invalid_argument("--task must be POTRF, TRSM, SYRK, or GEMM");
}

struct options
{
  task_type task = task_type::gemm;
  int device = 0;
  int tile_size = 1024;
  unsigned int frequency_mhz = 2520;
  std::size_t warmup = 5;
  std::size_t latency_samples = 25;
  std::size_t energy_batches = 5;
  double target_batch_ms = 500.0;
  std::filesystem::path output;
};

options parse_options(const int argc, char** argv)
{
  options result;
  bool task_seen = false;
  for (int index = 1; index < argc; ++index)
  {
    const std::string argument = argv[index];
    if (argument == "--task" && index + 1 < argc)
    {
      result.task = parse_task(argv[++index]);
      task_seen = true;
    }
    else if (argument == "--device" && index + 1 < argc)
    {
      result.device = std::stoi(argv[++index]);
    }
    else if (argument == "--tile-size" && index + 1 < argc)
    {
      result.tile_size = std::stoi(argv[++index]);
    }
    else if (argument == "--frequency-mhz" && index + 1 < argc)
    {
      result.frequency_mhz = static_cast<unsigned int>(std::stoul(argv[++index]));
    }
    else if (argument == "--warmup" && index + 1 < argc)
    {
      result.warmup = std::stoul(argv[++index]);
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
    else if (argument == "--output" && index + 1 < argc)
    {
      result.output = argv[++index];
    }
    else
    {
      throw std::invalid_argument("unknown or incomplete argument: " + argument);
    }
  }
  if (!task_seen || result.output.empty())
  {
    throw std::invalid_argument("--task and --output are required");
  }
  if (result.tile_size <= 0 || result.frequency_mhz == 0 || result.latency_samples == 0
      || result.energy_batches == 0 || result.target_batch_ms <= 0.0)
  {
    throw std::invalid_argument("profiling counts, tile size, frequency, and target batch time must be positive");
  }
  return result;
}

__global__ void initialize_matrices(double* const a, double* const b, double* const c, const int n)
{
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= n * n)
  {
    return;
  }
  const int row = index % n;
  const int column = index / n;
  a[index] = row == column ? static_cast<double>(2 * n) : 1.0 / static_cast<double>(row + column + 1);
  b[index] = row == column ? 1.0 : 0.0001 * static_cast<double>((row + 3 * column) % 29);
  c[index] = row == column ? 1.0 : 0.0;
}

class nvml_measurement_device
{
public:
  explicit nvml_measurement_device(const int cuda_device)
  {
    PROFILE_NVML_CHECK(nvmlInit_v2());
    initialized_ = true;
    std::array<char, 32> pci_bus_id{};
    PROFILE_CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id.data(), pci_bus_id.size(), cuda_device));
    pci_bus_id_ = pci_bus_id.data();
    PROFILE_NVML_CHECK(nvmlDeviceGetHandleByPciBusId_v2(pci_bus_id_.c_str(), &handle_));
    std::array<char, NVML_DEVICE_UUID_BUFFER_SIZE> uuid{};
    PROFILE_NVML_CHECK(nvmlDeviceGetUUID(handle_, uuid.data(), uuid.size()));
    uuid_ = uuid.data();
    std::array<char, NVML_DEVICE_NAME_BUFFER_SIZE> name{};
    PROFILE_NVML_CHECK(nvmlDeviceGetName(handle_, name.data(), name.size()));
    name_ = name.data();
  }

  ~nvml_measurement_device()
  {
    if (locked_)
    {
      static_cast<void>(nvmlDeviceResetGpuLockedClocks(handle_));
    }
    if (initialized_)
    {
      static_cast<void>(nvmlShutdown());
    }
  }

  unsigned long long energy_mj() const
  {
    unsigned long long result = 0;
    PROFILE_NVML_CHECK(nvmlDeviceGetTotalEnergyConsumption(handle_, &result));
    return result;
  }

  void lock_graphics_clock(const unsigned int frequency_mhz)
  {
    PROFILE_NVML_CHECK(nvmlDeviceSetGpuLockedClocks(handle_, frequency_mhz, frequency_mhz));
    locked_ = true;
  }

  void reset_graphics_clock()
  {
    if (!locked_)
    {
      return;
    }
    PROFILE_NVML_CHECK(nvmlDeviceResetGpuLockedClocks(handle_));
    locked_ = false;
  }

  unsigned int graphics_clock_mhz() const
  {
    unsigned int result = 0;
    PROFILE_NVML_CHECK(nvmlDeviceGetClockInfo(handle_, NVML_CLOCK_GRAPHICS, &result));
    return result;
  }

  const std::string& uuid() const noexcept
  {
    return uuid_;
  }

  const std::string& pci_bus_id() const noexcept
  {
    return pci_bus_id_;
  }

  const std::string& name() const noexcept
  {
    return name_;
  }

private:
  nvmlDevice_t handle_ = nullptr;
  std::string uuid_;
  std::string pci_bus_id_;
  std::string name_;
  bool initialized_ = false;
  bool locked_ = false;
};

class task_fixture
{
public:
  explicit task_fixture(const int tile_size)
      : tile_size_(tile_size)
      , bytes_(static_cast<std::size_t>(tile_size) * tile_size * sizeof(double))
  {
    PROFILE_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    PROFILE_CUBLAS_CHECK(cublasCreate(&cublas_));
    PROFILE_CUSOLVER_CHECK(cusolverDnCreate(&cusolver_));
    PROFILE_CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    PROFILE_CUSOLVER_CHECK(cusolverDnSetStream(cusolver_, stream_));
    PROFILE_CUDA_CHECK(cudaMalloc(&a_, bytes_));
    PROFILE_CUDA_CHECK(cudaMalloc(&b_, bytes_));
    PROFILE_CUDA_CHECK(cudaMalloc(&c_, bytes_));
    PROFILE_CUDA_CHECK(cudaMalloc(&original_a_, bytes_));
    PROFILE_CUDA_CHECK(cudaMalloc(&info_, sizeof(int)));
    initialize_matrices<<<(tile_size_ * tile_size_ + 255) / 256, 256, 0, stream_>>>(a_, b_, c_, tile_size_);
    PROFILE_CUDA_CHECK(cudaGetLastError());
    PROFILE_CUDA_CHECK(cudaMemcpyAsync(original_a_, a_, bytes_, cudaMemcpyDeviceToDevice, stream_));
    PROFILE_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
      cusolver_, CUBLAS_FILL_MODE_LOWER, tile_size_, a_, tile_size_, &workspace_elements_));
    PROFILE_CUDA_CHECK(
      cudaMalloc(&workspace_, static_cast<std::size_t>(workspace_elements_) * sizeof(double)));
    PROFILE_CUDA_CHECK(cudaStreamSynchronize(stream_));
  }

  ~task_fixture()
  {
    for (double* pointer : potrf_pool_)
    {
      static_cast<void>(cudaFree(pointer));
    }
    static_cast<void>(cudaFree(workspace_));
    static_cast<void>(cudaFree(info_));
    static_cast<void>(cudaFree(original_a_));
    static_cast<void>(cudaFree(c_));
    static_cast<void>(cudaFree(b_));
    static_cast<void>(cudaFree(a_));
    static_cast<void>(cusolverDnDestroy(cusolver_));
    static_cast<void>(cublasDestroy(cublas_));
    static_cast<void>(cudaStreamDestroy(stream_));
  }

  cudaStream_t stream() const noexcept
  {
    return stream_;
  }

  void reset(const task_type task)
  {
    initialize_matrices<<<(tile_size_ * tile_size_ + 255) / 256, 256, 0, stream_>>>(a_, b_, c_, tile_size_);
    PROFILE_CUDA_CHECK(cudaGetLastError());
    if (task == task_type::potrf)
    {
      PROFILE_CUDA_CHECK(cudaMemcpyAsync(a_, original_a_, bytes_, cudaMemcpyDeviceToDevice, stream_));
    }
  }

  void ensure_potrf_pool(const std::size_t count)
  {
    if (potrf_pool_.size() >= count)
    {
      return;
    }
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    PROFILE_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    static_cast<void>(total_bytes);
    const std::size_t maximum_count = std::max<std::size_t>(1, free_bytes * 35 / 100 / bytes_);
    if (count > maximum_count)
    {
      throw std::runtime_error(
        "adaptive POTRF batch requires " + std::to_string(count) + " matrices but the 35% memory cap permits "
        + std::to_string(maximum_count));
    }
    while (potrf_pool_.size() < count)
    {
      double* pointer = nullptr;
      PROFILE_CUDA_CHECK(cudaMalloc(&pointer, bytes_));
      potrf_pool_.push_back(pointer);
    }
  }

  std::size_t maximum_potrf_pool_size() const
  {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    PROFILE_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    static_cast<void>(total_bytes);
    return std::max<std::size_t>(1, free_bytes * 35 / 100 / bytes_);
  }

  void reset_potrf_pool(const std::size_t count)
  {
    ensure_potrf_pool(count);
    for (std::size_t index = 0; index < count; ++index)
    {
      PROFILE_CUDA_CHECK(
        cudaMemcpyAsync(potrf_pool_[index], original_a_, bytes_, cudaMemcpyDeviceToDevice, stream_));
    }
  }

  void submit(const task_type task, const std::size_t potrf_index = 0)
  {
    constexpr double one = 1.0;
    constexpr double minus_one = -1.0;
    switch (task)
    {
      case task_type::potrf:
      {
        double* const factor = potrf_pool_.empty() ? a_ : potrf_pool_.at(potrf_index);
        PROFILE_CUSOLVER_CHECK(cusolverDnDpotrf(
          cusolver_,
          CUBLAS_FILL_MODE_LOWER,
          tile_size_,
          factor,
          tile_size_,
          workspace_,
          workspace_elements_,
          info_));
        break;
      }
      case task_type::trsm:
        PROFILE_CUBLAS_CHECK(cublasDtrsm(
          cublas_,
          CUBLAS_SIDE_RIGHT,
          CUBLAS_FILL_MODE_LOWER,
          CUBLAS_OP_T,
          CUBLAS_DIAG_NON_UNIT,
          tile_size_,
          tile_size_,
          &one,
          a_,
          tile_size_,
          b_,
          tile_size_));
        break;
      case task_type::syrk:
        PROFILE_CUBLAS_CHECK(cublasDsyrk(
          cublas_,
          CUBLAS_FILL_MODE_LOWER,
          CUBLAS_OP_N,
          tile_size_,
          tile_size_,
          &minus_one,
          a_,
          tile_size_,
          &one,
          c_,
          tile_size_));
        break;
      case task_type::gemm:
        PROFILE_CUBLAS_CHECK(cublasDgemm(
          cublas_,
          CUBLAS_OP_N,
          CUBLAS_OP_T,
          tile_size_,
          tile_size_,
          tile_size_,
          &minus_one,
          a_,
          tile_size_,
          b_,
          tile_size_,
          &one,
          c_,
          tile_size_));
        break;
    }
  }

private:
  int tile_size_;
  std::size_t bytes_;
  cudaStream_t stream_ = nullptr;
  cublasHandle_t cublas_ = nullptr;
  cusolverDnHandle_t cusolver_ = nullptr;
  double* a_ = nullptr;
  double* b_ = nullptr;
  double* c_ = nullptr;
  double* original_a_ = nullptr;
  double* workspace_ = nullptr;
  int* info_ = nullptr;
  int workspace_elements_ = 0;
  std::vector<double*> potrf_pool_;
};

double time_one(task_fixture& fixture, const task_type task)
{
  if (task == task_type::potrf)
  {
    fixture.reset_potrf_pool(1);
  }
  else
  {
    fixture.reset(task);
  }
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  PROFILE_CUDA_CHECK(cudaEventCreate(&start));
  PROFILE_CUDA_CHECK(cudaEventCreate(&stop));
  PROFILE_CUDA_CHECK(cudaEventRecord(start, fixture.stream()));
  fixture.submit(task);
  PROFILE_CUDA_CHECK(cudaEventRecord(stop, fixture.stream()));
  PROFILE_CUDA_CHECK(cudaEventSynchronize(stop));
  float elapsed_ms = 0.0F;
  PROFILE_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
  PROFILE_CUDA_CHECK(cudaEventDestroy(stop));
  PROFILE_CUDA_CHECK(cudaEventDestroy(start));
  return elapsed_ms;
}

struct energy_batch
{
  std::size_t operations = 0;
  double elapsed_ms = 0.0;
  double energy_mj = 0.0;
  std::vector<unsigned int> observed_clocks_mhz;
};

energy_batch measure_energy_batch(
  task_fixture& fixture,
  const task_type task,
  const std::size_t operations,
  const nvml_measurement_device& monitor)
{
  if (task == task_type::potrf)
  {
    fixture.reset_potrf_pool(operations);
  }
  else
  {
    fixture.reset(task);
  }
  PROFILE_CUDA_CHECK(cudaStreamSynchronize(fixture.stream()));

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  PROFILE_CUDA_CHECK(cudaEventCreate(&start));
  PROFILE_CUDA_CHECK(cudaEventCreate(&stop));
  const unsigned long long energy_before = monitor.energy_mj();
  PROFILE_CUDA_CHECK(cudaEventRecord(start, fixture.stream()));
  for (std::size_t operation = 0; operation < operations; ++operation)
  {
    fixture.submit(task, operation);
  }
  PROFILE_CUDA_CHECK(cudaEventRecord(stop, fixture.stream()));

  std::vector<unsigned int> clocks;
  while (true)
  {
    const cudaError_t status = cudaEventQuery(stop);
    if (status == cudaSuccess)
    {
      break;
    }
    if (status != cudaErrorNotReady)
    {
      PROFILE_CUDA_CHECK(status);
    }
    clocks.push_back(monitor.graphics_clock_mhz());
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  const unsigned long long energy_after = monitor.energy_mj();
  float elapsed_ms = 0.0F;
  PROFILE_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
  PROFILE_CUDA_CHECK(cudaEventDestroy(stop));
  PROFILE_CUDA_CHECK(cudaEventDestroy(start));
  if (clocks.empty())
  {
    clocks.push_back(monitor.graphics_clock_mhz());
  }
  return {operations, elapsed_ms, static_cast<double>(energy_after - energy_before), std::move(clocks)};
}
}

int main(int argc, char** argv)
{
  try
  {
    const options parsed = parse_options(argc, argv);
    PROFILE_CUDA_CHECK(cudaSetDevice(parsed.device));
    nvml_measurement_device monitor(parsed.device);
    monitor.lock_graphics_clock(parsed.frequency_mhz);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    task_fixture fixture(parsed.tile_size);
    for (std::size_t iteration = 0; iteration < parsed.warmup; ++iteration)
    {
      static_cast<void>(time_one(fixture, parsed.task));
    }

    std::vector<double> latencies_ms;
    latencies_ms.reserve(parsed.latency_samples);
    for (std::size_t sample = 0; sample < parsed.latency_samples; ++sample)
    {
      latencies_ms.push_back(time_one(fixture, parsed.task));
    }
    std::vector<double> sorted = latencies_ms;
    std::sort(sorted.begin(), sorted.end());
    const double pilot_median_ms = sorted[sorted.size() / 2];
    std::size_t batch_operations = static_cast<std::size_t>(std::clamp(
      std::ceil(parsed.target_batch_ms / std::max(1.0e-6, pilot_median_ms)), 1.0, 10000.0));
    if (parsed.task == task_type::potrf)
    {
      batch_operations = std::min(batch_operations, fixture.maximum_potrf_pool_size());
    }

    std::vector<energy_batch> energy_batches;
    energy_batches.reserve(parsed.energy_batches);
    for (std::size_t batch = 0; batch < parsed.energy_batches; ++batch)
    {
      energy_batches.push_back(measure_energy_batch(fixture, parsed.task, batch_operations, monitor));
    }
    monitor.reset_graphics_clock();

    std::filesystem::create_directories(parsed.output.parent_path());
    std::ofstream output(parsed.output);
    output << "record_kind,task_type,tile_size,requested_clock_mhz,observed_clock_mean_mhz,"
              "observed_clock_min_mhz,observed_clock_max_mhz,cuda_device,gpu_uuid,pci_bus_id,gpu_name,"
              "sample_or_batch,operations,latency_ms,total_energy_mj,per_task_energy_mj,measurement_method\n";
    for (std::size_t sample = 0; sample < latencies_ms.size(); ++sample)
    {
      output << "latency," << to_string(parsed.task) << ',' << parsed.tile_size << ',' << parsed.frequency_mhz
             << ",,,," << parsed.device << ',' << monitor.uuid() << ',' << monitor.pci_bus_id() << ','
             << monitor.name() << ',' << sample << ",1," << std::setprecision(17) << latencies_ms[sample]
             << ",,,CUDA_EVENT\n";
    }
    for (std::size_t batch = 0; batch < energy_batches.size(); ++batch)
    {
      const energy_batch& value = energy_batches[batch];
      const double clock_mean = std::accumulate(
                                  value.observed_clocks_mhz.begin(), value.observed_clocks_mhz.end(), 0.0)
                              / static_cast<double>(value.observed_clocks_mhz.size());
      const auto [minimum_clock, maximum_clock] = std::minmax_element(
        value.observed_clocks_mhz.begin(), value.observed_clocks_mhz.end());
      output << "energy," << to_string(parsed.task) << ',' << parsed.tile_size << ',' << parsed.frequency_mhz << ','
             << std::setprecision(17) << clock_mean << ',' << *minimum_clock << ',' << *maximum_clock << ','
             << parsed.device << ',' << monitor.uuid() << ',' << monitor.pci_bus_id() << ',' << monitor.name() << ','
             << batch << ',' << value.operations << ',' << value.elapsed_ms / value.operations << ','
             << value.energy_mj << ',' << value.energy_mj / value.operations
             << ",NVML_TOTAL_ENERGY_BATCH\n";
    }
    std::cout << "TASK_PROFILE_PASS task=" << to_string(parsed.task) << " tile_size=" << parsed.tile_size
              << " frequency_mhz=" << parsed.frequency_mhz << " batch_operations=" << batch_operations << '\n';
    return 0;
  }
  catch (const nvml_clock_unavailable& error)
  {
    std::cerr << "TASK_PROFILE_SKIP_DVFS: " << error.what() << '\n';
    return 77;
  }
  catch (const std::exception& error)
  {
    std::cerr << "TASK_PROFILE_FAIL: " << error.what() << '\n';
    return 1;
  }
}
