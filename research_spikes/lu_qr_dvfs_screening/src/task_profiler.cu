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

#define SCREEN_CUDA_CHECK(call) check_cuda((call), #call)
#define SCREEN_CUBLAS_CHECK(call) check_cublas((call), #call)
#define SCREEN_CUSOLVER_CHECK(call) check_cusolver((call), #call)
#define SCREEN_NVML_CHECK(call) check_nvml((call), #call)

enum class task_type
{
  lu_getrf,
  lu_trsm,
  lu_gemm,
  qr_geqrf,
  qr_ormqr
};

const char* to_string(const task_type task) noexcept
{
  switch (task)
  {
    case task_type::lu_getrf:
      return "LU_GETRF";
    case task_type::lu_trsm:
      return "LU_TRSM";
    case task_type::lu_gemm:
      return "LU_GEMM";
    case task_type::qr_geqrf:
      return "QR_GEQRF";
    case task_type::qr_ormqr:
      return "QR_ORMQR";
  }
  return "UNKNOWN";
}

task_type parse_task(const std::string& value)
{
  if (value == "LU_GETRF")
  {
    return task_type::lu_getrf;
  }
  if (value == "LU_TRSM")
  {
    return task_type::lu_trsm;
  }
  if (value == "LU_GEMM")
  {
    return task_type::lu_gemm;
  }
  if (value == "QR_GEQRF")
  {
    return task_type::qr_geqrf;
  }
  if (value == "QR_ORMQR")
  {
    return task_type::qr_ormqr;
  }
  throw std::invalid_argument(
    "--task must be LU_GETRF, LU_TRSM, LU_GEMM, QR_GEQRF, or QR_ORMQR");
}

struct options
{
  task_type task = task_type::lu_gemm;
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
    throw std::invalid_argument("profiling parameters must be positive");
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
  c[index] = row == column ? 1.0 : 0.0002 * static_cast<double>((3 * row + column) % 31);
}

class nvml_measurement_device
{
public:
  explicit nvml_measurement_device(const int cuda_device)
  {
    SCREEN_NVML_CHECK(nvmlInit_v2());
    initialized_ = true;
    std::array<char, 32> pci_bus_id{};
    SCREEN_CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id.data(), pci_bus_id.size(), cuda_device));
    pci_bus_id_ = pci_bus_id.data();
    SCREEN_NVML_CHECK(nvmlDeviceGetHandleByPciBusId_v2(pci_bus_id_.c_str(), &handle_));
    std::array<char, NVML_DEVICE_UUID_BUFFER_SIZE> uuid{};
    SCREEN_NVML_CHECK(nvmlDeviceGetUUID(handle_, uuid.data(), uuid.size()));
    uuid_ = uuid.data();
    std::array<char, NVML_DEVICE_NAME_BUFFER_SIZE> name{};
    SCREEN_NVML_CHECK(nvmlDeviceGetName(handle_, name.data(), name.size()));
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
    SCREEN_NVML_CHECK(nvmlDeviceGetTotalEnergyConsumption(handle_, &result));
    return result;
  }

  void lock_graphics_clock(const unsigned int frequency_mhz)
  {
    SCREEN_NVML_CHECK(nvmlDeviceSetGpuLockedClocks(handle_, frequency_mhz, frequency_mhz));
    locked_ = true;
  }

  void reset_graphics_clock()
  {
    if (locked_)
    {
      SCREEN_NVML_CHECK(nvmlDeviceResetGpuLockedClocks(handle_));
      locked_ = false;
    }
  }

  unsigned int graphics_clock_mhz() const
  {
    unsigned int result = 0;
    SCREEN_NVML_CHECK(nvmlDeviceGetClockInfo(handle_, NVML_CLOCK_GRAPHICS, &result));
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
    SCREEN_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    SCREEN_CUBLAS_CHECK(cublasCreate(&cublas_));
    SCREEN_CUSOLVER_CHECK(cusolverDnCreate(&cusolver_));
    SCREEN_CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    SCREEN_CUSOLVER_CHECK(cusolverDnSetStream(cusolver_, stream_));
    SCREEN_CUDA_CHECK(cudaMalloc(&a_, bytes_));
    SCREEN_CUDA_CHECK(cudaMalloc(&b_, bytes_));
    SCREEN_CUDA_CHECK(cudaMalloc(&c_, bytes_));
    SCREEN_CUDA_CHECK(cudaMalloc(&original_a_, bytes_));
    SCREEN_CUDA_CHECK(cudaMalloc(&tau_, static_cast<std::size_t>(tile_size_) * sizeof(double)));
    SCREEN_CUDA_CHECK(cudaMalloc(&pivots_, static_cast<std::size_t>(tile_size_) * sizeof(int)));
    SCREEN_CUDA_CHECK(cudaMalloc(&info_, sizeof(int)));
    initialize_matrices<<<(tile_size_ * tile_size_ + 255) / 256, 256, 0, stream_>>>(
      a_, b_, c_, tile_size_);
    SCREEN_CUDA_CHECK(cudaGetLastError());
    SCREEN_CUDA_CHECK(cudaMemcpyAsync(original_a_, a_, bytes_, cudaMemcpyDeviceToDevice, stream_));

    int getrf_workspace = 0;
    int geqrf_workspace = 0;
    SCREEN_CUSOLVER_CHECK(
      cusolverDnDgetrf_bufferSize(cusolver_, tile_size_, tile_size_, a_, tile_size_, &getrf_workspace));
    SCREEN_CUSOLVER_CHECK(
      cusolverDnDgeqrf_bufferSize(cusolver_, tile_size_, tile_size_, a_, tile_size_, &geqrf_workspace));
    int ormqr_workspace = 0;
    SCREEN_CUSOLVER_CHECK(cusolverDnDormqr_bufferSize(
      cusolver_,
      CUBLAS_SIDE_LEFT,
      CUBLAS_OP_T,
      tile_size_,
      tile_size_,
      tile_size_,
      a_,
      tile_size_,
      tau_,
      c_,
      tile_size_,
      &ormqr_workspace));
    workspace_elements_ = std::max({getrf_workspace, geqrf_workspace, ormqr_workspace});
    SCREEN_CUDA_CHECK(cudaMalloc(&workspace_, static_cast<std::size_t>(workspace_elements_) * sizeof(double)));

    SCREEN_CUDA_CHECK(cudaMemcpyAsync(a_, original_a_, bytes_, cudaMemcpyDeviceToDevice, stream_));
    SCREEN_CUSOLVER_CHECK(cusolverDnDgeqrf(
      cusolver_,
      tile_size_,
      tile_size_,
      a_,
      tile_size_,
      tau_,
      workspace_,
      workspace_elements_,
      info_));
    SCREEN_CUDA_CHECK(cudaStreamSynchronize(stream_));
    check_info(task_type::qr_geqrf);
  }

  ~task_fixture()
  {
    for (double* const pointer : factor_pool_)
    {
      static_cast<void>(cudaFree(pointer));
    }
    static_cast<void>(cudaFree(workspace_));
    static_cast<void>(cudaFree(info_));
    static_cast<void>(cudaFree(pivots_));
    static_cast<void>(cudaFree(tau_));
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

  bool needs_fresh_factor(const task_type task) const noexcept
  {
    return task == task_type::lu_getrf || task == task_type::qr_geqrf;
  }

  void check_info(const task_type task) const
  {
    if (task != task_type::lu_getrf && task != task_type::qr_geqrf && task != task_type::qr_ormqr)
    {
      return;
    }
    int host_info = -1;
    SCREEN_CUDA_CHECK(cudaMemcpy(&host_info, info_, sizeof(int), cudaMemcpyDeviceToHost));
    if (host_info != 0)
    {
      throw std::runtime_error(
        std::string(to_string(task)) + " returned devInfo=" + std::to_string(host_info));
    }
  }

  void reset(const task_type task)
  {
    if (task == task_type::qr_ormqr)
    {
      initialize_matrices<<<(tile_size_ * tile_size_ + 255) / 256, 256, 0, stream_>>>(
        original_a_, b_, c_, tile_size_);
    }
    else
    {
      initialize_matrices<<<(tile_size_ * tile_size_ + 255) / 256, 256, 0, stream_>>>(
        original_a_, b_, c_, tile_size_);
    }
    SCREEN_CUDA_CHECK(cudaGetLastError());
  }

  std::size_t maximum_factor_pool_size() const
  {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    SCREEN_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    static_cast<void>(total_bytes);
    return std::max<std::size_t>(1, free_bytes * 35 / 100 / bytes_);
  }

  void reset_factor_pool(const std::size_t count)
  {
    if (factor_pool_.size() < count)
    {
      const std::size_t maximum_count = maximum_factor_pool_size();
      if (count > maximum_count)
      {
        throw std::runtime_error(
          "factor batch needs " + std::to_string(count) + " matrices, cap permits "
          + std::to_string(maximum_count));
      }
      while (factor_pool_.size() < count)
      {
        double* pointer = nullptr;
        SCREEN_CUDA_CHECK(cudaMalloc(&pointer, bytes_));
        factor_pool_.push_back(pointer);
      }
    }
    for (std::size_t index = 0; index < count; ++index)
    {
      SCREEN_CUDA_CHECK(
        cudaMemcpyAsync(factor_pool_[index], original_a_, bytes_, cudaMemcpyDeviceToDevice, stream_));
    }
  }

  void submit(const task_type task, const std::size_t factor_index = 0)
  {
    constexpr double one = 1.0;
    constexpr double minus_one = -1.0;
    switch (task)
    {
      case task_type::lu_getrf:
        SCREEN_CUSOLVER_CHECK(cusolverDnDgetrf(
          cusolver_,
          tile_size_,
          tile_size_,
          factor_pool_.at(factor_index),
          tile_size_,
          workspace_,
          pivots_,
          info_));
        break;
      case task_type::lu_trsm:
        SCREEN_CUBLAS_CHECK(cublasDtrsm(
          cublas_,
          CUBLAS_SIDE_LEFT,
          CUBLAS_FILL_MODE_LOWER,
          CUBLAS_OP_N,
          CUBLAS_DIAG_UNIT,
          tile_size_,
          tile_size_,
          &one,
          original_a_,
          tile_size_,
          b_,
          tile_size_));
        break;
      case task_type::lu_gemm:
        SCREEN_CUBLAS_CHECK(cublasDgemm(
          cublas_,
          CUBLAS_OP_N,
          CUBLAS_OP_N,
          tile_size_,
          tile_size_,
          tile_size_,
          &minus_one,
          original_a_,
          tile_size_,
          b_,
          tile_size_,
          &one,
          c_,
          tile_size_));
        break;
      case task_type::qr_geqrf:
        SCREEN_CUSOLVER_CHECK(cusolverDnDgeqrf(
          cusolver_,
          tile_size_,
          tile_size_,
          factor_pool_.at(factor_index),
          tile_size_,
          tau_,
          workspace_,
          workspace_elements_,
          info_));
        break;
      case task_type::qr_ormqr:
        SCREEN_CUSOLVER_CHECK(cusolverDnDormqr(
          cusolver_,
          CUBLAS_SIDE_LEFT,
          CUBLAS_OP_T,
          tile_size_,
          tile_size_,
          tile_size_,
          a_,
          tile_size_,
          tau_,
          c_,
          tile_size_,
          workspace_,
          workspace_elements_,
          info_));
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
  double* tau_ = nullptr;
  double* workspace_ = nullptr;
  int* pivots_ = nullptr;
  int* info_ = nullptr;
  int workspace_elements_ = 0;
  std::vector<double*> factor_pool_;
};

double time_one(task_fixture& fixture, const task_type task)
{
  if (fixture.needs_fresh_factor(task))
  {
    fixture.reset_factor_pool(1);
  }
  else
  {
    fixture.reset(task);
  }
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  SCREEN_CUDA_CHECK(cudaEventCreate(&start));
  SCREEN_CUDA_CHECK(cudaEventCreate(&stop));
  SCREEN_CUDA_CHECK(cudaEventRecord(start, fixture.stream()));
  fixture.submit(task);
  SCREEN_CUDA_CHECK(cudaEventRecord(stop, fixture.stream()));
  SCREEN_CUDA_CHECK(cudaEventSynchronize(stop));
  fixture.check_info(task);
  float elapsed_ms = 0.0F;
  SCREEN_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
  SCREEN_CUDA_CHECK(cudaEventDestroy(stop));
  SCREEN_CUDA_CHECK(cudaEventDestroy(start));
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
  if (fixture.needs_fresh_factor(task))
  {
    fixture.reset_factor_pool(operations);
  }
  else
  {
    fixture.reset(task);
  }
  SCREEN_CUDA_CHECK(cudaStreamSynchronize(fixture.stream()));

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  SCREEN_CUDA_CHECK(cudaEventCreate(&start));
  SCREEN_CUDA_CHECK(cudaEventCreate(&stop));
  const unsigned long long energy_before = monitor.energy_mj();
  SCREEN_CUDA_CHECK(cudaEventRecord(start, fixture.stream()));
  for (std::size_t operation = 0; operation < operations; ++operation)
  {
    fixture.submit(task, operation);
  }
  SCREEN_CUDA_CHECK(cudaEventRecord(stop, fixture.stream()));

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
      SCREEN_CUDA_CHECK(status);
    }
    clocks.push_back(monitor.graphics_clock_mhz());
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  const unsigned long long energy_after = monitor.energy_mj();
  fixture.check_info(task);
  float elapsed_ms = 0.0F;
  SCREEN_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
  SCREEN_CUDA_CHECK(cudaEventDestroy(stop));
  SCREEN_CUDA_CHECK(cudaEventDestroy(start));
  if (clocks.empty())
  {
    clocks.push_back(monitor.graphics_clock_mhz());
  }
  return {operations, elapsed_ms, static_cast<double>(energy_after - energy_before), std::move(clocks)};
}
} // namespace

int main(int argc, char** argv)
{
  try
  {
    const options parsed = parse_options(argc, argv);
    SCREEN_CUDA_CHECK(cudaSetDevice(parsed.device));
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
    if (fixture.needs_fresh_factor(parsed.task))
    {
      batch_operations = std::min(batch_operations, fixture.maximum_factor_pool_size());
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
      output << "latency," << to_string(parsed.task) << ',' << parsed.tile_size << ','
             << parsed.frequency_mhz << ",,,," << parsed.device << ',' << monitor.uuid() << ','
             << monitor.pci_bus_id() << ',' << monitor.name() << ',' << sample << ",1,"
             << std::setprecision(17) << latencies_ms[sample] << ",,,CUDA_EVENT\n";
    }
    for (std::size_t batch = 0; batch < energy_batches.size(); ++batch)
    {
      const energy_batch& value = energy_batches[batch];
      const double clock_mean = std::accumulate(
                                  value.observed_clocks_mhz.begin(), value.observed_clocks_mhz.end(), 0.0)
                              / static_cast<double>(value.observed_clocks_mhz.size());
      const auto [minimum_clock, maximum_clock] = std::minmax_element(
        value.observed_clocks_mhz.begin(), value.observed_clocks_mhz.end());
      output << "energy," << to_string(parsed.task) << ',' << parsed.tile_size << ','
             << parsed.frequency_mhz << ',' << std::setprecision(17) << clock_mean << ','
             << *minimum_clock << ',' << *maximum_clock << ',' << parsed.device << ','
             << monitor.uuid() << ',' << monitor.pci_bus_id() << ',' << monitor.name() << ','
             << batch << ',' << value.operations << ',' << value.elapsed_ms / value.operations << ','
             << value.energy_mj << ',' << value.energy_mj / value.operations
             << ",NVML_TOTAL_ENERGY_BATCH\n";
    }
    std::cout << "LU_QR_TASK_PROFILE_PASS task=" << to_string(parsed.task)
              << " tile_size=" << parsed.tile_size << " frequency_mhz=" << parsed.frequency_mhz
              << " batch_operations=" << batch_operations << '\n';
    return 0;
  }
  catch (const nvml_clock_unavailable& error)
  {
    std::cerr << "LU_QR_TASK_PROFILE_SKIP_DVFS: " << error.what() << '\n';
    return 77;
  }
  catch (const std::exception& error)
  {
    std::cerr << "LU_QR_TASK_PROFILE_FAIL: " << error.what() << '\n';
    return 1;
  }
}
