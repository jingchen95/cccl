// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Implementation-matched operator profiler for the propagation/dense phase-boundary executor
// (research_spikes/dvfs_boundary_gpu_20261112/executor/phase_boundary.cu, sha256 7e221c1d..., copied to ../upstream).
// One GPU, static locked clocks: for every declared (frequency point, operator) unit, lock the clock and settle OUTSIDE
// the window, warm up, run a separate pilot to choose ops/window, then run a fixed number of identical real operator
// calls in each measured window. CUDA events time the operator stream; NVML's total-energy counter gives the whole-card
// window energy; a light sampler records the in-load graphics clock. No result is reused, cancelled or skipped: every
// counted op is one library call or kernel launch on its own input/output buffers.
//
// Operators (identity strings are written to identity.txt and checked by the CPU parser):
//   spmm  cuSPARSE CSR(int32, base 0) A[N,N] x row-major X[N,F] -> Y[N,F], FP32, NON_TRANSPOSE/NON_TRANSPOSE,
//         CUSPARSE_SPMM_ALG_DEFAULT, alpha=1, beta=0, descriptors created/destroyed per call and cusparseSetStream per
//         call, exactly as the executor's task body.
//   gemm  row-major Y[N,F] = X[N,F] W[F,F] through column-major cublasSgemm computing Y^T = W^T X^T:
//         (m,n,k)=(F,N,F), operands W then X, lda=ldb=ldc=F, CUBLAS_OP_N twice, CUBLAS_PEDANTIC_MATH,
//         cublasSetStream per call, as the executor.
//   init  the executor's batch-reset kernel initialize_input<<<ceil(N*F/256),256>>> writing N*F floats.
// Graph / weight / input generators are the executor's kernels verbatim (compile with --fmad=false, as its build).

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <math_constants.h>
#include <nvml.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef PROFILER_SOURCE_SHA256
#  define PROFILER_SOURCE_SHA256 "unrecorded"
#endif

namespace
{
#define CUDA_CHECK(call) do { const auto status = (call); if (status != cudaSuccess) \
  throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(status)); } while (false)
#define SPARSE_CHECK(call) do { const auto status = (call); if (status != CUSPARSE_STATUS_SUCCESS) \
  throw std::runtime_error(std::string(#call) + ": " + cusparseGetErrorString(status)); } while (false)
#define BLAS_CHECK(call) do { if ((call) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(#call); } while (false)
#define NVML_CHECK(call) do { const auto status = (call); if (status != NVML_SUCCESS) \
  throw std::runtime_error(std::string(#call) + ": " + nvmlErrorString(status)); } while (false)

using clock_type = std::chrono::steady_clock;

struct options
{
  std::filesystem::path output;
  int gpu = 0;
  int rows = 2097152, nnz = 16, features = 256, batch = 0;
  std::vector<std::string> operators{"spmm", "gemm", "init"};
  std::vector<unsigned> frequencies; // requested locked clocks, MHz
  bool unlocked = false;             // separately named unlocked control point
  bool verify_only = false;          // tiny full-output dump, no clocks / windows
  std::uint64_t seed = 20261112;
  int windows = 3, warmup_ops = 3, settle_ms = 100, sample_ms = 10;
  double target_ms = 2500, pilot_ms = 300, min_window_ms = 1000;
  long long max_ops = 1000000;
};

std::vector<std::string> split(const std::string& text, char separator)
{
  std::vector<std::string> out;
  std::stringstream input(text);
  std::string item;
  while (std::getline(input, item, separator)) out.push_back(item);
  return out;
}

long long parse_integer(const std::string& text)
{
  std::size_t used = 0;
  const long long value = std::stoll(text, &used);
  if (used != text.size()) throw std::runtime_error("not an integer: " + text);
  return value;
}

double parse_real(const std::string& text)
{
  std::size_t used = 0;
  const double value = std::stod(text, &used);
  if (used != text.size() || !std::isfinite(value)) throw std::runtime_error("not a finite number: " + text);
  return value;
}

options parse(int argc, char** argv)
{
  options out;
  bool frequencies_given = false;
  for (int i = 1; i < argc; ++i)
  {
    const std::string key = argv[i];
    auto value = [&]() -> std::string {
      if (++i == argc) throw std::runtime_error("missing value for " + key);
      return argv[i];
    };
    if (key == "--output") out.output = value();
    else if (key == "--gpu") out.gpu = static_cast<int>(parse_integer(value()));
    else if (key == "--rows") out.rows = static_cast<int>(parse_integer(value()));
    else if (key == "--nnz-per-row") out.nnz = static_cast<int>(parse_integer(value()));
    else if (key == "--features") out.features = static_cast<int>(parse_integer(value()));
    else if (key == "--batch") out.batch = static_cast<int>(parse_integer(value()));
    else if (key == "--operators") out.operators = split(value(), ',');
    else if (key == "--frequencies")
    {
      // explicit list "a,b,c" or grid "lo:hi:step" (inclusive); no rounding is ever applied to a request
      frequencies_given = true;
      const std::string spec = value();
      if (spec.find(':') != std::string::npos)
      {
        const auto parts = split(spec, ':');
        if (parts.size() != 3) throw std::runtime_error("--frequencies grid must be lo:hi:step");
        const long long lo = parse_integer(parts[0]), hi = parse_integer(parts[1]), step = parse_integer(parts[2]);
        if (lo < 1 || hi < lo || step < 1 || (hi - lo) % step != 0) throw std::runtime_error("invalid frequency grid");
        for (long long f = lo; f <= hi; f += step) out.frequencies.push_back(static_cast<unsigned>(f));
      }
      else
        for (const auto& item : split(spec, ','))
        {
          const long long f = parse_integer(item);
          if (f < 1) throw std::runtime_error("requested frequency must be positive; use --unlocked for the unlocked control");
          out.frequencies.push_back(static_cast<unsigned>(f));
        }
    }
    else if (key == "--unlocked") out.unlocked = true;
    else if (key == "--verify-only") out.verify_only = true;
    else if (key == "--seed") out.seed = static_cast<std::uint64_t>(parse_integer(value()));
    else if (key == "--windows") out.windows = static_cast<int>(parse_integer(value()));
    else if (key == "--warmup-ops") out.warmup_ops = static_cast<int>(parse_integer(value()));
    else if (key == "--settle-ms") out.settle_ms = static_cast<int>(parse_integer(value()));
    else if (key == "--clock-sample-ms") out.sample_ms = static_cast<int>(parse_integer(value()));
    else if (key == "--target-window-ms") out.target_ms = parse_real(value());
    else if (key == "--pilot-ms") out.pilot_ms = parse_real(value());
    else if (key == "--min-window-ms") out.min_window_ms = parse_real(value());
    else if (key == "--max-ops") out.max_ops = parse_integer(value());
    else throw std::runtime_error("unknown argument: " + key);
  }
  if (out.output.empty()) throw std::runtime_error("--output required");
  if (!frequencies_given && !out.verify_only)
    for (unsigned f = 480; f <= 1410; f += 15) out.frequencies.push_back(f); // declared default: 63-point A100 grid
  if (out.rows < 1 || out.nnz < 1 || out.features < 1 || out.batch < 0 || out.gpu < 0)
    throw std::runtime_error("positive shapes, nonnegative batch and GPU required");
  if (static_cast<long long>(out.rows) * out.nnz > std::numeric_limits<int>::max()
      || static_cast<long long>(out.features) * out.features > std::numeric_limits<int>::max())
    throw std::runtime_error("int32 index capacity exceeded (as in the executor)");
  for (const auto& name : out.operators)
    if (name != "spmm" && name != "gemm" && name != "init") throw std::runtime_error("unknown operator " + name);
  if (out.operators.empty() || std::set<std::string>(out.operators.begin(), out.operators.end()).size() != out.operators.size())
    throw std::runtime_error("operators must be a nonempty list without repeats");
  if (std::set<unsigned>(out.frequencies.begin(), out.frequencies.end()).size() != out.frequencies.size())
    throw std::runtime_error("repeated requested frequency");
  if (out.verify_only)
  {
    if (!out.frequencies.empty() || out.unlocked) throw std::runtime_error("--verify-only takes no frequency point");
    if (static_cast<std::uint64_t>(out.rows) * out.features > 1000000ULL)
      throw std::runtime_error("--verify-only dumps full outputs: rows*features must be <= 1,000,000");
  }
  else if (out.frequencies.empty() && !out.unlocked) throw std::runtime_error("no frequency point declared");
  if (out.windows < 1 || out.warmup_ops < 1 || out.settle_ms < 0 || out.sample_ms < 1 || out.sample_ms > 1000
      || out.target_ms <= 0 || out.pilot_ms <= 0 || out.min_window_ms <= 0 || out.min_window_ms > out.target_ms || out.max_ops < 1)
    throw std::runtime_error("invalid window / pilot / sampling parameters");
  return out;
}

// ---- executor generators, verbatim from phase_boundary.cu (sha256 7e221c1d...) ----
__global__ void initialize_graph(int* row_ptr, int* columns, float* values, int rows, int degree, float normalizer)
{
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index <= rows) row_ptr[index] = index * degree;
  if (index < rows * degree)
  {
    const int row = index / degree, lane = index % degree;
    columns[index] = static_cast<int>((static_cast<long long>(row) + static_cast<long long>(lane) * 8191) % rows);
    values[index] = degree == 1 ? 1.0F : (lane == 0 ? 0.95F : (0.05F / static_cast<float>(lane)) / normalizer);
  }
}

__global__ void initialize_weights(float* weights, int features, float normalizer)
{
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < features * features)
  {
    const int row = index / features, column = index % features;
    const int offset = (column - row + features) % features;
    weights[index] = (row == column ? 0.99F : 0.0F) + 0.01F / static_cast<float>(offset + 1) / normalizer;
  }
}

__global__ void initialize_input(float* data, std::size_t count, int batch)
{
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count)
    data[index] = 0.01F * (1.0F + static_cast<float>(batch) / 64.0F)
                  + 0.002F * static_cast<float>((index * 17 + 11 + static_cast<std::size_t>(batch) * 7919) % 251) / 251.0F;
}

float harmonic(int count)
{
  float sum = 0;
  for (int i = 1; i <= count; ++i) sum += 1.0F / static_cast<float>(i);
  return sum;
}
// ---- end of verbatim executor code ----

inline constexpr int sample_count = 64;

__host__ __device__ std::size_t sample_index(int sample, std::size_t count) // as the executor's output samples
{
  if (sample == 0) return 0;
  if (sample == 1) return count - 1;
  return (static_cast<std::size_t>(sample) * 2654435761ULL + 12345ULL) % count;
}

__global__ void sample_output(const float* data, std::size_t count, float* samples)
{
  if (threadIdx.x < sample_count) samples[threadIdx.x] = data[sample_index(threadIdx.x, count)];
}

// splitmix64: a fully specified generator so that the CPU parser can recompute the declared schedule exactly
std::uint64_t splitmix64(std::uint64_t& state)
{
  std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

class nvml_device
{
public:
  explicit nvml_device(int gpu)
  {
    NVML_CHECK(nvmlInit_v2());
    std::array<char, 32> bus{};
    CUDA_CHECK(cudaDeviceGetPCIBusId(bus.data(), static_cast<int>(bus.size()), gpu));
    NVML_CHECK(nvmlDeviceGetHandleByPciBusId_v2(bus.data(), &handle_));
    std::array<char, NVML_DEVICE_UUID_BUFFER_SIZE> uuid{};
    NVML_CHECK(nvmlDeviceGetUUID(handle_, uuid.data(), uuid.size()));
    uuid_ = uuid.data();
    bus_ = bus.data();
  }
  ~nvml_device()
  {
    if (touched_) static_cast<void>(nvmlDeviceResetGpuLockedClocks(handle_));
    static_cast<void>(nvmlShutdown());
  }
  nvml_device(const nvml_device&) = delete;
  nvml_device& operator=(const nvml_device&) = delete;
  void lock(unsigned mhz)
  {
    touched_ = true;
    NVML_CHECK(nvmlDeviceSetGpuLockedClocks(handle_, mhz, mhz));
  }
  void unlock()
  {
    touched_ = true;
    NVML_CHECK(nvmlDeviceResetGpuLockedClocks(handle_));
  }
  unsigned clock(nvmlClockType_t type) const
  {
    unsigned value = 0;
    NVML_CHECK(nvmlDeviceGetClockInfo(handle_, type, &value));
    return value;
  }
  unsigned long long energy_mj() const
  {
    unsigned long long value = 0;
    NVML_CHECK(nvmlDeviceGetTotalEnergyConsumption(handle_, &value));
    return value;
  }
  unsigned temperature_c() const
  {
    unsigned value = 0;
    NVML_CHECK(nvmlDeviceGetTemperature(handle_, NVML_TEMPERATURE_GPU, &value));
    return value;
  }
  unsigned long long throttle_reasons() const
  {
    unsigned long long value = 0;
    NVML_CHECK(nvmlDeviceGetCurrentClocksThrottleReasons(handle_, &value));
    return value;
  }
  std::vector<unsigned> supported_graphics(unsigned memory_mhz) const
  {
    unsigned count = 0;
    const nvmlReturn_t size_query = nvmlDeviceGetSupportedGraphicsClocks(handle_, memory_mhz, &count, nullptr);
    if (size_query != NVML_ERROR_INSUFFICIENT_SIZE && size_query != NVML_SUCCESS) NVML_CHECK(size_query);
    std::vector<unsigned> clocks(count);
    NVML_CHECK(nvmlDeviceGetSupportedGraphicsClocks(handle_, memory_mhz, &count, clocks.data()));
    clocks.resize(count);
    return clocks;
  }
  std::vector<unsigned> supported_memory() const
  {
    unsigned count = 0;
    const nvmlReturn_t size_query = nvmlDeviceGetSupportedMemoryClocks(handle_, &count, nullptr);
    if (size_query != NVML_ERROR_INSUFFICIENT_SIZE && size_query != NVML_SUCCESS) NVML_CHECK(size_query);
    std::vector<unsigned> clocks(count);
    NVML_CHECK(nvmlDeviceGetSupportedMemoryClocks(handle_, &count, clocks.data()));
    clocks.resize(count);
    return clocks;
  }
  unsigned power_limit_mw() const
  {
    unsigned value = 0;
    NVML_CHECK(nvmlDeviceGetEnforcedPowerLimit(handle_, &value));
    return value;
  }
  const std::string& uuid() const { return uuid_; }
  const std::string& bus() const { return bus_; }
private:
  nvmlDevice_t handle_ = nullptr;
  std::string uuid_, bus_;
  bool touched_ = false;
};

struct clock_sample { int window_index; double begin_ms, end_ms; unsigned graphics_mhz, sm_mhz; };

// Precreated thread and bounded storage; sampling runs only while a window is active. Exhaustion or a failed query is a
// FAIL of that window, never a silently partial sample set.
class clock_sampler
{
public:
  clock_sampler(const nvml_device& nvml, int interval_ms) : nvml_(nvml), interval_ms_(interval_ms)
  {
    samples_.resize(1 << 20);
    worker_ = std::thread([this] { run(); });
  }
  ~clock_sampler()
  {
    state_.store(stopped);
    if (worker_.joinable()) worker_.join();
  }
  clock_sampler(const clock_sampler&) = delete;
  clock_sampler& operator=(const clock_sampler&) = delete;
  void start(int window_index, clock_type::time_point base)
  {
    window_ = window_index;
    base_ = base;
    first_ = count_.load();
    state_.store(active);
  }
  // -> samples of the finished window; throws if the sampler failed during it
  std::vector<clock_sample> stop()
  {
    state_.store(idle);
    while (busy_.load()) std::this_thread::yield();
    if (failed_.load()) throw std::runtime_error("clock sampler failed: " + error_);
    return {samples_.begin() + static_cast<std::ptrdiff_t>(first_), samples_.begin() + static_cast<std::ptrdiff_t>(count_.load())};
  }
private:
  static constexpr int idle = 0, active = 1, stopped = 2;
  void run()
  {
    while (state_.load() != stopped)
    {
      if (state_.load() == active)
      {
        busy_.store(true);
        if (state_.load() == active)
        {
          try
          {
            const auto begin = clock_type::now();
            const unsigned graphics = nvml_.clock(NVML_CLOCK_GRAPHICS), sm = nvml_.clock(NVML_CLOCK_SM);
            const auto end = clock_type::now();
            const std::size_t index = count_.load();
            if (index == samples_.size()) throw std::runtime_error("sample storage exhausted");
            samples_[index] = {window_, std::chrono::duration<double, std::milli>(begin - base_).count(),
                               std::chrono::duration<double, std::milli>(end - base_).count(), graphics, sm};
            count_.store(index + 1);
          }
          catch (const std::exception& failure)
          {
            error_ = failure.what();
            failed_.store(true);
          }
        }
        busy_.store(false);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms_));
    }
  }
  const nvml_device& nvml_;
  int interval_ms_;
  std::vector<clock_sample> samples_;
  std::atomic<std::size_t> count_{0};
  std::size_t first_ = 0;
  std::atomic<int> state_{idle};
  std::atomic<bool> busy_{false}, failed_{false};
  int window_ = -1;
  clock_type::time_point base_;
  std::string error_;
  std::thread worker_;
};

struct device_data
{
  int rows, nnz, features;
  int* row_ptr = nullptr;
  int* columns = nullptr;
  float* values = nullptr;
  float* weights = nullptr;
  // independent input / output per operator (no buffer is shared between operators)
  float* spmm_in = nullptr;
  float* spmm_out = nullptr;
  float* gemm_in = nullptr;
  float* gemm_out = nullptr;
  float* init_out = nullptr;
  void* spmm_workspace = nullptr;
  std::size_t spmm_workspace_bytes = 0;
  float* samples = nullptr;
  cusparseHandle_t sparse = nullptr;
  cublasHandle_t dense = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr, end = nullptr;
  ~device_data()
  {
    for (void* pointer : {static_cast<void*>(row_ptr), static_cast<void*>(columns), static_cast<void*>(values), static_cast<void*>(weights),
                          static_cast<void*>(spmm_in), static_cast<void*>(spmm_out), static_cast<void*>(gemm_in), static_cast<void*>(gemm_out),
                          static_cast<void*>(init_out), spmm_workspace, static_cast<void*>(samples)})
      if (pointer) static_cast<void>(cudaFree(pointer));
    if (start) static_cast<void>(cudaEventDestroy(start));
    if (end) static_cast<void>(cudaEventDestroy(end));
    if (dense) static_cast<void>(cublasDestroy(dense));
    if (sparse) static_cast<void>(cusparseDestroy(sparse));
    if (stream) static_cast<void>(cudaStreamDestroy(stream));
  }
  [[nodiscard]] std::size_t dense_count() const { return static_cast<std::size_t>(rows) * features; }
};

std::unique_ptr<device_data> prepare(const options& o, std::ofstream& environment)
{
  auto d = std::make_unique<device_data>();
  d->rows = o.rows;
  d->nnz = o.nnz;
  d->features = o.features;
  std::size_t free_before = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
  const std::size_t nnz = static_cast<std::size_t>(o.rows) * o.nnz;
  const std::size_t dense_bytes = d->dense_count() * sizeof(float);
  const std::size_t data_bytes = 5 * dense_bytes + (static_cast<std::size_t>(o.rows) + 1) * sizeof(int) + nnz * (sizeof(int) + sizeof(float))
                               + static_cast<std::size_t>(o.features) * o.features * sizeof(float);
  if (data_bytes > free_before || free_before - data_bytes < (3ULL << 30))
    throw std::runtime_error("data violates the 3GiB memory reserve (executor rule)");
  CUDA_CHECK(cudaStreamCreateWithFlags(&d->stream, cudaStreamNonBlocking));
  SPARSE_CHECK(cusparseCreate(&d->sparse));
  BLAS_CHECK(cublasCreate(&d->dense));
  BLAS_CHECK(cublasSetMathMode(d->dense, CUBLAS_PEDANTIC_MATH));
  CUDA_CHECK(cudaEventCreate(&d->start));
  CUDA_CHECK(cudaEventCreate(&d->end));
  CUDA_CHECK(cudaMalloc(&d->row_ptr, (static_cast<std::size_t>(o.rows) + 1) * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d->columns, nnz * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d->values, nnz * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d->weights, static_cast<std::size_t>(o.features) * o.features * sizeof(float)));
  for (float** pointer : {&d->spmm_in, &d->spmm_out, &d->gemm_in, &d->gemm_out, &d->init_out}) CUDA_CHECK(cudaMalloc(pointer, dense_bytes));
  CUDA_CHECK(cudaMalloc(&d->samples, sample_count * sizeof(float)));
  // generator launches exactly as the executor's allocate()
  initialize_graph<<<static_cast<unsigned>((std::max(nnz, static_cast<std::size_t>(o.rows) + 1) + 255) / 256), 256, 0, d->stream>>>(
    d->row_ptr, d->columns, d->values, o.rows, o.nnz, harmonic(o.nnz - 1));
  initialize_weights<<<static_cast<unsigned>((static_cast<std::size_t>(o.features) * o.features + 255) / 256), 256, 0, d->stream>>>(
    d->weights, o.features, harmonic(o.features));
  for (float* input : {d->spmm_in, d->gemm_in})
    initialize_input<<<static_cast<unsigned>((d->dense_count() + 255) / 256), 256, 0, d->stream>>>(input, d->dense_count(), o.batch);
  CUDA_CHECK(cudaGetLastError());
  // actual cuSPARSE workspace query for this call identity
  cusparseSpMatDescr_t matrix = nullptr;
  cusparseDnMatDescr_t input = nullptr, output = nullptr;
  SPARSE_CHECK(cusparseCreateCsr(&matrix, o.rows, o.rows, static_cast<long long>(nnz), d->row_ptr, d->columns, d->values,
                                 CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
  SPARSE_CHECK(cusparseCreateDnMat(&input, o.rows, o.features, o.features, d->spmm_in, CUDA_R_32F, CUSPARSE_ORDER_ROW));
  SPARSE_CHECK(cusparseCreateDnMat(&output, o.rows, o.features, o.features, d->spmm_out, CUDA_R_32F, CUSPARSE_ORDER_ROW));
  const float alpha = 1, beta = 0;
  SPARSE_CHECK(cusparseSpMM_bufferSize(d->sparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matrix, input,
                                       &beta, output, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &d->spmm_workspace_bytes));
  SPARSE_CHECK(cusparseDestroyDnMat(output));
  SPARSE_CHECK(cusparseDestroyDnMat(input));
  SPARSE_CHECK(cusparseDestroySpMat(matrix));
  CUDA_CHECK(cudaMalloc(&d->spmm_workspace, std::max<std::size_t>(d->spmm_workspace_bytes, 1)));
  CUDA_CHECK(cudaStreamSynchronize(d->stream));
  std::size_t free_after = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
  int runtime = 0, driver = 0, blas = 0, sparse = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  CUDA_CHECK(cudaDriverGetVersion(&driver));
  BLAS_CHECK(cublasGetVersion(d->dense, &blas));
  SPARSE_CHECK(cusparseGetVersion(d->sparse, &sparse));
  environment << "memory_total_bytes=" << total << "\nmemory_free_before_bytes=" << free_before << "\nmemory_free_after_bytes=" << free_after
              << "\nknown_data_bytes=" << data_bytes << "\nspmm_workspace_query_bytes=" << d->spmm_workspace_bytes
              << "\ncublas_workspace=library-default\ncuda_runtime_version=" << runtime << "\ncuda_driver_version=" << driver
              << "\ncublas_version=" << blas << "\ncusparse_version=" << sparse << '\n';
  return d;
}

// One counted op = one real library call / kernel launch, identical to the executor's task body.
void enqueue(const std::string& name, device_data& d, int batch)
{
  const float alpha = 1, beta = 0;
  if (name == "spmm")
  {
    SPARSE_CHECK(cusparseSetStream(d.sparse, d.stream));
    cusparseSpMatDescr_t matrix = nullptr;
    cusparseDnMatDescr_t left = nullptr, right = nullptr;
    SPARSE_CHECK(cusparseCreateCsr(&matrix, d.rows, d.rows, static_cast<long long>(d.rows) * d.nnz, d.row_ptr, d.columns, d.values,
                                   CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    SPARSE_CHECK(cusparseCreateDnMat(&left, d.rows, d.features, d.features, d.spmm_in, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    SPARSE_CHECK(cusparseCreateDnMat(&right, d.rows, d.features, d.features, d.spmm_out, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    SPARSE_CHECK(cusparseSpMM(d.sparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matrix, left, &beta,
                              right, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, d.spmm_workspace));
    SPARSE_CHECK(cusparseDestroyDnMat(right));
    SPARSE_CHECK(cusparseDestroyDnMat(left));
    SPARSE_CHECK(cusparseDestroySpMat(matrix));
  }
  else if (name == "gemm")
  {
    BLAS_CHECK(cublasSetStream(d.dense, d.stream));
    // Row-major Y=XW; column-major API computes Y^T = W^T X^T.
    BLAS_CHECK(cublasSgemm(d.dense, CUBLAS_OP_N, CUBLAS_OP_N, d.features, d.rows, d.features, &alpha, d.weights, d.features, d.gemm_in,
                           d.features, &beta, d.gemm_out, d.features));
  }
  else
  {
    initialize_input<<<static_cast<unsigned>((d.dense_count() + 255) / 256), 256, 0, d.stream>>>(d.init_out, d.dense_count(), batch);
    CUDA_CHECK(cudaGetLastError());
  }
}

float* output_of(const std::string& name, device_data& d)
{
  return name == "spmm" ? d.spmm_out : name == "gemm" ? d.gemm_out : d.init_out;
}

struct window_result
{
  double event_ms = 0, host_ms = 0;
  unsigned long long energy_start = 0, energy_end = 0;
  unsigned temperature_start = 0, temperature_end = 0;
  unsigned long long throttle_end = 0;
  std::vector<clock_sample> samples;
};

window_result run_window(const std::string& name, long long ops, device_data& d, const nvml_device& nvml, clock_sampler* sampler,
                         int window_index, int batch)
{
  window_result r;
  CUDA_CHECK(cudaStreamSynchronize(d.stream));
  r.temperature_start = nvml.temperature_c();
  r.energy_start = nvml.energy_mj();
  const auto begin = clock_type::now();
  if (sampler) sampler->start(window_index, begin);
  CUDA_CHECK(cudaEventRecord(d.start, d.stream));
  for (long long op = 0; op < ops; ++op) enqueue(name, d, batch);
  CUDA_CHECK(cudaEventRecord(d.end, d.stream));
  CUDA_CHECK(cudaEventSynchronize(d.end));
  const auto finish = clock_type::now();
  r.energy_end = nvml.energy_mj();
  if (sampler) r.samples = sampler->stop();
  r.temperature_end = nvml.temperature_c();
  r.throttle_end = nvml.throttle_reasons();
  float event_ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&event_ms, d.start, d.end));
  r.event_ms = event_ms;
  r.host_ms = std::chrono::duration<double, std::milli>(finish - begin).count();
  if (r.energy_end < r.energy_start) throw std::runtime_error("NVML energy counter went backwards");
  return r;
}

struct unit { int index; std::string point; unsigned requested_mhz; std::string op; };

std::vector<unit> declared_schedule(const options& o)
{
  std::vector<std::pair<std::string, unsigned>> points;
  for (const unsigned f : o.frequencies) points.emplace_back("mhz_" + std::to_string(f), f);
  if (o.unlocked) points.emplace_back("unlocked", 0U);
  std::vector<unit> units;
  for (const auto& [label, mhz] : points)
    for (const auto& op : o.operators) units.push_back({0, label, mhz, op});
  std::uint64_t state = o.seed;
  for (std::size_t i = units.size(); i > 1; --i)
    std::swap(units[i - 1], units[static_cast<std::size_t>(splitmix64(state) % i)]);
  for (std::size_t i = 0; i < units.size(); ++i) units[i].index = static_cast<int>(i);
  return units;
}

void write_identity(const options& o, const nvml_device& nvml)
{
  std::ofstream f(o.output / "identity.txt");
  f << "schema_version=1\nprofiler_source_sha256=" << PROFILER_SOURCE_SHA256
    << "\nexecutor_source_sha256=7e221c1dbb38bb7bb81bc6c872737180bf4cfc0151559fd4b975c515ba4d1b9d"
    << "\nrows=" << o.rows << "\nnnz_per_row=" << o.nnz << "\nfeatures=" << o.features << "\nbatch=" << o.batch
    << "\nactivation_layout=row-major\nprecision=fp32"
    << "\nspmm_call=cusparseSpMM;CSR int32 base0;A(rows,rows);X,Y row-major(rows,features) ld=features;CUSPARSE_ORDER_ROW"
    << "\nspmm_operations=NON_TRANSPOSE,NON_TRANSPOSE\nspmm_algorithm=CUSPARSE_SPMM_ALG_DEFAULT\nspmm_alpha_beta=1,0"
    << "\nspmm_descriptors=per-call-create-destroy;cusparseSetStream-per-call"
    << "\ngemm_call=cublasSgemm;row-major Y=XW as column-major Y^T=W^T X^T\ngemm_mnk=features,rows,features"
    << "\ngemm_operands=W;X\ngemm_ld=features,features,features\ngemm_ops=CUBLAS_OP_N,CUBLAS_OP_N\ngemm_alpha_beta=1,0"
    << "\nblas_math=CUBLAS_PEDANTIC_MATH\ngemm_stream=cublasSetStream-per-call"
    << "\ninit_call=initialize_input<<<ceil(rows*features/256),256>>>;batch=" << o.batch
    << "\ngraph_initializer=executor initialize_graph (self 0.95, neighbours (row+lane*8191) mod rows, 0.05 harmonic)"
    << "\nweight_initializer=executor initialize_weights (0.99 I + 0.01 circulant harmonic)"
    << "\ninput_initializer=executor initialize_input(batch)\ngenerator_build=--fmad=false"
    << "\noperator_buffers=independent input/output per operator"
    << "\ngpu_ordinal=" << o.gpu << "\npci_bus=" << nvml.bus() << "\nnvml_uuid=" << nvml.uuid() << '\n';
}

int profile(const options& o)
{
  CUDA_CHECK(cudaSetDevice(o.gpu));
  CUDA_CHECK(cudaFree(nullptr));
  nvml_device nvml(o.gpu);
  write_identity(o, nvml);
  std::ofstream environment(o.output / "environment.txt");
  cudaDeviceProp properties{};
  CUDA_CHECK(cudaGetDeviceProperties(&properties, o.gpu));
  std::array<char, 96> driver{}, nvml_version{};
  NVML_CHECK(nvmlSystemGetDriverVersion(driver.data(), static_cast<unsigned>(driver.size())));
  NVML_CHECK(nvmlSystemGetNVMLVersion(nvml_version.data(), static_cast<unsigned>(nvml_version.size())));
  const unsigned memory_mhz = nvml.clock(NVML_CLOCK_MEM);
  const auto supported = nvml.supported_graphics(memory_mhz);
  environment << "device_name=" << properties.name << "\ncompute_capability=" << properties.major << properties.minor
              << "\nnvidia_driver=" << driver.data() << "\nnvml_version=" << nvml_version.data() << "\nenforced_power_limit_mw="
              << nvml.power_limit_mw() << "\nmemory_clock_mhz=" << memory_mhz << "\nsupported_memory_clocks_mhz=";
  for (const unsigned m : nvml.supported_memory()) environment << m << ';';
  environment << "\nsupported_graphics_clocks_mhz=";
  for (const unsigned g : supported) environment << g << ';';
  environment << "\nseed=" << o.seed << "\nwindows=" << o.windows << "\nwarmup_ops=" << o.warmup_ops << "\nsettle_ms=" << o.settle_ms
              << "\nclock_sample_ms=" << o.sample_ms << "\ntarget_window_ms=" << o.target_ms << "\npilot_ms=" << o.pilot_ms
              << "\nmin_window_ms=" << o.min_window_ms << "\nmax_ops=" << o.max_ops << '\n';
  auto d = prepare(o, environment);
  environment.close();
  if (o.verify_only)
  {
    std::ofstream dump(o.output / "dump.csv");
    dump << "operator,file,elements,warmup_ops\n";
    std::vector<float> host(d->dense_count());
    for (const auto& op : o.operators)
    {
      for (int i = 0; i < o.warmup_ops + 1; ++i) enqueue(op, *d, o.batch);
      CUDA_CHECK(cudaStreamSynchronize(d->stream));
      CUDA_CHECK(cudaMemcpy(host.data(), output_of(op, *d), host.size() * sizeof(float), cudaMemcpyDeviceToHost));
      std::ofstream full(o.output / ("output_" + op + ".f32"), std::ios::binary);
      full.write(reinterpret_cast<const char*>(host.data()), static_cast<std::streamsize>(host.size() * sizeof(float)));
      if (!full) throw std::runtime_error("output dump failed");
      dump << op << ",output_" << op << ".f32," << host.size() << ',' << o.warmup_ops << '\n';
    }
    return 0;
  }
  const auto schedule = declared_schedule(o);
  {
    std::ofstream file(o.output / "schedule.csv"); // declared before any collection
    file << "index,point,requested_mhz,operator\n";
    for (const auto& u : schedule) file << u.index << ',' << u.point << ',' << u.requested_mhz << ',' << u.op << '\n';
  }
  std::ofstream windows(o.output / "windows.csv"), clocks(o.output / "clock_samples.csv"), units(o.output / "units.csv"),
    outputs(o.output / "output_samples.csv");
  windows << "unit,point,requested_mhz,operator,role,window,ops,event_ms,host_ms,energy_start_mj,energy_end_mj,energy_mj,"
             "per_op_ms,per_op_mj,temperature_start_c,temperature_end_c,throttle_reasons_end,clock_samples\n";
  clocks << "unit,role,window,begin_ms,end_ms,graphics_mhz,sm_mhz\n";
  units << "unit,point,requested_mhz,operator,status,lock_return_ms,settle_ms,pilot_per_op_ms,ops_per_window,detail\n";
  outputs << "unit,operator,sample,index,value\n";
  const std::size_t window_count = static_cast<std::size_t>(o.windows);
  clock_sampler sampler(nvml, o.sample_ms);
  for (const auto& u : schedule)
  {
    const bool locked = u.requested_mhz != 0;
    if (locked && std::find(supported.begin(), supported.end(), u.requested_mhz) == supported.end())
    {
      // never rounded to a neighbouring clock: the point is reported as unsupported and not measured
      units << u.index << ',' << u.point << ',' << u.requested_mhz << ',' << u.op << ",UNSUPPORTED_FREQUENCY,,,,,not in the supported list\n";
      continue;
    }
    auto record = [&](const std::string& role, int window, long long ops, const window_result& r) {
      windows << u.index << ',' << u.point << ',' << u.requested_mhz << ',' << u.op << ',' << role << ',' << window << ',' << ops << ','
              << std::setprecision(17) << r.event_ms << ',' << r.host_ms << ',' << r.energy_start << ',' << r.energy_end << ','
              << (r.energy_end - r.energy_start) << ',' << r.event_ms / static_cast<double>(ops) << ','
              << static_cast<double>(r.energy_end - r.energy_start) / static_cast<double>(ops) << ',' << r.temperature_start << ','
              << r.temperature_end << ',' << r.throttle_end << ',' << r.samples.size() << '\n';
      for (const auto& s : r.samples)
        clocks << u.index << ',' << role << ',' << window << ',' << std::setprecision(17) << s.begin_ms << ',' << s.end_ms << ','
               << s.graphics_mhz << ',' << s.sm_mhz << '\n';
    };
    // working point outside every window: lock (or reset for the unlocked control) and the declared settle wait
    const auto lock_begin = clock_type::now();
    if (locked) nvml.lock(u.requested_mhz);
    else nvml.unlock();
    const double lock_ms = std::chrono::duration<double, std::milli>(clock_type::now() - lock_begin).count();
    std::this_thread::sleep_for(std::chrono::milliseconds(o.settle_ms));
    record("warmup", 0, o.warmup_ops, run_window(u.op, o.warmup_ops, *d, nvml, nullptr, -1, o.batch));
    // pilot: doubling op counts until one pilot window reaches pilot_ms; calibration of ops/window only
    long long pilot_ops = 1;
    double per_op = 0;
    for (int pilot = 0;; ++pilot)
    {
      const auto r = run_window(u.op, pilot_ops, *d, nvml, nullptr, -1, o.batch);
      record("pilot", pilot, pilot_ops, r);
      per_op = r.event_ms / static_cast<double>(pilot_ops);
      if (r.event_ms >= o.pilot_ms || pilot_ops >= o.max_ops) break;
      pilot_ops = std::min(o.max_ops, pilot_ops * 2);
    }
    if (!(std::isfinite(per_op) && per_op > 0)) throw std::runtime_error("nonpositive pilot op time");
    const long long ops = std::min(o.max_ops, std::max(1LL, static_cast<long long>(std::ceil(o.target_ms / per_op))));
    std::string status = "MEASURED", detail;
    for (std::size_t w = 0; w < window_count; ++w)
    {
      const auto r = run_window(u.op, ops, *d, nvml, &sampler, static_cast<int>(w), o.batch);
      record("measured", static_cast<int>(w), ops, r);
      if (r.event_ms < o.min_window_ms)
      {
        status = "SHORT_WINDOW";
        detail = "event window below min_window_ms";
      }
    }
    // the unit's output after its last measured window: finite / nonzero evidence that the calls produced a result
    sample_output<<<1, sample_count, 0, d->stream>>>(output_of(u.op, *d), d->dense_count(), d->samples);
    CUDA_CHECK(cudaGetLastError());
    std::array<float, sample_count> host{};
    CUDA_CHECK(cudaMemcpyAsync(host.data(), d->samples, sizeof(host), cudaMemcpyDeviceToHost, d->stream));
    CUDA_CHECK(cudaStreamSynchronize(d->stream));
    for (int s = 0; s < sample_count; ++s)
      outputs << u.index << ',' << u.op << ',' << s << ',' << sample_index(s, d->dense_count()) << ',' << std::setprecision(9) << host[s] << '\n';
    units << u.index << ',' << u.point << ',' << u.requested_mhz << ',' << u.op << ',' << status << ',' << std::setprecision(17) << lock_ms
          << ',' << o.settle_ms << ',' << per_op << ',' << ops << ',' << detail << '\n';
  }
  nvml.unlock();
  return 0;
}

void write_status(const options& o, const std::string& status, int exit_code, const std::string& detail)
{
  std::ofstream file(o.output / "execution.txt");
  if (!file) return;
  file << "schema_version=1\nstatus=" << status << "\nexit_code=" << exit_code << "\nmode=" << (o.verify_only ? "verify-only" : "profile")
       << "\nunits=time_ms(CUDA events),energy_mj(NVML total energy counter, whole card),clock_mhz(NVML)"
       << "\nper_op_rule=per_op_ms=event_ms/ops;per_op_mj=window_energy_mj/ops (whole-card energy during the window)"
       << "\nscope=static locked points; not a frequency-attainment PASS; not numerical verification"
       << "\ndetail=" << detail << '\n';
}
} // namespace

int main(int argc, char** argv)
{
  options o;
  bool created = false;
  try
  {
    o = parse(argc, argv);
    if (std::filesystem::exists(o.output)) throw std::runtime_error("output directory must not exist");
    std::filesystem::create_directories(o.output);
    created = true;
    {
      std::ofstream command(o.output / "command.txt");
      for (int i = 0; i < argc; ++i) command << (i ? " " : "") << argv[i];
      command << '\n';
    }
    const int code = profile(o);
    write_status(o, "EXECUTION_COMPLETE", code, "");
    std::cout << "OPERATOR_PROFILER_EXECUTION_COMPLETE; parse_profile.py validates and exports\n";
    return code;
  }
  catch (const std::exception& error)
  {
    if (created) write_status(o, "FAIL", 1, error.what());
    std::cerr << "OPERATOR_PROFILER_FAIL: " << error.what() << '\n';
    return 1;
  }
}
