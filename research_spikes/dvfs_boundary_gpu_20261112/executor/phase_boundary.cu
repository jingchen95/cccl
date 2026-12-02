// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Preparation source only: no GPU compilation or execution is implied by this file.
// Per batch: K sparse propagations, then M dense transforms. Activations are ROW major.
// Every task takes the per-GPU token read-write: execution is serial within a GPU and
// independent across GPUs, including when consecutive batches use different buffer slots.

#include <cuda/experimental/stf.cuh>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <math_constants.h>
#include <nvml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

using namespace cuda::experimental::stf;
namespace
{
#define CUDA_CHECK(call) do { const auto status = (call); if (status != cudaSuccess) \
  throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(status)); } while (false)
#define SPARSE_CHECK(call) do { const auto status = (call); if (status != CUSPARSE_STATUS_SUCCESS) \
  throw std::runtime_error(std::string(#call) + ": " + cusparseGetErrorString(status)); } while (false)
#define BLAS_CHECK(call) do { if ((call) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(#call); } while (false)
#define NVML_CHECK(call) do { const auto status = (call); if (status != NVML_SUCCESS) \
  throw std::runtime_error(std::string(#call) + ": " + nvmlErrorString(status)); } while (false)

struct options
{
  std::filesystem::path plan, output;
  int propagation_steps = 8, dense_steps = 16;
  int rows = 2097152, nnz = 16, features = 256, batches = 64, gpus = 4, slots_per_gpu = 2;
  int warmup = 1, repeats = 1;
  int clock_sample_ms = 10;
  bool trace = false, verify = false, no_clocks = false;
  bool dump_full = false;
};

options parse(int argc, char** argv)
{
  options out;
  for (int i = 1; i < argc; ++i)
  {
    const std::string key = argv[i];
    auto value = [&]() -> std::string {
      if (++i == argc) throw std::runtime_error("missing value for " + key);
      return argv[i];
    };
    if (key == "--plan") out.plan = value();
    else if (key == "--output") out.output = value();
    else if (key == "--propagation-steps") out.propagation_steps = std::stoi(value());
    else if (key == "--dense-steps") out.dense_steps = std::stoi(value());
    else if (key == "--rows") out.rows = std::stoi(value());
    else if (key == "--nnz-per-row") out.nnz = std::stoi(value());
    else if (key == "--features") out.features = std::stoi(value());
    else if (key == "--batches") out.batches = std::stoi(value());
    else if (key == "--gpus") out.gpus = std::stoi(value());
    else if (key == "--slots-per-gpu") out.slots_per_gpu = std::stoi(value());
    else if (key == "--warmup") out.warmup = std::stoi(value());
    else if (key == "--repeats") out.repeats = std::stoi(value());
    else if (key == "--clock-sample-ms") out.clock_sample_ms = std::stoi(value());
    else if (key == "--trace") out.trace = true;
    else if (key == "--verify") out.verify = true;
    else if (key == "--dump-full") out.dump_full = true;
    else if (key == "--no-clocks") out.no_clocks = true;
    else throw std::runtime_error("unknown argument: " + key);
  }
  if (out.plan.empty() || out.output.empty()) throw std::runtime_error("--plan and --output required");
  if (out.rows < 1 || out.nnz < 1 || out.features < 1 || out.batches < 1 || out.gpus < 1 || out.slots_per_gpu < 1
      || out.propagation_steps < 1 || out.dense_steps < 1 || out.warmup < 0 || out.repeats < 1)
    throw std::runtime_error("positive shapes/steps/counts required; warmup may be zero");
  if (out.clock_sample_ms < 0 || out.clock_sample_ms > 1000) throw std::runtime_error("clock sample interval must be 0..1000ms");
  if (static_cast<long long>(out.rows) * out.nnz > std::numeric_limits<int>::max())
    throw std::runtime_error("CSR int32 index capacity exceeded");
  if (static_cast<long long>(out.features) * out.features > std::numeric_limits<int>::max())
    throw std::runtime_error("weight matrix int32 initialization capacity exceeded");
  if (static_cast<long long>(out.batches) * (static_cast<long long>(out.propagation_steps) + out.dense_steps)
      > std::numeric_limits<int>::max()) throw std::runtime_error("task_id int32 capacity exceeded");
  if (out.dump_full && (!out.verify || static_cast<std::uint64_t>(out.rows) * out.features * out.batches > 1000000ULL))
    throw std::runtime_error("--dump-full requires --verify and <=1,000,000 output elements");
  return out;
}

struct task_row
{
  int task_id, batch, step, slot, gpu, region;
  unsigned mhz;
  bool spmm;
};

struct plan_data
{
  std::vector<task_row> rows;
  std::map<int, std::pair<int, int>> batch_owner; // batch -> (GPU, global slot)
  std::map<int, std::set<int>> slots;
  int switches = 0;
};

std::vector<std::string> cells(const std::string& line)
{
  std::vector<std::string> out;
  std::stringstream input(line);
  std::string item;
  while (std::getline(input, item, ',')) out.push_back(item);
  return out;
}

plan_data load_plan(const options& o)
{
  std::ifstream file(o.plan);
  if (!file) throw std::runtime_error("cannot open plan");
  std::string line;
  if (!std::getline(file, line)) throw std::runtime_error("empty plan");
  if (!line.empty() && line.back() == '\r') line.pop_back();
  const std::vector<std::string> header{"task_id", "kind", "batch", "step", "slot", "gpu", "lane", "region_id",
                                        "frequency_mhz", "rows", "nnz", "features"};
  if (cells(line) != header) throw std::runtime_error("plan CSV schema mismatch");
  plan_data result;
  std::set<int> ids;
  std::map<int, int> next_step;
  std::map<int, int> previous_batch; // every GPU's batches are submitted in increasing order
  std::map<std::pair<int, int>, std::tuple<int, int, unsigned>> region_owner;
  std::map<std::pair<int, int>, int> phase_region;
  std::map<int, unsigned> previous_clock;
  const int total_steps = o.propagation_steps + o.dense_steps;
  while (std::getline(file, line))
  {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) throw std::runtime_error("blank plan row");
    const auto row = cells(line);
    if (row.size() != header.size()) throw std::runtime_error("plan row width mismatch");
    auto integer = [&](std::size_t index) {
      std::size_t used = 0;
      const int value = std::stoi(row[index], &used);
      if (used != row[index].size()) throw std::runtime_error("non-integer plan field");
      return value;
    };
    const int frequency = integer(8);
    task_row task{integer(0), integer(2), integer(3), integer(4), integer(5), integer(7),
                  static_cast<unsigned>(frequency), row[1] == "spmm"};
    if (row[1] != "spmm" && row[1] != "gemm") throw std::runtime_error("unknown task kind");
    if (task.task_id < 0 || !ids.insert(task.task_id).second || task.batch < 0 || task.batch >= o.batches
        || task.gpu < 0 || task.gpu >= o.gpus || task.slot < 0 || task.region < 0 || frequency < 0
        || integer(6) != 0 || integer(9) != o.rows || integer(10) != o.nnz || integer(11) != o.features)
      throw std::runtime_error("plan task identity, ownership, frequency or shape mismatch");
    if (task.task_id != task.batch * total_steps + task.step) throw std::runtime_error("task_id does not identify batch/step");
    if (task.step != next_step[task.batch]++ || task.step >= total_steps
        || task.spmm != (task.step < o.propagation_steps))
      throw std::runtime_error("missing/reordered phase step");
    const auto owner = std::make_pair(task.gpu, task.slot);
    auto [position, inserted] = result.batch_owner.emplace(task.batch, owner);
    if (!inserted && position->second != owner) throw std::runtime_error("batch moves between GPU or slot");
    if (task.step == 0)
    {
      auto old = previous_batch.find(task.gpu);
      if (old != previous_batch.end() && (old->second >= task.batch || next_step[old->second] != total_steps))
        throw std::runtime_error("per-GPU batches must complete submission in increasing order");
      previous_batch[task.gpu] = task.batch;
    }
    const int phase = task.spmm ? 0 : 1;
    const auto identity = std::make_tuple(task.batch, phase, task.mhz);
    const auto region_key = std::make_pair(task.gpu, task.region);
    auto [region_it, new_region] = region_owner.emplace(region_key, identity);
    if (!new_region && region_it->second != identity) throw std::runtime_error("region spans batches/phases/clocks");
    auto [phase_it, new_phase] = phase_region.emplace(std::make_pair(task.batch, phase), task.region);
    if (!new_phase && phase_it->second != task.region) throw std::runtime_error("one phase has multiple regions");
    if (previous_clock.count(task.gpu) && previous_clock[task.gpu] != task.mhz) ++result.switches;
    previous_clock[task.gpu] = task.mhz;
    result.slots[task.gpu].insert(task.slot);
    result.rows.push_back(task);
  }
  if (result.rows.size() != static_cast<std::size_t>(o.batches) * total_steps
      || result.slots.size() != static_cast<std::size_t>(o.gpus)) throw std::runtime_error("incomplete task/GPU coverage");
  for (int batch = 0; batch < o.batches; ++batch)
  {
    if (next_step[batch] != total_steps) throw std::runtime_error("incomplete batch");
    if (result.batch_owner.at(batch).first != batch % o.gpus) throw std::runtime_error("fixed round-robin batch owner required");
  }
  for (const auto& [gpu, slots] : result.slots)
    if (slots.size() > static_cast<std::size_t>(o.slots_per_gpu)) throw std::runtime_error("slot capacity exceeded");
  return result;
}

// CSR coefficients are positive and row-normalised. W is a nontrivial near-identity
// doubly-stochastic circulant matrix; long chains remain bounded without skipping work.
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

inline constexpr int reduction_blocks = 128;
inline constexpr int sample_count = 64;

// Fixed block/grid and reduction tree: moments do not use cross-block atomics.
__global__ void summarize_output(const float* data, std::size_t count, double* partials)
{
  __shared__ double sums[256], squares[256], lows[256], highs[256];
  double sum = 0, square = 0, low = CUDART_INF, high = -CUDART_INF;
  for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += static_cast<std::size_t>(gridDim.x) * blockDim.x)
  {
    const double value = data[index];
    sum += value;
    square += value * value;
    low = fmin(low, value);
    high = fmax(high, value);
  }
  sums[threadIdx.x] = sum;
  squares[threadIdx.x] = square;
  lows[threadIdx.x] = low;
  highs[threadIdx.x] = high;
  __syncthreads();
  for (unsigned stride = blockDim.x / 2; stride; stride /= 2)
  {
    if (threadIdx.x < stride)
    {
      sums[threadIdx.x] += sums[threadIdx.x + stride];
      squares[threadIdx.x] += squares[threadIdx.x + stride];
      lows[threadIdx.x] = fmin(lows[threadIdx.x], lows[threadIdx.x + stride]);
      highs[threadIdx.x] = fmax(highs[threadIdx.x], highs[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0)
  {
    partials[4 * blockIdx.x] = sums[0];
    partials[4 * blockIdx.x + 1] = squares[0];
    partials[4 * blockIdx.x + 2] = lows[0];
    partials[4 * blockIdx.x + 3] = highs[0];
  }
}

__host__ __device__ std::size_t sample_index(int sample, std::size_t count)
{
  if (sample == 0) return 0;
  if (sample == 1) return count - 1;
  return (static_cast<std::size_t>(sample) * 2654435761ULL + 12345ULL) % count;
}

__global__ void sample_output(const float* data, std::size_t count, float* samples)
{
  if (threadIdx.x < sample_count) samples[threadIdx.x] = data[sample_index(threadIdx.x, count)];
}

float harmonic(int count)
{
  float sum = 0;
  for (int i = 1; i <= count; ++i) sum += 1.0F / static_cast<float>(i);
  return sum;
}

class nvml_owner
{
public:
  nvml_owner() { NVML_CHECK(nvmlInit_v2()); }
  ~nvml_owner()
  {
    for (const int gpu : touched_) static_cast<void>(nvmlDeviceResetGpuLockedClocks(handles_.at(gpu)));
    static_cast<void>(nvmlShutdown());
  }
  void add(int gpu)
  {
    std::array<char, 32> bus{};
    CUDA_CHECK(cudaDeviceGetPCIBusId(bus.data(), static_cast<int>(bus.size()), gpu));
    nvmlDevice_t handle = nullptr;
    NVML_CHECK(nvmlDeviceGetHandleByPciBusId_v2(bus.data(), &handle));
    handles_[gpu] = handle;
    std::array<char, NVML_DEVICE_UUID_BUFFER_SIZE> uuid{};
    NVML_CHECK(nvmlDeviceGetUUID(handle, uuid.data(), uuid.size()));
    uuids_[gpu] = uuid.data();
    buses_[gpu] = bus.data();
  }
  void clock(int gpu, unsigned frequency)
  {
    {
      std::lock_guard<std::mutex> guard(touched_mutex_);
      touched_.insert(gpu);
    }
    if (frequency) NVML_CHECK(nvmlDeviceSetGpuLockedClocks(handles_.at(gpu), frequency, frequency));
    else NVML_CHECK(nvmlDeviceResetGpuLockedClocks(handles_.at(gpu)));
  }
  unsigned observed(int gpu) const
  {
    unsigned result = 0;
    NVML_CHECK(nvmlDeviceGetClockInfo(handles_.at(gpu), NVML_CLOCK_GRAPHICS, &result));
    return result;
  }
  unsigned long long energy(int gpu) const
  {
    unsigned long long result = 0;
    NVML_CHECK(nvmlDeviceGetTotalEnergyConsumption(handles_.at(gpu), &result));
    return result;
  }
  const std::string& uuid(int gpu) const { return uuids_.at(gpu); }
  const std::string& bus(int gpu) const { return buses_.at(gpu); }
  void reset()
  {
    for (const int gpu : touched_) NVML_CHECK(nvmlDeviceResetGpuLockedClocks(handles_.at(gpu)));
    touched_.clear();
  }
private:
  std::map<int, nvmlDevice_t> handles_;
  std::map<int, std::string> uuids_, buses_;
  std::set<int> touched_;
  std::mutex touched_mutex_;
};

struct clock_sample { int gpu; double begin_ms, end_ms; unsigned mhz; };

class clock_sampler
{
public:
  clock_sampler(nvml_owner& nvml, int gpus, int interval) : nvml_(nvml), gpus_(gpus), interval_(interval)
  {
    // Bounded allocation before the window. Exhaustion is a failure, never a
    // silent partial-sampling PASS or a vector reallocation inside the window.
    samples.reserve(262144);
    if (interval_) worker_ = std::thread([this] { run(); });
  }
  ~clock_sampler() { stop(); }
  void start(std::chrono::steady_clock::time_point time)
  {
    if (!interval_) return;
    {
      std::lock_guard<std::mutex> guard(mutex_);
      base_ = time;
      active_ = true;
    }
    cv_.notify_all();
  }
  void stop()
  {
    {
      std::lock_guard<std::mutex> guard(mutex_);
      stopped_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }
  std::vector<clock_sample> samples;
  std::string error;
private:
  void run()
  {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return active_ || stopped_; });
    while (!stopped_)
    {
      lock.unlock();
      try
      {
        for (int gpu = 0; gpu < gpus_; ++gpu)
        {
          const auto begin = std::chrono::steady_clock::now();
          const auto frequency = nvml_.observed(gpu);
          const auto end = std::chrono::steady_clock::now();
          if (samples.size() == samples.capacity()) throw std::runtime_error("clock sampler capacity exhausted");
          samples.push_back({gpu, std::chrono::duration<double, std::milli>(begin - base_).count(),
                             std::chrono::duration<double, std::milli>(end - base_).count(), frequency});
        }
      }
      catch (const std::exception& failure)
      {
        error = failure.what();
        lock.lock();
        stopped_ = true;
        break;
      }
      lock.lock();
      cv_.wait_for(lock, std::chrono::milliseconds(interval_), [&] { return stopped_; });
    }
  }
  nvml_owner& nvml_;
  int gpus_, interval_;
  std::thread worker_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool active_ = false, stopped_ = false;
  std::chrono::steady_clock::time_point base_;
};

struct slot_buffers { float* values[2]{nullptr, nullptr}; void* workspace = nullptr; };
struct device_state
{
  int gpu = 0;
  int* row_ptr = nullptr;
  int* columns = nullptr;
  float* values = nullptr;
  float* weights = nullptr;
  cusparseHandle_t sparse = nullptr;
  cublasHandle_t dense = nullptr;
  std::map<int, slot_buffers> slots;
  cudaEvent_t base = nullptr;
  std::size_t workspace_bytes = 0;
  ~device_state()
  {
    static_cast<void>(cudaSetDevice(gpu));
    for (auto& [slot, buffer] : slots)
    {
      for (float* pointer : buffer.values) if (pointer) static_cast<void>(cudaFree(pointer));
      if (buffer.workspace) static_cast<void>(cudaFree(buffer.workspace));
    }
    if (base) static_cast<void>(cudaEventDestroy(base));
    if (dense) static_cast<void>(cublasDestroy(dense));
    if (sparse) static_cast<void>(cusparseDestroy(sparse));
    if (weights) static_cast<void>(cudaFree(weights));
    if (values) static_cast<void>(cudaFree(values));
    if (columns) static_cast<void>(cudaFree(columns));
    if (row_ptr) static_cast<void>(cudaFree(row_ptr));
  }
};

std::size_t dense_bytes(const options& o) { return static_cast<std::size_t>(o.rows) * o.features * sizeof(float); }

std::map<int, std::unique_ptr<device_state>> allocate(const options& o, const plan_data& plan, nvml_owner& nvml)
{
  int visible = 0;
  CUDA_CHECK(cudaGetDeviceCount(&visible));
  if (visible < o.gpus) throw std::runtime_error("insufficient visible GPUs");
  std::map<int, std::unique_ptr<device_state>> states;
  std::ofstream memory(o.output / "memory.csv");
  memory << "gpu,uuid,pci_bus,total_bytes,free_before_bytes,known_data_bytes,queried_workspace_bytes,slots,free_after_bytes\n";
  const std::size_t nnz = static_cast<std::size_t>(o.rows) * o.nnz;
  const std::size_t graph_bytes = (static_cast<std::size_t>(o.rows) + 1) * sizeof(int) + nnz * (sizeof(int) + sizeof(float))
                                + static_cast<std::size_t>(o.features) * o.features * sizeof(float);
  for (const auto& [gpu, slots] : plan.slots)
  {
    CUDA_CHECK(cudaSetDevice(gpu));
    CUDA_CHECK(cudaFree(nullptr));
    nvml.add(gpu);
    std::size_t free_before = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
    const std::size_t need = slots.size() * 2 * dense_bytes(o) + graph_bytes;
    if (need > free_before || free_before - need < (3ULL << 30))
      throw std::runtime_error("data alone violates 3GiB memory reserve on GPU " + std::to_string(gpu));
    auto state = std::make_unique<device_state>();
    state->gpu = gpu;
    SPARSE_CHECK(cusparseCreate(&state->sparse));
    BLAS_CHECK(cublasCreate(&state->dense));
    BLAS_CHECK(cublasSetMathMode(state->dense, CUBLAS_PEDANTIC_MATH));
    CUDA_CHECK(cudaEventCreate(&state->base));
    CUDA_CHECK(cudaMalloc(&state->row_ptr, (static_cast<std::size_t>(o.rows) + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&state->columns, nnz * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&state->values, nnz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&state->weights, static_cast<std::size_t>(o.features) * o.features * sizeof(float)));
    initialize_graph<<<static_cast<unsigned>((std::max(nnz, static_cast<std::size_t>(o.rows) + 1) + 255) / 256), 256>>>(
      state->row_ptr, state->columns, state->values, o.rows, o.nnz, harmonic(o.nnz - 1));
    initialize_weights<<<static_cast<unsigned>((static_cast<std::size_t>(o.features) * o.features + 255) / 256), 256>>>(
      state->weights, o.features, harmonic(o.features));
    CUDA_CHECK(cudaGetLastError());
    for (const int slot : slots)
    {
      slot_buffers buffer;
      for (float*& pointer : buffer.values) CUDA_CHECK(cudaMalloc(&pointer, dense_bytes(o)));
      state->slots.emplace(slot, buffer);
    }
    auto& probe = state->slots.begin()->second;
    cusparseSpMatDescr_t matrix = nullptr;
    cusparseDnMatDescr_t input = nullptr, output = nullptr;
    SPARSE_CHECK(cusparseCreateCsr(&matrix, o.rows, o.rows, static_cast<long long>(nnz), state->row_ptr, state->columns,
                                 state->values, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    SPARSE_CHECK(cusparseCreateDnMat(&input, o.rows, o.features, o.features, probe.values[0], CUDA_R_32F, CUSPARSE_ORDER_ROW));
    SPARSE_CHECK(cusparseCreateDnMat(&output, o.rows, o.features, o.features, probe.values[1], CUDA_R_32F, CUSPARSE_ORDER_ROW));
    const float alpha = 1, beta = 0;
    SPARSE_CHECK(cusparseSpMM_bufferSize(state->sparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
      &alpha, matrix, input, &beta, output, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &state->workspace_bytes));
    SPARSE_CHECK(cusparseDestroyDnMat(output));
    SPARSE_CHECK(cusparseDestroyDnMat(input));
    SPARSE_CHECK(cusparseDestroySpMat(matrix));
    std::size_t free_workspace = 0, unused_total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_workspace, &unused_total));
    const std::size_t workspace_total = slots.size() * std::max<std::size_t>(state->workspace_bytes, 1);
    if (workspace_total > free_workspace || free_workspace - workspace_total < (3ULL << 30))
      throw std::runtime_error("queried workspace violates 3GiB reserve on GPU " + std::to_string(gpu));
    for (auto& [slot, buffer] : state->slots)
      CUDA_CHECK(cudaMalloc(&buffer.workspace, std::max<std::size_t>(state->workspace_bytes, 1)));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::size_t free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &unused_total));
    memory << gpu << ',' << nvml.uuid(gpu) << ',' << nvml.bus(gpu) << ',' << total << ',' << free_before << ',' << need << ','
           << state->workspace_bytes << ',' << slots.size() << ',' << free_after << '\n';
    states.emplace(gpu, std::move(state));
  }
  return states;
}

struct trace_span
{
  int task_id = -1, batch = -1, step = -1, region = -1, gpu = 0;
  std::string kind;
  cudaEvent_t start = nullptr, end = nullptr;
};

struct run_files
{
  std::ofstream raw, switches, trace, verification, samples, clocks, trace_origins;
  explicit run_files(const options& o)
      : raw(o.output / "raw_runs.csv"), switches(o.output / "switches.csv"), trace(o.output / "task_trace.csv"),
        verification(o.output / "verification.csv"), samples(o.output / "samples.csv"), clocks(o.output / "clock_samples.csv"),
        trace_origins(o.output / "trace_origins.csv")
  {
    if (!raw || !switches || !trace || !verification || !samples || !clocks || !trace_origins)
      throw std::runtime_error("cannot create run evidence");
    raw << "iteration,warmup,time_ms,energy_mj,per_gpu_energy_mj,switches,clocks_end_mhz\n";
    switches << "iteration,warmup,gpu,task_id,from_mhz,to_mhz,observed_mhz,start_ms,cost_ms,end_ms\n";
    trace << "iteration,warmup,task_id,kind,batch,step,region_id,gpu,lane,start_ms,end_ms\n";
    verification << "iteration,warmup,batch,sum,sum_of_squares,min,max,finite,nonzero,full_output\n";
    samples << "iteration,warmup,batch,sample,index,value\n";
    clocks << "iteration,warmup,gpu,start_ms,end_ms,observed_mhz\n";
    trace_origins << "iteration,warmup,gpu,host_begin_ms,host_end_ms\n";
  }
};

void replay(const options& o, const plan_data& plan, std::map<int, std::unique_ptr<device_state>>& states,
            nvml_owner& nvml, int iteration, bool warmup, run_files& files)
{
  std::map<int, unsigned> current;
  for (const auto& task : plan.rows) if (!current.count(task.gpu)) current[task.gpu] = task.mhz;
  if (!o.no_clocks)
    for (const auto& [gpu, frequency] : current) nvml.clock(gpu, frequency);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  stream_ctx context;
  using logical = logical_data<slice<float>>;
  std::map<std::pair<int, int>, std::array<logical, 2>> buffers;
  std::map<int, decltype(context.token())> tokens;
  for (auto& [gpu, state] : states)
  {
    tokens.emplace(gpu, context.token());
    for (const auto& [slot, storage] : state->slots)
    {
      std::array<logical, 2> data{
        context.logical_data(storage.values[0], dense_bytes(o) / sizeof(float), data_place::device(gpu)),
        context.logical_data(storage.values[1], dense_bytes(o) / sizeof(float), data_place::device(gpu))};
      for (auto& object : data) object.set_write_back(false);
      buffers.emplace(std::make_pair(gpu, slot), std::move(data));
    }
  }
  std::vector<trace_span> spans;
  std::map<int, std::size_t> prologue, init;
  std::vector<std::size_t> compute;
  auto add_span = [&](int gpu, std::string kind, int batch, int step, int id, int region) {
    trace_span span{id, batch, step, region, gpu, std::move(kind), nullptr, nullptr};
    if (o.trace)
    {
      CUDA_CHECK(cudaSetDevice(gpu));
      CUDA_CHECK(cudaEventCreate(&span.start));
      CUDA_CHECK(cudaEventCreate(&span.end));
    }
    spans.push_back(span);
    return spans.size() - 1;
  };
  for (const auto& [gpu, state] : states) prologue[gpu] = add_span(gpu, "shared_pull", -1, -1, -1, -1);
  for (const auto& task : plan.rows)
  {
    if (task.step == 0) init[task.batch] = add_span(task.gpu, "init", task.batch, -1, -1, -1);
    compute.push_back(add_span(task.gpu, task.spmm ? "spmm" : "gemm", task.batch, task.step, task.task_id, task.region));
  }
  // Verification allocations and all timing events precede the counter window.
  std::map<int, float*> verification_copies, verification_samples;
  std::map<int, double*> verification_partials;
  if (o.verify)
    for (const auto& [batch, owner] : plan.batch_owner)
    {
      CUDA_CHECK(cudaSetDevice(owner.first));
      CUDA_CHECK(cudaMalloc(&verification_partials[batch], reduction_blocks * 4 * sizeof(double)));
      CUDA_CHECK(cudaMalloc(&verification_samples[batch], sample_count * sizeof(float)));
      if (o.dump_full) CUDA_CHECK(cudaMalloc(&verification_copies[batch], dense_bytes(o)));
    }
  std::map<int, std::pair<std::chrono::steady_clock::time_point, std::chrono::steady_clock::time_point>> origins;
  for (const auto& [gpu, state] : states)
  {
    CUDA_CHECK(cudaSetDevice(gpu));
    CUDA_CHECK(cudaDeviceSynchronize());
    if (o.trace)
    {
      const auto begin = std::chrono::steady_clock::now();
      CUDA_CHECK(cudaEventRecord(state->base));
      CUDA_CHECK(cudaEventSynchronize(state->base));
      origins[gpu] = {begin, std::chrono::steady_clock::now()};
    }
  }
  clock_sampler sampler(nvml, o.gpus, o.clock_sample_ms);
  std::map<int, unsigned long long> before;
  for (const auto& [gpu, state] : states) before[gpu] = nvml.energy(gpu);
  const auto started = std::chrono::steady_clock::now();
  sampler.start(started);
  // Keep callback state alive until every submitted operation has been finalized,
  // including when a synchronous enqueue operation throws part-way through.
  std::mutex switch_mutex;
  int switch_count = 0;
  std::exception_ptr enqueue_error;
  try
  {
    for (const auto& [gpu, state] : states)
    {
      CUDA_CHECK(cudaSetDevice(gpu));
      const auto span = spans.at(prologue.at(gpu));
      auto task = context.task(exec_place::device(gpu), tokens.at(gpu).rw());
      task.set_symbol("shared_pull[g" + std::to_string(gpu) + "]");
      task->*[&, gpu, span](cudaStream_t stream) {
        if (span.start) CUDA_CHECK(cudaEventRecord(span.start, stream));
        if (gpu != 0)
        {
          auto& destination = *states.at(gpu);
          const auto& source = *states.at(0);
          CUDA_CHECK(cudaMemcpyPeerAsync(destination.row_ptr, gpu, source.row_ptr, 0,
            (static_cast<std::size_t>(o.rows) + 1) * sizeof(int), stream));
          CUDA_CHECK(cudaMemcpyPeerAsync(destination.columns, gpu, source.columns, 0,
            static_cast<std::size_t>(o.rows) * o.nnz * sizeof(int), stream));
          CUDA_CHECK(cudaMemcpyPeerAsync(destination.values, gpu, source.values, 0,
            static_cast<std::size_t>(o.rows) * o.nnz * sizeof(float), stream));
          CUDA_CHECK(cudaMemcpyPeerAsync(destination.weights, gpu, source.weights, 0,
            static_cast<std::size_t>(o.features) * o.features * sizeof(float), stream));
        }
        if (span.end) CUDA_CHECK(cudaEventRecord(span.end, stream));
      };
    }
    for (std::size_t index = 0; index < plan.rows.size(); ++index)
    {
      const auto task = plan.rows[index];
      // host_launch borrows the current device's pool. Select this task's GPU
      // explicitly before its drain callback and kernels, independently of the
      // preceding prologue/device/library calls.
      CUDA_CHECK(cudaSetDevice(task.gpu));
      auto& state = *states.at(task.gpu);
      auto& token = tokens.at(task.gpu);
      auto& pair = buffers.at({task.gpu, task.slot});
      auto& input = pair[task.step % 2];
      auto& output = pair[(task.step + 1) % 2];
      const auto place = exec_place::device(task.gpu);
      const auto data = data_place::device(task.gpu);
      if (!o.no_clocks && current.at(task.gpu) != task.mhz)
      {
        const unsigned from = current.at(task.gpu);
        context.host_launch(token.rw())->*[&, task, from]() {
          const auto first = std::chrono::steady_clock::now();
          nvml.clock(task.gpu, task.mhz);
          const auto last = std::chrono::steady_clock::now();
          const auto observed = nvml.observed(task.gpu);
          std::lock_guard<std::mutex> guard(switch_mutex);
          ++switch_count;
          files.switches << iteration << ',' << warmup << ',' << task.gpu << ',' << task.task_id << ',' << from << ',' << task.mhz << ','
            << observed << ',' << std::chrono::duration<double, std::milli>(first - started).count() << ','
            << std::chrono::duration<double, std::milli>(last - first).count() << ','
            << std::chrono::duration<double, std::milli>(last - started).count() << '\n';
        };
        current[task.gpu] = task.mhz;
      }
      if (task.step == 0)
      {
        const auto span = spans.at(init.at(task.batch));
        auto initialize = context.task(place, token.rw(), input.write(data));
        initialize.set_symbol("init[b" + std::to_string(task.batch) + "]");
        initialize->*[&, task, span](cudaStream_t stream, auto view) {
          if (span.start) CUDA_CHECK(cudaEventRecord(span.start, stream));
          const auto count = dense_bytes(o) / sizeof(float);
          initialize_input<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(view.data_handle(), count, task.batch);
          CUDA_CHECK(cudaGetLastError());
          if (span.end) CUDA_CHECK(cudaEventRecord(span.end, stream));
        };
      }
      const auto span = spans.at(compute.at(index));
      auto compute_task = context.task(place, token.rw(), input.read(data), output.write(data));
      compute_task.set_symbol((task.spmm ? "spmm" : "gemm") + std::string("[b") + std::to_string(task.batch) + ",s" + std::to_string(task.step) + "]");
      compute_task->*[&, task, span](cudaStream_t stream, auto input_view, auto output_view) {
        auto& device = *states.at(task.gpu);
        if (span.start) CUDA_CHECK(cudaEventRecord(span.start, stream));
        const float alpha = 1, beta = 0;
        if (task.spmm)
        {
          SPARSE_CHECK(cusparseSetStream(device.sparse, stream));
          cusparseSpMatDescr_t matrix = nullptr;
          cusparseDnMatDescr_t left = nullptr, right = nullptr;
          SPARSE_CHECK(cusparseCreateCsr(&matrix, o.rows, o.rows, static_cast<long long>(o.rows) * o.nnz,
            device.row_ptr, device.columns, device.values, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
          SPARSE_CHECK(cusparseCreateDnMat(&left, o.rows, o.features, o.features,
            const_cast<float*>(input_view.data_handle()), CUDA_R_32F, CUSPARSE_ORDER_ROW));
          SPARSE_CHECK(cusparseCreateDnMat(&right, o.rows, o.features, o.features,
            output_view.data_handle(), CUDA_R_32F, CUSPARSE_ORDER_ROW));
          SPARSE_CHECK(cusparseSpMM(device.sparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matrix, left, &beta, right, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, device.slots.at(task.slot).workspace));
          SPARSE_CHECK(cusparseDestroyDnMat(right));
          SPARSE_CHECK(cusparseDestroyDnMat(left));
          SPARSE_CHECK(cusparseDestroySpMat(matrix));
        }
        else
        {
          BLAS_CHECK(cublasSetStream(device.dense, stream));
          // Row-major Y=XW; column-major API computes Y^T = W^T X^T.
          BLAS_CHECK(cublasSgemm(device.dense, CUBLAS_OP_N, CUBLAS_OP_N, o.features, o.rows, o.features,
            &alpha, device.weights, o.features, input_view.data_handle(), o.features, &beta, output_view.data_handle(), o.features));
        }
        if (span.end) CUDA_CHECK(cudaEventRecord(span.end, stream));
        if (o.verify && task.step + 1 == o.propagation_steps + o.dense_steps)
        {
          const auto count = dense_bytes(o) / sizeof(float);
          summarize_output<<<reduction_blocks, 256, 0, stream>>>(output_view.data_handle(), count, verification_partials.at(task.batch));
          sample_output<<<1, sample_count, 0, stream>>>(output_view.data_handle(), count, verification_samples.at(task.batch));
          CUDA_CHECK(cudaGetLastError());
          if (o.dump_full)
            CUDA_CHECK(cudaMemcpyAsync(verification_copies.at(task.batch), output_view.data_handle(), dense_bytes(o), cudaMemcpyDeviceToDevice, stream));
        }
      };
    }
  }
  catch (...)
  {
    enqueue_error = std::current_exception();
  }
  // Finalize exactly once while all referenced local callback state still lives.
  // A fatal device/driver error may still terminate the process; allocation-level
  // cleanup belongs to the supervising runner, not this C++ exception path.
  context.finalize();
  if (enqueue_error) std::rethrow_exception(enqueue_error);
  for (const auto& [gpu, state] : states) { CUDA_CHECK(cudaSetDevice(gpu)); CUDA_CHECK(cudaDeviceSynchronize()); }
  const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  double energy = 0;
  std::ostringstream per_gpu, clocks;
  for (const auto& [gpu, state] : states)
  {
    const auto after = nvml.energy(gpu);
    if (after < before.at(gpu)) throw std::runtime_error("NVML energy counter went backwards");
    energy += static_cast<double>(after - before.at(gpu));
    per_gpu << (gpu ? ";" : "") << gpu << '=' << after - before.at(gpu);
    clocks << (gpu ? ";" : "") << gpu << '=' << nvml.observed(gpu);
  }
  sampler.stop();
  for (const auto& sample : sampler.samples)
    files.clocks << iteration << ',' << warmup << ',' << sample.gpu << ',' << std::setprecision(17)
                 << sample.begin_ms << ',' << sample.end_ms << ',' << sample.mhz << '\n';
  if (!sampler.error.empty()) throw std::runtime_error(sampler.error);
  if (o.clock_sample_ms && sampler.samples.empty()) throw std::runtime_error("clock sampling enabled but no samples");
  if (!std::isfinite(elapsed) || elapsed <= 0 || !std::isfinite(energy) || energy < 0 || (!o.verify && energy == 0))
    throw std::runtime_error("nonpositive or nonfinite measured window");
  if (switch_count != (o.no_clocks ? 0 : plan.switches)) throw std::runtime_error("executed switch count differs from plan");
  files.raw << iteration << ',' << warmup << ',' << std::setprecision(17) << elapsed << ',' << energy << ',' << per_gpu.str() << ','
            << switch_count << ',' << clocks.str() << '\n';
  if (o.trace)
  {
    for (const auto& [gpu, origin] : origins)
      files.trace_origins << iteration << ',' << warmup << ',' << gpu << ',' << std::setprecision(17)
        << std::chrono::duration<double, std::milli>(origin.first - started).count() << ','
        << std::chrono::duration<double, std::milli>(origin.second - started).count() << '\n';
    for (auto& span : spans)
    {
      CUDA_CHECK(cudaSetDevice(span.gpu));
      float begin = 0, end = 0;
      CUDA_CHECK(cudaEventElapsedTime(&begin, states.at(span.gpu)->base, span.start));
      CUDA_CHECK(cudaEventElapsedTime(&end, states.at(span.gpu)->base, span.end));
      if (!std::isfinite(begin) || !std::isfinite(end) || begin < 0 || end < begin) throw std::runtime_error("invalid trace span");
      files.trace << iteration << ',' << warmup << ',' << span.task_id << ',' << span.kind << ',' << span.batch << ',' << span.step << ','
                  << span.region << ',' << span.gpu << ",0," << std::setprecision(9) << begin << ',' << end << '\n';
      CUDA_CHECK(cudaEventDestroy(span.start));
      CUDA_CHECK(cudaEventDestroy(span.end));
    }
  }
  if (o.verify)
    for (const auto& [batch, pointer] : verification_partials)
    {
      const int gpu = plan.batch_owner.at(batch).first;
      CUDA_CHECK(cudaSetDevice(gpu));
      std::array<double, reduction_blocks * 4> partials{};
      std::array<float, sample_count> samples{};
      CUDA_CHECK(cudaMemcpy(partials.data(), pointer, partials.size() * sizeof(double), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(samples.data(), verification_samples.at(batch), samples.size() * sizeof(float), cudaMemcpyDeviceToHost));
      double sum = 0, sumsq = 0;
      double low = std::numeric_limits<double>::infinity(), high = -low;
      bool finite = true, nonzero = false;
      for (int block = 0; block < reduction_blocks; ++block)
      {
        const double part_sum = partials[4 * block], part_square = partials[4 * block + 1];
        finite &= std::isfinite(part_sum) && std::isfinite(part_square);
        sum += part_sum;
        sumsq += part_square;
        low = std::min(low, partials[4 * block + 2]);
        high = std::max(high, partials[4 * block + 3]);
      }
      for (int sample = 0; sample < sample_count; ++sample)
      {
        finite &= std::isfinite(samples[sample]);
        nonzero |= samples[sample] != 0;
        files.samples << iteration << ',' << warmup << ',' << batch << ',' << sample << ','
                      << sample_index(sample, dense_bytes(o) / sizeof(float)) << ',' << std::setprecision(9) << samples[sample] << '\n';
      }
      const std::string filename = "output_i" + std::to_string(iteration) + "_b" + std::to_string(batch) + ".f32";
      if (o.dump_full)
      {
        std::vector<float> host(dense_bytes(o) / sizeof(float));
        CUDA_CHECK(cudaMemcpy(host.data(), verification_copies.at(batch), dense_bytes(o), cudaMemcpyDeviceToHost));
        std::ofstream full(o.output / filename, std::ios::binary);
        full.write(reinterpret_cast<const char*>(host.data()), static_cast<std::streamsize>(dense_bytes(o)));
        if (!full) throw std::runtime_error("output dump failed");
      }
      files.verification << iteration << ',' << warmup << ',' << batch << ',' << std::setprecision(17) << sum << ',' << sumsq << ','
                         << low << ',' << high << ',' << finite << ',' << nonzero << ',' << (o.dump_full ? filename : "") << '\n';
      CUDA_CHECK(cudaFree(pointer));
      CUDA_CHECK(cudaFree(verification_samples.at(batch)));
      if (o.dump_full) CUDA_CHECK(cudaFree(verification_copies.at(batch)));
      if (!finite || !nonzero) throw std::runtime_error("verification output is nonfinite or identically zero");
    }
}

void write_status(const options& o, const std::string& status, int exit_code)
{
  std::ofstream file(o.output / "execution.txt");
  if (!file) return;
  file << "schema_version=1\nstatus=" << status << "\nexit_code=" << exit_code << "\nmode=" << (o.verify ? "verification" : "measurement")
       << "\nplan_source=" << o.plan.string()
       << "\npropagation_steps=" << o.propagation_steps << "\ndense_steps=" << o.dense_steps << "\nrows=" << o.rows
       << "\nnnz_per_row=" << o.nnz << "\nfeatures=" << o.features << "\nbatches=" << o.batches << "\ngpus=" << o.gpus
       << "\nslots_per_gpu=" << o.slots_per_gpu << "\nbuffers_per_slot=2\nactivation_layout=row-major\ninput_mode=batch-reset"
       << "\nshared_home=gpu0\nshared_pull=explicit-peer-prologue\nper_gpu_task_order=serial-token-rw\ncontrol_device_selection=explicit-before-task-submission\nswitch_mode=drain"
       << "\ninitial_clock=before-window\ninitial_clock_wait_ms=100\nallow_clocks=" << (!o.no_clocks)
       << "\ntrace=" << o.trace << "\ntrace_events_created=before-window\nverify=" << o.verify << "\ndump_full=" << o.dump_full
       << "\nclock_sample_ms=" << o.clock_sample_ms << "\nclock_sampler=precreated-bounded-storage"
       << "\nwarmup=" << o.warmup << "\nrepeats=" << o.repeats << "\nwarmup_outputs_recorded=1"
       << "\nblas_math=CUBLAS_PEDANTIC_MATH\nspmm_algorithm=CUSPARSE_SPMM_ALG_DEFAULT"
       << "\nblas_m=features\nblas_n=rows\nblas_k=features\nblas_operands=W;X"
       << "\nverification_scope=" << (o.verify ? "finite/nonzero outputs; independent comparison still required" : "none")
       << "\nclock_observation_scope=in-window-samples-and-after-call;coverage-needs-analysis\n";
}
} // namespace

int main(int argc, char** argv)
{
  options o;
  bool created_output = false;
  try
  {
    o = parse(argc, argv);
    if (std::filesystem::exists(o.output)) throw std::runtime_error("output directory must not exist");
    std::filesystem::create_directories(o.output);
    created_output = true;
    const auto plan = load_plan(o);
    nvml_owner nvml;
    auto states = allocate(o, plan, nvml);
    run_files files(o);
    for (int iteration = 0; iteration < o.warmup + o.repeats; ++iteration)
      replay(o, plan, states, nvml, iteration, iteration < o.warmup, files);
    nvml.reset();
    write_status(o, "EXECUTION_COMPLETE", 0);
    std::cout << "PHASE_BOUNDARY_EXECUTION_COMPLETE; numerical comparison is a separate gate\n";
    return 0;
  }
  catch (const std::exception& error)
  {
    if (created_output) write_status(o, "FAIL", 1);
    std::cerr << "PHASE_BOUNDARY_FAIL: " << error.what() << '\n';
    return 1;
  }
}
