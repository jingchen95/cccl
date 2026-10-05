//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <cuda_runtime.h>
#include <nvml.h>

#include <cublas_v2.h>
#include <cusparse.h>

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

void check_cusparse(const cusparseStatus_t status, const char* const expression)
{
  if (status != CUSPARSE_STATUS_SUCCESS)
  {
    throw std::runtime_error(std::string(expression) + ": cuSPARSE status " + std::to_string(status));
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
#define SCREEN_CUSPARSE_CHECK(call) check_cusparse((call), #call)
#define SCREEN_NVML_CHECK(call) check_nvml((call), #call)

enum class operator_type
{
  gnn_spmm,
  gnn_gemm,
  dlrm_embedding,
  dlrm_gemm,
  transformer_gemm,
  transformer_softmax,
  transformer_layernorm,
  transformer_qk
};

const char* to_string(const operator_type operation) noexcept
{
  switch (operation)
  {
    case operator_type::gnn_spmm:
      return "GNN_SPMM";
    case operator_type::gnn_gemm:
      return "GNN_GEMM";
    case operator_type::dlrm_embedding:
      return "DLRM_EMBEDDING";
    case operator_type::dlrm_gemm:
      return "DLRM_GEMM";
    case operator_type::transformer_gemm:
      return "TRANSFORMER_GEMM";
    case operator_type::transformer_softmax:
      return "TRANSFORMER_SOFTMAX";
    case operator_type::transformer_layernorm:
      return "TRANSFORMER_LAYERNORM";
    case operator_type::transformer_qk:
      return "TRANSFORMER_QK";
  }
  return "UNKNOWN";
}

operator_type parse_operator(const std::string& value)
{
  if (value == "GNN_SPMM")
  {
    return operator_type::gnn_spmm;
  }
  if (value == "GNN_GEMM")
  {
    return operator_type::gnn_gemm;
  }
  if (value == "DLRM_EMBEDDING")
  {
    return operator_type::dlrm_embedding;
  }
  if (value == "DLRM_GEMM")
  {
    return operator_type::dlrm_gemm;
  }
  if (value == "TRANSFORMER_GEMM")
  {
    return operator_type::transformer_gemm;
  }
  if (value == "TRANSFORMER_SOFTMAX")
  {
    return operator_type::transformer_softmax;
  }
  if (value == "TRANSFORMER_LAYERNORM")
  {
    return operator_type::transformer_layernorm;
  }
  if (value == "TRANSFORMER_QK")
  {
    return operator_type::transformer_qk;
  }
  throw std::invalid_argument("unknown --operator: " + value);
}

struct options
{
  operator_type operation = operator_type::gnn_spmm;
  int device = 0;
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
  bool operator_seen = false;
  for (int index = 1; index < argc; ++index)
  {
    const std::string argument = argv[index];
    if (argument == "--operator" && index + 1 < argc)
    {
      result.operation = parse_operator(argv[++index]);
      operator_seen = true;
    }
    else if (argument == "--device" && index + 1 < argc)
    {
      result.device = std::stoi(argv[++index]);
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
  if (!operator_seen || result.output.empty())
  {
    throw std::invalid_argument("--operator and --output are required");
  }
  if (result.frequency_mhz == 0 || result.latency_samples == 0 || result.energy_batches == 0
      || result.target_batch_ms <= 0.0)
  {
    throw std::invalid_argument("profiling parameters must be positive");
  }
  return result;
}

__global__ void initialize_values(float* const values, const std::size_t count, const float scale)
{
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count)
  {
    values[index] = scale * static_cast<float>((index * 17 + 11) % 251) / 251.0F;
  }
}

__global__ void initialize_csr(
  int* const row_offsets,
  int* const column_indices,
  float* const values,
  const int rows,
  const int columns,
  const int entries_per_row)
{
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int nonzeros = rows * entries_per_row;
  if (index <= rows)
  {
    row_offsets[index] = index * entries_per_row;
  }
  if (index < nonzeros)
  {
    const int row = index / entries_per_row;
    const int lane = index % entries_per_row;
    column_indices[index] = (row * 131 + lane * 8191) % columns;
    values[index] = 1.0F / static_cast<float>(lane + 1);
  }
}

__global__ void initialize_indices(int* const indices, const int count, const int table_rows)
{
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count)
  {
    indices[index] = static_cast<int>((static_cast<unsigned long long>(index) * 104729ULL + 17ULL) % table_rows);
  }
}

__global__ void embedding_gather(
  const float* const table,
  const int* const indices,
  float* const output,
  const int lookups,
  const int width)
{
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t count = static_cast<std::size_t>(lookups) * width;
  if (index < count)
  {
    const int lookup = static_cast<int>(index / width);
    const int column = static_cast<int>(index % width);
    output[index] = table[static_cast<std::size_t>(indices[lookup]) * width + column];
  }
}

template <bool IsLayerNorm>
__global__ void row_reduction(const float* const input, float* const output, const int columns)
{
  extern __shared__ float scratch[];
  const int row = blockIdx.x;
  float first = IsLayerNorm ? 0.0F : -3.402823466e+38F;
  for (int column = threadIdx.x; column < columns; column += blockDim.x)
  {
    const float value = input[static_cast<std::size_t>(row) * columns + column];
    first = IsLayerNorm ? first + value : fmaxf(first, value);
  }
  scratch[threadIdx.x] = first;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
  {
    if (threadIdx.x < stride)
    {
      scratch[threadIdx.x] = IsLayerNorm ? scratch[threadIdx.x] + scratch[threadIdx.x + stride]
                                          : fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float center = IsLayerNorm ? scratch[0] / columns : scratch[0];

  float second = 0.0F;
  for (int column = threadIdx.x; column < columns; column += blockDim.x)
  {
    const float value = input[static_cast<std::size_t>(row) * columns + column];
    const float term = IsLayerNorm ? (value - center) * (value - center) : expf(value - center);
    second += term;
  }
  scratch[threadIdx.x] = second;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
  {
    if (threadIdx.x < stride)
    {
      scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float denominator = IsLayerNorm ? rsqrtf(scratch[0] / columns + 1.0e-5F) : 1.0F / scratch[0];
  for (int column = threadIdx.x; column < columns; column += blockDim.x)
  {
    const std::size_t index = static_cast<std::size_t>(row) * columns + column;
    output[index] = IsLayerNorm ? (input[index] - center) * denominator
                                : expf(input[index] - center) * denominator;
  }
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

  [[nodiscard]] unsigned long long energy_mj() const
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

  [[nodiscard]] unsigned int graphics_clock_mhz() const
  {
    unsigned int result = 0;
    SCREEN_NVML_CHECK(nvmlDeviceGetClockInfo(handle_, NVML_CLOCK_GRAPHICS, &result));
    return result;
  }

  [[nodiscard]] const std::string& uuid() const noexcept
  {
    return uuid_;
  }

  [[nodiscard]] const std::string& pci_bus_id() const noexcept
  {
    return pci_bus_id_;
  }

  [[nodiscard]] const std::string& name() const noexcept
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

class operator_fixture
{
public:
  explicit operator_fixture(const operator_type operation)
      : operation_(operation)
  {
    SCREEN_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    SCREEN_CUBLAS_CHECK(cublasCreate(&cublas_));
    SCREEN_CUSPARSE_CHECK(cusparseCreate(&cusparse_));
    SCREEN_CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    SCREEN_CUSPARSE_CHECK(cusparseSetStream(cusparse_, stream_));
    initialize();
    SCREEN_CUDA_CHECK(cudaStreamSynchronize(stream_));
  }

  ~operator_fixture()
  {
    if (sparse_a_ != nullptr)
    {
      static_cast<void>(cusparseDestroySpMat(sparse_a_));
      static_cast<void>(cusparseDestroyDnMat(sparse_b_));
      static_cast<void>(cusparseDestroyDnMat(sparse_c_));
    }
    static_cast<void>(cudaFree(sparse_buffer_));
    static_cast<void>(cudaFree(indices_));
    static_cast<void>(cudaFree(row_offsets_));
    static_cast<void>(cudaFree(column_indices_));
    static_cast<void>(cudaFree(sparse_values_));
    static_cast<void>(cudaFree(c_));
    static_cast<void>(cudaFree(b_));
    static_cast<void>(cudaFree(a_));
    static_cast<void>(cusparseDestroy(cusparse_));
    static_cast<void>(cublasDestroy(cublas_));
    static_cast<void>(cudaStreamDestroy(stream_));
  }

  operator_fixture(const operator_fixture&) = delete;
  operator_fixture& operator=(const operator_fixture&) = delete;

  [[nodiscard]] cudaStream_t stream() const noexcept
  {
    return stream_;
  }

  [[nodiscard]] const std::string& configuration() const noexcept
  {
    return configuration_;
  }

  void submit() const
  {
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    switch (operation_)
    {
      case operator_type::gnn_spmm:
        SCREEN_CUSPARSE_CHECK(cusparseSpMM(
          cusparse_,
          CUSPARSE_OPERATION_NON_TRANSPOSE,
          CUSPARSE_OPERATION_NON_TRANSPOSE,
          &alpha,
          sparse_a_,
          sparse_b_,
          &beta,
          sparse_c_,
          CUDA_R_32F,
          CUSPARSE_SPMM_ALG_DEFAULT,
          sparse_buffer_));
        break;
      case operator_type::gnn_gemm:
      case operator_type::dlrm_gemm:
      case operator_type::transformer_gemm:
        SCREEN_CUBLAS_CHECK(cublasSgemm(
          cublas_,
          CUBLAS_OP_N,
          CUBLAS_OP_N,
          gemm_m_,
          gemm_n_,
          gemm_k_,
          &alpha,
          a_,
          gemm_m_,
          b_,
          gemm_k_,
          &beta,
          c_,
          gemm_m_));
        break;
      case operator_type::dlrm_embedding:
      {
        const std::size_t count = static_cast<std::size_t>(embedding_lookups_) * embedding_width_;
        embedding_gather<<<(count + 255) / 256, 256, 0, stream_>>>(
          a_, indices_, c_, embedding_lookups_, embedding_width_);
        SCREEN_CUDA_CHECK(cudaGetLastError());
        break;
      }
      case operator_type::transformer_softmax:
        row_reduction<false><<<reduction_rows_, 256, 256 * sizeof(float), stream_>>>(a_, c_, reduction_columns_);
        SCREEN_CUDA_CHECK(cudaGetLastError());
        break;
      case operator_type::transformer_layernorm:
        row_reduction<true><<<reduction_rows_, 256, 256 * sizeof(float), stream_>>>(a_, c_, reduction_columns_);
        SCREEN_CUDA_CHECK(cudaGetLastError());
        break;
      case operator_type::transformer_qk:
        SCREEN_CUBLAS_CHECK(cublasSgemmStridedBatched(
          cublas_,
          CUBLAS_OP_T,
          CUBLAS_OP_N,
          attention_sequence_,
          attention_sequence_,
          attention_head_dimension_,
          &alpha,
          a_,
          attention_head_dimension_,
          static_cast<long long>(attention_head_dimension_) * attention_sequence_,
          b_,
          attention_head_dimension_,
          static_cast<long long>(attention_head_dimension_) * attention_sequence_,
          &beta,
          c_,
          attention_sequence_,
          static_cast<long long>(attention_sequence_) * attention_sequence_,
          attention_batches_));
        break;
    }
  }

  void validate() const
  {
    std::array<float, 64> values{};
    SCREEN_CUDA_CHECK(cudaMemcpy(values.data(), c_, values.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (!std::all_of(values.begin(), values.end(), [](const float value) { return std::isfinite(value); }))
    {
      throw std::runtime_error("operator output contains non-finite values");
    }
  }

private:
  void allocate(float** const pointer, const std::size_t elements)
  {
    SCREEN_CUDA_CHECK(cudaMalloc(pointer, elements * sizeof(float)));
    initialize_values<<<(elements + 255) / 256, 256, 0, stream_>>>(*pointer, elements, 0.01F);
    SCREEN_CUDA_CHECK(cudaGetLastError());
  }

  void initialize_gemm(const int m, const int n, const int k, const std::string& name)
  {
    gemm_m_ = m;
    gemm_n_ = n;
    gemm_k_ = k;
    allocate(&a_, static_cast<std::size_t>(m) * k);
    allocate(&b_, static_cast<std::size_t>(k) * n);
    allocate(&c_, static_cast<std::size_t>(m) * n);
    configuration_ = name + ":FP32:m=" + std::to_string(m) + ";n=" + std::to_string(n)
                   + ";k=" + std::to_string(k);
  }

  void initialize_spmm()
  {
    constexpr int rows = 262144;
    constexpr int columns = 262144;
    constexpr int dense_columns = 128;
    constexpr int entries_per_row = 32;
    constexpr long long nonzeros = static_cast<long long>(rows) * entries_per_row;
    SCREEN_CUDA_CHECK(cudaMalloc(&row_offsets_, static_cast<std::size_t>(rows + 1) * sizeof(int)));
    SCREEN_CUDA_CHECK(cudaMalloc(&column_indices_, static_cast<std::size_t>(nonzeros) * sizeof(int)));
    SCREEN_CUDA_CHECK(cudaMalloc(&sparse_values_, static_cast<std::size_t>(nonzeros) * sizeof(float)));
    initialize_csr<<<(std::max<long long>(rows + 1, nonzeros) + 255) / 256, 256, 0, stream_>>>(
      row_offsets_, column_indices_, sparse_values_, rows, columns, entries_per_row);
    SCREEN_CUDA_CHECK(cudaGetLastError());
    allocate(&a_, static_cast<std::size_t>(columns) * dense_columns);
    allocate(&c_, static_cast<std::size_t>(rows) * dense_columns);
    SCREEN_CUSPARSE_CHECK(cusparseCreateCsr(
      &sparse_a_,
      rows,
      columns,
      nonzeros,
      row_offsets_,
      column_indices_,
      sparse_values_,
      CUSPARSE_INDEX_32I,
      CUSPARSE_INDEX_32I,
      CUSPARSE_INDEX_BASE_ZERO,
      CUDA_R_32F));
    SCREEN_CUSPARSE_CHECK(cusparseCreateDnMat(
      &sparse_b_, columns, dense_columns, dense_columns, a_, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    SCREEN_CUSPARSE_CHECK(cusparseCreateDnMat(
      &sparse_c_, rows, dense_columns, dense_columns, c_, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    SCREEN_CUSPARSE_CHECK(cusparseSpMM_bufferSize(
      cusparse_,
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      CUSPARSE_OPERATION_NON_TRANSPOSE,
      &alpha,
      sparse_a_,
      sparse_b_,
      &beta,
      sparse_c_,
      CUDA_R_32F,
      CUSPARSE_SPMM_ALG_DEFAULT,
      &sparse_buffer_bytes_));
    SCREEN_CUDA_CHECK(cudaMalloc(&sparse_buffer_, sparse_buffer_bytes_));
    configuration_ = "cusparseSpMM:FP32:rows=262144;columns=262144;features=128;nnz_per_row=32";
  }

  void initialize_embedding()
  {
    constexpr int table_rows = 1048576;
    embedding_lookups_ = 1048576;
    embedding_width_ = 128;
    allocate(&a_, static_cast<std::size_t>(table_rows) * embedding_width_);
    allocate(&c_, static_cast<std::size_t>(embedding_lookups_) * embedding_width_);
    SCREEN_CUDA_CHECK(cudaMalloc(&indices_, static_cast<std::size_t>(embedding_lookups_) * sizeof(int)));
    initialize_indices<<<(embedding_lookups_ + 255) / 256, 256, 0, stream_>>>(
      indices_, embedding_lookups_, table_rows);
    SCREEN_CUDA_CHECK(cudaGetLastError());
    configuration_ = "CUDA_gather:FP32:table_rows=1048576;lookups=1048576;width=128";
  }

  void initialize_reduction(const bool layernorm)
  {
    reduction_rows_ = 65536;
    reduction_columns_ = 1024;
    const std::size_t elements = static_cast<std::size_t>(reduction_rows_) * reduction_columns_;
    allocate(&a_, elements);
    allocate(&c_, elements);
    configuration_ = std::string(layernorm ? "CUDA_layernorm" : "CUDA_softmax")
                   + ":FP32:rows=65536;columns=1024";
  }

  void initialize_attention()
  {
    attention_batches_ = 64;
    attention_sequence_ = 1024;
    attention_head_dimension_ = 64;
    const std::size_t inputs = static_cast<std::size_t>(attention_batches_) * attention_sequence_
                             * attention_head_dimension_;
    const std::size_t outputs = static_cast<std::size_t>(attention_batches_) * attention_sequence_
                              * attention_sequence_;
    allocate(&a_, inputs);
    allocate(&b_, inputs);
    allocate(&c_, outputs);
    configuration_ = "cublasSgemmStridedBatched:FP32:heads=64;sequence=1024;head_dimension=64";
  }

  void initialize()
  {
    switch (operation_)
    {
      case operator_type::gnn_spmm:
        initialize_spmm();
        break;
      case operator_type::gnn_gemm:
        initialize_gemm(262144, 512, 512, "cublasSgemm");
        break;
      case operator_type::dlrm_embedding:
        initialize_embedding();
        break;
      case operator_type::dlrm_gemm:
        initialize_gemm(65536, 1024, 512, "cublasSgemm");
        break;
      case operator_type::transformer_gemm:
        initialize_gemm(8192, 4096, 4096, "cublasSgemm");
        break;
      case operator_type::transformer_softmax:
        initialize_reduction(false);
        break;
      case operator_type::transformer_layernorm:
        initialize_reduction(true);
        break;
      case operator_type::transformer_qk:
        initialize_attention();
        break;
    }
  }

  operator_type operation_;
  cudaStream_t stream_ = nullptr;
  cublasHandle_t cublas_ = nullptr;
  cusparseHandle_t cusparse_ = nullptr;
  float* a_ = nullptr;
  float* b_ = nullptr;
  float* c_ = nullptr;
  int* indices_ = nullptr;
  int* row_offsets_ = nullptr;
  int* column_indices_ = nullptr;
  float* sparse_values_ = nullptr;
  void* sparse_buffer_ = nullptr;
  std::size_t sparse_buffer_bytes_ = 0;
  cusparseSpMatDescr_t sparse_a_ = nullptr;
  cusparseDnMatDescr_t sparse_b_ = nullptr;
  cusparseDnMatDescr_t sparse_c_ = nullptr;
  int gemm_m_ = 0;
  int gemm_n_ = 0;
  int gemm_k_ = 0;
  int embedding_lookups_ = 0;
  int embedding_width_ = 0;
  int reduction_rows_ = 0;
  int reduction_columns_ = 0;
  int attention_batches_ = 0;
  int attention_sequence_ = 0;
  int attention_head_dimension_ = 0;
  std::string configuration_;
};

double time_one(const operator_fixture& fixture)
{
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  SCREEN_CUDA_CHECK(cudaEventCreate(&start));
  SCREEN_CUDA_CHECK(cudaEventCreate(&stop));
  SCREEN_CUDA_CHECK(cudaEventRecord(start, fixture.stream()));
  fixture.submit();
  SCREEN_CUDA_CHECK(cudaEventRecord(stop, fixture.stream()));
  SCREEN_CUDA_CHECK(cudaEventSynchronize(stop));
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
  const operator_fixture& fixture,
  const std::size_t operations,
  const nvml_measurement_device& monitor)
{
  SCREEN_CUDA_CHECK(cudaStreamSynchronize(fixture.stream()));
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  SCREEN_CUDA_CHECK(cudaEventCreate(&start));
  SCREEN_CUDA_CHECK(cudaEventCreate(&stop));
  const unsigned long long energy_before = monitor.energy_mj();
  SCREEN_CUDA_CHECK(cudaEventRecord(start, fixture.stream()));
  for (std::size_t operation = 0; operation < operations; ++operation)
  {
    fixture.submit();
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

    operator_fixture fixture(parsed.operation);
    for (std::size_t iteration = 0; iteration < parsed.warmup; ++iteration)
    {
      static_cast<void>(time_one(fixture));
    }
    fixture.validate();

    std::vector<double> latencies_ms;
    latencies_ms.reserve(parsed.latency_samples);
    for (std::size_t sample = 0; sample < parsed.latency_samples; ++sample)
    {
      latencies_ms.push_back(time_one(fixture));
    }
    std::vector<double> sorted = latencies_ms;
    std::sort(sorted.begin(), sorted.end());
    const double pilot_median_ms = sorted[sorted.size() / 2];
    const std::size_t batch_operations = static_cast<std::size_t>(std::clamp(
      std::ceil(parsed.target_batch_ms / std::max(1.0e-6, pilot_median_ms)), 1.0, 10000.0));

    std::vector<energy_batch> energy_batches;
    energy_batches.reserve(parsed.energy_batches);
    for (std::size_t batch = 0; batch < parsed.energy_batches; ++batch)
    {
      energy_batches.push_back(measure_energy_batch(fixture, batch_operations, monitor));
    }
    fixture.validate();
    monitor.reset_graphics_clock();

    std::filesystem::create_directories(parsed.output.parent_path());
    std::ofstream output(parsed.output);
    output << "record_kind,operator_type,configuration,requested_clock_mhz,observed_clock_mean_mhz,"
              "observed_clock_min_mhz,observed_clock_max_mhz,cuda_device,gpu_uuid,pci_bus_id,gpu_name,"
              "sample_or_batch,operations,latency_ms,total_energy_mj,per_operation_energy_mj,measurement_method\n";
    for (std::size_t sample = 0; sample < latencies_ms.size(); ++sample)
    {
      output << "latency," << to_string(parsed.operation) << ',' << fixture.configuration() << ','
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
      output << "energy," << to_string(parsed.operation) << ',' << fixture.configuration() << ','
             << parsed.frequency_mhz << ',' << std::setprecision(17) << clock_mean << ','
             << *minimum_clock << ',' << *maximum_clock << ',' << parsed.device << ',' << monitor.uuid()
             << ',' << monitor.pci_bus_id() << ',' << monitor.name() << ',' << batch << ','
             << value.operations << ',' << value.elapsed_ms / value.operations << ',' << value.energy_mj
             << ',' << value.energy_mj / value.operations << ",NVML_TOTAL_ENERGY_BATCH\n";
    }
    std::cout << "MIXED_OPERATOR_PROFILE_PASS operator=" << to_string(parsed.operation)
              << " frequency_mhz=" << parsed.frequency_mhz << " batch_operations=" << batch_operations
              << '\n';
    return 0;
  }
  catch (const nvml_clock_unavailable& error)
  {
    std::cerr << "MIXED_OPERATOR_PROFILE_SKIP_DVFS: " << error.what() << '\n';
    return 77;
  }
  catch (const std::exception& error)
  {
    std::cerr << "MIXED_OPERATOR_PROFILE_FAIL: " << error.what() << '\n';
    return 1;
  }
}
