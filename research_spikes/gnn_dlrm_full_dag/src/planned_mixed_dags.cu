//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "nvml_clock_controller.cuh"

#include <cuda/experimental/stf.cuh>
#include <cuda_runtime.h>
#include <nvml.h>

#include <cublas_v2.h>
#include <cusparse.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stf = cuda::experimental::stf;

namespace
{
using steady_clock = std::chrono::steady_clock;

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

void check_nvml(const nvmlReturn_t status, const char* const expression)
{
  if (status != NVML_SUCCESS)
  {
    throw std::runtime_error(std::string(expression) + ": " + nvmlErrorString(status));
  }
}

#define FULL_DAG_CUDA_CHECK(call) check_cuda((call), #call)
#define FULL_DAG_CUBLAS_CHECK(call) check_cublas((call), #call)
#define FULL_DAG_CUSPARSE_CHECK(call) check_cusparse((call), #call)
#define FULL_DAG_NVML_CHECK(call) check_nvml((call), #call)

std::uint64_t timestamp_ns()
{
  return static_cast<std::uint64_t>(
    std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

enum class workload_kind
{
  gnn,
  dlrm
};

const char* to_string(const workload_kind workload) noexcept
{
  return workload == workload_kind::gnn ? "GNN" : "DLRM";
}

struct options
{
  workload_kind workload = workload_kind::gnn;
  std::filesystem::path plan_file;
  std::filesystem::path results_dir;
  std::size_t warmup_iterations = 1;
  std::size_t repetitions = 5;
  std::size_t energy_batch_repetitions = 10;
  double energy_window_ms = 1000.0;
  double energy_max_window_ms = 5000.0;
  stf::region_peer_copy_mode peer_copy_mode = stf::region_peer_copy_mode::direct;
  std::string transport_name = "DIRECT_P2P";
  bool export_graph_dot = true;
  bool verify = false;
  bool test_fail_after_first_replay = false;
  int gnn_partitions = 4;
  int gnn_rows = 131072;
  int gnn_nnz_per_row = 32;
  int gnn_spmm_features = 256;
  int gnn_gemm_output_width = 512;
  int gnn_island_gemms = 1;
  bool gnn_low_tail = false;
  bool application_only = false;
};

options parse_options(const int argc, char** argv)
{
  options result;
  bool workload_seen = false;
  for (int index = 1; index < argc; ++index)
  {
    const std::string argument = argv[index];
    if (argument == "--workload" && index + 1 < argc)
    {
      const std::string value = argv[++index];
      if (value == "gnn")
      {
        result.workload = workload_kind::gnn;
      }
      else if (value == "dlrm")
      {
        result.workload = workload_kind::dlrm;
      }
      else
      {
        throw std::invalid_argument("--workload must be gnn or dlrm");
      }
      workload_seen = true;
    }
    else if (argument == "--plan" && index + 1 < argc)
    {
      result.plan_file = argv[++index];
    }
    else if (argument == "--results-dir" && index + 1 < argc)
    {
      result.results_dir = argv[++index];
    }
    else if (argument == "--transport" && index + 1 < argc)
    {
      const std::string transport = argv[++index];
      if (transport == "staged")
      {
        result.peer_copy_mode = stf::region_peer_copy_mode::staged;
        result.transport_name = "STAGED_D2H_H2D";
      }
      else if (transport != "direct")
      {
        throw std::invalid_argument("--transport must be direct or staged");
      }
    }
    else if (argument == "--warmup" && index + 1 < argc)
    {
      result.warmup_iterations = std::stoul(argv[++index]);
    }
    else if (argument == "--repetitions" && index + 1 < argc)
    {
      result.repetitions = std::stoul(argv[++index]);
    }
    else if (argument == "--energy-batch-repetitions" && index + 1 < argc)
    {
      result.energy_batch_repetitions = std::stoul(argv[++index]);
    }
    else if (argument == "--energy-window-ms" && index + 1 < argc)
    {
      result.energy_window_ms = std::stod(argv[++index]);
    }
    else if (argument == "--energy-max-window-ms" && index + 1 < argc)
    {
      result.energy_max_window_ms = std::stod(argv[++index]);
    }
    else if (argument == "--verify")
    {
      result.verify = true;
    }
    else if (argument == "--test-fail-after-first-replay")
    {
      result.test_fail_after_first_replay = true;
    }
    else if (argument == "--skip-graph-dot")
    {
      result.export_graph_dot = false;
    }
    else if (argument == "--gnn-partitions" && index + 1 < argc)
    {
      result.gnn_partitions = std::stoi(argv[++index]);
    }
    else if (argument == "--gnn-rows" && index + 1 < argc)
    {
      result.gnn_rows = std::stoi(argv[++index]);
    }
    else if (argument == "--gnn-nnz-per-row" && index + 1 < argc)
    {
      result.gnn_nnz_per_row = std::stoi(argv[++index]);
    }
    else if (argument == "--gnn-spmm-features" && index + 1 < argc)
    {
      result.gnn_spmm_features = std::stoi(argv[++index]);
    }
    else if (argument == "--gnn-gemm-output-width" && index + 1 < argc)
    {
      result.gnn_gemm_output_width = std::stoi(argv[++index]);
    }
    else if (argument == "--gnn-island-gemms" && index + 1 < argc)
    {
      result.gnn_island_gemms = std::stoi(argv[++index]);
    }
    else if (argument == "--gnn-low-tail")
    {
      result.gnn_low_tail = true;
    }
    else if (argument == "--application-only")
    {
      result.application_only = true;
    }
    else
    {
      throw std::invalid_argument("unknown or incomplete argument: " + argument);
    }
  }
  if (!workload_seen || result.plan_file.empty() || result.results_dir.empty())
  {
    throw std::invalid_argument("--workload, --plan, and --results-dir are required");
  }
  if (result.repetitions == 0 || result.energy_batch_repetitions == 0)
  {
    throw std::invalid_argument("repetition counts must be positive");
  }
  if (result.gnn_partitions < 1 || result.gnn_rows < 1 || result.gnn_nnz_per_row < 1
      || result.gnn_spmm_features < 1 || result.gnn_gemm_output_width < 1 || result.gnn_island_gemms < 1)
  {
    throw std::invalid_argument("GNN dimensions and partition count must be positive");
  }
  if ((result.gnn_island_gemms > 1 || result.gnn_low_tail)
      && result.gnn_spmm_features != result.gnn_gemm_output_width)
  {
    throw std::invalid_argument("GNN frequency-island chains require equal input/output feature widths");
  }
  if (result.application_only && (result.verify || result.workload != workload_kind::gnn))
  {
    throw std::invalid_argument("--application-only is a GNN measurement mode, incompatible with --verify");
  }
  return result;
}

struct plan_row
{
  stf::logical_task_id task = 0;
  std::string symbol;
  stf::region_id region = 0;
  int gpu = 0;
  std::optional<unsigned int> frequency_mhz;
};

std::vector<std::string> split_csv(const std::string& line)
{
  std::vector<std::string> result;
  std::istringstream input(line);
  std::string field;
  while (std::getline(input, field, ','))
  {
    result.push_back(field);
  }
  return result;
}

std::vector<plan_row> read_plan(const std::filesystem::path& path)
{
  std::ifstream input(path);
  if (!input)
  {
    throw std::runtime_error("cannot open plan file: " + path.string());
  }
  std::string line;
  if (!std::getline(input, line))
  {
    throw std::runtime_error("missing plan CSV header");
  }
  if (!line.empty() && line.back() == '\r')
  {
    line.pop_back();
  }
  if (line != "task_id,symbol,region_id,gpu,frequency_mhz")
  {
    throw std::runtime_error("unexpected plan CSV header");
  }
  std::vector<plan_row> result;
  while (std::getline(input, line))
  {
    if (line.empty())
    {
      continue;
    }
    if (line.back() == '\r')
    {
      line.pop_back();
    }
    const auto fields = split_csv(line);
    if (fields.size() != 5)
    {
      throw std::runtime_error("plan row must contain five fields: " + line);
    }
    plan_row row;
    row.task = std::stoul(fields[0]);
    row.symbol = fields[1];
    row.region = std::stoul(fields[2]);
    row.gpu = std::stoi(fields[3]);
    if (!fields[4].empty() && fields[4] != "0")
    {
      row.frequency_mhz = static_cast<unsigned int>(std::stoul(fields[4]));
    }
    result.push_back(std::move(row));
  }
  std::sort(result.begin(), result.end(), [](const plan_row& left, const plan_row& right) {
    return left.task < right.task;
  });
  for (std::size_t index = 0; index < result.size(); ++index)
  {
    if (result[index].task != index)
    {
      throw std::runtime_error("plan task IDs must be dense and zero-based");
    }
  }
  return result;
}

class csv_region_planner final : public stf::region_planner
{
public:
  csv_region_planner(std::vector<plan_row> rows, const bool verification)
      : rows_(std::move(rows))
      , verification_(verification)
  {}

  stf::region_plan plan(const stf::logical_task_graph& dag) const override
  {
    if ((!verification_ && dag.nodes().size() != rows_.size()) || dag.nodes().size() < rows_.size())
    {
      throw std::invalid_argument("plan and retained computation DAG task counts differ");
    }
    stf::region_plan result(dag.nodes().size());
    std::map<stf::region_id, std::pair<int, std::optional<unsigned int>>> properties;
    std::set<stf::region_id> application_regions;
    for (const plan_row& row : rows_)
    {
      if (dag.node(row.task).symbol != row.symbol)
      {
        throw std::invalid_argument(
          "plan symbol mismatch for task " + std::to_string(row.task) + ": expected "
          + dag.node(row.task).symbol + ", got " + row.symbol);
      }
      result.assign(row.task, row.region);
      if (row.symbol.find("OUTPUT") == std::string::npos && row.symbol.find("READOUT") == std::string::npos
          && row.symbol.find("VERIFY_COPYOUT") == std::string::npos)
      {
        application_regions.insert(row.region);
      }
      const auto [found, inserted] = properties.emplace(row.region, std::pair{row.gpu, row.frequency_mhz});
      if (!inserted && found->second != std::pair{row.gpu, row.frequency_mhz})
      {
        throw std::invalid_argument("one region has inconsistent GPU/frequency rows");
      }
    }
    for (const auto& [region, placement] : properties)
    {
      result.place(region, stf::exec_place::device(placement.first));
      if (placement.second.has_value() && application_regions.contains(region))
      {
        result.target_core_clock_mhz(region, *placement.second);
      }
    }
    for (stf::logical_task_id task = rows_.size(); task < dag.nodes().size(); ++task)
    {
      if (!verification_ || dag.node(task).symbol.rfind("VERIFY_COPYOUT_", 0) != 0
          || dag.node(task).predecessors.size() != 1)
      {
        throw std::invalid_argument("unexpected task after planned computation DAG");
      }
      result.assign(task, result.region_of(dag.node(task).predecessors.front()));
    }
    return result;
  }

private:
  std::vector<plan_row> rows_;
  bool verification_;
};

std::set<int> plan_devices(const std::vector<plan_row>& rows)
{
  std::set<int> result;
  for (const plan_row& row : rows)
  {
    result.insert(row.gpu);
  }
  return result;
}

class library_handles
{
public:
  void initialize(const std::set<int>& devices)
  {
    for (const int device : devices)
    {
      FULL_DAG_CUDA_CHECK(cudaSetDevice(device));
      cublasHandle_t cublas = nullptr;
      cusparseHandle_t cusparse = nullptr;
      FULL_DAG_CUBLAS_CHECK(cublasCreate(&cublas));
      FULL_DAG_CUSPARSE_CHECK(cusparseCreate(&cusparse));
      cublas_.emplace(device, cublas);
      cusparse_.emplace(device, cusparse);
    }
    FULL_DAG_CUDA_CHECK(cudaSetDevice(0));
  }

  ~library_handles()
  {
    for (const auto& [device, handle] : cusparse_)
    {
      static_cast<void>(cudaSetDevice(device));
      static_cast<void>(cusparseDestroy(handle));
    }
    for (const auto& [device, handle] : cublas_)
    {
      static_cast<void>(cudaSetDevice(device));
      static_cast<void>(cublasDestroy(handle));
    }
  }

  cublasHandle_t cublas()
  {
    int device = -1;
    FULL_DAG_CUDA_CHECK(cudaGetDevice(&device));
    return cublas_.at(device);
  }

  cusparseHandle_t cusparse()
  {
    int device = -1;
    FULL_DAG_CUDA_CHECK(cudaGetDevice(&device));
    return cusparse_.at(device);
  }

private:
  std::map<int, cublasHandle_t> cublas_;
  std::map<int, cusparseHandle_t> cusparse_;
};

template <typename T>
void register_host_vector(std::vector<T>& values)
{
  if (!values.empty())
  {
    FULL_DAG_CUDA_CHECK(cudaHostRegister(values.data(), values.size() * sizeof(T), cudaHostRegisterPortable));
  }
}

template <typename T>
void unregister_host_vector(std::vector<T>& values) noexcept
{
  if (!values.empty())
  {
    static_cast<void>(cudaHostUnregister(values.data()));
  }
}

__global__ void embedding_gather(
  const float* const table,
  const int* const indices,
  float* const output,
  const std::size_t lookups,
  const int width)
{
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t count = lookups * static_cast<std::size_t>(width);
  if (index < count)
  {
    const std::size_t lookup = index / width;
    const int column = static_cast<int>(index % width);
    output[index] = table[static_cast<std::size_t>(indices[lookup]) * width + column];
  }
}

__global__ void dlrm_interaction(
  const float* const bottom,
  const float* const embedding0,
  const float* const embedding1,
  const float* const embedding2,
  const float* const embedding3,
  float* const output,
  const std::size_t count,
  const int dense_width,
  const int embedding_width)
{
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count)
  {
    const std::size_t row = index / dense_width;
    const int column = static_cast<int>(index % dense_width);
    const std::size_t embedding_index = row * embedding_width + column % embedding_width;
    const float embedding_mean = 0.25F
                               * (embedding0[embedding_index] + embedding1[embedding_index]
                                  + embedding2[embedding_index] + embedding3[embedding_index]);
    output[index] = 0.5F * (bottom[index] + embedding_mean);
  }
}

__global__ void maximum_unit_error(const float* const input, const std::size_t count, unsigned int* const result)
{
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count)
  {
    atomicMax(result, __float_as_uint(fabsf(input[index] - 1.0F)));
  }
}

__global__ void combine_errors(
  const unsigned int* const error0,
  const unsigned int* const error1,
  const unsigned int* const error2,
  const unsigned int* const error3,
  unsigned int* const result)
{
  if (blockIdx.x == 0 && threadIdx.x == 0)
  {
    *result = max(max(*error0, *error1), max(*error2, *error3));
  }
}

__global__ void combine_two_errors(
  const unsigned int* const error0,
  const unsigned int* const error1,
  unsigned int* const result)
{
  if (blockIdx.x == 0 && threadIdx.x == 0)
  {
    *result = max(*error0, *error1);
  }
}

using float_data = stf::logical_data<stf::slice<float>>;
using int_data = stf::logical_data<stf::slice<int>>;
using uint_data = stf::logical_data<stf::slice<unsigned int>>;
using byte_data = stf::logical_data<stf::slice<unsigned char>>;

class workload_fixture
{
public:
  virtual ~workload_fixture() = default;
  virtual void submit(stf::planned_graph_ctx&, library_handles&) = 0;
  virtual void submit_verification(stf::planned_graph_ctx&) = 0;
  virtual double verification_error() const = 0;
  virtual std::size_t computation_tasks() const noexcept = 0;
  virtual std::map<std::string, std::size_t> task_type_counts() const = 0;
  virtual std::string configuration() const = 0;
};

struct gnn_config
{
  int partitions = 4;
  int rows = 131072;
  int nnz_per_row = 32;
  int spmm_features = 256;
  int gemm_output_width = 512;
  int island_gemms = 1;
  bool low_tail = false;
  bool application_only = false;
};

class gnn_fixture final : public workload_fixture
{
public:
  explicit gnn_fixture(stf::planned_graph_ctx& context, const gnn_config& config)
      : config_(config)
      , columns_(config.rows)
      , nonzeros_(static_cast<std::size_t>(config.rows) * config.nnz_per_row)
      , sparse_output_elements_(static_cast<std::size_t>(config.rows) * config.spmm_features)
      , dense_output_elements_(static_cast<std::size_t>(config.rows) * config.gemm_output_width)
      , row_offsets_(static_cast<std::size_t>(config.rows) + 1)
      , column_indices_(nonzeros_)
      , sparse_values_(nonzeros_, 1.0F / config.nnz_per_row)
      , input_features_(static_cast<std::size_t>(columns_) * config.spmm_features, 1.0F)
      , dense_weights_(static_cast<std::size_t>(config.spmm_features) * config.gemm_output_width,
                       1.0F / config.spmm_features)
      , verification_values_(1)
      , sparse_outputs_(config.partitions)
      , dense_outputs_(config.partitions)
      , errors_(config.partitions)
  {
    for (int row = 0; row <= config_.rows; ++row)
    {
      row_offsets_[row] = row * config_.nnz_per_row;
    }
    for (int row = 0; row < config_.rows; ++row)
    {
      for (int entry = 0; entry < config_.nnz_per_row; ++entry)
      {
        column_indices_[static_cast<std::size_t>(row) * config_.nnz_per_row + entry] =
          (row + entry * 4099) % columns_;
      }
    }
    register_host_vector(row_offsets_);
    register_host_vector(column_indices_);
    register_host_vector(sparse_values_);
    register_host_vector(input_features_);
    register_host_vector(dense_weights_);
    register_host_vector(verification_values_);

    row_data_ = context.logical_data(stf::make_slice(row_offsets_.data(), row_offsets_.size()));
    column_data_ = context.logical_data(stf::make_slice(column_indices_.data(), column_indices_.size()));
    value_data_ = context.logical_data(stf::make_slice(sparse_values_.data(), sparse_values_.size()));
    input_data_ = context.logical_data(stf::make_slice(input_features_.data(), input_features_.size()));
    weight_data_ = context.logical_data(stf::make_slice(dense_weights_.data(), dense_weights_.size()));
    row_data_.set_symbol("GNN_CSR_ROWS");
    column_data_.set_symbol("GNN_CSR_COLUMNS");
    value_data_.set_symbol("GNN_CSR_VALUES");
    input_data_.set_symbol("GNN_INPUT_FEATURES");
    weight_data_.set_symbol("GNN_DENSE_WEIGHTS");
    for (int partition = 0; partition < config_.partitions; ++partition)
    {
      sparse_outputs_[partition] = context.logical_data<float>(sparse_output_elements_);
      dense_outputs_[partition] = context.logical_data<float>(dense_output_elements_);
      errors_[partition] = context.logical_data<unsigned int>(1);
      sparse_outputs_[partition].set_symbol("GNN_SPARSE_OUTPUT_P" + std::to_string(partition));
      dense_outputs_[partition].set_symbol("GNN_DENSE_OUTPUT_P" + std::to_string(partition));
      errors_[partition].set_symbol("GNN_ERROR_P" + std::to_string(partition));
    }
  }

  ~gnn_fixture() override
  {
    unregister_host_vector(verification_values_);
    unregister_host_vector(dense_weights_);
    unregister_host_vector(input_features_);
    unregister_host_vector(sparse_values_);
    unregister_host_vector(column_indices_);
    unregister_host_vector(row_offsets_);
  }

  void submit(stf::planned_graph_ctx& context, library_handles& handles) override
  {
    // The same real sparse aggregation is reused for the optional trailing
    // island. Its input is the preceding MLP output, not a synthetic barrier.
    const auto submit_spmm = [&](float_data input_data, float_data output_data, const std::string& symbol) {
      byte_data workspace = context.logical_data<unsigned char>(64 * 1024 * 1024);
      workspace.set_allocator(context.get_default_allocator());
      context
        .task(
          row_data_.read(),
          column_data_.read(),
          value_data_.read(),
          input_data.read(),
          output_data.write(),
          workspace.write())
        .set_symbol(symbol)
        ->*[&handles,
            rows = config_.rows,
            columns = columns_,
            nonzeros = nonzeros_,
            sparse_features = config_.spmm_features](cudaStream_t stream,
                                                      auto row_offsets,
                                                      auto column_indices,
                                                      auto values,
                                                      auto input,
                                                      auto output,
                                                      auto work) {
        cusparseHandle_t handle = handles.cusparse();
        FULL_DAG_CUSPARSE_CHECK(cusparseSetStream(handle, stream));
        cusparseSpMatDescr_t sparse_matrix = nullptr;
        cusparseDnMatDescr_t dense_input = nullptr;
        cusparseDnMatDescr_t dense_output = nullptr;
        FULL_DAG_CUSPARSE_CHECK(cusparseCreateCsr(
          &sparse_matrix,
          rows,
          columns,
          static_cast<std::int64_t>(nonzeros),
          const_cast<int*>(row_offsets.data_handle()),
          const_cast<int*>(column_indices.data_handle()),
          const_cast<float*>(values.data_handle()),
          CUSPARSE_INDEX_32I,
          CUSPARSE_INDEX_32I,
          CUSPARSE_INDEX_BASE_ZERO,
          CUDA_R_32F));
        FULL_DAG_CUSPARSE_CHECK(cusparseCreateDnMat(
          &dense_input,
          columns,
          sparse_features,
          sparse_features,
          const_cast<float*>(input.data_handle()),
          CUDA_R_32F,
          CUSPARSE_ORDER_ROW));
        FULL_DAG_CUSPARSE_CHECK(cusparseCreateDnMat(
          &dense_output,
          rows,
          sparse_features,
          sparse_features,
          output.data_handle(),
          CUDA_R_32F,
          CUSPARSE_ORDER_ROW));
        constexpr float alpha = 1.0F;
        constexpr float beta = 0.0F;
        std::size_t required_bytes = 0;
        FULL_DAG_CUSPARSE_CHECK(cusparseSpMM_bufferSize(
          handle,
          CUSPARSE_OPERATION_NON_TRANSPOSE,
          CUSPARSE_OPERATION_NON_TRANSPOSE,
          &alpha,
          sparse_matrix,
          dense_input,
          &beta,
          dense_output,
          CUDA_R_32F,
          CUSPARSE_SPMM_ALG_DEFAULT,
          &required_bytes));
        if (required_bytes > work.extent(0))
        {
          throw std::runtime_error("GNN SpMM workspace is larger than the retained allocation");
        }
        FULL_DAG_CUSPARSE_CHECK(cusparseSpMM(
          handle,
          CUSPARSE_OPERATION_NON_TRANSPOSE,
          CUSPARSE_OPERATION_NON_TRANSPOSE,
          &alpha,
          sparse_matrix,
          dense_input,
          &beta,
          dense_output,
          CUDA_R_32F,
          CUSPARSE_SPMM_ALG_DEFAULT,
          work.data_handle()));
        FULL_DAG_CUSPARSE_CHECK(cusparseDestroyDnMat(dense_output));
        FULL_DAG_CUSPARSE_CHECK(cusparseDestroyDnMat(dense_input));
        FULL_DAG_CUSPARSE_CHECK(cusparseDestroySpMat(sparse_matrix));
      };
    };

    for (int partition = 0; partition < config_.partitions; ++partition)
    {
      submit_spmm(input_data_, sparse_outputs_[partition], "GNN_SPMM_P" + std::to_string(partition));
      float_data current = sparse_outputs_[partition];
      for (int step = 0; step < config_.island_gemms; ++step)
      {
        float_data output = step == config_.island_gemms - 1 ? dense_outputs_[partition]
                                                           : context.logical_data<float>(dense_output_elements_);
        if (config_.island_gemms > 1)
        {
          output.set_symbol("GNN_DENSE_OUTPUT_P" + std::to_string(partition) + "_S" + std::to_string(step));
        }
        context.task(current.read(), weight_data_.read(), output.write())
          .set_symbol("GNN_GEMM_P" + std::to_string(partition)
                      + (config_.island_gemms == 1 ? "" : "_S" + std::to_string(step)))
          ->*[&handles,
              rows = config_.rows,
              sparse_features = config_.spmm_features,
              dense_features = config_.gemm_output_width](cudaStream_t stream, auto input, auto weights, auto output) {
          cublasHandle_t handle = handles.cublas();
          FULL_DAG_CUBLAS_CHECK(cublasSetStream(handle, stream));
          constexpr float alpha = 1.0F;
          constexpr float beta = 0.0F;
          FULL_DAG_CUBLAS_CHECK(cublasSgemm(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            dense_features,
            rows,
            sparse_features,
            &alpha,
            weights.data_handle(),
            dense_features,
            input.data_handle(),
            sparse_features,
            &beta,
            output.data_handle(),
            dense_features));
        };
        current = output;
      }
      if (config_.low_tail)
      {
        submit_spmm(current, sparse_outputs_[partition], "GNN_SPMM_TAIL_P" + std::to_string(partition));
        current = sparse_outputs_[partition];
      }
      if (config_.application_only)
      {
        continue;
      }

      context.task(current.read(), errors_[partition].write())
        .set_symbol("GNN_OUTPUT_P" + std::to_string(partition))
        ->*[dense_output_elements = dense_output_elements_](cudaStream_t stream, auto input, auto error) {
        FULL_DAG_CUDA_CHECK(cudaMemsetAsync(error.data_handle(), 0, sizeof(unsigned int), stream));
        maximum_unit_error<<<(dense_output_elements + 255) / 256, 256, 0, stream>>>(
          input.data_handle(), dense_output_elements, error.data_handle());
        FULL_DAG_CUDA_CHECK(cudaGetLastError());
      };
    }
    if (config_.application_only)
    {
      return;
    }
    if (config_.partitions == 4)
    {
      final_error_ = context.logical_data<unsigned int>(1);
      final_error_.set_symbol("GNN_FINAL_ERROR");
      context
        .task(errors_[0].read(), errors_[1].read(), errors_[2].read(), errors_[3].read(), final_error_.write())
        .set_symbol("GNN_READOUT")
        ->*[](cudaStream_t stream, auto error0, auto error1, auto error2, auto error3, auto result) {
        combine_errors<<<1, 1, 0, stream>>>(
          error0.data_handle(), error1.data_handle(), error2.data_handle(), error3.data_handle(), result.data_handle());
        FULL_DAG_CUDA_CHECK(cudaGetLastError());
      };
      readout_task_count_ = 1;
    }
    else
    {
      std::vector<uint_data> current = errors_;
      std::size_t level = 0;
      while (current.size() > 1)
      {
        std::vector<uint_data> next;
        for (std::size_t pair = 0; pair + 1 < current.size(); pair += 2)
        {
          uint_data result = context.logical_data<unsigned int>(1);
          result.set_symbol("GNN_READOUT_L" + std::to_string(level) + "_P" + std::to_string(pair / 2));
          context.task(current[pair].read(), current[pair + 1].read(), result.write())
            .set_symbol("GNN_READOUT_L" + std::to_string(level) + "_P" + std::to_string(pair / 2))
            ->*[](cudaStream_t stream, auto error0, auto error1, auto output) {
            combine_two_errors<<<1, 1, 0, stream>>>(error0.data_handle(), error1.data_handle(), output.data_handle());
            FULL_DAG_CUDA_CHECK(cudaGetLastError());
          };
          next.push_back(result);
          ++readout_task_count_;
        }
        if (current.size() % 2 != 0)
        {
          next.push_back(current.back());
        }
        current = std::move(next);
        ++level;
      }
      final_error_ = current.front();
    }
  }

  void submit_verification(stf::planned_graph_ctx& context) override
  {
    std::fill(verification_values_.begin(), verification_values_.end(), ~0U);
    context.task(stf::exec_place::device(0), final_error_.read()).set_symbol("VERIFY_COPYOUT_GNN")
      ->*[destination = verification_values_.data()](cudaStream_t stream, auto source) {
      FULL_DAG_CUDA_CHECK(cudaMemcpyAsync(
        destination, source.data_handle(), sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
    };
  }

  double verification_error() const override
  {
    double result = 0.0;
    for (const unsigned int value : verification_values_)
    {
      result = std::max(result, static_cast<double>(std::bit_cast<float>(value)));
    }
    if (!std::isfinite(result) || result > 2.0e-5)
    {
      throw std::runtime_error("GNN numerical verification failed: maximum unit error=" + std::to_string(result));
    }
    return result;
  }

  std::size_t computation_tasks() const noexcept override
  {
    return static_cast<std::size_t>((1 + config_.island_gemms + int(config_.low_tail)
                                    + int(!config_.application_only)) * config_.partitions) + readout_task_count_;
  }

  std::map<std::string, std::size_t> task_type_counts() const override
  {
    return {{"SPMM", static_cast<std::size_t>(config_.partitions * (1 + int(config_.low_tail)))},
            {"GEMM", static_cast<std::size_t>(config_.partitions * config_.island_gemms)},
            {"OUTPUT", config_.application_only ? 0 : static_cast<std::size_t>(config_.partitions)},
            {"READOUT", readout_task_count_}};
  }

  std::string configuration() const override
  {
    return "partitions=" + std::to_string(config_.partitions) + ";rows=" + std::to_string(config_.rows)
         + ";columns=" + std::to_string(columns_) + ";nnz_per_row=" + std::to_string(config_.nnz_per_row)
         + ";spmm_features=" + std::to_string(config_.spmm_features)
         + ";gemm_features=" + std::to_string(config_.gemm_output_width)
         + ";island_gemms=" + std::to_string(config_.island_gemms)
         + ";low_tail=" + std::to_string(config_.low_tail)
         + ";application_only=" + std::to_string(config_.application_only);
  }

private:
  gnn_config config_;
  int columns_ = 0;
  std::size_t nonzeros_ = 0;
  std::size_t sparse_output_elements_ = 0;
  std::size_t dense_output_elements_ = 0;
  std::vector<int> row_offsets_;
  std::vector<int> column_indices_;
  std::vector<float> sparse_values_;
  std::vector<float> input_features_;
  std::vector<float> dense_weights_;
  std::vector<unsigned int> verification_values_;
  int_data row_data_;
  int_data column_data_;
  float_data value_data_;
  float_data input_data_;
  float_data weight_data_;
  std::vector<float_data> sparse_outputs_;
  std::vector<float_data> dense_outputs_;
  std::vector<uint_data> errors_;
  uint_data final_error_;
  std::size_t readout_task_count_ = 0;
};

class dlrm_fixture final : public workload_fixture
{
public:
  static constexpr int embedding_branches = 4;
  static constexpr int batch = 131072;
  static constexpr int dense_input_width = 512;
  static constexpr int bottom_width = 512;
  static constexpr int table_rows = 1048576;
  static constexpr int embedding_width = 128;
  static constexpr int top_width = 256;
  static constexpr std::size_t bottom_elements = static_cast<std::size_t>(batch) * bottom_width;
  static constexpr std::size_t embedding_elements = static_cast<std::size_t>(batch) * embedding_width;
  static constexpr std::size_t top_elements = static_cast<std::size_t>(batch) * top_width;

  explicit dlrm_fixture(stf::planned_graph_ctx& context)
      : dense_input_(static_cast<std::size_t>(batch) * dense_input_width, 1.0F)
      , bottom_weights_(static_cast<std::size_t>(dense_input_width) * bottom_width, 1.0F / dense_input_width)
      , embedding_table_(static_cast<std::size_t>(table_rows) * embedding_width, 1.0F)
      , embedding_indices_(embedding_branches, std::vector<int>(batch))
      , top_weights_(static_cast<std::size_t>(bottom_width) * top_width, 1.0F / bottom_width)
      , verification_value_(1, ~0U)
      , index_data_(embedding_branches)
      , embedding_outputs_(embedding_branches)
  {
    for (int branch = 0; branch < embedding_branches; ++branch)
    {
      for (int row = 0; row < batch; ++row)
      {
        embedding_indices_[branch][row] = (row * 8191 + branch * 65537) % table_rows;
      }
    }
    register_host_vector(dense_input_);
    register_host_vector(bottom_weights_);
    register_host_vector(embedding_table_);
    for (auto& indices : embedding_indices_)
    {
      register_host_vector(indices);
    }
    register_host_vector(top_weights_);
    register_host_vector(verification_value_);

    dense_input_data_ = context.logical_data(stf::make_slice(dense_input_.data(), dense_input_.size()));
    bottom_weight_data_ = context.logical_data(stf::make_slice(bottom_weights_.data(), bottom_weights_.size()));
    table_data_ = context.logical_data(stf::make_slice(embedding_table_.data(), embedding_table_.size()));
    top_weight_data_ = context.logical_data(stf::make_slice(top_weights_.data(), top_weights_.size()));
    dense_input_data_.set_symbol("DLRM_DENSE_INPUT");
    bottom_weight_data_.set_symbol("DLRM_BOTTOM_WEIGHTS");
    table_data_.set_symbol("DLRM_EMBEDDING_TABLE");
    top_weight_data_.set_symbol("DLRM_TOP_WEIGHTS");
    for (int branch = 0; branch < embedding_branches; ++branch)
    {
      index_data_[branch] =
        context.logical_data(stf::make_slice(embedding_indices_[branch].data(), embedding_indices_[branch].size()));
      embedding_outputs_[branch] = context.logical_data<float>(embedding_elements);
      index_data_[branch].set_symbol("DLRM_INDICES_B" + std::to_string(branch));
      embedding_outputs_[branch].set_symbol("DLRM_EMBEDDING_OUTPUT_B" + std::to_string(branch));
    }
    bottom_output_ = context.logical_data<float>(bottom_elements);
    interaction_output_ = context.logical_data<float>(bottom_elements);
    top_output_ = context.logical_data<float>(top_elements);
    error_ = context.logical_data<unsigned int>(1);
    bottom_output_.set_symbol("DLRM_BOTTOM_OUTPUT");
    interaction_output_.set_symbol("DLRM_INTERACTION_OUTPUT");
    top_output_.set_symbol("DLRM_TOP_OUTPUT");
    error_.set_symbol("DLRM_ERROR");
  }

  ~dlrm_fixture() override
  {
    unregister_host_vector(verification_value_);
    unregister_host_vector(top_weights_);
    for (auto& indices : embedding_indices_)
    {
      unregister_host_vector(indices);
    }
    unregister_host_vector(embedding_table_);
    unregister_host_vector(bottom_weights_);
    unregister_host_vector(dense_input_);
  }

  void submit(stf::planned_graph_ctx& context, library_handles& handles) override
  {
    context.task(dense_input_data_.read(), bottom_weight_data_.read(), bottom_output_.write())
      .set_symbol("DLRM_BOTTOM_GEMM")
      ->*[&handles](cudaStream_t stream, auto input, auto weights, auto output) {
      cublasHandle_t handle = handles.cublas();
      FULL_DAG_CUBLAS_CHECK(cublasSetStream(handle, stream));
      constexpr float alpha = 1.0F;
      constexpr float beta = 0.0F;
      FULL_DAG_CUBLAS_CHECK(cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        bottom_width,
        batch,
        dense_input_width,
        &alpha,
        weights.data_handle(),
        bottom_width,
        input.data_handle(),
        dense_input_width,
        &beta,
        output.data_handle(),
        bottom_width));
    };

    for (int branch = 0; branch < embedding_branches; ++branch)
    {
      context.task(table_data_.read(), index_data_[branch].read(), embedding_outputs_[branch].write())
        .set_symbol("DLRM_EMBEDDING_B" + std::to_string(branch))
        ->*[](cudaStream_t stream, auto table, auto indices, auto output) {
        embedding_gather<<<(embedding_elements + 255) / 256, 256, 0, stream>>>(
          table.data_handle(), indices.data_handle(), output.data_handle(), batch, embedding_width);
        FULL_DAG_CUDA_CHECK(cudaGetLastError());
      };
    }

    context
      .task(
        bottom_output_.read(),
        embedding_outputs_[0].read(),
        embedding_outputs_[1].read(),
        embedding_outputs_[2].read(),
        embedding_outputs_[3].read(),
        interaction_output_.write())
      .set_symbol("DLRM_INTERACTION")
      ->*[](cudaStream_t stream, auto bottom, auto embedding0, auto embedding1, auto embedding2, auto embedding3, auto output) {
      dlrm_interaction<<<(bottom_elements + 255) / 256, 256, 0, stream>>>(
        bottom.data_handle(),
        embedding0.data_handle(),
        embedding1.data_handle(),
        embedding2.data_handle(),
        embedding3.data_handle(),
        output.data_handle(),
        bottom_elements,
        bottom_width,
        embedding_width);
      FULL_DAG_CUDA_CHECK(cudaGetLastError());
    };

    context.task(interaction_output_.read(), top_weight_data_.read(), top_output_.write())
      .set_symbol("DLRM_TOP_GEMM")
      ->*[&handles](cudaStream_t stream, auto input, auto weights, auto output) {
      cublasHandle_t handle = handles.cublas();
      FULL_DAG_CUBLAS_CHECK(cublasSetStream(handle, stream));
      constexpr float alpha = 1.0F;
      constexpr float beta = 0.0F;
      FULL_DAG_CUBLAS_CHECK(cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        top_width,
        batch,
        bottom_width,
        &alpha,
        weights.data_handle(),
        top_width,
        input.data_handle(),
        bottom_width,
        &beta,
        output.data_handle(),
        top_width));
    };

    context.task(top_output_.read(), error_.write()).set_symbol("DLRM_OUTPUT")
      ->*[](cudaStream_t stream, auto input, auto error) {
      FULL_DAG_CUDA_CHECK(cudaMemsetAsync(error.data_handle(), 0, sizeof(unsigned int), stream));
      maximum_unit_error<<<(top_elements + 255) / 256, 256, 0, stream>>>(
        input.data_handle(), top_elements, error.data_handle());
      FULL_DAG_CUDA_CHECK(cudaGetLastError());
    };
  }

  void submit_verification(stf::planned_graph_ctx& context) override
  {
    verification_value_[0] = ~0U;
    context.task(stf::exec_place::device(0), error_.read()).set_symbol("VERIFY_COPYOUT_DLRM")
      ->*[destination = verification_value_.data()](cudaStream_t stream, auto source) {
      FULL_DAG_CUDA_CHECK(cudaMemcpyAsync(
        destination, source.data_handle(), sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
    };
  }

  double verification_error() const override
  {
    const double result = std::bit_cast<float>(verification_value_[0]);
    if (!std::isfinite(result) || result > 2.0e-5)
    {
      throw std::runtime_error("DLRM numerical verification failed: maximum unit error=" + std::to_string(result));
    }
    return result;
  }

  std::size_t computation_tasks() const noexcept override
  {
    return 8;
  }

  std::map<std::string, std::size_t> task_type_counts() const override
  {
    return {{"BOTTOM_GEMM", 1}, {"EMBEDDING", 4}, {"INTERACTION", 1}, {"TOP_GEMM", 1}, {"OUTPUT", 1}};
  }

  std::string configuration() const override
  {
    return "batch=131072;dense_width=512;embedding_branches=4;table_rows=1048576;embedding_width=128;top_width=256";
  }

private:
  std::vector<float> dense_input_;
  std::vector<float> bottom_weights_;
  std::vector<float> embedding_table_;
  std::vector<std::vector<int>> embedding_indices_;
  std::vector<float> top_weights_;
  std::vector<unsigned int> verification_value_;
  float_data dense_input_data_;
  float_data bottom_weight_data_;
  float_data table_data_;
  std::vector<int_data> index_data_;
  float_data top_weight_data_;
  float_data bottom_output_;
  std::vector<float_data> embedding_outputs_;
  float_data interaction_output_;
  float_data top_output_;
  uint_data error_;
};

class nvml_monitor
{
public:
  struct sample_record
  {
    std::size_t iteration = 0;
    bool warmup = false;
    std::uint64_t time_ns = 0;
    long long replay_id = -1;
    int gpu = -1;
    unsigned int clock_mhz = 0;
    unsigned int power_mw = 0;
    unsigned long long throttle_reasons = 0;
  };

  explicit nvml_monitor(const std::set<int>& cuda_devices)
  {
    FULL_DAG_NVML_CHECK(nvmlInit_v2());
    initialized_ = true;
    for (const int cuda_device : cuda_devices)
    {
      std::array<char, 32> pci_bus_id{};
      FULL_DAG_CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id.data(), pci_bus_id.size(), cuda_device));
      nvmlDevice_t handle = nullptr;
      FULL_DAG_NVML_CHECK(nvmlDeviceGetHandleByPciBusId_v2(pci_bus_id.data(), &handle));
      handles_.emplace(cuda_device, handle);
    }
  }

  ~nvml_monitor()
  {
    stop();
    if (initialized_)
    {
      static_cast<void>(nvmlShutdown());
    }
  }

  std::map<int, unsigned long long> energy_mj() const
  {
    std::map<int, unsigned long long> result;
    for (const auto& [gpu, handle] : handles_)
    {
      unsigned long long value = 0;
      FULL_DAG_NVML_CHECK(nvmlDeviceGetTotalEnergyConsumption(handle, &value));
      result.emplace(gpu, value);
    }
    return result;
  }

  void start(const std::size_t iteration, const bool warmup)
  {
    stop();
    active_.store(true);
    sampler_ = std::thread([this, iteration, warmup] {
      while (active_.load())
      {
        for (const auto& [gpu, handle] : handles_)
        {
          sample_record sample;
          sample.iteration = iteration;
          sample.warmup = warmup;
          sample.time_ns = timestamp_ns();
          sample.replay_id = replay_id_.load();
          sample.gpu = gpu;
          if (nvmlDeviceGetClockInfo(handle, NVML_CLOCK_SM, &sample.clock_mhz) != NVML_SUCCESS)
          {
            continue;
          }
          static_cast<void>(nvmlDeviceGetPowerUsage(handle, &sample.power_mw));
          static_cast<void>(nvmlDeviceGetCurrentClocksThrottleReasons(handle, &sample.throttle_reasons));
          std::lock_guard lock(samples_mutex_);
          samples_.push_back(sample);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    });
  }

  void stop()
  {
    active_.store(false);
    if (sampler_.joinable())
    {
      sampler_.join();
    }
  }

  void set_replay(const long long replay_id)
  {
    replay_id_.store(replay_id);
  }

  void write(const std::filesystem::path& path) const
  {
    std::ofstream output(path);
    output << "replay_id,iteration,warmup,time_ns,gpu,observed_sm_clock_mhz,power_mw,throttle_reasons,power_cap_active\n";
    std::lock_guard lock(samples_mutex_);
    for (const auto& sample : samples_)
    {
      const bool power_cap =
        (sample.throttle_reasons & nvmlClocksThrottleReasonSwPowerCap) != 0;
      output << sample.replay_id << ',' << sample.iteration << ',' << sample.warmup << ',' << sample.time_ns << ',' << sample.gpu << ','
             << sample.clock_mhz << ',' << sample.power_mw << ",0x" << std::hex << sample.throttle_reasons
             << std::dec << ',' << power_cap << '\n';
    }
  }

private:
  std::map<int, nvmlDevice_t> handles_;
  mutable std::mutex samples_mutex_;
  std::vector<sample_record> samples_;
  std::atomic<bool> active_{false};
  std::atomic<long long> replay_id_{-1};
  std::thread sampler_;
  bool initialized_ = false;
};

std::size_t computation_region_count(const std::vector<plan_row>& rows)
{
  std::set<stf::region_id> regions;
  for (const plan_row& row : rows)
  {
    regions.insert(row.region);
  }
  return regions.size();
}

void write_logical_dag(const stf::logical_task_graph& dag, const std::filesystem::path& directory)
{
  std::ofstream nodes(directory / "logical_tasks.csv");
  nodes << "task_id,symbol,predecessor_count,successor_count\n";
  for (const auto& node : dag.nodes())
  {
    nodes << node.id << ',' << node.symbol << ',' << node.predecessors.size() << ',' << node.successors.size() << '\n';
  }
  std::ofstream edges(directory / "logical_edges.csv");
  edges << "from_task,to_task\n";
  for (const auto& [from, to] : dag.edges())
  {
    edges << from << ',' << to << '\n';
  }
  std::ofstream dot(directory / "logical_dag.dot");
  dag.dump_dot(dot);
}

void write_region_metadata(
  const stf::region_plan& plan,
  const std::vector<stf::region_data_dependency>& dependencies,
  const std::filesystem::path& directory)
{
  std::ofstream tasks(directory / "task_regions.csv");
  tasks << "task_id,region_id\n";
  for (std::size_t task = 0; task < plan.task_regions().size(); ++task)
  {
    tasks << task << ',' << plan.region_of(task) << '\n';
  }
  std::ofstream regions(directory / "region_placements.csv");
  regions << "region_id,exec_place,target_core_clock_mhz\n";
  for (const auto& [region, place] : plan.region_places())
  {
    regions << region << ',' << place.to_string() << ',';
    if (const auto frequency = plan.target_core_clock_mhz(region); frequency.has_value())
    {
      regions << *frequency;
    }
    regions << '\n';
  }
  std::ofstream data(directory / "region_data.csv");
  data << "region_id,data_id,data_symbol,boundary_mode,live_in,live_out,internal\n";
  for (const auto& dependency : dependencies)
  {
    data << dependency.region << ',' << dependency.data_id << ',' << dependency.data_symbol << ','
         << static_cast<int>(dependency.boundary_mode) << ',' << dependency.live_in << ',' << dependency.live_out
         << ',' << dependency.internal << '\n';
  }
}

struct graph_summary
{
  std::size_t region_handles = 0;
  std::size_t peer_copies = 0;
  std::size_t peer_copy_bytes = 0;
};

graph_summary write_graphs(
  const std::vector<stf::region_execution_handle>& handles,
  const std::filesystem::path& directory,
  const bool export_dot)
{
  std::ofstream output(directory / "region_handles.csv");
  output << "region_id,gpu,graph,executable,resource_owner,target_core_clock_mhz,peer_copies,peer_copy_bytes\n";
  graph_summary result;
  result.region_handles = handles.size();
  for (const auto& handle : handles)
  {
    const auto place = handle.place().affine_data_place();
    const int gpu = place.is_device() ? stf::device_ordinal(place) : -1;
    output << handle.id() << ',' << gpu << ',' << reinterpret_cast<std::uintptr_t>(handle.graph()) << ','
           << reinterpret_cast<std::uintptr_t>(handle.executable()) << ','
           << reinterpret_cast<std::uintptr_t>(handle.resource_identity()) << ',';
    if (handle.target_core_clock_mhz().has_value())
    {
      output << *handle.target_core_clock_mhz();
    }
    output << ',' << handle.peer_copy_count() << ',' << handle.peer_copy_bytes() << '\n';
    result.peer_copies += handle.peer_copy_count();
    result.peer_copy_bytes += handle.peer_copy_bytes();
    if (export_dot)
    {
      const auto path = directory / ("region_" + std::to_string(handle.id()) + ".dot");
      FULL_DAG_CUDA_CHECK(cudaGraphDebugDotPrint(handle.graph(), path.c_str(), cudaGraphDebugDotFlagsVerbose));
    }
  }
  return result;
}

void write_executor_diagnostics(
  const stf::region_dag_executor& executor,
  const std::filesystem::path& directory,
  const std::map<std::size_t, std::pair<std::size_t, bool>>& replay_metadata)
{
  std::ofstream launches(directory / "region_launches.csv");
  launches << "replay_id,iteration,warmup,region_id,level,predecessor_count,ready_at_ns,launched_at_ns,execution_ms,peer_copy_ms\n";
  for (const auto& record : executor.records())
  {
    const auto& metadata = replay_metadata.at(record.iteration);
    launches << record.iteration << ',' << metadata.first << ',' << metadata.second << ',' << record.region << ',' << record.level << ',' << record.predecessor_count
             << ',' << record.ready_at_ns << ',' << record.launched_at_ns << ',' << record.execution_ms << ','
             << record.peer_copy_ms << '\n';
  }
  std::ofstream transitions(directory / "dvfs_transitions.csv");
  transitions << "replay_id,iteration,warmup,region_id,gpu,old_mhz,new_mhz,observed_before_mhz,observed_after_mhz,"
                 "synchronized_regions,wait_start_ns,start_ns,end_ns,duration_ms\n";
  for (const auto& record : executor.clock_transitions())
  {
    const auto& metadata = replay_metadata.at(record.iteration);
    transitions << record.iteration << ',' << metadata.first << ',' << metadata.second << ',' << record.triggering_region << ',' << record.cuda_device << ',';
    if (record.old_frequency_mhz.has_value())
    {
      transitions << *record.old_frequency_mhz;
    }
    transitions << ',' << record.new_frequency_mhz << ',';
    if (record.observed_before_mhz.has_value())
    {
      transitions << *record.observed_before_mhz;
    }
    transitions << ',';
    if (record.observed_after_mhz.has_value())
    {
      transitions << *record.observed_after_mhz;
    }
    transitions << ',' << record.synchronized_region_count << ',' << record.wait_started_at_ns << ',' << record.transition_started_at_ns << ','
                << record.transition_ended_at_ns << ','
                << static_cast<double>(record.transition_ended_at_ns - record.transition_started_at_ns) / 1.0e6 << '\n';
  }
}

struct run_measurement
{
  std::size_t iteration = 0;
  bool warmup = false;
  std::size_t batch_repetitions = 1;
  double makespan_ms = 0.0;
  double energy_mj = 0.0;
  std::map<int, double> gpu_energy_mj;
  std::size_t transition_count = 0;
};

struct replay_accounting
{
  std::size_t replay_id = 0;
  std::size_t iteration = 0;
  bool warmup = false;
  std::uint64_t wall_start_ns = 0;
  std::uint64_t wall_end_ns = 0;
  double wall_ms = 0.0;
  double region_gpu_ms_sum = 0.0;
  double p2p_ms_sum = 0.0;
  double dvfs_transition_ms = 0.0;
  double dvfs_wait_ms = 0.0;
  double critical_path_estimate_ms = 0.0;
  double host_control_ms = 0.0;
  std::size_t region_count = 0;
  std::size_t p2p_copy_count = 0;
  std::size_t p2p_bytes = 0;
  std::size_t dvfs_transition_count = 0;
};

double critical_path_estimate(
  const std::vector<stf::region_execution_handle>& handles,
  const std::vector<std::pair<stf::region_id, stf::region_id>>& region_edges,
  const std::vector<stf::region_launch_record>& records,
  const std::vector<stf::region_clock_transition_record>& transitions,
  const std::size_t record_begin,
  const std::size_t record_end,
  const std::size_t transition_begin,
  const std::size_t transition_end)
{
  std::map<stf::region_id, std::size_t> indices;
  std::map<stf::region_id, int> devices;
  for (std::size_t index = 0; index < handles.size(); ++index)
  {
    indices.emplace(handles[index].id(), index);
    const auto place = handles[index].place().affine_data_place();
    devices.emplace(
      handles[index].id(), place.is_device() ? stf::device_ordinal(place) : -1);
  }

  std::vector<double> weights(handles.size(), 0.0);
  std::vector<std::size_t> order;
  order.reserve(record_end - record_begin);
  for (std::size_t index = record_begin; index < record_end; ++index)
  {
    const auto& record = records[index];
    const auto found = indices.find(record.region);
    if (found == indices.end())
    {
      continue;
    }
    order.push_back(found->second);
    weights[found->second] += static_cast<double>(record.execution_ms) + record.peer_copy_ms;
  }
  for (std::size_t index = transition_begin; index < transition_end; ++index)
  {
    const auto found = indices.find(transitions[index].triggering_region);
    if (found != indices.end())
    {
      weights[found->second] +=
        static_cast<double>(transitions[index].transition_ended_at_ns - transitions[index].transition_started_at_ns)
        / 1.0e6;
    }
  }

  std::vector<std::vector<std::size_t>> predecessors(handles.size());
  for (const auto& edge : region_edges)
  {
    const auto from = indices.find(edge.first);
    const auto to = indices.find(edge.second);
    if (from != indices.end() && to != indices.end())
    {
      predecessors[to->second].push_back(from->second);
    }
  }
  std::map<int, std::size_t> last_on_device;
  for (const std::size_t index : order)
  {
    const int device = devices.at(handles[index].id());
    if (device >= 0)
    {
      const auto previous = last_on_device.find(device);
      if (previous != last_on_device.end())
      {
        predecessors[index].push_back(previous->second);
      }
      last_on_device[device] = index;
    }
  }

  std::vector<double> longest(handles.size(), 0.0);
  double result = 0.0;
  for (const std::size_t index : order)
  {
    double predecessor_path = 0.0;
    for (const std::size_t predecessor : predecessors[index])
    {
      predecessor_path = std::max(predecessor_path, longest[predecessor]);
    }
    longest[index] = predecessor_path + weights[index];
    result = std::max(result, longest[index]);
  }
  return result;
}
} // namespace

int main(int argc, char** argv)
{
  std::shared_ptr<region_validation::nvml_clock_controller> error_clock_controller;
  std::filesystem::path error_diagnostic_directory;
  try
  {
    const options parsed = parse_options(argc, argv);
    if (!std::isfinite(parsed.energy_window_ms) || !std::isfinite(parsed.energy_max_window_ms)
        || parsed.energy_window_ms <= 0.0 || parsed.energy_max_window_ms < parsed.energy_window_ms)
    {
      throw std::invalid_argument("invalid energy window limits");
    }
    if (std::filesystem::exists(parsed.results_dir) && !std::filesystem::is_empty(parsed.results_dir))
    {
      throw std::runtime_error("refusing to overwrite nonempty result directory");
    }
    std::filesystem::create_directories(parsed.results_dir);
    const std::vector<plan_row> plan_rows = read_plan(parsed.plan_file);
    const std::set<int> devices = plan_devices(plan_rows);

    library_handles libraries;
    libraries.initialize(devices);
    auto planner = std::make_shared<csv_region_planner>(plan_rows, parsed.verify);
    stf::planned_graph_ctx context(planner, stf::async_resources_handle(nullptr), parsed.peer_copy_mode);
    std::unique_ptr<workload_fixture> fixture;
    if (parsed.workload == workload_kind::gnn)
    {
      fixture = std::make_unique<gnn_fixture>(
        context,
        gnn_config{
          parsed.gnn_partitions,
          parsed.gnn_rows,
          parsed.gnn_nnz_per_row,
          parsed.gnn_spmm_features,
          parsed.gnn_gemm_output_width,
          parsed.gnn_island_gemms,
          parsed.gnn_low_tail,
          parsed.application_only});
    }
    else
    {
      fixture = std::make_unique<dlrm_fixture>(context);
    }
    fixture->submit(context, libraries);
    if (parsed.verify)
    {
      fixture->submit_verification(context);
    }

    const stf::logical_task_graph& dag = context.logical_graph();
    const std::size_t verification_tasks = parsed.verify ? 1 : 0;
    if (plan_rows.size() != fixture->computation_tasks()
        || dag.nodes().size() != fixture->computation_tasks() + verification_tasks)
    {
      throw std::runtime_error("unexpected retained workload DAG task count");
    }
    write_logical_dag(dag, parsed.results_dir);

    const auto materialization_start = steady_clock::now();
    std::vector<stf::region_execution_handle> handles = context.materialize_regions();
    const auto materialization_end = steady_clock::now();
    const double materialization_ms =
      std::chrono::duration<double, std::milli>(materialization_end - materialization_start).count();
    const auto region_edges = context.region_edges();
    write_region_metadata(context.selected_plan(), context.region_data_dependencies(), parsed.results_dir);
    const graph_summary graphs = write_graphs(handles, parsed.results_dir, parsed.export_graph_dot);

    auto clock_controller = std::make_shared<region_validation::nvml_clock_controller>();
    error_clock_controller = clock_controller;
    error_diagnostic_directory = parsed.results_dir;
    nvml_monitor monitor(devices);
    stf::region_dag_executor executor(handles, region_edges, clock_controller);
    std::vector<run_measurement> measurements;
    std::vector<replay_accounting> accounting;
    std::map<std::size_t, std::pair<std::size_t, bool>> replay_metadata;
    std::ofstream copies(parsed.results_dir / "p2p_copies.csv");
    copies << "replay_id,iteration,warmup,region_id,copy_index,object_id,src_gpu,dst_gpu,bytes,copy_start_event,copy_end_event,copy_ms\n";
    std::ofstream energy_batches(parsed.results_dir / "energy_batches.csv");
    energy_batches << "iteration,warmup,gpu,batch_energy_before_mJ,batch_energy_after_mJ,batch_energy_delta_mJ,batch_replays,batch_window_ms,energy_per_replay_mJ,status\n";
    std::size_t next_replay_id = 0;
    std::size_t previous_transition_count = 0;
    const std::size_t total_iterations = parsed.warmup_iterations + parsed.repetitions;
    for (std::size_t iteration = 0; iteration < total_iterations; ++iteration)
    {
      const bool warmup = iteration < parsed.warmup_iterations;
      const std::size_t minimum_replays = warmup || parsed.verify ? 1 : parsed.energy_batch_repetitions;
      std::size_t batch_repetitions = 0;
      const auto energy_before = monitor.energy_mj();
      monitor.start(iteration, warmup);
      const auto start = steady_clock::now();
      while (true)
      {
        const std::size_t record_begin = executor.records().size();
        const std::size_t transition_begin = executor.clock_transitions().size();
        monitor.set_replay(static_cast<long long>(next_replay_id));
        const std::uint64_t wall_start_ns = timestamp_ns();
        executor.execute();
        executor.wait();
        if (parsed.test_fail_after_first_replay)
        {
          throw std::runtime_error("intentional measurement-repair error-path test after GPU replay");
        }
        const std::uint64_t wall_end_ns = timestamp_ns();
        monitor.set_replay(-1);
        const std::size_t record_end = executor.records().size();
        const std::size_t transition_end = executor.clock_transitions().size();
        replay_accounting replay_record;
        replay_record.replay_id = next_replay_id++;
        replay_metadata.emplace(replay_record.replay_id, std::make_pair(iteration, warmup));
        replay_record.iteration = iteration;
        replay_record.warmup = warmup;
        replay_record.wall_start_ns = wall_start_ns;
        replay_record.wall_end_ns = wall_end_ns;
        replay_record.wall_ms = static_cast<double>(wall_end_ns - wall_start_ns) / 1.0e6;
        replay_record.region_count = record_end - record_begin;
        replay_record.dvfs_transition_count = transition_end - transition_begin;
        for (std::size_t record_index = record_begin; record_index < record_end; ++record_index)
        {
          const auto& record = executor.records()[record_index];
          replay_record.region_gpu_ms_sum += record.execution_ms;
          replay_record.p2p_ms_sum += record.peer_copy_ms;
          const auto handle = std::find_if(handles.begin(), handles.end(), [&](const auto& candidate) {
            return candidate.id() == record.region;
          });
          if (handle != handles.end())
          {
            replay_record.p2p_copy_count += handle->peer_copy_count();
            replay_record.p2p_bytes += handle->peer_copy_bytes();
            std::size_t copy_index = 0;
            for (const auto& copy : handle->last_peer_copy_timings())
            {
              copies << replay_record.replay_id << ',' << iteration << ',' << warmup << ',' << record.region
                     << ',' << copy_index++ << ",," << copy.src_device << ',' << copy.dst_device << ',' << copy.bytes
                     << ',' << reinterpret_cast<std::uintptr_t>(copy.start_event)
                     << ',' << reinterpret_cast<std::uintptr_t>(copy.end_event) << ',';
              if (copy.elapsed_ms.has_value())
              {
                copies << std::setprecision(17) << *copy.elapsed_ms;
              }
              copies << '\n';
            }
          }
        }
        for (std::size_t transition_index = transition_begin; transition_index < transition_end; ++transition_index)
        {
          const auto& transition = executor.clock_transitions()[transition_index];
          replay_record.dvfs_wait_ms +=
            static_cast<double>(transition.transition_started_at_ns - transition.wait_started_at_ns) / 1.0e6;
          replay_record.dvfs_transition_ms +=
            static_cast<double>(transition.transition_ended_at_ns - transition.transition_started_at_ns) / 1.0e6;
        }
        replay_record.critical_path_estimate_ms = critical_path_estimate(
          handles,
          region_edges,
          executor.records(),
          executor.clock_transitions(),
          record_begin,
          record_end,
          transition_begin,
          transition_end);
        replay_record.host_control_ms =
          std::max(0.0, replay_record.wall_ms - replay_record.critical_path_estimate_ms);
        accounting.push_back(replay_record);
        ++batch_repetitions;
        const double elapsed_ms = std::chrono::duration<double, std::milli>(steady_clock::now() - start).count();
        if (batch_repetitions >= minimum_replays && (warmup || parsed.verify))
        {
          break;
        }
        if (elapsed_ms >= parsed.energy_window_ms && batch_repetitions >= minimum_replays)
        {
          const auto current_energy = monitor.energy_mj();
          const bool positive = std::all_of(devices.begin(), devices.end(), [&](const int gpu) {
            return current_energy.at(gpu) > energy_before.at(gpu);
          });
          if (positive || elapsed_ms >= parsed.energy_max_window_ms)
          {
            break;
          }
        }
      }
      const auto end = steady_clock::now();
      monitor.stop();
      const auto energy_after = monitor.energy_mj();

      run_measurement measurement;
      measurement.iteration = iteration;
      measurement.warmup = warmup;
      measurement.batch_repetitions = batch_repetitions;
      measurement.makespan_ms =
        std::chrono::duration<double, std::milli>(end - start).count() / batch_repetitions;
      for (const int gpu : devices)
      {
        const bool valid_counter = energy_after.at(gpu) > energy_before.at(gpu);
        const double batch_delta = valid_counter ? static_cast<double>(energy_after.at(gpu) - energy_before.at(gpu)) : 0.0;
        const double delta = valid_counter ? batch_delta / batch_repetitions : std::numeric_limits<double>::quiet_NaN();
        energy_batches << iteration << ',' << warmup << ',' << gpu << ',' << energy_before.at(gpu) << ','
                       << energy_after.at(gpu) << ',' << std::setprecision(17) << batch_delta << ',' << batch_repetitions
                       << ',' << std::chrono::duration<double, std::milli>(end - start).count() << ',';
        if (valid_counter)
        {
          energy_batches << delta;
        }
        energy_batches << ',' << (valid_counter ? "POSITIVE_COUNTER_DELTA" : "UNRESOLVED_COUNTER_DELTA") << '\n';
        measurement.gpu_energy_mj.emplace(gpu, delta);
        measurement.energy_mj += delta;
      }
      measurement.transition_count = executor.clock_transitions().size() - previous_transition_count;
      previous_transition_count = executor.clock_transitions().size();
      measurements.push_back(measurement);
      if (parsed.verify)
      {
        const double error = fixture->verification_error();
        std::ofstream(parsed.results_dir / ("verification_" + std::to_string(iteration) + ".txt"))
          << std::setprecision(17) << "maximum_unit_error=" << error << "\nstatus=PASS\n";
      }
    }
    executor.reset_clocks();
    write_executor_diagnostics(executor, parsed.results_dir, replay_metadata);
    monitor.write(parsed.results_dir / "gpu_telemetry.csv");

    std::ofstream raw(parsed.results_dir / "raw_runs.csv");
    raw << "iteration,warmup,batch_repetitions,makespan_ms,total_gpu_energy_mj,dvfs_transitions";
    for (const int gpu : devices)
    {
      raw << ",gpu" << gpu << "_energy_mj";
    }
    raw << ",wall_start_ns,wall_end_ns,wall_ms,region_gpu_ms_sum,p2p_ms_sum,dvfs_transition_ms,dvfs_wait_ms,"
           "host_control_ms,critical_path_estimate_ms,p2p_copy_count,p2p_bytes,total_region_execution_ms,total_p2p_ms,"
           "total_dvfs_transition_ms,total_host_control_ms\n";
    for (const auto& measurement : measurements)
    {
      raw << measurement.iteration << ',' << measurement.warmup << ',' << measurement.batch_repetitions << ','
          << std::setprecision(17) << measurement.makespan_ms << ',' << measurement.energy_mj << ','
          << measurement.transition_count;
      for (const int gpu : devices)
      {
        raw << ',' << measurement.gpu_energy_mj.at(gpu);
      }
      std::vector<const replay_accounting*> iteration_records;
      for (const auto& record : accounting)
      {
        if (record.iteration == measurement.iteration)
        {
          iteration_records.push_back(&record);
        }
      }
      if (!iteration_records.empty())
      {
        double wall_ms = 0.0;
        double region_gpu_ms_sum = 0.0;
        double p2p_ms_sum = 0.0;
        double dvfs_transition_ms = 0.0;
        double dvfs_wait_ms = 0.0;
        double host_control_ms = 0.0;
        double critical_path_estimate_ms = 0.0;
        std::size_t p2p_copy_count = 0;
        std::size_t p2p_bytes = 0;
        for (const auto* record : iteration_records)
        {
          wall_ms += record->wall_ms;
          region_gpu_ms_sum += record->region_gpu_ms_sum;
          p2p_ms_sum += record->p2p_ms_sum;
          dvfs_transition_ms += record->dvfs_transition_ms;
          dvfs_wait_ms += record->dvfs_wait_ms;
          host_control_ms += record->host_control_ms;
          critical_path_estimate_ms += record->critical_path_estimate_ms;
          p2p_copy_count += record->p2p_copy_count;
          p2p_bytes += record->p2p_bytes;
        }
        const double count = static_cast<double>(iteration_records.size());
        raw << ',' << iteration_records.front()->wall_start_ns << ',' << iteration_records.back()->wall_end_ns
            << ',' << wall_ms / count << ',' << region_gpu_ms_sum / count << ',' << p2p_ms_sum / count << ','
            << dvfs_transition_ms / count << ',' << dvfs_wait_ms / count << ',' << host_control_ms / count << ','
            << critical_path_estimate_ms / count << ',' << p2p_copy_count / iteration_records.size() << ','
            << p2p_bytes / iteration_records.size() << ',' << region_gpu_ms_sum / count << ',' << p2p_ms_sum / count
            << ',' << dvfs_transition_ms / count << ',' << host_control_ms / count;
      }
      raw << '\n';
    }

    std::ofstream replay_output(parsed.results_dir / "replay_accounting.csv");
    replay_output << "replay_id,iteration,warmup,wall_start_ns,wall_end_ns,wall_ms,region_gpu_ms_sum,p2p_ms_sum,"
                     "dvfs_transition_ms,dvfs_wait_ms,host_control_ms,critical_path_estimate_ms,region_count,"
                     "p2p_copy_count,p2p_bytes,dvfs_transition_count,total_region_execution_ms,total_p2p_ms,"
                     "total_dvfs_transition_ms,total_host_control_ms\n";
    for (const auto& record : accounting)
    {
      replay_output << record.replay_id << ',' << record.iteration << ',' << record.warmup << ','
                    << record.wall_start_ns << ',' << record.wall_end_ns << ',' << std::setprecision(17)
                    << record.wall_ms << ',' << record.region_gpu_ms_sum << ',' << record.p2p_ms_sum << ','
                    << record.dvfs_transition_ms << ',' << record.dvfs_wait_ms << ',' << record.host_control_ms
                    << ',' << record.critical_path_estimate_ms << ',' << record.region_count << ','
                    << record.p2p_copy_count << ',' << record.p2p_bytes << ',' << record.dvfs_transition_count << ','
                    << record.region_gpu_ms_sum << ',' << record.p2p_ms_sum << ',' << record.dvfs_transition_ms << ','
                    << record.host_control_ms << '\n';
    }

    std::ofstream summary(parsed.results_dir / "summary.txt");
    summary << "status=PASS\nmode=" << (parsed.verify ? "verification" : "measurement") << '\n';
    summary << "workload=" << to_string(parsed.workload) << "\nconfiguration=" << fixture->configuration() << '\n';
    summary << "transport=" << parsed.transport_name << "\ncomputation_tasks=" << fixture->computation_tasks() << '\n';
    for (const auto& [type, count] : fixture->task_type_counts())
    {
      summary << "task_type_" << type << '=' << count << '\n';
    }
    summary << "computation_regions=" << computation_region_count(plan_rows) << "\nmaterialized_regions="
            << graphs.region_handles << "\nregion_edges=" << region_edges.size() << '\n';
    summary << "actual_peer_copies=" << graphs.peer_copies << "\nactual_peer_copy_bytes=" << graphs.peer_copy_bytes
            << "\nmaterialization_ms=" << std::setprecision(17) << materialization_ms << '\n';
    summary << "warmup_iterations=" << parsed.warmup_iterations << "\nmeasured_iterations=" << parsed.repetitions
            << "\nenergy_batch_repetitions=" << parsed.energy_batch_repetitions << '\n';
    summary << "graph_exec_reused=true\nclocks_reset=" << std::boolalpha << clock_controller->all_clocks_reset() << '\n';
    std::cout << "PLANNED_MIXED_DAG_PASS workload=" << to_string(parsed.workload)
              << " mode=" << (parsed.verify ? "verification" : "measurement")
              << " regions=" << computation_region_count(plan_rows) << " gpus=" << devices.size() << '\n';
    return 0;
  }
  catch (const region_validation::nvml_clock_unavailable& error)
  {
    std::cerr << "PLANNED_MIXED_DAG_SKIP_DVFS: " << error.what() << '\n';
    return 77;
  }
  catch (const std::exception& error)
  {
    // The executor has already unwound and reset modified clocks. Keep the
    // controller alive long enough to expose the actual reset result.
    if (error_clock_controller != nullptr)
    {
      std::ofstream(error_diagnostic_directory / "error_path_clock_reset.txt")
        << "clocks_reset=" << std::boolalpha << error_clock_controller->all_clocks_reset() << '\n';
    }
    std::cerr << "PLANNED_MIXED_DAG_FAIL: " << error.what() << '\n';
    return 1;
  }
}
