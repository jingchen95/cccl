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
#include <cusolverDn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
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

void check_cusolver(const cusolverStatus_t status, const char* const expression)
{
  if (status != CUSOLVER_STATUS_SUCCESS)
  {
    throw std::runtime_error(std::string(expression) + ": cuSOLVER status " + std::to_string(status));
  }
}

void check_nvml(const nvmlReturn_t status, const char* const expression)
{
  if (status != NVML_SUCCESS)
  {
    throw std::runtime_error(std::string(expression) + ": " + nvmlErrorString(status));
  }
}

#define PHASE3B_CUDA_CHECK(call) check_cuda((call), #call)
#define PHASE3B_CUBLAS_CHECK(call) check_cublas((call), #call)
#define PHASE3B_CUSOLVER_CHECK(call) check_cusolver((call), #call)
#define PHASE3B_NVML_CHECK(call) check_nvml((call), #call)

std::uint64_t timestamp_ns()
{
  return static_cast<std::uint64_t>(
    std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

struct options
{
  std::filesystem::path plan_file;
  std::filesystem::path results_dir;
  int tile_size = 1024;
  int tile_count = 4;
  std::size_t warmup_iterations = 1;
  std::size_t repetitions = 5;
  std::size_t energy_batch_repetitions = 1;
  stf::region_peer_copy_mode peer_copy_mode = stf::region_peer_copy_mode::staged;
  std::string transport_name = "STAGED_D2H_H2D";
  bool export_graph_dot = true;
  bool verify = false;
};

options parse_options(const int argc, char** argv)
{
  options result;
  for (int index = 1; index < argc; ++index)
  {
    const std::string argument = argv[index];
    if (argument == "--plan" && index + 1 < argc)
    {
      result.plan_file = argv[++index];
    }
    else if (argument == "--results-dir" && index + 1 < argc)
    {
      result.results_dir = argv[++index];
    }
    else if (argument == "--tile-size" && index + 1 < argc)
    {
      result.tile_size = std::stoi(argv[++index]);
    }
    else if (argument == "--ntiles" && index + 1 < argc)
    {
      result.tile_count = std::stoi(argv[++index]);
    }
    else if (argument == "--transport" && index + 1 < argc)
    {
      const std::string transport = argv[++index];
      if (transport == "direct")
      {
        result.peer_copy_mode = stf::region_peer_copy_mode::direct;
        result.transport_name = "DIRECT_P2P";
      }
      else if (transport != "staged")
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
    else if (argument == "--verify")
    {
      result.verify = true;
    }
    else if (argument == "--skip-graph-dot")
    {
      result.export_graph_dot = false;
    }
    else
    {
      throw std::invalid_argument("unknown or incomplete argument: " + argument);
    }
  }
  if (result.plan_file.empty() || result.results_dir.empty())
  {
    throw std::invalid_argument("--plan and --results-dir are required");
  }
  if (result.tile_size <= 0 || result.tile_count <= 0 || result.repetitions == 0
      || result.energy_batch_repetitions == 0)
  {
    throw std::invalid_argument("tile size, tile count, and repetition count must be positive");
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
    const std::vector<std::string> fields = split_csv(line);
    if (fields.size() != 5)
    {
      throw std::runtime_error("plan row must contain five CSV fields: " + line);
    }
    plan_row row;
    row.task   = std::stoul(fields[0]);
    row.symbol = fields[1];
    row.region = std::stoul(fields[2]);
    row.gpu    = std::stoi(fields[3]);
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
    if (dag.nodes().size() < rows_.size())
    {
      throw std::invalid_argument("plan contains more tasks than the retained logical DAG");
    }
    if (!verification_ && dag.nodes().size() != rows_.size())
    {
      throw std::invalid_argument("measured retained DAG must contain exactly the planned computation tasks");
    }

    stf::region_plan result(dag.nodes().size());
    std::map<stf::region_id, std::pair<int, std::optional<unsigned int>>> region_properties;
    for (const plan_row& row : rows_)
    {
      if (dag.node(row.task).symbol != row.symbol)
      {
        throw std::invalid_argument(
          "plan symbol mismatch for task " + std::to_string(row.task) + ": expected " + dag.node(row.task).symbol
          + ", got " + row.symbol);
      }
      result.assign(row.task, row.region);
      const auto [found, inserted] = region_properties.emplace(row.region, std::pair{row.gpu, row.frequency_mhz});
      if (!inserted && found->second != std::pair{row.gpu, row.frequency_mhz})
      {
        throw std::invalid_argument("one region has inconsistent GPU/frequency rows");
      }
    }
    for (const auto& [region, properties] : region_properties)
    {
      result.place(region, stf::exec_place::device(properties.first));
      if (properties.second.has_value())
      {
        result.target_core_clock_mhz(region, *properties.second);
      }
    }

    if (verification_)
    {
      for (stf::logical_task_id task = rows_.size(); task < dag.nodes().size(); ++task)
      {
        if (dag.node(task).symbol == "VERIFY_PEER_PROBE_A00")
        {
          result.assign(task, result.region_of(1));
          continue;
        }
        if (dag.node(task).symbol.rfind("VERIFY_COPYOUT_", 0) != 0)
        {
          throw std::invalid_argument("unexpected non-compute task in verification DAG");
        }
        if (dag.node(task).predecessors.size() != 1)
        {
          throw std::invalid_argument("verification copyout must have exactly one last-writer predecessor");
        }
        result.assign(task, result.region_of(dag.node(task).predecessors.front()));
      }
    }
    return result;
  }

private:
  std::vector<plan_row> rows_;
  bool verification_;
};

class library_handles
{
public:
  void initialize(const std::set<int>& devices)
  {
    for (const int device : devices)
    {
      PHASE3B_CUDA_CHECK(cudaSetDevice(device));
      cublasHandle_t cublas = nullptr;
      cusolverDnHandle_t cusolver = nullptr;
      PHASE3B_CUBLAS_CHECK(cublasCreate(&cublas));
      PHASE3B_CUSOLVER_CHECK(cusolverDnCreate(&cusolver));
      cublas_.emplace(device, cublas);
      cusolver_.emplace(device, cusolver);
    }
    PHASE3B_CUDA_CHECK(cudaSetDevice(0));
  }

  ~library_handles()
  {
    for (const auto& [device, handle] : cusolver_)
    {
      static_cast<void>(cudaSetDevice(device));
      static_cast<void>(cusolverDnDestroy(handle));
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
    PHASE3B_CUDA_CHECK(cudaGetDevice(&device));
    return cublas_.at(device);
  }

  cusolverDnHandle_t cusolver()
  {
    int device = -1;
    PHASE3B_CUDA_CHECK(cudaGetDevice(&device));
    return cusolver_.at(device);
  }

private:
  std::map<int, cublasHandle_t> cublas_;
  std::map<int, cusolverDnHandle_t> cusolver_;
};

class tiled_matrix
{
public:
  tiled_matrix(
    stf::planned_graph_ctx& context,
    const int tile_size,
    const int tile_count,
    const bool retain_factor_copy)
      : context_(context)
      , tile_size_(tile_size)
      , tile_count_(tile_count)
      , matrix_size_(tile_size * tile_count)
      , input_(static_cast<std::size_t>(matrix_size_) * matrix_size_)
      , factor_copy_(retain_factor_copy ? input_.size() : 0)
      , tiles_(static_cast<std::size_t>(tile_count) * tile_count)
  {
    PHASE3B_CUDA_CHECK(cudaHostRegister(input_.data(), input_.size() * sizeof(double), cudaHostRegisterPortable));
    if (!factor_copy_.empty())
    {
      PHASE3B_CUDA_CHECK(
        cudaHostRegister(factor_copy_.data(), factor_copy_.size() * sizeof(double), cudaHostRegisterPortable));
    }
    fill_input();
    for (int column = 0; column < tile_count_; ++column)
    {
      for (int row = column; row < tile_count_; ++row)
      {
        auto& tile = tiles_[tile_index(row, column)];
        tile = context_.logical_data(stf::make_slice(
          input_.data() + tile_index(row, column) * tile_elements(),
          std::tuple{tile_size_, tile_size_},
          tile_size_));
        tile.set_symbol("A_" + std::to_string(row) + "_" + std::to_string(column));
        tile.set_write_back(false);
      }
    }
  }

  ~tiled_matrix()
  {
    if (!factor_copy_.empty())
    {
      static_cast<void>(cudaHostUnregister(factor_copy_.data()));
    }
    static_cast<void>(cudaHostUnregister(input_.data()));
  }

  tiled_matrix(const tiled_matrix&)            = delete;
  tiled_matrix& operator=(const tiled_matrix&) = delete;

  auto& tile(const int row, const int column)
  {
    return tiles_[tile_index(row, column)];
  }

  int tile_size() const noexcept
  {
    return tile_size_;
  }

  int tile_count() const noexcept
  {
    return tile_count_;
  }

  int matrix_size() const noexcept
  {
    return matrix_size_;
  }

  std::size_t tile_elements() const noexcept
  {
    return static_cast<std::size_t>(tile_size_) * tile_size_;
  }

  void fill_input()
  {
    for (int column_tile = 0; column_tile < tile_count_; ++column_tile)
    {
      for (int row_tile = column_tile; row_tile < tile_count_; ++row_tile)
      {
        double* const block = input_.data() + tile_index(row_tile, column_tile) * tile_elements();
        for (int column = 0; column < tile_size_; ++column)
        {
          for (int row = 0; row < tile_size_; ++row)
          {
            const int global_row = row_tile * tile_size_ + row;
            const int global_column = column_tile * tile_size_ + column;
            block[row + column * tile_size_] = original_value(global_row, global_column);
          }
        }
      }
    }
  }

  void clear_factor_copy()
  {
    std::fill(factor_copy_.begin(), factor_copy_.end(), std::nan(""));
  }

  void submit_copyout_tasks()
  {
    for (int column = 0; column < tile_count_; ++column)
    {
      for (int row = column; row < tile_count_; ++row)
      {
        double* const destination =
          factor_copy_.data() + tile_index(row, column) * tile_elements();
        context_.task(stf::exec_place::device(0), tile(row, column).read())
          .set_symbol("VERIFY_COPYOUT_" + std::to_string(row) + "_" + std::to_string(column))
          ->*[destination, bytes = tile_elements() * sizeof(double)](cudaStream_t stream, auto source) {
          PHASE3B_CUDA_CHECK(cudaMemcpyAsync(
            destination, source.data_handle(), bytes, cudaMemcpyDeviceToHost, stream));
        };
      }
    }
  }

  double verify_factor() const
  {
    double maximum_scaled_error = 0.0;
    for (int diagonal = 0; diagonal < matrix_size_; diagonal += std::max(1, matrix_size_ / 64))
    {
      const double value = factor_value(diagonal, diagonal);
      if (!std::isfinite(value) || value <= 0.0)
      {
        throw std::runtime_error(
          "factor has a non-positive or non-finite diagonal at index " + std::to_string(diagonal)
          + ": " + std::to_string(value));
      }
    }

    constexpr int sample_count = 512;
    std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    for (int sample = 0; sample < sample_count; ++sample)
    {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      int row = static_cast<int>((state >> 16) % static_cast<std::uint64_t>(matrix_size_));
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      int column = static_cast<int>((state >> 16) % static_cast<std::uint64_t>(matrix_size_));
      if (row < column)
      {
        std::swap(row, column);
      }
      long double reconstructed = 0.0;
      for (int inner = 0; inner <= column; ++inner)
      {
        reconstructed += static_cast<long double>(factor_value(row, inner)) * factor_value(column, inner);
      }
      const double expected = original_value(row, column);
      const double absolute_error = std::abs(static_cast<double>(reconstructed) - expected);
      const double scale = std::max(1.0, std::abs(expected));
      maximum_scaled_error = std::max(maximum_scaled_error, absolute_error / scale);
    }
    if (!std::isfinite(maximum_scaled_error) || maximum_scaled_error > 1.0e-8)
    {
      throw std::runtime_error(
        "sampled factorization residual is too large: " + std::to_string(maximum_scaled_error));
    }
    return maximum_scaled_error;
  }

private:
  std::size_t tile_index(const int row, const int column) const noexcept
  {
    return static_cast<std::size_t>(row) + static_cast<std::size_t>(tile_count_) * column;
  }

  double original_value(const int row, const int column) const noexcept
  {
    return 1.0 / static_cast<double>(row + column + 1)
         + static_cast<double>(2 * matrix_size_) * static_cast<double>(row == column);
  }

  double factor_value(const int row, const int column) const
  {
    if (row < column)
    {
      return 0.0;
    }
    const int tile_row = row / tile_size_;
    const int tile_column = column / tile_size_;
    const int local_row = row % tile_size_;
    const int local_column = column % tile_size_;
    const double* const block =
      factor_copy_.data() + tile_index(tile_row, tile_column) * tile_elements();
    return block[local_row + local_column * tile_size_];
  }

  stf::planned_graph_ctx& context_;
  int tile_size_;
  int tile_count_;
  int matrix_size_;
  std::vector<double> input_;
  std::vector<double> factor_copy_;
  std::vector<stf::logical_data<stf::slice<double, 2>>> tiles_;
};

void submit_potrf(stf::planned_graph_ctx& context, library_handles& handles, tiled_matrix& matrix, const int diagonal)
{
  auto& tile = matrix.tile(diagonal, diagonal);
  int workspace_elements = 0;
  PHASE3B_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
    handles.cusolver(), CUBLAS_FILL_MODE_LOWER, matrix.tile_size(), nullptr, 0, &workspace_elements));
  auto workspace = context.logical_data<double>(static_cast<std::size_t>(workspace_elements));
  workspace.set_allocator(context.get_default_allocator());
  auto info = context.logical_data(stf::shape_of<stf::slice<int>>(1));
  context.task(tile.rw(), workspace.write(), info.write())
    .set_symbol("POTRF_" + std::to_string(diagonal))
    ->*[&handles](cudaStream_t stream, auto factor, auto work, auto dev_info) {
    cusolverDnHandle_t handle = handles.cusolver();
    PHASE3B_CUSOLVER_CHECK(cusolverDnSetStream(handle, stream));
    PHASE3B_CUSOLVER_CHECK(cusolverDnDpotrf(
      handle,
      CUBLAS_FILL_MODE_LOWER,
      factor.extent(0),
      factor.data_handle(),
      factor.stride(1),
      work.data_handle(),
      work.extent(0),
      dev_info.data_handle()));
  };
}

void submit_trsm(
  stf::planned_graph_ctx& context,
  library_handles& handles,
  tiled_matrix& matrix,
  const int row,
  const int column)
{
  const double alpha = 1.0;
  context.task(matrix.tile(column, column).read(), matrix.tile(row, column).rw())
    .set_symbol("TRSM_" + std::to_string(row) + "_" + std::to_string(column))
    ->*[&handles, alpha](cudaStream_t stream, auto diagonal, auto panel) {
    cublasHandle_t handle = handles.cublas();
    PHASE3B_CUBLAS_CHECK(cublasSetStream(handle, stream));
    constexpr std::size_t maximum_capturable_rows = 2048;
    for (std::size_t row = 0; row < panel.extent(0); row += maximum_capturable_rows)
    {
      const std::size_t row_count = std::min(maximum_capturable_rows, panel.extent(0) - row);
      PHASE3B_CUBLAS_CHECK(cublasDtrsm(
        handle,
        CUBLAS_SIDE_RIGHT,
        CUBLAS_FILL_MODE_LOWER,
        CUBLAS_OP_T,
        CUBLAS_DIAG_NON_UNIT,
        static_cast<int>(row_count),
        panel.extent(1),
        &alpha,
        diagonal.data_handle(),
        diagonal.stride(1),
        panel.data_handle() + row,
        panel.stride(1)));
    }
  };
}

void submit_gemm(
  stf::planned_graph_ctx& context,
  library_handles& handles,
  tiled_matrix& matrix,
  const int row,
  const int column,
  const int panel)
{
  const double alpha = -1.0;
  const double beta = 1.0;
  context.task(matrix.tile(row, panel).read(), matrix.tile(column, panel).read(), matrix.tile(row, column).rw())
    .set_symbol(
      "GEMM_" + std::to_string(row) + "_" + std::to_string(column) + "_" + std::to_string(panel))
    ->*[&handles, alpha, beta](cudaStream_t stream, auto left, auto right, auto trailing) {
    cublasHandle_t handle = handles.cublas();
    PHASE3B_CUBLAS_CHECK(cublasSetStream(handle, stream));
    PHASE3B_CUBLAS_CHECK(cublasDgemm(
      handle,
      CUBLAS_OP_N,
      CUBLAS_OP_T,
      trailing.extent(0),
      trailing.extent(1),
      left.extent(1),
      &alpha,
      left.data_handle(),
      left.stride(1),
      right.data_handle(),
      right.stride(1),
      &beta,
      trailing.data_handle(),
      trailing.stride(1)));
  };
}

void submit_syrk(
  stf::planned_graph_ctx& context,
  library_handles& handles,
  tiled_matrix& matrix,
  const int row,
  const int panel)
{
  const double alpha = -1.0;
  const double beta = 1.0;
  context.task(matrix.tile(row, panel).read(), matrix.tile(row, row).rw())
    .set_symbol("SYRK_" + std::to_string(row) + "_" + std::to_string(panel))
    ->*[&handles, alpha, beta](cudaStream_t stream, auto panel_tile, auto diagonal) {
    cublasHandle_t handle = handles.cublas();
    PHASE3B_CUBLAS_CHECK(cublasSetStream(handle, stream));
    PHASE3B_CUBLAS_CHECK(cublasDsyrk(
      handle,
      CUBLAS_FILL_MODE_LOWER,
      CUBLAS_OP_N,
      diagonal.extent(0),
      panel_tile.extent(1),
      &alpha,
      panel_tile.data_handle(),
      panel_tile.stride(1),
      &beta,
      diagonal.data_handle(),
      diagonal.stride(1)));
  };
}

void submit_cholesky(stf::planned_graph_ctx& context, library_handles& handles, tiled_matrix& matrix)
{
  for (int panel = 0; panel < matrix.tile_count(); ++panel)
  {
    submit_potrf(context, handles, matrix, panel);
    for (int row = panel + 1; row < matrix.tile_count(); ++row)
    {
      submit_trsm(context, handles, matrix, row, panel);
      for (int column = panel + 1; column < row; ++column)
      {
        submit_gemm(context, handles, matrix, row, column, panel);
      }
      submit_syrk(context, handles, matrix, row, panel);
    }
  }
}

std::set<int> plan_devices(const std::vector<plan_row>& rows)
{
  std::set<int> result;
  for (const plan_row& row : rows)
  {
    result.insert(row.gpu);
  }
  return result;
}

class nvml_energy_meter
{
public:
  explicit nvml_energy_meter(const std::set<int>& cuda_devices)
  {
    PHASE3B_NVML_CHECK(nvmlInit_v2());
    initialized_ = true;
    for (const int cuda_device : cuda_devices)
    {
      std::array<char, 32> pci_bus_id{};
      PHASE3B_CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id.data(), pci_bus_id.size(), cuda_device));
      nvmlDevice_t handle = nullptr;
      PHASE3B_NVML_CHECK(nvmlDeviceGetHandleByPciBusId_v2(pci_bus_id.data(), &handle));
      handles_.emplace(cuda_device, handle);
    }
  }

  ~nvml_energy_meter()
  {
    if (initialized_)
    {
      static_cast<void>(nvmlShutdown());
    }
  }

  std::map<int, unsigned long long> sample() const
  {
    std::map<int, unsigned long long> result;
    for (const auto& [cuda_device, handle] : handles_)
    {
      unsigned long long energy_mj = 0;
      PHASE3B_NVML_CHECK(nvmlDeviceGetTotalEnergyConsumption(handle, &energy_mj));
      result.emplace(cuda_device, energy_mj);
    }
    return result;
  }

private:
  std::map<int, nvmlDevice_t> handles_;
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

void write_executor_diagnostics(
  const stf::region_dag_executor& executor,
  const std::filesystem::path& directory)
{
  std::ofstream launches(directory / "region_launches.csv");
  launches << "iteration,region_id,level,predecessor_count,ready_at_ns,launched_at_ns\n";
  for (const auto& record : executor.records())
  {
    launches << record.iteration << ',' << record.region << ',' << record.level << ',' << record.predecessor_count
             << ',' << record.ready_at_ns << ',' << record.launched_at_ns << '\n';
  }
  std::ofstream transitions(directory / "dvfs_transitions.csv");
  transitions << "iteration,region_id,gpu,old_mhz,new_mhz,observed_before_mhz,observed_after_mhz,"
                 "synchronized_regions,start_ns,end_ns\n";
  for (const auto& record : executor.clock_transitions())
  {
    transitions << record.iteration << ',' << record.triggering_region << ',' << record.cuda_device << ',';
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
    transitions << ',' << record.synchronized_region_count << ',' << record.transition_started_at_ns << ','
                << record.transition_ended_at_ns << '\n';
  }
}

struct graph_transfer_summary
{
  std::size_t memcpy_nodes = 0;
  std::size_t inter_gpu_nodes = 0;
  std::size_t inter_gpu_bytes = 0;
  std::size_t deferred_peer_copies = 0;
  std::size_t deferred_peer_copy_bytes = 0;
};

template <typename Function>
void visit_graph_nodes(cudaGraph_t graph, const std::size_t depth, Function&& function)
{
  std::size_t node_count = 0;
  PHASE3B_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));
  std::vector<cudaGraphNode_t> nodes(node_count);
  PHASE3B_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));
  for (std::size_t index = 0; index < nodes.size(); ++index)
  {
    cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
    PHASE3B_CUDA_CHECK(cudaGraphNodeGetType(nodes[index], &type));
    function(nodes[index], type, depth, index);
    if (type == cudaGraphNodeTypeGraph)
    {
      cudaGraph_t child = nullptr;
      PHASE3B_CUDA_CHECK(cudaGraphChildGraphNodeGetGraph(nodes[index], &child));
      visit_graph_nodes(child, depth + 1, function);
    }
  }
}

graph_transfer_summary write_graphs(
  const std::vector<stf::region_execution_handle>& handles,
  const std::filesystem::path& directory,
  const bool export_graph_dot)
{
  std::ofstream output(directory / "region_handles.csv");
  output << "region_id,gpu,graph,executable,resource_owner,target_core_clock_mhz,"
            "deferred_peer_copies,deferred_peer_copy_bytes\n";
  graph_transfer_summary result;
  for (const auto& handle : handles)
  {
    const auto data_place = handle.place().affine_data_place();
    const int gpu = data_place.is_device() ? stf::device_ordinal(data_place) : -1;
    output << handle.id() << ',' << gpu << ',' << reinterpret_cast<std::uintptr_t>(handle.graph()) << ','
           << reinterpret_cast<std::uintptr_t>(handle.executable()) << ','
           << reinterpret_cast<std::uintptr_t>(handle.resource_identity()) << ',';
    if (handle.target_core_clock_mhz().has_value())
    {
      output << *handle.target_core_clock_mhz();
    }
    output << ',' << handle.peer_copy_count() << ',' << handle.peer_copy_bytes() << '\n';
    result.deferred_peer_copies += handle.peer_copy_count();
    result.deferred_peer_copy_bytes += handle.peer_copy_bytes();
    if (export_graph_dot)
    {
      const std::filesystem::path graph_path = directory / ("region_" + std::to_string(handle.id()) + ".dot");
      PHASE3B_CUDA_CHECK(cudaGraphDebugDotPrint(handle.graph(), graph_path.c_str(), cudaGraphDebugDotFlagsVerbose));
    }
  }

  std::unordered_map<void*, int> allocation_devices;
  for (const auto& handle : handles)
  {
    visit_graph_nodes(
      handle.graph(), 0, [&](cudaGraphNode_t node, const cudaGraphNodeType type, std::size_t, std::size_t) {
        if (type == cudaGraphNodeTypeMemAlloc)
        {
          cudaMemAllocNodeParams parameters{};
          PHASE3B_CUDA_CHECK(cudaGraphMemAllocNodeGetParams(node, &parameters));
          allocation_devices.emplace(parameters.dptr, parameters.poolProps.location.id);
        }
      });
  }
  const auto pointer_device = [&](void* pointer) {
    if (const auto found = allocation_devices.find(pointer); found != allocation_devices.end())
    {
      return found->second;
    }
    cudaPointerAttributes attributes{};
    const cudaError_t status = cudaPointerGetAttributes(&attributes, pointer);
    if (status == cudaSuccess && attributes.type == cudaMemoryTypeDevice)
    {
      return attributes.device;
    }
    if (status != cudaSuccess)
    {
      cudaGetLastError();
    }
    return -1;
  };

  std::ofstream transfers(directory / "graph_memcpy_nodes.csv");
  transfers << "region_id,depth,node_index,kind,bytes,source_device,destination_device,inter_gpu\n";
  for (const auto& handle : handles)
  {
    visit_graph_nodes(
      handle.graph(), 0, [&](cudaGraphNode_t node, const cudaGraphNodeType type, const std::size_t depth, const std::size_t index) {
        if (type != cudaGraphNodeTypeMemcpy)
        {
          return;
        }
        cudaMemcpy3DParms parameters{};
        PHASE3B_CUDA_CHECK(cudaGraphMemcpyNodeGetParams(node, &parameters));
        const int source_device = pointer_device(parameters.srcPtr.ptr);
        const int destination_device = pointer_device(parameters.dstPtr.ptr);
        const bool inter_gpu =
          source_device >= 0 && destination_device >= 0 && source_device != destination_device;
        const std::size_t bytes = parameters.extent.width * std::max<std::size_t>(parameters.extent.height, 1)
                                * std::max<std::size_t>(parameters.extent.depth, 1);
        ++result.memcpy_nodes;
        if (inter_gpu)
        {
          ++result.inter_gpu_nodes;
          result.inter_gpu_bytes += bytes;
        }
        transfers << handle.id() << ',' << depth << ',' << index << ',' << static_cast<int>(parameters.kind) << ','
                  << bytes << ',' << source_device << ',' << destination_device << ',' << std::boolalpha
                  << inter_gpu << '\n';
      });
  }
  return result;
}

struct run_measurement
{
  std::size_t iteration = 0;
  bool warmup = false;
  std::size_t batch_repetitions = 1;
  double makespan_ms = 0.0;
  double total_energy_mj = 0.0;
  std::map<int, double> gpu_energy_mj;
  std::size_t transition_count = 0;
};
}

int main(int argc, char** argv)
{
  try
  {
    const options parsed = parse_options(argc, argv);
    std::filesystem::create_directories(parsed.results_dir);
    const std::vector<plan_row> plan_rows = read_plan(parsed.plan_file);
    const std::set<int> devices = plan_devices(plan_rows);

    library_handles libraries;
    libraries.initialize(devices);
    auto planner = std::make_shared<csv_region_planner>(plan_rows, parsed.verify);
    stf::planned_graph_ctx context(
      planner, stf::async_resources_handle(nullptr), parsed.peer_copy_mode);
    tiled_matrix matrix(context, parsed.tile_size, parsed.tile_count, parsed.verify);
    submit_cholesky(context, libraries, matrix);
    if (parsed.verify)
    {
      matrix.clear_factor_copy();
      matrix.submit_copyout_tasks();
    }

    const stf::logical_task_graph& dag = context.logical_graph();
    const std::size_t verification_tasks = parsed.verify
                                           ? static_cast<std::size_t>(parsed.tile_count) * (parsed.tile_count + 1) / 2
                                           : 0;
    const std::size_t expected_tasks = plan_rows.size() + verification_tasks;
    if (dag.nodes().size() != expected_tasks)
    {
      throw std::runtime_error("unexpected retained Cholesky DAG task count");
    }
    const std::array<std::string, 4> prefixes{{"POTRF_", "TRSM_", "SYRK_", "GEMM_"}};
    std::array<std::size_t, 4> counts{};
    for (std::size_t task = 0; task < plan_rows.size(); ++task)
    {
      for (std::size_t type = 0; type < prefixes.size(); ++type)
      {
        counts[type] += dag.node(task).symbol.rfind(prefixes[type], 0) == 0 ? 1 : 0;
      }
    }
    if (counts[0] + counts[1] + counts[2] + counts[3] != plan_rows.size())
    {
      throw std::runtime_error("the retained computation DAG contains an unknown task type");
    }
    write_logical_dag(dag, parsed.results_dir);

    const auto materialization_start = steady_clock::now();
    std::vector<stf::region_execution_handle> handles = context.materialize_regions();
    const auto materialization_end = steady_clock::now();
    const double materialization_ms =
      std::chrono::duration<double, std::milli>(materialization_end - materialization_start).count();
    const auto region_edges = context.region_edges();
    write_region_metadata(context.selected_plan(), context.region_data_dependencies(), parsed.results_dir);
    const graph_transfer_summary graph_transfers =
      write_graphs(handles, parsed.results_dir, parsed.export_graph_dot);

    auto clock_controller = std::make_shared<region_validation::nvml_clock_controller>();
    nvml_energy_meter energy_meter(devices);
    stf::region_dag_executor executor(handles, region_edges, clock_controller);
    std::vector<run_measurement> measurements;
    const std::size_t total_iterations = parsed.warmup_iterations + parsed.repetitions;
    std::size_t previous_transition_count = 0;
    for (std::size_t iteration = 0; iteration < total_iterations; ++iteration)
    {
      matrix.fill_input();
      if (parsed.verify)
      {
        matrix.clear_factor_copy();
      }
      const auto energy_before = energy_meter.sample();
      const auto start = steady_clock::now();
      const bool warmup = iteration < parsed.warmup_iterations;
      const std::size_t batch_repetitions = warmup || parsed.verify ? 1 : parsed.energy_batch_repetitions;
      for (std::size_t replay = 0; replay < batch_repetitions; ++replay)
      {
        executor.execute();
        executor.wait();
      }
      const auto end = steady_clock::now();
      const auto energy_after = energy_meter.sample();

      run_measurement measurement;
      measurement.iteration = iteration;
      measurement.warmup = warmup;
      measurement.batch_repetitions = batch_repetitions;
      measurement.makespan_ms =
        std::chrono::duration<double, std::milli>(end - start).count() / batch_repetitions;
      for (const int device : devices)
      {
        const double delta =
          static_cast<double>(energy_after.at(device) - energy_before.at(device)) / batch_repetitions;
        measurement.gpu_energy_mj.emplace(device, delta);
        measurement.total_energy_mj += delta;
      }
      measurement.transition_count = executor.clock_transitions().size() - previous_transition_count;
      previous_transition_count = executor.clock_transitions().size();
      measurements.push_back(measurement);
      if (parsed.verify)
      {
        const double residual = matrix.verify_factor();
        std::ofstream(parsed.results_dir / ("verification_" + std::to_string(iteration) + ".txt"))
          << std::setprecision(17) << "sampled_scaled_residual=" << residual << "\nstatus=PASS\n";
      }
    }
    executor.reset_clocks();
    write_executor_diagnostics(executor, parsed.results_dir);

    std::ofstream raw(parsed.results_dir / "raw_runs.csv");
    raw << "iteration,warmup,batch_repetitions,makespan_ms,total_gpu_energy_mj,dvfs_transitions";
    for (const int device : devices)
    {
      raw << ",gpu" << device << "_energy_mj";
    }
    raw << '\n';
    for (const run_measurement& measurement : measurements)
    {
      raw << measurement.iteration << ',' << measurement.warmup << ',' << measurement.batch_repetitions << ','
          << std::setprecision(17)
          << measurement.makespan_ms << ',' << measurement.total_energy_mj << ',' << measurement.transition_count;
      for (const int device : devices)
      {
        raw << ',' << measurement.gpu_energy_mj.at(device);
      }
      raw << '\n';
    }

    std::ofstream summary(parsed.results_dir / "summary.txt");
    summary << "status=PASS\n";
    summary << "mode=" << (parsed.verify ? "verification" : "measurement") << '\n';
    summary << "tile_size=" << parsed.tile_size << "\nntiles=" << parsed.tile_count << '\n';
    summary << "transport=" << parsed.transport_name << '\n';
    summary << "computation_tasks=" << plan_rows.size() << '\n';
    summary << "potrf_tasks=" << counts[0] << "\ntrsm_tasks=" << counts[1] << "\nsyrk_tasks=" << counts[2]
            << "\ngemm_tasks=" << counts[3] << '\n';
    summary << "computation_regions=" << computation_region_count(plan_rows) << '\n';
    summary << "materialized_regions=" << handles.size() << '\n';
    summary << "region_edges=" << region_edges.size() << '\n';
    summary << "native_memcpy_nodes=" << graph_transfers.memcpy_nodes << '\n';
    summary << "native_inter_gpu_memcpy_nodes=" << graph_transfers.inter_gpu_nodes << '\n';
    summary << "native_inter_gpu_memcpy_bytes=" << graph_transfers.inter_gpu_bytes << '\n';
    summary << "deferred_peer_copies=" << graph_transfers.deferred_peer_copies << '\n';
    summary << "deferred_peer_copy_bytes=" << graph_transfers.deferred_peer_copy_bytes << '\n';
    summary << "materialization_ms=" << std::setprecision(17) << materialization_ms << '\n';
    summary << "graph_dot_exported=" << std::boolalpha << parsed.export_graph_dot << '\n';
    summary << "warmup_iterations=" << parsed.warmup_iterations << '\n';
    summary << "measured_iterations=" << parsed.repetitions << '\n';
    summary << "energy_batch_repetitions=" << parsed.energy_batch_repetitions << '\n';
    summary << "graph_exec_reused=true\n";
    summary << "clocks_reset=" << std::boolalpha << clock_controller->all_clocks_reset() << '\n';
    std::cout << "PLANNED_CHOLESKY_PASS mode=" << (parsed.verify ? "verification" : "measurement")
              << " tile_size=" << parsed.tile_size << " ntiles=" << parsed.tile_count
              << " transport=" << parsed.transport_name << " regions=" << computation_region_count(plan_rows)
              << '\n';
    return 0;
  }
  catch (const region_validation::nvml_clock_unavailable& error)
  {
    std::cerr << "PLANNED_CHOLESKY_SKIP_DVFS: " << error.what() << '\n';
    return 77;
  }
  catch (const std::exception& error)
  {
    std::cerr << "PLANNED_CHOLESKY_FAIL: " << error.what() << '\n';
    return 1;
  }
}
