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
  // --transport-pairs MODE:S-D[,S-D...]: those (source, destination) pairs use MODE, every other pair --transport
  // (H100 NVL abacus27, 2026-10-30: direct_src inside the NVLink pairs (0,1)/(2,3), staged across)
  struct transport_pair { int src; int dst; stf::region_peer_copy_mode mode; };
  std::vector<transport_pair> transport_pairs;
  std::string transport_pairs_name = "none";
  bool switch_daemon = false; // --switch-mode daemon: clock requests posted from the device stream, applied by a CPU thread
  bool daemon_per_gpu = false; // --switch-mode daemon-pergpu: one NVML thread per GPU, requests held until the replay is enqueued
  bool export_graph_dot = true;
  bool verify = false;
  bool phase_log = false; // --phase-log (E4, 2026-11-20): phases.csv with wall-clock + NVML energy at process-phase edges
  std::string factorization = "cholesky"; // --factorization cholesky|qr (tiled Householder QR: GEQRT, UNMQR, TSQRT, TSMQR)
  std::set<std::string> skip_tasks; // --skip-task SYMBOL[,SYMBOL...]: negative control, the task's body is not run
  bool restore_from_host = false; // --restore host: device-resident input without a pristine replica; the working tiles
                                  // are restored from the pinned host copy (H2D) before each replay, halving the device
                                  // memory of the input (for the large instances, whose windows hold one replay)
  bool input_on_host = false; // --input-host: the historical set-up, input tiles staged from pinned host memory by memcpy
  int inline_capture = -1; // --inline-capture 0|1: tasks captured into the region graph (not child graphs); default 1 for qr
  std::string qr_buffers = "region"; // --qr-buffers region|task. region (2026-10-30): QR workspaces, TSMQR scratches and info
                                     // words are RAW per-GPU buffers (cudaMalloc once, no logical data, no dependencies);
                                     // every task of a region gets its own buffer index (position in the region), so tasks
                                     // of one region never share a buffer, and regions of one GPU are launched in order on
                                     // that GPU's single execution stream (planned_graph_ctx __device_streams_), so they
                                     // never overlap: race-free without any added dependency. Buffers per GPU = the largest
                                     // region on it. task = the historical per-task graph allocations (auto-freed only at
                                     // the region's next launch: a whole replay's buffers live together, ~56 GiB per A100 at
                                     // 12x12 x 4096). The logical-data pool of 2026-10-29 was dropped: CUDASTF orders shared
                                     // data in SUBMISSION order, which closed cycles against the region order.
  std::string publish = "none"; // --publish none|plan|auto: early publish of tasks (plan column `publish`, or every safe task)
                              // nodes inside the first region touching each tile, on every replay; default (since
                              // 2026-10-19): input resident on the GPU that first touches the tile, restored by a
                              // device-to-device copy from a pristine replica before every replay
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
      else if (transport == "direct_src")
      {
        // peer copies on per-pair SOURCE-device streams: no head-of-line blocking across destinations (OAR 2238930)
        result.peer_copy_mode = stf::region_peer_copy_mode::direct_source_stream;
        result.transport_name = "DIRECT_P2P_SRC_STREAM";
      }
      else if (transport == "staged")
      {
        // must reset: the runners pass --transport direct first and a site override later (granite, 2026-10-20)
        result.peer_copy_mode = stf::region_peer_copy_mode::staged;
        result.transport_name = "STAGED_D2H_H2D";
      }
      else
      {
        throw std::invalid_argument("--transport must be direct, direct_src or staged");
      }
    }
    else if (argument == "--transport-pairs" && index + 1 < argc)
    {
      const std::string spec = argv[++index];
      const auto colon = spec.find(':');
      if (colon == std::string::npos)
      {
        throw std::invalid_argument("--transport-pairs expects MODE:S-D[,S-D...]");
      }
      const std::string mode_name = spec.substr(0, colon);
      stf::region_peer_copy_mode mode;
      if (mode_name == "direct") mode = stf::region_peer_copy_mode::direct;
      else if (mode_name == "direct_src") mode = stf::region_peer_copy_mode::direct_source_stream;
      else if (mode_name == "staged") mode = stf::region_peer_copy_mode::staged;
      else throw std::invalid_argument("--transport-pairs mode must be direct, direct_src or staged");
      result.transport_pairs.clear();
      std::string rest = spec.substr(colon + 1);
      for (std::size_t start = 0; start <= rest.size();)
      {
        const std::size_t end = std::min(rest.find(',', start), rest.size());
        const std::string item = rest.substr(start, end - start);
        const auto dash = item.find('-');
        if (dash == std::string::npos) throw std::invalid_argument("--transport-pairs pair must be S-D: " + item);
        result.transport_pairs.push_back({std::stoi(item.substr(0, dash)), std::stoi(item.substr(dash + 1)), mode});
        start = end + 1;
      }
      result.transport_pairs_name = spec;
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
    else if (argument == "--switch-mode" && index + 1 < argc)
    {
      const std::string mode = argv[++index];
      if (mode == "daemon") result.switch_daemon = true;
      else if (mode == "daemon-pergpu") { result.switch_daemon = true; result.daemon_per_gpu = true; }
      else if (mode == "drain") result.switch_daemon = false;
      else throw std::runtime_error("--switch-mode drain|daemon|daemon-pergpu");
    }
    else if (argument == "--verify")
    {
      result.verify = true;
    }
    else if (argument == "--factorization" && index + 1 < argc)
    {
      result.factorization = argv[++index];
      if (result.factorization != "cholesky" && result.factorization != "qr")
      {
        throw std::invalid_argument("--factorization cholesky|qr");
      }
    }
    else if (argument == "--input-host")
    {
      result.input_on_host = true;
    }
    else if (argument == "--inline-capture" && index + 1 < argc)
    {
      result.inline_capture = std::stoi(argv[++index]);
    }
    else if (argument == "--publish" && index + 1 < argc)
    {
      result.publish = argv[++index];
      if (result.publish != "none" && result.publish != "plan" && result.publish != "auto")
      {
        throw std::invalid_argument("--publish none|plan|auto");
      }
    }
    else if (argument == "--qr-buffers" && index + 1 < argc)
    {
      result.qr_buffers = argv[++index];
      if (result.qr_buffers != "region" && result.qr_buffers != "task") throw std::invalid_argument("--qr-buffers region|task");
    }
    else if (argument == "--restore" && index + 1 < argc)
    {
      const std::string mode = argv[++index];
      if (mode == "host") result.restore_from_host = true;
      else if (mode == "device") result.restore_from_host = false;
      else throw std::invalid_argument("--restore host|device");
    }
    else if (argument == "--skip-task" && index + 1 < argc)
    {
      std::istringstream list(argv[++index]);
      for (std::string symbol; std::getline(list, symbol, ',');)
      {
        if (!symbol.empty()) result.skip_tasks.insert(symbol);
      }
    }
    else if (argument == "--skip-graph-dot")
    {
      result.export_graph_dot = false;
    }
    else if (argument == "--phase-log")
    {
      result.phase_log = true;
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
  bool publish = false; // optional sixth column: an event is recorded right after this task inside its region graph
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
  bool has_publish = false;
  if (line == "task_id,symbol,region_id,gpu,frequency_mhz,publish")
  {
    has_publish = true;
  }
  else if (line != "task_id,symbol,region_id,gpu,frequency_mhz")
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
    if (fields.size() != (has_publish ? 6u : 5u))
    {
      throw std::runtime_error("plan row must contain five CSV fields (six with a publish column): " + line);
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
    if (has_publish)
    {
      row.publish = fields[5] == "1" || fields[5] == "true";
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
  //! tile_home: for every lower tile (row, column) the device that first touches it (empty = input on the host).
  tiled_matrix(
    stf::planned_graph_ctx& context,
    const int tile_size,
    const int tile_count,
    const bool retain_factor_copy,
    const std::map<std::pair<int, int>, int>& tile_home = {},
    const bool pristine_on_device = true,
    const bool full = false)
      : context_(context)
      , full_(full)
      , tile_size_(tile_size)
      , tile_count_(tile_count)
      , matrix_size_(tile_size * tile_count)
      , input_(static_cast<std::size_t>(matrix_size_) * matrix_size_)
      , factor_copy_(retain_factor_copy ? input_.size() : 0)
      , tiles_(static_cast<std::size_t>(tile_count) * tile_count)
      , device_resident_(!tile_home.empty())
  {
    PHASE3B_CUDA_CHECK(cudaHostRegister(input_.data(), input_.size() * sizeof(double), cudaHostRegisterPortable));
    if (!factor_copy_.empty())
    {
      PHASE3B_CUDA_CHECK(
        cudaHostRegister(factor_copy_.data(), factor_copy_.size() * sizeof(double), cudaHostRegisterPortable));
    }
    fill_input();
    const std::size_t bytes = tile_elements() * sizeof(double);
    for (int column = 0; column < tile_count_; ++column)
    {
      for (int row = first_row(column); row < tile_count_; ++row)
      {
        auto& tile = tiles_[tile_index(row, column)];
        double* const host_block = input_.data() + tile_index(row, column) * tile_elements();
        if (device_resident_)
        {
          const int home = tile_home.at({row, column});
          PHASE3B_CUDA_CHECK(cudaSetDevice(home));
          double *working = nullptr, *pristine = nullptr;
          PHASE3B_CUDA_CHECK(cudaMalloc(&working, bytes));
          PHASE3B_CUDA_CHECK(cudaMemcpy(working, host_block, bytes, cudaMemcpyHostToDevice));
          if (pristine_on_device)
          {
            PHASE3B_CUDA_CHECK(cudaMalloc(&pristine, bytes));
            PHASE3B_CUDA_CHECK(cudaMemcpy(pristine, working, bytes, cudaMemcpyDeviceToDevice));
          }
          resident_.push_back({home, working, pristine, host_block});
          tile = context_.logical_data(
            stf::make_slice(working, std::tuple{tile_size_, tile_size_}, tile_size_), stf::data_place::device(home));
        }
        else
        {
          tile = context_.logical_data(stf::make_slice(host_block, std::tuple{tile_size_, tile_size_}, tile_size_));
        }
        tile.set_symbol("A_" + std::to_string(row) + "_" + std::to_string(column));
        tile.set_write_back(false);
      }
    }
    if (device_resident_)
    {
      std::set<int> homes;
      for (const auto& r : resident_) homes.insert(r.device);
      for (const int device : homes)
      {
        PHASE3B_CUDA_CHECK(cudaSetDevice(device));
        PHASE3B_CUDA_CHECK(cudaDeviceSynchronize());
      }
    }
  }

  bool device_resident() const noexcept
  {
    return device_resident_;
  }

  //! Device-resident input: restore every working tile from its pristine replica (device-to-device, on each home
  //! device's null stream), and wait. The factorisation is in place, so this precedes every replay. Returns the
  //! wall time of the restore in ms.
  double restore()
  {
    if (!device_resident_)
    {
      fill_input();
      return 0.0;
    }
    const auto start = std::chrono::steady_clock::now();
    const std::size_t bytes = tile_elements() * sizeof(double);
    std::set<int> homes;
    for (const auto& r : resident_)
    {
      PHASE3B_CUDA_CHECK(cudaSetDevice(r.device));
      if (r.pristine != nullptr)
      {
        PHASE3B_CUDA_CHECK(cudaMemcpyAsync(r.working, r.pristine, bytes, cudaMemcpyDeviceToDevice, nullptr));
      }
      else
      {
        PHASE3B_CUDA_CHECK(cudaMemcpyAsync(r.working, r.host, bytes, cudaMemcpyHostToDevice, nullptr));
      }
      homes.insert(r.device);
    }
    for (const int device : homes)
    {
      PHASE3B_CUDA_CHECK(cudaSetDevice(device));
      PHASE3B_CUDA_CHECK(cudaDeviceSynchronize());
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  }

  ~tiled_matrix()
  {
    if (!factor_copy_.empty())
    {
      static_cast<void>(cudaHostUnregister(factor_copy_.data()));
    }
    static_cast<void>(cudaHostUnregister(input_.data()));
    for (const auto& r : resident_)
    {
      static_cast<void>(cudaSetDevice(r.device));
      static_cast<void>(cudaFree(r.working));
      if (r.pristine != nullptr) static_cast<void>(cudaFree(r.pristine));
    }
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

  //! Cholesky stores the lower tiles only; QR stores the full matrix.
  int first_row(const int column) const noexcept
  {
    return full_ ? 0 : column;
  }

  bool full() const noexcept
  {
    return full_;
  }

  void fill_input()
  {
    for (int column_tile = 0; column_tile < tile_count_; ++column_tile)
    {
      for (int row_tile = first_row(column_tile); row_tile < tile_count_; ++row_tile)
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
      for (int row = first_row(column); row < tile_count_; ++row)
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

  struct verification_result
  {
    double sampled_scaled_residual = 0.0; // old metric: max |(L L^T)_ij - A_ij| / max(1, |A_ij|) over the random positions
    double backward_error = 0.0; // max |(L L^T)_ij - A_ij| / sum_m |L_im L_jm| over all checked positions
    double threshold = 0.0; // gamma_{n+1} = (n+1)u / (1 - (n+1)u)
    int worst_row = -1, worst_column = -1;
    std::size_t positions = 0;
    bool diagonal_ok = true;
    bool pass = false;
  };

  //! Factor check. Every diagonal entry must be finite and positive; at 512 pseudo-random lower positions (fixed seed)
  //! plus four per lower tile (top-left, bottom-right, bottom-left, one hashed interior position) the componentwise
  //! backward error |(L L^T)_ij - A_ij| / sum_{m<=j} |L_im L_jm| must not exceed gamma_{n+1}, the classical bound for a
  //! backward-stable Cholesky factorisation (accumulated in long double). The old metric (scale max(1, |A_ij|), random
  //! positions only, threshold 1e-8) is still reported: on this diagonally dominant matrix it misses most omitted
  //! GEMM/SYRK updates (scripts/verifier_sensitivity.py).
  verification_result verify_factor() const
  {
    verification_result result;
    for (int diagonal = 0; diagonal < matrix_size_; ++diagonal)
    {
      const double value = factor_value(diagonal, diagonal);
      if (!std::isfinite(value) || value <= 0.0)
      {
        result.diagonal_ok = false;
        result.worst_row = result.worst_column = diagonal;
        break;
      }
    }
    std::vector<std::pair<int, int>> positions;
    constexpr int sample_count = 512;
    std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    for (int sample = 0; sample < sample_count; ++sample)
    {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      int row = static_cast<int>((state >> 16) % static_cast<std::uint64_t>(matrix_size_));
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      int column = static_cast<int>((state >> 16) % static_cast<std::uint64_t>(matrix_size_));
      positions.emplace_back(std::max(row, column), std::min(row, column));
    }
    for (int r = 0; r < tile_count_; ++r)
    {
      for (int c = 0; c <= r; ++c)
      {
        const long long h = (static_cast<long long>(r) * 7919 + static_cast<long long>(c) * 104729)
                          % (static_cast<long long>(tile_size_) * tile_size_);
        const std::array<std::pair<int, int>, 4> candidates{{
          {r * tile_size_, c * tile_size_},
          {r * tile_size_ + tile_size_ - 1, c * tile_size_ + tile_size_ - 1},
          {r * tile_size_ + tile_size_ - 1, c * tile_size_},
          {r * tile_size_ + static_cast<int>(h / tile_size_), c * tile_size_ + static_cast<int>(h % tile_size_)}}};
        for (const auto& [i, j] : candidates)
        {
          positions.emplace_back(std::max(i, j), std::min(i, j));
        }
      }
    }
    const double u = std::ldexp(1.0, -53);
    const double nu = static_cast<double>(matrix_size_ + 1) * u;
    result.threshold = nu / (1.0 - nu);
    result.positions = positions.size();
    for (std::size_t p = 0; p < positions.size(); ++p)
    {
      const auto [row, column] = positions[p];
      long double reconstructed = 0.0L, magnitude = 0.0L;
      for (int inner = 0; inner <= column; ++inner)
      {
        const long double product = static_cast<long double>(factor_value(row, inner)) * factor_value(column, inner);
        reconstructed += product;
        magnitude += product < 0 ? -product : product;
      }
      const double expected = original_value(row, column);
      const double absolute_error = std::abs(static_cast<double>(reconstructed - static_cast<long double>(expected)));
      if (p < static_cast<std::size_t>(sample_count))
      {
        result.sampled_scaled_residual =
          std::max(result.sampled_scaled_residual, absolute_error / std::max(1.0, std::abs(expected)));
      }
      const double backward = magnitude > 0 ? absolute_error / static_cast<double>(magnitude) : INFINITY;
      if (!(backward <= result.backward_error)) // also catches NaN
      {
        result.backward_error = std::isfinite(backward) ? backward : INFINITY;
        if (result.diagonal_ok)
        {
          result.worst_row = row;
          result.worst_column = column;
        }
      }
    }
    result.pass = result.diagonal_ok && result.backward_error <= result.threshold;
    return result;
  }

  //! QR check (R in the upper triangle of the tile matrix): R^T R must equal A^T A, which is known analytically.
  //! Positions: 512 pseudo-random (p, q) (fixed seed) plus four per tile; componentwise error |(R^T R - A^T A)_pq| /
  //! sum_m |R_mp R_mq|, accumulated in long double, against 4 gamma_{N+1} (the product squares the factorisation's
  //! backward error; the bound is provisional until the GPU negative controls fix it). All R diagonals finite.
  verification_result verify_qr() const
  {
    verification_result result;
    for (int d = 0; d < matrix_size_; ++d)
    {
      if (!std::isfinite(factor_value(d, d)))
      {
        result.diagonal_ok = false;
        result.worst_row = result.worst_column = d;
        break;
      }
    }
    std::vector<std::pair<int, int>> positions;
    constexpr int sample_count = 512;
    std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    for (int sample = 0; sample < sample_count; ++sample)
    {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      const int p = static_cast<int>((state >> 16) % static_cast<std::uint64_t>(matrix_size_));
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      const int q = static_cast<int>((state >> 16) % static_cast<std::uint64_t>(matrix_size_));
      positions.emplace_back(p, q);
    }
    for (int r = 0; r < tile_count_; ++r)
    {
      for (int c = 0; c < tile_count_; ++c)
      {
        const long long h = (static_cast<long long>(r) * 7919 + static_cast<long long>(c) * 104729)
                          % (static_cast<long long>(tile_size_) * tile_size_);
        positions.emplace_back(r * tile_size_, c * tile_size_);
        positions.emplace_back(r * tile_size_ + tile_size_ - 1, c * tile_size_ + tile_size_ - 1);
        positions.emplace_back(r * tile_size_ + static_cast<int>(h / tile_size_), c * tile_size_ + static_cast<int>(h % tile_size_));
      }
    }
    const double u = std::ldexp(1.0, -53);
    const double nu = static_cast<double>(matrix_size_ + 1) * u;
    result.threshold = 4.0 * nu / (1.0 - nu);
    result.positions = positions.size();
    for (const auto& [p, q] : positions)
    {
      long double rr = 0.0L, magnitude = 0.0L, aa = 0.0L;
      const int top = std::min(p, q);
      for (int m = 0; m <= top; ++m)
      {
        const long double product = static_cast<long double>(factor_value(m, p)) * factor_value(m, q);
        rr += product;
        magnitude += product < 0 ? -product : product;
      }
      for (int m = 0; m < matrix_size_; ++m)
      {
        aa += static_cast<long double>(original_value(m, p)) * original_value(m, q);
      }
      const double absolute_error = std::abs(static_cast<double>(rr - aa));
      const double backward = magnitude > 0 ? absolute_error / static_cast<double>(magnitude) : INFINITY;
      if (!(backward <= result.backward_error))
      {
        result.backward_error = std::isfinite(backward) ? backward : INFINITY;
        if (result.diagonal_ok)
        {
          result.worst_row = p;
          result.worst_column = q;
        }
      }
    }
    result.pass = result.diagonal_ok && result.backward_error <= result.threshold;
    return result;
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
    if (row < column && !full_)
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
  struct resident_tile
  {
    int device;
    double* working;
    double* pristine; // nullptr with --restore host
    const double* host; // the pinned input block
  };
  std::vector<resident_tile> resident_;
  bool device_resident_ = false;
  bool full_ = false;
  std::vector<double> input_;
  std::vector<double> factor_copy_;
  std::vector<stf::logical_data<stf::slice<double, 2>>> tiles_;
};

//! Rows per cublasDtrsm call inside a task. cuBLAS 12.9 on the A100 allocates temporary memory (stream-ordered
//! alloc/free nodes) when it captures a 2048-row TRSM, and a captured graph with memory nodes cannot be a child graph
//! (cudaErrorNotSupported in planned_graph_ctx); rows of a right-side TRSM are independent, so the panel is solved in
//! row chunks. choose_trsm_rows() picks the largest of 2048, 1024, 512 rows whose capture has no memory node.
std::size_t trsm_capturable_rows = 2048;

std::size_t choose_trsm_rows(const int tile)
{
  PHASE3B_CUDA_CHECK(cudaSetDevice(0));
  const std::size_t n = static_cast<std::size_t>(tile) * tile;
  double *diagonal = nullptr, *panel = nullptr;
  PHASE3B_CUDA_CHECK(cudaMalloc(&diagonal, n * sizeof(double)));
  PHASE3B_CUDA_CHECK(cudaMalloc(&panel, n * sizeof(double)));
  cublasHandle_t handle = nullptr;
  PHASE3B_CUBLAS_CHECK(cublasCreate(&handle));
  cudaStream_t stream = nullptr;
  PHASE3B_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  PHASE3B_CUBLAS_CHECK(cublasSetStream(handle, stream));
  const double alpha = 1.0;
  std::size_t chosen = 0;
  for (const std::size_t rows : {std::size_t{2048}, std::size_t{1024}, std::size_t{512}})
  {
    const std::size_t r = std::min<std::size_t>(rows, static_cast<std::size_t>(tile));
    PHASE3B_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    PHASE3B_CUBLAS_CHECK(cublasDtrsm(handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                                     static_cast<int>(r), tile, &alpha, diagonal, tile, panel, tile));
    cudaGraph_t graph = nullptr;
    PHASE3B_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    std::size_t count = 0;
    PHASE3B_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    PHASE3B_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count));
    bool memory_node = false;
    for (cudaGraphNode_t node : nodes)
    {
      cudaGraphNodeType type;
      PHASE3B_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
      memory_node |= type == cudaGraphNodeTypeMemAlloc || type == cudaGraphNodeTypeMemFree;
    }
    PHASE3B_CUDA_CHECK(cudaGraphDestroy(graph));
    if (!memory_node)
    {
      chosen = r;
      break;
    }
  }
  cublasDestroy(handle);
  cudaStreamDestroy(stream);
  cudaFree(diagonal);
  cudaFree(panel);
  if (chosen == 0)
  {
    throw std::runtime_error("every probed TRSM chunk size captures memory nodes; the task graph cannot be a child graph");
  }
  return chosen;
}

//! Negative controls (--skip-task): symbols whose task body is replaced by an empty kernel; the task keeps its
//! dependencies and data accesses, so the factorisation runs as planned with one update lost.
std::set<std::string> skipped_task_symbols;

__global__ void skipped_task_kernel() {}

void submit_potrf(stf::planned_graph_ctx& context, library_handles& handles, tiled_matrix& matrix, const int diagonal)
{
  auto& tile = matrix.tile(diagonal, diagonal);
  int workspace_elements = 0;
  PHASE3B_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
    handles.cusolver(), CUBLAS_FILL_MODE_LOWER, matrix.tile_size(), nullptr, 0, &workspace_elements));
  auto workspace = context.logical_data<double>(static_cast<std::size_t>(workspace_elements));
  workspace.set_allocator(context.get_default_allocator());
  auto info = context.logical_data(stf::shape_of<stf::slice<int>>(1));
  const std::string symbol = "POTRF_" + std::to_string(diagonal);
  const bool skip = skipped_task_symbols.count(symbol) > 0;
  context.task(tile.rw(), workspace.write(), info.write())
    .set_symbol(symbol)
    ->*[&handles, skip](cudaStream_t stream, auto factor, auto work, auto dev_info) {
    if (skip)
    {
      skipped_task_kernel<<<1, 1, 0, stream>>>();
      return;
    }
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
  const std::string symbol = "TRSM_" + std::to_string(row) + "_" + std::to_string(column);
  const bool skip = skipped_task_symbols.count(symbol) > 0;
  context.task(matrix.tile(column, column).read(), matrix.tile(row, column).rw())
    .set_symbol(symbol)
    ->*[&handles, alpha, skip](cudaStream_t stream, auto diagonal, auto panel) {
    if (skip)
    {
      skipped_task_kernel<<<1, 1, 0, stream>>>();
      return;
    }
    cublasHandle_t handle = handles.cublas();
    PHASE3B_CUBLAS_CHECK(cublasSetStream(handle, stream));
    const std::size_t maximum_capturable_rows = trsm_capturable_rows;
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
  const std::string symbol = "GEMM_" + std::to_string(row) + "_" + std::to_string(column) + "_" + std::to_string(panel);
  const bool skip = skipped_task_symbols.count(symbol) > 0;
  context.task(matrix.tile(row, panel).read(), matrix.tile(column, panel).read(), matrix.tile(row, column).rw())
    .set_symbol(symbol)
    ->*[&handles, alpha, beta, skip](cudaStream_t stream, auto left, auto right, auto trailing) {
    if (skip)
    {
      skipped_task_kernel<<<1, 1, 0, stream>>>();
      return;
    }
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
  const std::string symbol = "SYRK_" + std::to_string(row) + "_" + std::to_string(panel);
  const bool skip = skipped_task_symbols.count(symbol) > 0;
  context.task(matrix.tile(row, panel).read(), matrix.tile(row, row).rw())
    .set_symbol(symbol)
    ->*[&handles, alpha, beta, skip](cudaStream_t stream, auto panel_tile, auto diagonal) {
    if (skip)
    {
      skipped_task_kernel<<<1, 1, 0, stream>>>();
      return;
    }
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

// ---------------------------------------------------------------------------------------------------------------
// Tiled Householder QR (right-looking, flat reduction tree): GEQRT_k factors the diagonal tile, UNMQR_j_k applies it
// to row k, TSQRT_i_k factors the stacked [R_kk; A_ik] (the triangular-pentagonal kernels of LAPACK are not in
// cuSOLVER, so this is a plain geqrf of a 2n x n block, whose reflectors V_ik (2n x n) and tau_ik are kept), and
// TSMQR_i_j_k applies V_ik to the stacked [A_kj; A_ij] through a per-task 2n x n scratch (two tile copies in, two
// out, under 2% of the ormqr at 4096). The symbols put the panel index last so that the planner's phase tag works.

__global__ void zero_strict_lower(double* const s, const int lds, const int n)
{
  const int c = blockIdx.y * blockDim.y + threadIdx.y;
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < n && c < n && r > c) s[r + static_cast<std::size_t>(c) * lds] = 0.0;
}

__global__ void copy_upper(const double* const src, const int lds, double* const dst, const int ldd, const int n)
{
  const int c = blockIdx.y * blockDim.y + threadIdx.y;
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < n && c < n && r <= c) dst[r + static_cast<std::size_t>(c) * ldd] = src[r + static_cast<std::size_t>(c) * lds];
}

struct qr_state
{
  int n = 0;
  int lwork_geqrt = 0, lwork_tsqrt = 0, lwork_unmqr = 0, lwork_tsmqr = 0;
  std::map<std::pair<int, int>, stf::logical_data<stf::slice<double, 2>>> v; // (i, k) -> 2n x n reflectors
  std::map<std::pair<int, int>, stf::logical_data<stf::slice<double>>> tau; // (k, k) of GEQRT_k, (i, k) of TSQRT_i_k
  // --qr-buffers region: raw per-GPU buffers indexed by the task's position inside its region (see options::qr_buffers)
  bool region_buffers = false;
  int lwork_max       = 0;
  std::map<int, std::vector<double*>> raw_work, raw_scratch; // gpu -> buffers (lwork_max doubles / 2n x n doubles)
  std::map<int, std::vector<int*>> raw_info;                 // gpu -> info words
  std::map<std::string, std::tuple<int, std::size_t, std::size_t>> buffer_of_symbol; // symbol -> (gpu, work/info index, scratch index)
  std::map<int, std::size_t> buffers_per_gpu, scratches_per_gpu;
  std::vector<std::pair<int, void*>> owned; // for cudaFree at the end
};

qr_state make_qr_state(stf::planned_graph_ctx& context, library_handles& handles, tiled_matrix& matrix,
                       const std::vector<plan_row>& rows, const std::set<int>& devices, const bool region_buffers)
{
  qr_state q;
  q.n = matrix.tile_size();
  q.region_buffers = region_buffers;
  if (region_buffers)
  {
    // buffer index = position of the task inside its region (task id order), scratch index = position among the
    // region's TSMQR tasks; the per-GPU buffer count is the largest region of that GPU
    std::map<stf::region_id, std::pair<std::size_t, std::size_t>> next;
    std::map<stf::region_id, int> gpu_of_region;
    for (const plan_row& row : rows) // rows are in task id order
    {
      gpu_of_region[row.region] = row.gpu;
      auto& counters = next[row.region];
      const std::size_t wi = counters.first++;
      std::size_t si = 0;
      if (row.symbol.rfind("TSMQR_", 0) == 0) si = counters.second++;
      q.buffer_of_symbol[row.symbol] = {row.gpu, wi, si};
    }
    for (const auto& [region, counters] : next)
    {
      const int g = gpu_of_region.at(region);
      q.buffers_per_gpu[g]   = std::max(q.buffers_per_gpu[g], counters.first);
      q.scratches_per_gpu[g] = std::max(q.scratches_per_gpu[g], counters.second);
    }
  }
  const int n = q.n;
  PHASE3B_CUDA_CHECK(cudaSetDevice(0));
  cusolverDnHandle_t h = handles.cusolver();
  // the workspace queries are made with real device buffers: with null pointers cusolverDnDormqr_bufferSize returned a
  // size for which ormqr then allocated internally inside the capture (26 mem alloc nodes -> the task could not be a
  // child graph node, Minerva 278216); the capture probe with real pointers had no such nodes
  double *qa = nullptr, *qtall = nullptr, *qtau = nullptr, *qc = nullptr, *qctall = nullptr;
  const std::size_t nn = static_cast<std::size_t>(n) * n;
  PHASE3B_CUDA_CHECK(cudaMalloc(&qa, nn * sizeof(double)));
  PHASE3B_CUDA_CHECK(cudaMalloc(&qtall, 2 * nn * sizeof(double)));
  PHASE3B_CUDA_CHECK(cudaMalloc(&qtau, static_cast<std::size_t>(n) * sizeof(double)));
  PHASE3B_CUDA_CHECK(cudaMalloc(&qc, nn * sizeof(double)));
  PHASE3B_CUDA_CHECK(cudaMalloc(&qctall, 2 * nn * sizeof(double)));
  PHASE3B_CUSOLVER_CHECK(cusolverDnDgeqrf_bufferSize(h, n, n, qa, n, &q.lwork_geqrt));
  PHASE3B_CUSOLVER_CHECK(cusolverDnDgeqrf_bufferSize(h, 2 * n, n, qtall, 2 * n, &q.lwork_tsqrt));
  PHASE3B_CUSOLVER_CHECK(cusolverDnDormqr_bufferSize(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, n, n, n, qa, n, qtau, qc, n, &q.lwork_unmqr));
  PHASE3B_CUSOLVER_CHECK(cusolverDnDormqr_bufferSize(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, 2 * n, n, n, qtall, 2 * n, qtau, qctall, 2 * n, &q.lwork_tsmqr));
  std::cout << "PLANNED_CHOLESKY_QR_LWORK geqrt=" << q.lwork_geqrt << " tsqrt=" << q.lwork_tsqrt << " unmqr=" << q.lwork_unmqr
            << " tsmqr=" << q.lwork_tsmqr << '\n';
  // (2026-10-20: handing every call the largest workspace did not remove ormqr's internal allocations under capture,
  // Minerva 278219, and cost several GB on the 40 GB A100, OAR 2235713 OOM; per-call sizes again, internal allocations
  // are handled by inline task capture)
  PHASE3B_CUDA_CHECK(cudaFree(qa)); PHASE3B_CUDA_CHECK(cudaFree(qtall)); PHASE3B_CUDA_CHECK(cudaFree(qtau));
  PHASE3B_CUDA_CHECK(cudaFree(qc)); PHASE3B_CUDA_CHECK(cudaFree(qctall));
  q.lwork_max = std::max({q.lwork_geqrt, q.lwork_tsqrt, q.lwork_unmqr, q.lwork_tsmqr, 1});
  if (region_buffers)
  {
    std::size_t total_bytes = 0;
    for (const int g : devices)
    {
      PHASE3B_CUDA_CHECK(cudaSetDevice(g));
      const std::size_t nw = std::max<std::size_t>(q.buffers_per_gpu[g], 1), ns = q.scratches_per_gpu[g];
      for (std::size_t i = 0; i < nw; ++i)
      {
        double* w = nullptr;
        PHASE3B_CUDA_CHECK(cudaMalloc(&w, static_cast<std::size_t>(q.lwork_max) * sizeof(double)));
        q.raw_work[g].push_back(w); q.owned.emplace_back(g, w);
        int* info = nullptr;
        PHASE3B_CUDA_CHECK(cudaMalloc(&info, sizeof(int)));
        q.raw_info[g].push_back(info); q.owned.emplace_back(g, info);
        total_bytes += static_cast<std::size_t>(q.lwork_max) * sizeof(double) + sizeof(int);
      }
      for (std::size_t i = 0; i < ns; ++i)
      {
        double* c = nullptr;
        PHASE3B_CUDA_CHECK(cudaMalloc(&c, 2 * nn * sizeof(double)));
        q.raw_scratch[g].push_back(c); q.owned.emplace_back(g, c);
        total_bytes += 2 * nn * sizeof(double);
      }
      std::cout << "PLANNED_CHOLESKY_QR_BUFFERS gpu=" << g << " work=" << nw << " scratch=" << ns << '\n';
    }
    std::cout << "PLANNED_CHOLESKY_QR_BUFFERS mode=region lwork_max=" << q.lwork_max << " total_bytes=" << total_bytes << '\n';
    PHASE3B_CUDA_CHECK(cudaSetDevice(0));
  }
  for (int k = 0; k < matrix.tile_count(); ++k)
  {
    // V and tau cross GPUs: no explicit allocator binding, so they are allocated through the context's allocator at
    // materialization time, i.e. the planned executor's persistent cudaMalloc adapter. Bound to the graph allocator (as
    // before 2026-10-20) a consumer GPU's replica was a graph allocation of the not-yet-launched consumer graph, and the
    // deferred peer copy into it failed (cudaErrorInvalidValue, dst cudaMemoryTypeUnregistered; A100 2235786, L40S 278270).
    // Task-private workspaces and scratch keep the graph allocator (freed inside the graph; avoids the 40 GB OOM).
    auto t = context.logical_data(stf::shape_of<stf::slice<double>>(static_cast<std::size_t>(n)));
    t.set_symbol("tau_" + std::to_string(k) + "_" + std::to_string(k));
    q.tau.emplace(std::make_pair(k, k), std::move(t));
    for (int i = k + 1; i < matrix.tile_count(); ++i)
    {
      auto v = context.logical_data(stf::shape_of<stf::slice<double, 2>>(static_cast<std::size_t>(2 * n), static_cast<std::size_t>(n)));
      v.set_symbol("V_" + std::to_string(i) + "_" + std::to_string(k));
      q.v.emplace(std::make_pair(i, k), std::move(v));
      auto ti = context.logical_data(stf::shape_of<stf::slice<double>>(static_cast<std::size_t>(n)));
      ti.set_symbol("tau_" + std::to_string(i) + "_" + std::to_string(k));
      q.tau.emplace(std::make_pair(i, k), std::move(ti));
    }
  }
  return q;
}

template <typename Context>
auto make_workspace(Context& context, const int elements)
{
  auto w = context.template logical_data<double>(static_cast<std::size_t>(std::max(elements, 1)));
  w.set_allocator(context.get_default_allocator());
  return w;
}

//! Raw buffers of a QR task under --qr-buffers region: (workspace, info, scratch or nullptr) of its GPU and region position.
struct qr_raw
{
  double* work = nullptr;
  int* info    = nullptr;
  double* scratch = nullptr;
};
qr_raw qr_buffers_of(qr_state& q, const std::string& symbol)
{
  qr_raw r;
  if (!q.region_buffers) return r;
  const auto& [g, wi, si] = q.buffer_of_symbol.at(symbol);
  r.work = q.raw_work.at(g).at(wi);
  r.info = q.raw_info.at(g).at(wi);
  if (symbol.rfind("TSMQR_", 0) == 0) r.scratch = q.raw_scratch.at(g).at(si);
  return r;
}

int qr_lwork(const qr_state& q, const int per_call)
{
  return q.region_buffers ? q.lwork_max : per_call;
}

void submit_geqrt(stf::planned_graph_ctx& context, library_handles& handles, tiled_matrix& matrix, qr_state& q, const int k)
{
  const std::string symbol = "GEQRT_" + std::to_string(k);
  const bool skip = skipped_task_symbols.count(symbol) > 0;
  const int lwork = qr_lwork(q, q.lwork_geqrt);
  if (q.region_buffers)
  {
    const qr_raw raw = qr_buffers_of(q, symbol);
    context.task(matrix.tile(k, k).rw(), q.tau.at({k, k}).write()).set_symbol(symbol)->*[&handles, skip, lwork, raw](cudaStream_t stream, auto a, auto tau) {
      if (skip) { skipped_task_kernel<<<1, 1, 0, stream>>>(); return; }
      cusolverDnHandle_t handle = handles.cusolver();
      PHASE3B_CUSOLVER_CHECK(cusolverDnSetStream(handle, stream));
      PHASE3B_CUSOLVER_CHECK(cusolverDnDgeqrf(handle, a.extent(0), a.extent(1), a.data_handle(), a.stride(1), tau.data_handle(), raw.work, lwork, raw.info));
    };
    return;
  }
  auto work = make_workspace(context, q.lwork_geqrt);
  auto info = context.logical_data(stf::shape_of<stf::slice<int>>(1));
  context.task(matrix.tile(k, k).rw(), q.tau.at({k, k}).write(), work.write(), info.write())
    .set_symbol(symbol)
    ->*[&handles, skip, lwork](cudaStream_t stream, auto a, auto tau, auto w, auto dev_info) {
    if (skip) { skipped_task_kernel<<<1, 1, 0, stream>>>(); return; }
    cusolverDnHandle_t handle = handles.cusolver();
    PHASE3B_CUSOLVER_CHECK(cusolverDnSetStream(handle, stream));
    PHASE3B_CUSOLVER_CHECK(cusolverDnDgeqrf(handle, a.extent(0), a.extent(1), a.data_handle(), a.stride(1), tau.data_handle(),
                                            w.data_handle(), lwork, dev_info.data_handle()));
  };
}

void submit_unmqr(stf::planned_graph_ctx& context, library_handles& handles, tiled_matrix& matrix, qr_state& q, const int j, const int k)
{
  const std::string symbol = "UNMQR_" + std::to_string(j) + "_" + std::to_string(k);
  const bool skip = skipped_task_symbols.count(symbol) > 0;
  const int lwork = qr_lwork(q, q.lwork_unmqr);
  if (q.region_buffers)
  {
    const qr_raw raw = qr_buffers_of(q, symbol);
    context.task(matrix.tile(k, k).read(), q.tau.at({k, k}).read(), matrix.tile(k, j).rw()).set_symbol(symbol)
      ->*[&handles, skip, lwork, raw](cudaStream_t stream, auto a, auto tau, auto c) {
      if (skip) { skipped_task_kernel<<<1, 1, 0, stream>>>(); return; }
      cusolverDnHandle_t handle = handles.cusolver();
      PHASE3B_CUSOLVER_CHECK(cusolverDnSetStream(handle, stream));
      PHASE3B_CUSOLVER_CHECK(cusolverDnDormqr(handle, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, c.extent(0), c.extent(1), a.extent(1),
                                              a.data_handle(), a.stride(1), tau.data_handle(), c.data_handle(), c.stride(1), raw.work, lwork, raw.info));
    };
    return;
  }
  auto work = make_workspace(context, q.lwork_unmqr);
  auto info = context.logical_data(stf::shape_of<stf::slice<int>>(1));
  context.task(matrix.tile(k, k).read(), q.tau.at({k, k}).read(), matrix.tile(k, j).rw(), work.write(), info.write())
    .set_symbol(symbol)
    ->*[&handles, skip, lwork](cudaStream_t stream, auto a, auto tau, auto c, auto w, auto dev_info) {
    if (skip) { skipped_task_kernel<<<1, 1, 0, stream>>>(); return; }
    cusolverDnHandle_t handle = handles.cusolver();
    PHASE3B_CUSOLVER_CHECK(cusolverDnSetStream(handle, stream));
    PHASE3B_CUSOLVER_CHECK(cusolverDnDormqr(handle, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, c.extent(0), c.extent(1), a.extent(1),
                                            a.data_handle(), a.stride(1), tau.data_handle(), c.data_handle(), c.stride(1),
                                            w.data_handle(), lwork, dev_info.data_handle()));
  };
}

// TSQRT body shared by both buffer modes: S = [R_kk (upper of A_kk, strictly lower zeroed); A_ik] -> geqrf -> R_kk back
template <class A, class V, class TAU>
void tsqrt_body(library_handles& handles, cudaStream_t stream, A& akk, A& aik, V& v, TAU& tau, double* work, const int lwork, int* info)
{
  const int n = static_cast<int>(akk.extent(0));
  const int ldv = static_cast<int>(v.stride(1));
  const std::size_t width = static_cast<std::size_t>(n) * sizeof(double);
  PHASE3B_CUDA_CHECK(cudaMemcpy2DAsync(v.data_handle(), ldv * sizeof(double), akk.data_handle(), akk.stride(1) * sizeof(double), width, n, cudaMemcpyDeviceToDevice, stream));
  PHASE3B_CUDA_CHECK(cudaMemcpy2DAsync(v.data_handle() + n, ldv * sizeof(double), aik.data_handle(), aik.stride(1) * sizeof(double), width, n, cudaMemcpyDeviceToDevice, stream));
  const dim3 block(32, 8), grid((n + 31) / 32, (n + 7) / 8);
  zero_strict_lower<<<grid, block, 0, stream>>>(v.data_handle(), ldv, n);
  cusolverDnHandle_t handle = handles.cusolver();
  PHASE3B_CUSOLVER_CHECK(cusolverDnSetStream(handle, stream));
  PHASE3B_CUSOLVER_CHECK(cusolverDnDgeqrf(handle, 2 * n, n, v.data_handle(), ldv, tau.data_handle(), work, lwork, info));
  // the new R_kk is the upper triangle of the top block; A_kk's strictly lower part (V_kk of GEQRT_k) is kept
  copy_upper<<<grid, block, 0, stream>>>(v.data_handle(), ldv, akk.data_handle(), static_cast<int>(akk.stride(1)), n);
  PHASE3B_CUDA_CHECK(cudaGetLastError());
}

void submit_tsqrt(stf::planned_graph_ctx& context, library_handles& handles, tiled_matrix& matrix, qr_state& q, const int i, const int k)
{
  const std::string symbol = "TSQRT_" + std::to_string(i) + "_" + std::to_string(k);
  const bool skip = skipped_task_symbols.count(symbol) > 0;
  const int lwork = qr_lwork(q, q.lwork_tsqrt);
  if (q.region_buffers)
  {
    const qr_raw raw = qr_buffers_of(q, symbol);
    context.task(matrix.tile(k, k).rw(), matrix.tile(i, k).rw(), q.v.at({i, k}).write(), q.tau.at({i, k}).write()).set_symbol(symbol)
      ->*[&handles, skip, lwork, raw](cudaStream_t stream, auto akk, auto aik, auto v, auto tau) {
      if (skip) { skipped_task_kernel<<<1, 1, 0, stream>>>(); return; }
      tsqrt_body(handles, stream, akk, aik, v, tau, raw.work, lwork, raw.info);
    };
    return;
  }
  auto work = make_workspace(context, q.lwork_tsqrt);
  auto info = context.logical_data(stf::shape_of<stf::slice<int>>(1));
  context.task(matrix.tile(k, k).rw(), matrix.tile(i, k).rw(), q.v.at({i, k}).write(), q.tau.at({i, k}).write(), work.write(), info.write())
    .set_symbol(symbol)
    ->*[&handles, skip, lwork](cudaStream_t stream, auto akk, auto aik, auto v, auto tau, auto w, auto dev_info) {
    if (skip) { skipped_task_kernel<<<1, 1, 0, stream>>>(); return; }
    tsqrt_body(handles, stream, akk, aik, v, tau, w.data_handle(), lwork, dev_info.data_handle());
  };
}

// TSMQR body shared by both buffer modes: C = [A_kj; A_ij] -> ormqr with V_ik -> back
template <class V, class TAU, class A>
void tsmqr_body(library_handles& handles, cudaStream_t stream, V& v, TAU& tau, A& akj, A& aij, double* c, const int ldc, double* work, const int lwork, int* info)
{
  const int n = static_cast<int>(akj.extent(0));
  const std::size_t width = static_cast<std::size_t>(n) * sizeof(double);
  PHASE3B_CUDA_CHECK(cudaMemcpy2DAsync(c, ldc * sizeof(double), akj.data_handle(), akj.stride(1) * sizeof(double), width, n, cudaMemcpyDeviceToDevice, stream));
  PHASE3B_CUDA_CHECK(cudaMemcpy2DAsync(c + n, ldc * sizeof(double), aij.data_handle(), aij.stride(1) * sizeof(double), width, n, cudaMemcpyDeviceToDevice, stream));
  cusolverDnHandle_t handle = handles.cusolver();
  PHASE3B_CUSOLVER_CHECK(cusolverDnSetStream(handle, stream));
  PHASE3B_CUSOLVER_CHECK(cusolverDnDormqr(handle, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, 2 * n, n, n, v.data_handle(), v.stride(1), tau.data_handle(), c, ldc, work, lwork, info));
  PHASE3B_CUDA_CHECK(cudaMemcpy2DAsync(akj.data_handle(), akj.stride(1) * sizeof(double), c, ldc * sizeof(double), width, n, cudaMemcpyDeviceToDevice, stream));
  PHASE3B_CUDA_CHECK(cudaMemcpy2DAsync(aij.data_handle(), aij.stride(1) * sizeof(double), c + n, ldc * sizeof(double), width, n, cudaMemcpyDeviceToDevice, stream));
}

void submit_tsmqr(stf::planned_graph_ctx& context, library_handles& handles, tiled_matrix& matrix, qr_state& q, const int i, const int j, const int k)
{
  const std::string symbol = "TSMQR_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k);
  const bool skip = skipped_task_symbols.count(symbol) > 0;
  const int lwork = qr_lwork(q, q.lwork_tsmqr);
  if (q.region_buffers)
  {
    const qr_raw raw = qr_buffers_of(q, symbol);
    const int ldc = 2 * q.n;
    context.task(q.v.at({i, k}).read(), q.tau.at({i, k}).read(), matrix.tile(k, j).rw(), matrix.tile(i, j).rw()).set_symbol(symbol)
      ->*[&handles, skip, lwork, raw, ldc](cudaStream_t stream, auto v, auto tau, auto akj, auto aij) {
      if (skip) { skipped_task_kernel<<<1, 1, 0, stream>>>(); return; }
      tsmqr_body(handles, stream, v, tau, akj, aij, raw.scratch, ldc, raw.work, lwork, raw.info);
    };
    return;
  }
  auto work    = make_workspace(context, q.lwork_tsmqr);
  auto info    = context.logical_data(stf::shape_of<stf::slice<int>>(1));
  auto scratch = context.logical_data(stf::shape_of<stf::slice<double, 2>>(static_cast<std::size_t>(2 * q.n), static_cast<std::size_t>(q.n)));
  scratch.set_allocator(context.get_default_allocator());
  context.task(q.v.at({i, k}).read(), q.tau.at({i, k}).read(), matrix.tile(k, j).rw(), matrix.tile(i, j).rw(), scratch.write(), work.write(), info.write())
    .set_symbol(symbol)
    ->*[&handles, skip, lwork](cudaStream_t stream, auto v, auto tau, auto akj, auto aij, auto c, auto w, auto dev_info) {
    if (skip) { skipped_task_kernel<<<1, 1, 0, stream>>>(); return; }
    tsmqr_body(handles, stream, v, tau, akj, aij, c.data_handle(), static_cast<int>(c.stride(1)), w.data_handle(), lwork, dev_info.data_handle());
  };
}

void submit_qr(stf::planned_graph_ctx& context, library_handles& handles, tiled_matrix& matrix, qr_state& q)
{
  const int nt = matrix.tile_count();
  for (int k = 0; k < nt; ++k)
  {
    submit_geqrt(context, handles, matrix, q, k);
    for (int j = k + 1; j < nt; ++j) submit_unmqr(context, handles, matrix, q, j, k);
    for (int i = k + 1; i < nt; ++i)
    {
      submit_tsqrt(context, handles, matrix, q, i, k);
      for (int j = k + 1; j < nt; ++j) submit_tsmqr(context, handles, matrix, q, i, j, k);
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

//! E4 phase log (opt-in --phase-log, 2026-11-20). Contiguous phases: every edge is sampled once (system_clock epoch ns and the
//! NVML total-energy counter of every plan GPU) and closes one phase while opening the next, so phases neither overlap nor
//! leave gaps between the first and the last edge. Disabled: no NVML call, no file. The legacy replay window (raw_runs.csv)
//! lies strictly inside the 'window' phase of its iteration (that phase adds the two legacy counter reads at its edges).
class phase_logger
{
public:
  phase_logger(bool enabled, const std::set<int>& devices)
      : enabled_(enabled)
  {
    if (enabled_)
    {
      meter_.emplace(devices);
      last_ = sample();
    }
  }

  void mark(const std::string& phase, long long iteration)
  {
    if (!enabled_)
    {
      return;
    }
    edge next = sample();
    rows_.push_back({phase, iteration, last_, next});
    last_ = std::move(next);
  }

  void write(const std::filesystem::path& directory, const std::set<int>& devices) const
  {
    if (!enabled_)
    {
      return;
    }
    std::ofstream out(directory / "phases.csv");
    out << "phase,iteration,start_wall_ns,end_wall_ns,duration_ms,total_gpu_energy_mj";
    for (const int device : devices)
    {
      out << ",gpu" << device << "_energy_mj";
    }
    out << '\n';
    for (const auto& r : rows_)
    {
      long long total = 0;
      for (const int device : devices)
      {
        total += static_cast<long long>(r.end.energy_mj.at(device) - r.start.energy_mj.at(device));
      }
      out << r.phase << ',' << r.iteration << ',' << r.start.wall_ns << ',' << r.end.wall_ns << ',' << std::setprecision(17)
          << (r.end.wall_ns - r.start.wall_ns) / 1.0e6 << ',' << total;
      for (const int device : devices)
      {
        out << ',' << static_cast<long long>(r.end.energy_mj.at(device) - r.start.energy_mj.at(device));
      }
      out << '\n';
    }
  }

private:
  struct edge
  {
    long long wall_ns = 0;
    std::map<int, unsigned long long> energy_mj;
  };
  struct row
  {
    std::string phase;
    long long iteration;
    edge start, end;
  };

  edge sample() const
  {
    edge e;
    e.wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    e.energy_mj = meter_->sample();
    return e;
  }

  bool enabled_;
  std::optional<nvml_energy_meter> meter_;
  edge last_;
  std::vector<row> rows_;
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

//! region_edges.csv: the materialized region dependency structure the executor runs, with the release kind of each edge
//! (completion of the producer region, or the published events of all its producer tasks) and whether the edge was
//! added only to order deferred peer copies. The simulator can replay this structure (2026-10-20 review: copy-order
//! edges exist in the executor, not in the model).
void write_region_edges(
  const stf::planned_graph_ctx& context,
  const std::vector<stf::region_execution_handle>& handles,
  const std::vector<std::pair<stf::region_id, stf::region_id>>& edges,
  const std::filesystem::path& directory)
{
  std::map<stf::region_id, const stf::region_execution_handle*> by_id;
  for (const auto& handle : handles)
  {
    by_id[handle.id()] = &handle;
  }
  const auto& producers = context.region_edge_producers();
  const auto& copy_order = context.copy_order_edges();
  std::ofstream out(directory / "region_edges.csv");
  out << "from_region,to_region,copy_order,release,producer_tasks\n";
  for (const auto& edge : edges)
  {
    const auto it = producers.find(edge);
    bool published = it != producers.end() && !it->second.empty() && by_id.count(edge.first);
    std::string list;
    if (it != producers.end())
    {
      for (const auto task : it->second)
      {
        list += (list.empty() ? "" : ";") + std::to_string(task);
        if (published && by_id.at(edge.first)->published_event(task) == nullptr)
        {
          published = false;
        }
      }
    }
    out << edge.first << ',' << edge.second << ',' << (copy_order.count(edge) ? 1 : 0) << ','
        << (published ? "published" : "completion") << ',' << list << '\n';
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
  // peer_copies.csv: every deferred copy the executor will issue, with its ACTUAL source device (the replica it reads,
  // which may differ from the producer task's GPU) -- the model's per-pair costs are checked against this before a freeze
  // on a node whose links differ (H100 NVL, review 2026-10-30)
  std::ofstream copies(directory / "peer_copies.csv");
  copies << "region_id,region_gpu,src_device,dst_device,bytes\n";
  graph_transfer_summary result;
  for (const auto& handle : handles)
  {
    const auto data_place = handle.place().affine_data_place();
    const int gpu = data_place.is_device() ? stf::device_ordinal(data_place) : -1;
    for (const auto& copy : handle.peer_copy_infos()) // metadata only: no event has been recorded before the first replay
    {
      copies << handle.id() << ',' << gpu << ',' << copy.src_device << ',' << copy.dst_device << ',' << copy.bytes << '\n';
    }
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

//! --capture-probe: capture each tile operation alone on a stream, report the node types of the captured graph and
//! whether it can be added as a child graph node (planned_graph_ctx does that for every task), with and without a
//! user cuBLAS workspace. Diagnoses cudaErrorNotSupported in __materialize (Lille, CUDA 12.9, 2026-10-19).
int capture_probe(const int tile)
{
  PHASE3B_CUDA_CHECK(cudaSetDevice(0));
  const std::size_t n = static_cast<std::size_t>(tile) * tile;
  double *a = nullptr, *b = nullptr, *c = nullptr, *work = nullptr;
  int* info = nullptr;
  PHASE3B_CUDA_CHECK(cudaMalloc(&a, n * sizeof(double)));
  PHASE3B_CUDA_CHECK(cudaMalloc(&b, n * sizeof(double)));
  PHASE3B_CUDA_CHECK(cudaMalloc(&c, n * sizeof(double)));
  PHASE3B_CUDA_CHECK(cudaMalloc(&info, sizeof(int)));
  cublasHandle_t cublas = nullptr;
  cusolverDnHandle_t cusolver = nullptr;
  PHASE3B_CUBLAS_CHECK(cublasCreate(&cublas));
  PHASE3B_CUSOLVER_CHECK(cusolverDnCreate(&cusolver));
  int lwork = 0;
  PHASE3B_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(cusolver, CUBLAS_FILL_MODE_LOWER, tile, a, tile, &lwork));
  // QR kernels (tiled QR executor): GEQRT = geqrf n x n, UNMQR = ormqr n x n, TSQRT = geqrf 2n x n, TSMQR = ormqr 2n x n
  double *tall = nullptr, *tall_b = nullptr, *tau = nullptr;
  PHASE3B_CUDA_CHECK(cudaMalloc(&tall, 2 * n * sizeof(double)));
  PHASE3B_CUDA_CHECK(cudaMalloc(&tall_b, 2 * n * sizeof(double)));
  PHASE3B_CUDA_CHECK(cudaMalloc(&tau, static_cast<std::size_t>(tile) * sizeof(double)));
  int lw_geqrf = 0, lw_ormqr = 0, lw_geqrf_tall = 0, lw_ormqr_tall = 0;
  PHASE3B_CUSOLVER_CHECK(cusolverDnDgeqrf_bufferSize(cusolver, tile, tile, a, tile, &lw_geqrf));
  PHASE3B_CUSOLVER_CHECK(cusolverDnDormqr_bufferSize(cusolver, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, tile, tile, tile, a, tile, tau, b, tile, &lw_ormqr));
  PHASE3B_CUSOLVER_CHECK(cusolverDnDgeqrf_bufferSize(cusolver, 2 * tile, tile, tall, 2 * tile, &lw_geqrf_tall));
  PHASE3B_CUSOLVER_CHECK(cusolverDnDormqr_bufferSize(cusolver, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, 2 * tile, tile, tile, tall, 2 * tile, tau, tall_b, 2 * tile, &lw_ormqr_tall));
  lwork = std::max({lwork, lw_geqrf, lw_ormqr, lw_geqrf_tall, lw_ormqr_tall});
  PHASE3B_CUDA_CHECK(cudaMalloc(&work, static_cast<std::size_t>(std::max(lwork, 1)) * sizeof(double)));
  void* user_ws = nullptr;
  const std::size_t user_ws_bytes = 64ull << 20;
  PHASE3B_CUDA_CHECK(cudaMalloc(&user_ws, user_ws_bytes));
  cudaStream_t stream = nullptr;
  PHASE3B_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  const double one = 1.0, minus_one = -1.0;
  bool user_workspace = false;
  auto run = [&](const std::string& op) {
    if (op == "POTRF")
    {
      PHASE3B_CUSOLVER_CHECK(cusolverDnSetStream(cusolver, stream));
      PHASE3B_CUSOLVER_CHECK(cusolverDnDpotrf(cusolver, CUBLAS_FILL_MODE_LOWER, tile, a, tile, work, lwork, info));
    }
    else if (op == "GEQRT")
    {
      PHASE3B_CUSOLVER_CHECK(cusolverDnSetStream(cusolver, stream));
      PHASE3B_CUSOLVER_CHECK(cusolverDnDgeqrf(cusolver, tile, tile, a, tile, tau, work, lwork, info));
    }
    else if (op == "UNMQR")
    {
      PHASE3B_CUSOLVER_CHECK(cusolverDnSetStream(cusolver, stream));
      PHASE3B_CUSOLVER_CHECK(cusolverDnDormqr(cusolver, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, tile, tile, tile, a, tile, tau, b, tile, work, lwork, info));
    }
    else if (op == "TSQRT")
    {
      PHASE3B_CUSOLVER_CHECK(cusolverDnSetStream(cusolver, stream));
      PHASE3B_CUSOLVER_CHECK(cusolverDnDgeqrf(cusolver, 2 * tile, tile, tall, 2 * tile, tau, work, lwork, info));
    }
    else if (op == "TSMQR")
    {
      PHASE3B_CUSOLVER_CHECK(cusolverDnSetStream(cusolver, stream));
      PHASE3B_CUSOLVER_CHECK(cusolverDnDormqr(cusolver, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, 2 * tile, tile, tile, tall, 2 * tile, tau, tall_b, 2 * tile, work, lwork, info));
    }
    else
    {
      PHASE3B_CUBLAS_CHECK(cublasSetStream(cublas, stream));
      // cublasSetStream resets the workspace to the default pool, so the user workspace is set after it
      if (user_workspace) PHASE3B_CUBLAS_CHECK(cublasSetWorkspace(cublas, user_ws, user_ws_bytes));
      if (op == "TRSM")
        PHASE3B_CUBLAS_CHECK(cublasDtrsm(cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                                         tile, tile, &one, a, tile, b, tile));
      else if (op == "SYRK")
        PHASE3B_CUBLAS_CHECK(cublasDsyrk(cublas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, tile, tile, &minus_one, b, tile, &one, c, tile));
      else
        PHASE3B_CUBLAS_CHECK(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, tile, tile, tile, &minus_one, a, tile, b, tile, &one, c, tile));
    }
  };
  int status = 0;
  for (const bool with_ws : {false, true})
  {
    for (const std::string op : {"POTRF", "TRSM", "SYRK", "GEMM", "GEQRT", "UNMQR", "TSQRT", "TSMQR"})
    {
      user_workspace = with_ws;
      PHASE3B_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
      run(op);
      cudaGraph_t g = nullptr;
      PHASE3B_CUDA_CHECK(cudaStreamEndCapture(stream, &g));
      std::size_t count = 0;
      PHASE3B_CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &count));
      std::vector<cudaGraphNode_t> nodes(count);
      PHASE3B_CUDA_CHECK(cudaGraphGetNodes(g, nodes.data(), &count));
      std::map<int, int> types;
      for (cudaGraphNode_t node : nodes)
      {
        cudaGraphNodeType t;
        PHASE3B_CUDA_CHECK(cudaGraphNodeGetType(node, &t));
        ++types[static_cast<int>(t)];
      }
      cudaGraph_t parent = nullptr;
      PHASE3B_CUDA_CHECK(cudaGraphCreate(&parent, 0));
      cudaGraphNode_t child = nullptr;
      const cudaError_t rc = cudaGraphAddChildGraphNode(&child, parent, nullptr, 0, g);
      static_cast<void>(cudaGetLastError());
      std::cout << "CAPTURE_PROBE op=" << op << " user_cublas_workspace=" << with_ws << " nodes=" << count << " types=";
      for (const auto& [t, k] : types) std::cout << t << ':' << k << ';';
      std::cout << " add_child=" << cudaGetErrorString(rc) << '\n';
      status |= rc == cudaSuccess ? 0 : 1;
      cudaGraphDestroy(parent);
      cudaGraphDestroy(g);
    }
  }
  std::cout << "CAPTURE_PROBE node type codes: 0 kernel, 1 memcpy, 2 memset, 3 host, 4 graph, 5 empty, 6 wait event, "
               "7 event record, 8 ext sem signal, 9 ext sem wait, 10 mem alloc, 11 mem free, 13 conditional\n";
  return status;
}

int main(int argc, char** argv)
{
  try
  {
    for (int index = 1; index + 1 < argc; ++index)
    {
      if (std::string(argv[index]) == "--capture-probe")
      {
        return capture_probe(std::stoi(argv[index + 1]));
      }
    }
    const options parsed = parse_options(argc, argv);
    std::filesystem::create_directories(parsed.results_dir);
    const std::vector<plan_row> plan_rows = read_plan(parsed.plan_file);
    const std::set<int> devices = plan_devices(plan_rows);
    phase_logger phases(parsed.phase_log, devices); // first edge: after option and plan parsing

    library_handles libraries;
    libraries.initialize(devices);
    phases.mark("library_handles", -1);
    skipped_task_symbols = parsed.skip_tasks;
    const bool inline_capture = parsed.inline_capture >= 0 ? parsed.inline_capture != 0 : parsed.factorization == "qr";
    if (parsed.factorization != "qr")
    {
      // child-graph capture cannot hold the memory nodes of a large captured DTRSM, so it is split into row chunks;
      // inline capture can, so the TRSM is one call per tile (2026-10-20: the first inline A/B, OAR 2235721, still
      // chunked into 512 rows because this choice ignored the capture mode)
      trsm_capturable_rows = inline_capture ? static_cast<std::size_t>(parsed.tile_size) : choose_trsm_rows(parsed.tile_size);
      std::cout << "PLANNED_CHOLESKY_TRSM_ROWS " << trsm_capturable_rows << '\n';
    }
    if (inline_capture)
    {
      // cuSOLVER ormqr emits mem alloc/free nodes under capture (26 per 2048 call, Minerva 278216-278219): such a task
      // cannot be a child graph node but can be captured straight into the region graph (planned_graph_ctx reads this)
      setenv("PLANNED_INLINE_CAPTURE", "1", 1);
    }
    std::cout << "PLANNED_CHOLESKY_TASK_CAPTURE " << (inline_capture ? "inline" : "child") << '\n';
    auto planner = std::make_shared<csv_region_planner>(plan_rows, parsed.verify);
    stf::planned_graph_ctx context(
      planner, stf::async_resources_handle(nullptr), parsed.peer_copy_mode);
    for (const auto& pair : parsed.transport_pairs)
    {
      context.set_peer_copy_mode(pair.src, pair.dst, pair.mode);
    }
    // early publish: consumers on other GPUs wait for the published producer tasks instead of the whole region
    std::set<stf::logical_task_id> published_tasks;
    if (parsed.publish == "plan")
    {
      for (const plan_row& row : plan_rows)
      {
        if (row.publish) published_tasks.insert(row.task);
      }
      context.set_published_tasks(published_tasks);
    }
    else if (parsed.publish == "auto")
    {
      context.set_auto_publish(true);
    }
    // input residency: each lower tile lives on the GPU of the first plan task that writes it (plan rows are in task
    // id order, a topological order): POTRF_j -> (j,j), TRSM_i_j -> (i,j), SYRK_i_j -> (i,i), GEMM_i_j_k -> (i,j)
    const bool qr = parsed.factorization == "qr";
    std::map<std::pair<int, int>, int> tile_home;
    if (!parsed.input_on_host)
    {
      for (const plan_row& row : plan_rows)
      {
        std::vector<int> idx;
        std::istringstream parts(row.symbol.substr(row.symbol.find('_') + 1));
        for (std::string part; std::getline(parts, part, '_');) idx.push_back(std::stoi(part));
        const std::string head = row.symbol.substr(0, row.symbol.find('_'));
        std::pair<int, int> tile{0, 0};
        if (head == "POTRF" || head == "SYRK" || head == "GEQRT") tile = {idx[0], idx[0]};
        else if (head == "UNMQR") tile = {idx[1], idx[0]}; // UNMQR_j_k writes (k, j)
        else tile = {idx[0], idx[1]}; // TRSM_i_j, GEMM_i_j_k, TSQRT_i_k, TSMQR_i_j_k write (i, j)
        tile_home.emplace(tile, row.gpu); // emplace keeps the first writer
      }
    }
    tiled_matrix matrix(context, parsed.tile_size, parsed.tile_count, parsed.verify, tile_home, !parsed.restore_from_host, qr);
    std::cout << "PLANNED_CHOLESKY_INPUT " << (matrix.device_resident() ? "device-resident" : "host") << '\n';
    phases.mark("context_and_input_buffers", -1);
    std::optional<qr_state> qr_data;
    if (qr)
    {
      qr_data.emplace(make_qr_state(context, libraries, matrix, plan_rows, devices, parsed.qr_buffers == "region"));
      submit_qr(context, libraries, matrix, *qr_data);
    }
    else
    {
      submit_cholesky(context, libraries, matrix);
    }
    if (parsed.verify)
    {
      matrix.clear_factor_copy();
      matrix.submit_copyout_tasks();
    }
    phases.mark("task_submission", -1); // includes qr_state workspaces when --factorization qr

    const stf::logical_task_graph& dag = context.logical_graph();
    const std::size_t verification_tasks = !parsed.verify ? 0
                                           : qr ? static_cast<std::size_t>(parsed.tile_count) * parsed.tile_count
                                                : static_cast<std::size_t>(parsed.tile_count) * (parsed.tile_count + 1) / 2;
    const std::size_t expected_tasks = plan_rows.size() + verification_tasks;
    if (dag.nodes().size() != expected_tasks)
    {
      throw std::runtime_error("unexpected retained Cholesky DAG task count");
    }
    const std::array<std::string, 4> prefixes = qr ? std::array<std::string, 4>{{"GEQRT_", "UNMQR_", "TSQRT_", "TSMQR_"}}
                                                   : std::array<std::string, 4>{{"POTRF_", "TRSM_", "SYRK_", "GEMM_"}};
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
    phases.mark("logical_dag_check_and_export", -1);

    const auto materialization_start = steady_clock::now();
    std::vector<stf::region_execution_handle> handles = context.materialize_regions();
    const auto materialization_end = steady_clock::now();
    const double materialization_ms =
      std::chrono::duration<double, std::milli>(materialization_end - materialization_start).count();
    phases.mark("materialize_regions", -1); // capture + instantiation of every region graph
    const auto region_edges = context.region_edges();
    write_region_metadata(context.selected_plan(), context.region_data_dependencies(), parsed.results_dir);
    const graph_transfer_summary graph_transfers =
      write_graphs(handles, parsed.results_dir, parsed.export_graph_dot);
    // (inline capture: planned_graph_ctx audits each region graph for nodes that are not task nodes; the task bodies'
    // own cudaMemcpy2DAsync stacking copies are task nodes and are counted as such)

    auto clock_controller = std::make_shared<region_validation::nvml_clock_controller>();
    nvml_energy_meter energy_meter(devices);
    // the producer map makes an edge wait on published task events (early publish) instead of the region's completion;
    // without it the events are recorded but never waited on (the case of OAR 2235557 / Slurm 278209, fixed 2026-10-20)
    stf::region_dag_executor executor(handles, region_edges, clock_controller, &context.region_edge_producers());
    write_region_edges(context, handles, region_edges, parsed.results_dir);
    if (parsed.switch_daemon)
    {
      clock_controller->enable_asynchronous_requests(parsed.daemon_per_gpu);
      executor.set_asynchronous_clock_requests(true);
    }
    std::vector<run_measurement> measurements;
    struct region_run
    {
      std::size_t iteration, replay, region;
      int gpu;
      float execution_ms, peer_copy_ms, end_ms; // end_ms: completion relative to the replay's base event on that GPU
    };
    std::vector<region_run> region_runs;
    // one base event per device, recorded right before each replay: completion_event() - base = region end time
    std::map<int, cudaEvent_t> base_events;
    for (const int device : devices)
    {
      PHASE3B_CUDA_CHECK(cudaSetDevice(device));
      cudaEvent_t event = nullptr;
      PHASE3B_CUDA_CHECK(cudaEventCreate(&event));
      base_events.emplace(device, event);
    }
    PHASE3B_CUDA_CHECK(cudaSetDevice(*devices.begin()));
    phases.mark("structure_export_and_executor_setup", -1); // metadata/graph files, clock controller, executor, events
    const std::size_t total_iterations = parsed.warmup_iterations + parsed.repetitions;
    std::size_t verification_failures = 0;
    std::size_t previous_transition_count = 0;
    double restore_ms_total = 0.0;
    std::size_t restore_count = 0;
    for (std::size_t iteration = 0; iteration < total_iterations; ++iteration)
    {
      restore_ms_total += matrix.restore();
      ++restore_count;
      if (parsed.verify)
      {
        matrix.clear_factor_copy();
      }
      phases.mark("restore_before_window", static_cast<long long>(iteration));
      const auto energy_before = energy_meter.sample();
      const auto start = steady_clock::now();
      const bool warmup = iteration < parsed.warmup_iterations;
      const std::size_t batch_repetitions = warmup || parsed.verify ? 1 : parsed.energy_batch_repetitions;
      for (std::size_t replay = 0; replay < batch_repetitions; ++replay)
      {
        if (replay > 0)
        {
          // in-place factorisation: restore the input before the next replay of the window (device-to-device,
          // a few ms inside the timed window, logged as restore_ms); with the input on the host the graphs
          // re-stage it themselves and nothing is done here
          restore_ms_total += matrix.device_resident() ? matrix.restore() : 0.0;
          restore_count += matrix.device_resident() ? 1 : 0;
        }
        for (const auto& [device, event] : base_events)
        {
          PHASE3B_CUDA_CHECK(cudaSetDevice(device));
          PHASE3B_CUDA_CHECK(cudaEventRecord(event, nullptr));
        }
        PHASE3B_CUDA_CHECK(cudaSetDevice(*devices.begin()));
        // daemon-pergpu: hold the NVML requests until every region graph of the replay is enqueued, so that
        // the NVML calls cannot block the launch thread (they block CUDA calls on other threads)
        if (parsed.daemon_per_gpu) clock_controller->hold();
        executor.execute();
        if (parsed.daemon_per_gpu) clock_controller->release();
        // the measured window ends when the GPUs finish; the clock daemon's backlog (if any) is not waited
        // for here, it carries over into the next replay as it would in a pipeline, and is drained after
        // the batch has been timed (see below)
        executor.wait(false);
        if (!warmup)
        {
          // per-region GPU time (events around the region's graph launch) and its deferred peer copies
          for (const auto& handle : handles)
          {
            const auto data_place = handle.place().affine_data_place();
            const int gpu = data_place.is_device() ? stf::device_ordinal(data_place) : -1;
            float end_ms = -1.0F;
            if (gpu >= 0 && handle.launch_count() > 0 && base_events.count(gpu))
            {
              PHASE3B_CUDA_CHECK(cudaSetDevice(gpu));
              if (cudaEventElapsedTime(&end_ms, base_events.at(gpu), handle.completion_event()) != cudaSuccess)
              {
                static_cast<void>(cudaGetLastError());
                end_ms = -1.0F;
              }
            }
            region_runs.push_back({iteration, replay, handle.id(), gpu, handle.launch_count() > 0 ? handle.last_execution_ms() : -1.0F,
                                   handle.last_peer_copy_ms(), end_ms});
          }
        }
      }
      const auto end = steady_clock::now();
      const auto energy_after = energy_meter.sample();
      phases.mark("window", static_cast<long long>(iteration)); // contains the legacy window [energy_before, energy_after]
      executor.wait(); // drain pending clock requests outside the timed window
      phases.mark("drain_after_window", static_cast<long long>(iteration));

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
        const auto check = qr ? matrix.verify_qr() : matrix.verify_factor();
        verification_failures += check.pass ? 0 : 1;
        std::ofstream(parsed.results_dir / ("verification_" + std::to_string(iteration) + ".txt"))
          << std::setprecision(17) << "sampled_scaled_residual=" << check.sampled_scaled_residual
          << "\nbackward_error=" << check.backward_error << "\nthreshold=" << check.threshold
          << "\npositions=" << check.positions << "\ndiagonal_ok=" << std::boolalpha << check.diagonal_ok
          << "\nworst_row=" << check.worst_row << "\nworst_column=" << check.worst_column
          << "\nworst_tile=" << (check.worst_row >= 0 ? check.worst_row / parsed.tile_size : -1) << ','
          << (check.worst_column >= 0 ? check.worst_column / parsed.tile_size : -1)
          << "\nskipped_tasks=" << parsed.skip_tasks.size()
          << "\nstatus=" << (check.pass ? "PASS" : "FAIL") << '\n';
        std::cout << "PLANNED_CHOLESKY_VERIFY iteration=" << iteration << " status=" << (check.pass ? "PASS" : "FAIL")
                  << " backward_error=" << check.backward_error << " threshold=" << check.threshold
                  << " old_metric=" << check.sampled_scaled_residual << " worst=(" << check.worst_row << ','
                  << check.worst_column << ")\n";
      }
      phases.mark("bookkeeping_and_verification_after_window", static_cast<long long>(iteration));
    }
    executor.reset_clocks();
    phases.mark("clock_reset", -1);
    write_executor_diagnostics(executor, parsed.results_dir);
    {
      // daemon mode: when each request was posted by the stream and when NVML applied it
      std::ofstream requests(parsed.results_dir / "clock_requests.csv");
      requests << "gpu,new_mhz,posted_ns,applied_start_ns,applied_end_ns,observed_after_mhz\n";
      for (const auto& record : clock_controller->requests())
      {
        requests << record.cuda_device << ',' << record.frequency_mhz << ',' << record.posted_ns << ',' << record.applied_start_ns
                 << ',' << record.applied_end_ns << ',' << (record.observed_after_mhz ? std::to_string(*record.observed_after_mhz) : "")
                 << '\n';
      }
    }
    {
      std::ofstream runs(parsed.results_dir / "region_runs.csv");
      runs << "iteration,replay,region_id,gpu,execution_ms,peer_copy_ms,end_ms\n";
      for (const auto& r : region_runs)
        runs << r.iteration << ',' << r.replay << ',' << r.region << ',' << r.gpu << ',' << std::setprecision(9) << r.execution_ms << ','
             << r.peer_copy_ms << ',' << r.end_ms << '\n';
    }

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
    summary << "status=" << (verification_failures == 0 ? "PASS" : "VERIFY_FAIL") << '\n';
    summary << "verification_failures=" << verification_failures << '\n';
    summary << "skipped_tasks=";
    for (const auto& symbol : parsed.skip_tasks) summary << symbol << ';';
    summary << '\n';
    summary << "mode=" << (parsed.verify ? "verification" : "measurement") << '\n';
    summary << "factorization=" << parsed.factorization << '\n';
    summary << "tile_size=" << parsed.tile_size << "\nntiles=" << parsed.tile_count << '\n';
    summary << "transport=" << parsed.transport_name << '\n';
    summary << "transport_pairs=" << parsed.transport_pairs_name << '\n';
    summary << "switch_mode=" << (parsed.daemon_per_gpu ? "daemon-pergpu" : parsed.switch_daemon ? "daemon" : "drain") << '\n';
    summary << "computation_tasks=" << plan_rows.size() << '\n';
    summary << "potrf_tasks=" << counts[0] << "\ntrsm_tasks=" << counts[1] << "\nsyrk_tasks=" << counts[2]
            << "\ngemm_tasks=" << counts[3] << '\n';
    summary << "computation_regions=" << computation_region_count(plan_rows) << '\n';
    summary << "materialized_regions=" << handles.size() << '\n';
    summary << "region_edges=" << region_edges.size() << '\n';
    summary << "copy_order_edges=" << context.copy_order_edge_count() << '\n';
    {
      std::size_t published = 0;
      for (const auto& handle : handles) published += handle.published_count();
      summary << "publish_mode=" << parsed.publish << '\n';
      summary << "task_capture=" << (inline_capture ? "inline" : "child") << '\n';
      summary << "published_tasks=" << published << '\n';
      summary << "early_region_edges=" << executor.early_edge_count() << '\n';
    }
    summary << "trsm_rows_per_call=" << trsm_capturable_rows << '\n';
    summary << "qr_buffers=" << (qr ? parsed.qr_buffers : std::string("n/a")) << '\n';
    if (qr && qr_data)
    {
      summary << "qr_buffer_sets=";
      bool first = true;
      for (const auto& [g, n] : qr_data->buffers_per_gpu) { summary << (first ? "" : ";") << g << ':' << n << '/' << qr_data->scratches_per_gpu[g]; first = false; }
      summary << '\n';
    }
    summary << "input_residency=" << (matrix.device_resident() ? "device" : "host") << '\n';
    summary << "restore_source=" << (!matrix.device_resident() ? "graph" : parsed.restore_from_host ? "host" : "device") << '\n';
    summary << "restore_ms_mean=" << (restore_count ? restore_ms_total / restore_count : 0.0) << '\n';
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
    phases.mark("result_export", -1); // destructors (graphs, buffers, handles, NVML) run after this edge: not covered
    phases.write(parsed.results_dir, devices);
    std::cout << "PLANNED_CHOLESKY_PASS mode=" << (parsed.verify ? "verification" : "measurement")
              << " tile_size=" << parsed.tile_size << " ntiles=" << parsed.tile_count
              << " transport=" << parsed.transport_name << " regions=" << computation_region_count(plan_rows)
              << " verification_failures=" << verification_failures << '\n';
    return verification_failures == 0 ? 0 : 3;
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
