// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Multi-GPU replay of a planner plan for the multi-batch GCN in CUDASTF (stream backend).
//
// The operator chain is the one in region_scheduler_sim/workloads.gcn: per batch b and layer l,
// T = A·H (cuSPARSE SpMM) then H' = T·W (cuBLAS SGEMM), K buffer slots. Explicit --input-mode
// batch-reset gives each batch its own deterministic input in both measurement and verification.
// Legacy slot-reuse measurements instead consume the previous contents of the reused slot.
// The plan (CSV written by region_scheduler_sim/export_plan.py) gives every task a GPU, a lane, a
// region and the region's clock:
//   * a lane is a CUDASTF stream pool (independent tasks of a lane may overlap, as in stock CUDASTF);
//     a token per lane is read by every task of the lane only so that a clock switch can drain it;
//   * a GPU with lane_sms > 0 is split into two green contexts (lane 0 = lane_sms SMs, lane 1 = the
//     rest), otherwise both lanes are the whole device;
//   * when the plan changes a GPU's clock between regions, a host task that depends on both lane
//     tokens drains the GPU and locks the clock through NVML (root), so switches are asynchronous
//     with respect to the other GPUs but ordered on their own GPU.
// Data movement between GPUs is left to CUDASTF (each dependency names the executing GPU's data place).
// Output: raw_runs.csv (time, per-GPU NVML energy), switches.csv (when each switch happened), and with
// --trace task_trace.csv (per-task start/end from CUDA events, per GPU clock domain).

#include <cuda/experimental/stf.cuh>

#include <cublas_v2.h>
#include <cuda.h>
#include <cusparse.h>
#include <nvml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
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
#define P_CHECK(call)                                                                               \
  do                                                                                                \
  {                                                                                                 \
    const cudaError_t s_ = (call);                                                                  \
    if (s_ != cudaSuccess)                                                                          \
      throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(s_));                \
  } while (0)
#define P_CU(call)                                                                                  \
  do                                                                                                \
  {                                                                                                 \
    const CUresult s_ = (call);                                                                     \
    if (s_ != CUDA_SUCCESS)                                                                         \
    {                                                                                               \
      const char* n_ = nullptr;                                                                     \
      cuGetErrorName(s_, &n_);                                                                      \
      throw std::runtime_error(std::string(#call) + ": " + (n_ ? n_ : "?"));                        \
    }                                                                                               \
  } while (0)
#define P_CUBLAS(call)                                                                              \
  do                                                                                                \
  {                                                                                                 \
    if ((call) != CUBLAS_STATUS_SUCCESS)                                                            \
      throw std::runtime_error(#call);                                                              \
  } while (0)
#define P_CUSPARSE(call)                                                                            \
  do                                                                                                \
  {                                                                                                 \
    const cusparseStatus_t s_ = (call);                                                             \
    if (s_ != CUSPARSE_STATUS_SUCCESS)                                                              \
      throw std::runtime_error(std::string(#call) + ": " + cusparseGetErrorString(s_));            \
  } while (0)
#define P_NVML(call)                                                                                \
  do                                                                                                \
  {                                                                                                 \
    const nvmlReturn_t s_ = (call);                                                                 \
    if (s_ != NVML_SUCCESS)                                                                         \
      throw std::runtime_error(std::string(#call) + ": " + nvmlErrorString(s_));                   \
  } while (0)

struct options
{
  std::filesystem::path plan;
  std::string plan_name;
  int inflight = 4;
  int repeats = 3;
  int warmup = 1;
  int rows = 2097152, nnz = 16, features = 256;
  bool trace = false;
  bool allow_clocks = true; // false: ignore the plan's clocks (no root)
  bool switch_daemon = false; // --switch-mode daemon: the switch host task only posts the request, a CPU
                              // thread calls NVML, so the GPU never waits for the NVML latency
  std::string input_mode; // --input-mode batch-reset|slot-reuse, resolved after parsing. Omitting it preserves
                          // the legacy checksum=batch-reset / measurement=slot-reuse defaults.
  std::string shared_home = "gpu"; // --shared-home gpu|host: where the read-only graph CSR and W live. "host" (pinned)
                                   // makes every GPU pull its own copy from the host; needed where device-to-device
                                   // copies return wrong data (Blackwell granite / H100 cross-root-complex pairs,
                                   // GCN k=2 on granite gave all-zero outputs on GPU 1, Nancy OAR 6990053).
  bool checksum = false; // --checksum adds output reductions and indexed samples, so this is a verification
                         // run whose times must not be used as measurement results. New paired verification
                         // and measurement runs explicitly use input_mode=batch-reset in both modes.
  std::filesystem::path output = "planned_gcn_stf_out";
  bool phase_log = false; // --phase-log (E4, opt-in): contiguous wall/NVML-energy phases in phases.csv; the legacy
                          // window, its counter reads and every legacy output are unchanged
};

options parse(int argc, char** argv)
{
  options o;
  for (int i = 1; i < argc; ++i)
  {
    const std::string a = argv[i];
    const bool more = i + 1 < argc;
    if (a == "--plan" && more) o.plan = argv[++i];
    else if (a == "--inflight" && more) o.inflight = std::stoi(argv[++i]);
    else if (a == "--repeats" && more) o.repeats = std::stoi(argv[++i]);
    else if (a == "--warmup" && more) o.warmup = std::stoi(argv[++i]);
    else if (a == "--rows" && more) o.rows = std::stoi(argv[++i]);
    else if (a == "--nnz-per-row" && more) o.nnz = std::stoi(argv[++i]);
    else if (a == "--features" && more) o.features = std::stoi(argv[++i]);
    else if (a == "--input-mode" && more) o.input_mode = argv[++i];
    else if (a == "--shared-home" && more) o.shared_home = argv[++i];
    else if (a == "--output" && more) o.output = argv[++i];
    else if (a == "--trace") o.trace = true;
    else if (a == "--no-clocks") o.allow_clocks = false;
    else if (a == "--checksum") o.checksum = true;
    else if (a == "--phase-log") o.phase_log = true;
    else if (a == "--switch-mode" && more)
    {
      const std::string m = argv[++i];
      if (m == "daemon") o.switch_daemon = true;
      else if (m == "drain") o.switch_daemon = false;
      else throw std::runtime_error("--switch-mode drain|daemon");
    }
    else throw std::runtime_error("unknown argument " + a);
  }
  if (o.plan.empty()) throw std::runtime_error("--plan FILE is required");
  if (o.inflight < 1) throw std::runtime_error("--inflight >= 1");
  if (o.repeats < 1 || o.warmup < 0) throw std::runtime_error("--repeats >= 1 and --warmup >= 0");
  if (o.rows < 1 || o.nnz < 1 || o.features < 1) throw std::runtime_error("rows, nnz-per-row and features must be positive");
  if (o.input_mode.empty()) o.input_mode = o.checksum ? "batch-reset" : "slot-reuse";
  if (o.input_mode != "batch-reset" && o.input_mode != "slot-reuse")
    throw std::runtime_error("--input-mode batch-reset|slot-reuse");
  if (o.shared_home != "gpu" && o.shared_home != "host") throw std::runtime_error("--shared-home gpu|host");
  o.plan_name = o.plan.stem().string();
  return o;
}

// One task of the plan: kind spmm|gemm of (batch, layer), where it runs and at which clock.
struct plan_task
{
  int task_id = 0;
  bool spmm = true;
  int batch = 0, layer = 0, slot = -1;
  int rows = 0, nnz = 0; // graph shape of the batch (0 = the executable's --rows/--nnz-per-row)
  int region = 0, gpu = 0, lane = 0, lane_sms = 0;
  unsigned int mhz = 0;
};

struct plan_file
{
  std::vector<plan_task> tasks; // in submission order (the simulator's start order)
  int batches = 0, layers = 0;
  int features = 0; // optional CSV metadata; the executor has one fixed feature width for the whole chain
  int slots = 0; // buffer slots (from the plan's slot column, else --inflight with slot = batch % K)
  std::vector<int> slot_of; // per batch
  std::vector<std::pair<int, int>> shape_of; // per batch: (rows, nnz per row); filled in main from the plan or the options
  std::vector<int> gpus; // distinct, ascending
  std::map<int, int> lane_sms; // per GPU
};

plan_file read_plan(const std::filesystem::path& path)
{
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open plan " + path.string());
  plan_file p;
  std::string line;
  std::vector<std::string> header;
  std::set<std::tuple<int, int, int>> seen;
  while (std::getline(in, line))
  {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> cells;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) cells.push_back(cell);
    if (header.empty())
    {
      header = cells;
      continue;
    }
    std::map<std::string, std::string> row;
    for (std::size_t i = 0; i < header.size() && i < cells.size(); ++i) row[header[i]] = cells[i];
    plan_task t;
    t.task_id = std::stoi(row.at("task_id"));
    if (row.count("slot")) t.slot = std::stoi(row.at("slot"));
    if (row.count("rows")) t.rows = std::stoi(row.at("rows"));
    if (row.count("nnz")) t.nnz = std::stoi(row.at("nnz"));
    if (std::find(header.begin(), header.end(), "features") != header.end())
    {
      const int features = std::stoi(row.at("features"));
      if (features < 1 || (p.features && p.features != features))
        throw std::runtime_error("features must be positive and identical in every plan row");
      p.features = features;
    }
    const std::string kind = row.at("kind");
    if (kind != "spmm" && kind != "gemm") throw std::runtime_error("plan kind must be spmm|gemm: " + kind);
    t.spmm = kind == "spmm";
    t.batch = std::stoi(row.at("batch"));
    t.layer = std::stoi(row.at("layer"));
    t.region = std::stoi(row.at("region_id"));
    t.gpu = std::stoi(row.at("gpu"));
    t.lane = std::stoi(row.at("lane"));
    t.lane_sms = std::stoi(row.at("lane_sms"));
    t.mhz = static_cast<unsigned int>(std::stoi(row.at("frequency_mhz")));
    if (t.lane < 0 || t.lane > 1) throw std::runtime_error("lane must be 0 or 1");
    if (!seen.insert({t.batch, t.layer, t.spmm}).second) throw std::runtime_error("duplicate task in plan");
    p.batches = std::max(p.batches, t.batch + 1);
    p.layers = std::max(p.layers, t.layer + 1);
    auto it = p.lane_sms.find(t.gpu);
    if (it == p.lane_sms.end()) p.lane_sms[t.gpu] = t.lane_sms;
    else if (it->second != t.lane_sms) throw std::runtime_error("lane_sms differs within one GPU");
    p.tasks.push_back(t);
  }
  if (p.tasks.empty()) throw std::runtime_error("empty plan");
  if (static_cast<int>(p.tasks.size()) != p.batches * p.layers * 2) throw std::runtime_error("plan does not cover batches x layers x {spmm,gemm}");
  for (const auto& [g, _] : p.lane_sms) p.gpus.push_back(g);
  p.slot_of.assign(p.batches, -1);
  for (const plan_task& t : p.tasks)
  {
    if (t.slot < 0) continue;
    if (p.slot_of[t.batch] >= 0 && p.slot_of[t.batch] != t.slot) throw std::runtime_error("slot differs within one batch");
    p.slot_of[t.batch] = t.slot;
    p.slots = std::max(p.slots, t.slot + 1);
  }
  if (p.slots > 0 && std::any_of(p.slot_of.begin(), p.slot_of.end(), [](int s) { return s < 0; }))
    throw std::runtime_error("slot column present but not for every batch");
  // submission order must respect slot reuse: before the first task of batch b on slot k, every task of the
  // previous batch that used slot k must already have been submitted (otherwise the slot buffers' data
  // dependencies invert and the CUDASTF context teardown dereferences freed events)
  {
    const int K = p.slots > 0 ? p.slots : 0;
    auto slot = [&](int batch) { return K > 0 ? p.slot_of[batch] : -1; };
    std::map<int, int> remaining; // per batch: tasks not yet submitted
    for (const plan_task& t : p.tasks) ++remaining[t.batch];
    std::map<int, int> current_on_slot; // slot -> batch currently owning it
    std::set<int> started;
    for (const plan_task& t : p.tasks)
    {
      const int k = slot(t.batch);
      if (k >= 0 && !started.count(t.batch))
      {
        auto it = current_on_slot.find(k);
        if (it != current_on_slot.end() && remaining[it->second] > 0)
          throw std::runtime_error("plan order violates slot reuse: batch " + std::to_string(t.batch) + " starts on slot " + std::to_string(k)
                                   + " while batch " + std::to_string(it->second) + " still has " + std::to_string(remaining[it->second])
                                   + " unsubmitted tasks (regenerate the plan with region_scheduler_sim/export_plan.py)");
        current_on_slot[k] = t.batch;
        started.insert(t.batch);
      }
      --remaining[t.batch];
    }
  }
  int visible = 0;
  P_CHECK(cudaGetDeviceCount(&visible));
  if (p.gpus.back() >= visible) throw std::runtime_error("plan uses GPU " + std::to_string(p.gpus.back()) + " but only " + std::to_string(visible) + " visible");
  return p;
}

void validate_plan_options(const options& o, const plan_file& plan)
{
  if (plan.features && plan.features != o.features)
    throw std::runtime_error("plan features=" + std::to_string(plan.features) + " differs from --features=" + std::to_string(o.features));
}

__global__ void initialize_values(float* const v, const std::size_t n, const float scale)
{
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) v[i] = scale * static_cast<float>((i * 17 + 11) % 251) / 251.0F;
}

__global__ void initialize_csr(int* rp, int* ci, float* v, const int rows, const int cols, const int per_row)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int nnz = rows * per_row;
  if (i <= rows) rp[i] = i * per_row;
  if (i < nnz)
  {
    const int row = i / per_row, lane = i % per_row;
    ci[i] = static_cast<int>((static_cast<long long>(row) * 131 + static_cast<long long>(lane) * 8191) % cols);
    v[i] = 1.0F / static_cast<float>(lane + 1);
  }
}

class nvml_session
{
public:
  nvml_session() { P_NVML(nvmlInit_v2()); }
  ~nvml_session()
  {
    for (auto& [g, h] : handles_) static_cast<void>(nvmlDeviceResetGpuLockedClocks(h));
    static_cast<void>(nvmlShutdown());
  }
  void add(int device)
  {
    std::array<char, 32> bus{};
    P_CHECK(cudaDeviceGetPCIBusId(bus.data(), bus.size(), device));
    nvmlDevice_t h = nullptr;
    P_NVML(nvmlDeviceGetHandleByPciBusId_v2(bus.data(), &h));
    handles_[device] = h;
    std::array<char, NVML_DEVICE_UUID_BUFFER_SIZE> u{};
    P_NVML(nvmlDeviceGetUUID(h, u.data(), u.size()));
    uuid_[device] = u.data();
    std::array<char, NVML_DEVICE_NAME_BUFFER_SIZE> n{};
    P_NVML(nvmlDeviceGetName(h, n.data(), n.size()));
    name_ = n.data();
  }
  unsigned long long energy_mj(int device) const { unsigned long long r = 0; P_NVML(nvmlDeviceGetTotalEnergyConsumption(handles_.at(device), &r)); return r; }
  unsigned int clock_mhz(int device) const { unsigned int r = 0; P_NVML(nvmlDeviceGetClockInfo(handles_.at(device), NVML_CLOCK_GRAPHICS, &r)); return r; }
  // 0 = default (reset locked clocks)
  void set_clock(int device, unsigned int mhz)
  {
    if (mhz == 0) P_NVML(nvmlDeviceResetGpuLockedClocks(handles_.at(device)));
    else P_NVML(nvmlDeviceSetGpuLockedClocks(handles_.at(device), mhz, mhz));
  }
  const std::string& uuid(int device) const { return uuid_.at(device); }
  const std::string& name() const { return name_; }

private:
  std::map<int, nvmlDevice_t> handles_;
  std::map<int, std::string> uuid_;
  std::string name_;
};

// E4 --phase-log: each mark() samples system_clock and the NVML total-energy counter of every plan GPU once; the sample
// closes the current phase and opens the next, so phases are contiguous and nothing is counted twice. Disabled: mark()
// returns before sampling and the constructor samples nothing. NOTE: the counter steps every ~100 ms on some GPUs (L40S),
// so the energy of a phase shorter than a few hundred ms is not resolved; its wall time is.
class phase_logger
{
public:
  phase_logger(bool enabled, const nvml_session& nvml, std::vector<int> gpus)
      : enabled_(enabled), nvml_(nvml), gpus_(std::move(gpus))
  {
    if (enabled_)
    {
      last_ = sample();
      process_start_ns_ = last_.wall_ns;
    }
  }
  void mark(const std::string& phase, long long iteration)
  {
    if (!enabled_) return;
    edge next = sample();
    rows_.push_back({phase, iteration, last_, next});
    last_ = std::move(next);
  }
  void write(const std::filesystem::path& file, const std::string& plan_name) const
  {
    if (!enabled_) return;
    const bool fresh = !std::filesystem::exists(file) || std::filesystem::file_size(file) == 0;
    std::ofstream out(file, std::ios::app);
    if (fresh)
    {
      out << "plan,process_start_wall_ns,phase,iteration,start_wall_ns,end_wall_ns,duration_ms,total_gpu_energy_mj";
      for (const int g : gpus_) out << ",gpu" << g << "_energy_mj";
      out << '\n';
    }
    for (const auto& r : rows_)
    {
      long long total = 0;
      for (const int g : gpus_) total += static_cast<long long>(r.end.energy_mj.at(g) - r.start.energy_mj.at(g));
      out << plan_name << ',' << process_start_ns_ << ',' << r.phase << ',' << r.iteration << ',' << r.start.wall_ns << ',' << r.end.wall_ns << ','
          << std::setprecision(17) << (r.end.wall_ns - r.start.wall_ns) / 1.0e6 << ',' << total;
      for (const int g : gpus_) out << ',' << static_cast<long long>(r.end.energy_mj.at(g) - r.start.energy_mj.at(g));
      out << '\n';
    }
    if (!out) throw std::runtime_error("failed to write " + file.string());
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
    for (const int g : gpus_) e.energy_mj[g] = nvml_.energy_mj(g);
    return e;
  }
  bool enabled_;
  const nvml_session& nvml_;
  std::vector<int> gpus_;
  long long process_start_ns_ = 0;
  edge last_;
  std::vector<row> rows_;
};

// Two disjoint SM partitions of one device: the first group of a split-by-count(sms) and its complement.
struct partitions
{
  CUgreenCtx a = nullptr, b = nullptr;
  int sms_a = 0, sms_b = 0;
  partitions(int device, int sms)
  {
    CUdevice dev;
    P_CU(cuDeviceGet(&dev, device));
    CUcontext primary;
    P_CU(cuDevicePrimaryCtxRetain(&primary, dev));
    CUdevResource input{};
    P_CU(cuCtxGetDevResource(primary, &input, CU_DEV_RESOURCE_TYPE_SM));
    unsigned int groups = 0;
    P_CU(cuDevSmResourceSplitByCount(nullptr, &groups, &input, nullptr, 0, static_cast<unsigned int>(sms)));
    std::vector<CUdevResource> res(groups);
    CUdevResource rem{};
    P_CU(cuDevSmResourceSplitByCount(res.data(), &groups, &input, &rem, 0, static_cast<unsigned int>(sms)));
    if (groups == 0) throw std::runtime_error("SM split produced no partition");
    CUdevResource second = (groups >= 2 && res[1].type == CU_DEV_RESOURCE_TYPE_SM) ? res[1] : rem;
    if (second.type != CU_DEV_RESOURCE_TYPE_SM || second.sm.smCount == 0) throw std::runtime_error("no complement partition");
    sms_a = static_cast<int>(res[0].sm.smCount);
    sms_b = static_cast<int>(second.sm.smCount);
    CUdevResourceDesc da, db;
    P_CU(cuDevResourceGenerateDesc(&da, &res[0], 1));
    P_CU(cuDevResourceGenerateDesc(&db, &second, 1));
    P_CU(cuGreenCtxCreate(&a, da, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    P_CU(cuGreenCtxCreate(&b, db, dev, CU_GREEN_CTX_DEFAULT_STREAM));
  }
};

// Everything that lives for the whole process: places, handles, workspaces, buffers, events.
struct gpu_state
{
  int device = 0;
  std::array<exec_place, 2> place{exec_place::device(0), exec_place::device(0)};
  std::unique_ptr<partitions> parts;
  std::unique_ptr<green_ctx_view> view_a, view_b;
  int sms_a = 0, sms_b = 0;
  cusparseHandle_t cusparse = nullptr;
  cublasHandle_t cublas = nullptr;
  // cuSPARSE SpMM external buffer, one per buffer slot: the tasks of a lane run on a pool of streams and may overlap,
  // and two SpMMs on different graphs sharing one buffer corrupt each other (found by the --checksum check on the
  // mixed-size pipeline, 2026-10-18); two SpMMs of the same slot never overlap (they write the same T_k)
  std::vector<void*> work;
  cudaEvent_t base = nullptr;
  double* sums = nullptr; // --checksum: per batch (sum, sum of squares) of the last layer's output computed on this GPU
  float* samples = nullptr; // --checksum: per batch kSamples indexed values of the last layer's output
};

struct switch_record
{
  int gpu;
  double t_ms; // since replay start (host clock): when the switch task ran (drain) or posted its request (daemon)
  unsigned int from_mhz, to_mhz, observed_mhz;
  double cost_ms; // time spent in the NVML call
  double applied_ms = 0; // daemon: when NVML returned, since replay start (= t_ms + queueing + cost)
};

// Clock-switch daemon (--switch-mode daemon): the stream's host task posts (gpu, mhz) and returns at once; this
// thread calls NVML, so the NVML latency overlaps the kernels that follow the switch instead of idling the GPU.
class freq_daemon
{
public:
  freq_daemon(nvml_session& nvml, std::vector<switch_record>& out, std::mutex& out_mutex, std::chrono::steady_clock::time_point t0)
      : nvml_(nvml), out_(out), out_mutex_(out_mutex), t0_(t0), worker_([this] { run(); })
  {}
  ~freq_daemon() { stop(); }
  void post(int gpu, unsigned int from, unsigned int to)
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      queue_.push_back({gpu, from, to, std::chrono::steady_clock::now()});
    }
    cv_.notify_one();
  }
  // wait until every posted request has been applied, then end the thread
  void stop()
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_) return;
      stopping_ = true;
    }
    cv_.notify_one();
    if (worker_.joinable()) worker_.join();
  }

private:
  struct request { int gpu; unsigned int from, to; std::chrono::steady_clock::time_point posted; };
  void run()
  {
    for (;;)
    {
      request r{};
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) return;
        r = queue_.front();
        queue_.pop_front();
      }
      const auto s0 = std::chrono::steady_clock::now();
      nvml_.set_clock(r.gpu, r.to);
      const auto s1 = std::chrono::steady_clock::now();
      const unsigned int observed = nvml_.clock_mhz(r.gpu);
      std::lock_guard<std::mutex> lock(out_mutex_);
      out_.push_back({r.gpu, std::chrono::duration<double, std::milli>(r.posted - t0_).count(), r.from, r.to, observed,
                      std::chrono::duration<double, std::milli>(s1 - s0).count(), std::chrono::duration<double, std::milli>(s1 - t0_).count()});
    }
  }
  nvml_session& nvml_;
  std::vector<switch_record>& out_;
  std::mutex& out_mutex_;
  std::chrono::steady_clock::time_point t0_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<request> queue_;
  bool stopping_ = false;
  std::thread worker_;
};

// extra traced spans: kind "init" (batch-reset input kernel of one batch) and "shared_pull" (from the lane being ready to
// the read-only graph/W being resident on that GPU: CUDASTF's copy from the home instance, zero on the home GPU)
struct extra_trace
{
  std::string kind;
  int batch, gpu, lane;
  double start_ms, end_ms;
};

struct run_result
{
  double time_ms = 0;
  std::map<int, double> energy_mj; // per GPU
  double energy_total_mj = 0;
  std::vector<switch_record> switches;
  std::vector<std::array<double, 2>> task_ms; // per plan task: start, end (per-GPU event clock), only with --trace
  std::vector<extra_trace> extra; // batch-input initialization and shared-data pull spans, only with --trace
  std::vector<unsigned int> clocks_end; // per GPU observed clock at the end
  std::vector<std::array<double, 2>> sums; // per batch: (sum, sum of squares) of the last layer's output, with --checksum
  std::vector<float> samples; // per batch x kSamples indexed output values, with --checksum
};

constexpr int kSamples = 64;

// Position j of the indexed output check for a rows x features column-major output: the four corners, then rows
// and features spread by multiplicative hashing (covers both dimensions of the output, the same set for every plan).
__host__ __device__ inline void sample_position(const int j, const int rows, const int features, int& row, int& feature)
{
  if (j < 4)
  {
    row     = (j & 1) ? rows - 1 : 0;
    feature = (j & 2) ? features - 1 : 0;
    return;
  }
  row     = static_cast<int>((static_cast<unsigned long long>(j) * 2654435761ULL + 12345ULL) % static_cast<unsigned long long>(rows));
  feature = static_cast<int>((static_cast<unsigned long long>(j) * 40503ULL + 7ULL) % static_cast<unsigned long long>(features));
}

__global__ void gather_samples(const float* const v, const int rows, const int features, float* const out)
{
  const int j = static_cast<int>(threadIdx.x);
  if (j < kSamples)
  {
    int row = 0, feature = 0;
    sample_position(j, rows, features, row, feature);
    out[j] = v[static_cast<std::size_t>(row) + static_cast<std::size_t>(feature) * rows];
  }
}

// Batch-specific layer-0 input (row-major rows x features), so that a batch associated with another batch's buffer
// gives a different output.
__global__ void initialize_batch_input(float* const v, const std::size_t n, const int batch)
{
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) v[i] = 0.01F * static_cast<float>((i * 17 + 11 + static_cast<std::size_t>(batch) * 7919) % 251) / 251.0F;
}

// Accumulates sum and sum of squares of v[0..n) into out[0], out[1] (double atomics; the order of the atomic
// adds is not fixed, so two runs agree to rounding in double, which is far below the float differences looked for).
__global__ void accumulate_checksum(const float* const v, const std::size_t n, double* const out)
{
  __shared__ double s1[256], s2[256];
  double a = 0.0, b = 0.0;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
  {
    const double x = v[i];
    a += x;
    b += x * x;
  }
  s1[threadIdx.x] = a;
  s2[threadIdx.x] = b;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2)
  {
    if (threadIdx.x < stride)
    {
      s1[threadIdx.x] += s1[threadIdx.x + stride];
      s2[threadIdx.x] += s2[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0)
  {
    atomicAdd(out, s1[0]);
    atomicAdd(out + 1, s2[0]);
  }
}

struct csr_graph
{
  int rows = 0, nnz_per_row = 0;
  int *rp = nullptr, *ci = nullptr;
  float* av = nullptr;
};

struct dag_buffers
{
  int home = 0;
  int max_rows = 0;
  std::vector<csr_graph> graphs; // one per distinct (rows, nnz) shape
  std::vector<int> graph_of; // per batch: index into graphs
  float* w = nullptr;
  std::vector<float*> h, t, hout; // K slot buffers (H input, T, H output), each on the GPU that first uses its slot
  std::vector<int> slot_home; // per slot: that GPU (the simulator's "initial inputs resident where first used")
  std::size_t work_bytes = 0;
};

// Prints once per (gpu, lane) whether the task's stream really belongs to a green context.
void check_green(const std::string& tag, cudaStream_t s)
{
  static std::set<std::string> done;
  if (!done.insert(tag).second) return;
  CUgreenCtx gc = nullptr;
  const CUresult rc = cuStreamGetGreenCtx(static_cast<CUstream>(s), &gc);
  std::cout << "PLANNED_GCN_STF_CHECK " << tag << "_green_ctx=" << (rc == CUDA_SUCCESS && gc != nullptr ? "yes" : "no") << '\n';
}

run_result replay(const options& o, const plan_file& plan, std::map<int, gpu_state>& gpus, dag_buffers& buf, nvml_session& nvml,
                  bool timed, phase_logger& phases, long long iteration)
{
  const int K = plan.slots > 0 ? plan.slots : o.inflight;
  auto slot_of = [&](int batch) { return plan.slots > 0 ? plan.slot_of[batch] : batch % K; };
  const std::size_t dense = static_cast<std::size_t>(buf.max_rows) * o.features;
  run_result result;
  // initial clocks: each GPU starts at the clock of its first region (outside the timed window, as the
  // planned executor does), unless clocks are disabled
  std::map<int, unsigned int> current;
  for (const plan_task& t : plan.tasks)
    if (!current.count(t.gpu)) current[t.gpu] = o.allow_clocks ? t.mhz : 0U;
  if (o.allow_clocks)
  {
    for (const auto& [g, mhz] : current) nvml.set_clock(g, mhz);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  phases.mark("clock_set_and_settle", iteration); // from the previous mark (previous replay end or process setup)
  int last_layer = 0;
  for (const plan_task& t : plan.tasks) last_layer = std::max(last_layer, t.layer);
  for (const auto& [g, st] : gpus)
  {
    P_CHECK(cudaSetDevice(g));
    if (o.checksum && st.sums) P_CHECK(cudaMemset(st.sums, 0, 2 * sizeof(double) * static_cast<std::size_t>(plan.batches)));
    if (o.checksum && st.samples) P_CHECK(cudaMemset(st.samples, 0, sizeof(float) * kSamples * static_cast<std::size_t>(plan.batches)));
    P_CHECK(cudaDeviceSynchronize());
  }

  stream_ctx ctx;
  const data_place dp_home = o.shared_home == "host" ? data_place::host() : data_place::device(buf.home);
  auto lw = ctx.logical_data(buf.w, static_cast<std::size_t>(o.features) * o.features, dp_home);
  lw.set_symbol("W");
  std::vector<logical_data<slice<int>>> lrp, lci;
  std::vector<decltype(lw)> lav;
  for (std::size_t gi = 0; gi < buf.graphs.size(); ++gi)
  {
    const csr_graph& gr = buf.graphs[gi];
    const std::size_t nnz = static_cast<std::size_t>(gr.rows) * gr.nnz_per_row;
    lrp.push_back(ctx.logical_data(gr.rp, static_cast<std::size_t>(gr.rows + 1), dp_home));
    lci.push_back(ctx.logical_data(gr.ci, nnz, dp_home));
    lav.push_back(ctx.logical_data(gr.av, nnz, dp_home));
    lrp.back().set_symbol("rowptr" + std::to_string(gi));
    lci.back().set_symbol("colidx" + std::to_string(gi));
    lav.back().set_symbol("values" + std::to_string(gi));
  }
  std::vector<decltype(lw)> lh;
  std::vector<decltype(lw)> lt, lho;
  for (int k = 0; k < K; ++k)
  {
    const data_place dp_slot = data_place::device(buf.slot_home[k]);
    lh.push_back(ctx.logical_data(buf.h[k], dense, dp_slot));
    lt.push_back(ctx.logical_data(buf.t[k], dense, dp_slot));
    lho.push_back(ctx.logical_data(buf.hout[k], dense, dp_slot));
    // scratch buffers: their values do not matter across replays, so no write-back copy at finalize
    lh.back().set_write_back(false);
    lt.back().set_write_back(false);
    lho.back().set_write_back(false);
    lh.back().set_symbol("H" + std::to_string(k));
    lt.back().set_symbol("T" + std::to_string(k));
    lho.back().set_symbol("Hout" + std::to_string(k));
  }
  // one token per (gpu, lane): read by the lane's tasks, read-write by a clock switch (drain)
  std::map<int, std::array<decltype(ctx.token()), 2>> tokens;
  for (const int g : plan.gpus) tokens.emplace(g, std::array<decltype(ctx.token()), 2>{ctx.token(), ctx.token()});

  std::mutex log_mutex;
  std::vector<cudaEvent_t> ev_start, ev_end;
  if (o.trace)
  {
    ev_start.resize(plan.tasks.size(), nullptr);
    ev_end.resize(plan.tasks.size(), nullptr);
    for (std::size_t i = 0; i < plan.tasks.size(); ++i)
    {
      P_CHECK(cudaSetDevice(plan.tasks[i].gpu));
      P_CHECK(cudaEventCreate(&ev_start[i]));
      P_CHECK(cudaEventCreate(&ev_end[i]));
    }
  }
  P_CHECK(cudaSetDevice(buf.home));

  // extra trace spans: all events are created here, before the energy/time window opens, so tracing adds no CUDA API
  // work inside the window beyond the event records themselves
  std::vector<std::array<cudaEvent_t, 2>> ev_extra;
  std::vector<extra_trace> extra_meta;
  std::map<int, std::size_t> pull_index, init_index; // gpu -> prologue entry; batch -> init entry
  auto new_extra = [&](const std::string& kind, int batch, int gpu, int lane) {
    std::array<cudaEvent_t, 2> e{nullptr, nullptr};
    if (o.trace)
    {
      P_CHECK(cudaSetDevice(gpu));
      P_CHECK(cudaEventCreate(&e[0]));
      P_CHECK(cudaEventCreate(&e[1]));
    }
    ev_extra.push_back(e);
    extra_meta.push_back({kind, batch, gpu, lane, -1.0, -1.0});
    return ev_extra.size() - 1;
  };
  for (const int g : plan.gpus) pull_index[g] = new_extra("shared_pull", -1, g, 0);
  if (o.input_mode == "batch-reset")
    for (const plan_task& t : plan.tasks)
      if (t.spmm && t.layer == 0 && !init_index.count(t.batch)) init_index[t.batch] = new_extra("init", t.batch, t.gpu, t.lane);
  P_CHECK(cudaSetDevice(buf.home));

  std::map<int, unsigned long long> e0;
  phases.mark("checksum_reset_context_and_registration", iteration); // memsets + sync, stream_ctx, logical data, trace events
  for (const int g : plan.gpus) e0[g] = nvml.energy_mj(g);
  const auto t0 = std::chrono::steady_clock::now();
  std::unique_ptr<freq_daemon> daemon_owner;
  if (o.allow_clocks && o.switch_daemon) daemon_owner = std::make_unique<freq_daemon>(nvml, result.switches, log_mutex, t0);
  freq_daemon* daemon = daemon_owner.get();
  if (o.trace)
    for (auto& [g, st] : gpus)
    {
      P_CHECK(cudaSetDevice(g));
      P_CHECK(cudaEventRecord(st.base, nullptr));
    }
  P_CHECK(cudaSetDevice(buf.home));

  // prologue (always on, so traced and untraced replays execute the same schedule): every GPU pulls the read-only
  // graph/W before its first batch task, on lane 0. The marker takes the lane token read-write, so the pull task (token
  // read) is ordered strictly after it; with --trace the span from the marker's event to the pull task's start event is
  // the time from "lane ready" to "shared data resident on this GPU". That span is the copy CUDASTF performs before the
  // task body plus its issue latency; it does not separate transfer time from waiting, and it is ~0 on the home GPU in
  // gpu mode. Raw transfer rates come from the transfer profiler, not from this span.
  for (auto& [g, st] : gpus)
  {
    auto& tok = tokens.at(g);
    const data_place dp_g = data_place::device(g);
    const auto e = ev_extra[pull_index.at(g)];
    auto marker = ctx.task(st.place[0], tok[0].rw());
    marker.set_symbol("lane_ready[g" + std::to_string(g) + "]");
    marker->*[e](cudaStream_t s) {
      if (e[0]) static_cast<void>(cudaEventRecord(e[0], s));
    };
    auto pull = ctx.task(st.place[0], tok[0].read(), lw.read(dp_g));
    for (std::size_t gi = 0; gi < buf.graphs.size(); ++gi)
    {
      pull.add_deps(lrp[gi].read(dp_g), lci[gi].read(dp_g), lav[gi].read(dp_g));
    }
    pull.set_symbol("shared_pull[g" + std::to_string(g) + "]");
    pull->*[e](cudaStream_t s, auto) {
      if (e[1]) static_cast<void>(cudaEventRecord(e[1], s));
    };
  }
  P_CHECK(cudaSetDevice(buf.home));

  for (std::size_t i = 0; i < plan.tasks.size(); ++i)
  {
    const plan_task& t = plan.tasks[i];
    gpu_state& st = gpus.at(t.gpu);
    const data_place dp = data_place::device(t.gpu);
    const int k = slot_of(t.batch);
    auto& tok = tokens.at(t.gpu);
    // clock switch before the first task of a region at a new clock: drain both lanes of the GPU
    if (o.allow_clocks && current.at(t.gpu) != t.mhz)
    {
      const unsigned int from = current.at(t.gpu), to = t.mhz;
      const int g = t.gpu;
      // both tokens read-write: the switch runs after the previous region's tasks on this GPU and the next
      // region's tasks wait for it. Drain mode: the GPU idles for the whole NVML call. Daemon mode: the host
      // task only posts the request (microseconds), the next region starts at once and the clock lands
      // during its first tasks (NVML latency, measured as applied_ms - t_ms in switches.csv).
      if (daemon)
      {
        ctx.host_launch(tok[0].rw(), tok[1].rw())->*[daemon, g, from, to]() { daemon->post(g, from, to); };
      }
      else
      {
        ctx.host_launch(tok[0].rw(), tok[1].rw())->*[&nvml, &result, &log_mutex, t0, g, from, to]() {
          const auto s0 = std::chrono::steady_clock::now();
          nvml.set_clock(g, to);
          const auto s1 = std::chrono::steady_clock::now();
          const unsigned int observed = nvml.clock_mhz(g);
          std::lock_guard<std::mutex> lock(log_mutex);
          result.switches.push_back({g, std::chrono::duration<double, std::milli>(s0 - t0).count(), from, to, observed,
                                     std::chrono::duration<double, std::milli>(s1 - s0).count(),
                                     std::chrono::duration<double, std::milli>(s1 - t0).count()});
        };
      }
      current[t.gpu] = t.mhz;
    }
    auto& lin = (t.layer % 2 == 0) ? lh[k] : lho[k];
    auto& lout = (t.layer % 2 == 0) ? lho[k] : lh[k];
    const int gi = buf.graph_of[t.batch];
    const int rows_b = buf.graphs[gi].rows;
    const long long nnz_b = static_cast<long long>(rows_b) * buf.graphs[gi].nnz_per_row;
    const std::string tag = "gpu" + std::to_string(t.gpu) + "_lane" + std::to_string(t.lane);
    cudaEvent_t es = o.trace ? ev_start[i] : nullptr, ee = o.trace ? ev_end[i] : nullptr;
    if (o.input_mode == "batch-reset" && t.spmm && t.layer == 0)
    {
      // The same batch-specific input in verification and measurement, written after t0 and before its first
      // SpMM on the owning lane. Slot reuse and later reads depend on this write through logical_data.
      auto init = ctx.task(st.place[t.lane], tok[t.lane].read(), lin.write(dp));
      init.set_symbol("init[b" + std::to_string(t.batch) + "]");
      const std::size_t n_in = static_cast<std::size_t>(rows_b) * o.features;
      const int batch = t.batch;
      const auto e_init = ev_extra[init_index.at(t.batch)];
      init->*[n_in, batch, e_init](cudaStream_t s, auto v) {
        if (e_init[0]) static_cast<void>(cudaEventRecord(e_init[0], s));
        initialize_batch_input<<<static_cast<unsigned int>((n_in + 255) / 256), 256, 0, s>>>(v.data_handle(), n_in, batch);
        P_CHECK(cudaGetLastError());
        if (e_init[1]) static_cast<void>(cudaEventRecord(e_init[1], s));
      };
    }
    if (t.spmm)
    {
      auto task = ctx.task(st.place[t.lane], tok[t.lane].read(), lrp[gi].read(dp), lci[gi].read(dp), lav[gi].read(dp), lin.read(dp), lt[k].write(dp));
      task.set_symbol("spmm[b" + std::to_string(t.batch) + ",l" + std::to_string(t.layer) + "]");
      task->*[&, k, tag, es, ee, rows_b, nnz_b](cudaStream_t s, auto srp, auto sci, auto sav, auto sin, auto sto) {
        check_green(tag, s);
        if (es) static_cast<void>(cudaEventRecord(es, s));
        P_CUSPARSE(cusparseSetStream(st.cusparse, s));
        cusparseSpMatDescr_t mat;
        cusparseDnMatDescr_t bm, cm;
        // cuSPARSE descriptor APIs take void*; the read-only views are never written through
        P_CUSPARSE(cusparseCreateCsr(&mat, rows_b, rows_b, nnz_b, const_cast<int*>(srp.data_handle()), const_cast<int*>(sci.data_handle()),
                                     const_cast<float*>(sav.data_handle()), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                                     CUDA_R_32F));
        P_CUSPARSE(cusparseCreateDnMat(&bm, rows_b, o.features, o.features, const_cast<float*>(sin.data_handle()), CUDA_R_32F, CUSPARSE_ORDER_ROW));
        P_CUSPARSE(cusparseCreateDnMat(&cm, rows_b, o.features, o.features, sto.data_handle(), CUDA_R_32F, CUSPARSE_ORDER_ROW));
        const float alpha = 1.0F, beta = 0.0F;
        P_CUSPARSE(cusparseSpMM(st.cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat, bm, &beta, cm,
                                CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, st.work.at(k)));
        cusparseDestroyDnMat(cm);
        cusparseDestroyDnMat(bm);
        cusparseDestroySpMat(mat);
        if (ee) static_cast<void>(cudaEventRecord(ee, s));
      };
    }
    else
    {
      auto task = ctx.task(st.place[t.lane], tok[t.lane].read(), lt[k].read(dp), lw.read(dp), lout.write(dp));
      task.set_symbol("gemm[b" + std::to_string(t.batch) + ",l" + std::to_string(t.layer) + "]");
      const bool reduce_output = o.checksum && t.layer == last_layer;
      double* const sums_out = reduce_output ? st.sums + 2 * static_cast<std::size_t>(t.batch) : nullptr;
      float* const samples_out = reduce_output ? st.samples + static_cast<std::size_t>(kSamples) * t.batch : nullptr;
      task->*[&, tag, es, ee, rows_b, sums_out, samples_out](cudaStream_t s, auto sti, auto sw, auto so) {
        check_green(tag, s);
        if (es) static_cast<void>(cudaEventRecord(es, s));
        P_CUBLAS(cublasSetStream(st.cublas, s));
        const float alpha = 1.0F, beta = 0.0F;
        P_CUBLAS(cublasSgemm(st.cublas, CUBLAS_OP_N, CUBLAS_OP_N, rows_b, o.features, o.features, &alpha, sti.data_handle(), rows_b,
                             sw.data_handle(), o.features, &beta, so.data_handle(), rows_b));
        if (sums_out)
        {
          // the output of the pipeline's last layer, reduced on the stream that wrote it (same task, same lane)
          const std::size_t n = static_cast<std::size_t>(rows_b) * o.features;
          accumulate_checksum<<<1024, 256, 0, s>>>(so.data_handle(), n, sums_out);
          gather_samples<<<1, kSamples, 0, s>>>(so.data_handle(), rows_b, o.features, samples_out);
          P_CHECK(cudaGetLastError());
        }
        if (ee) static_cast<void>(cudaEventRecord(ee, s));
      };
    }
  }
  ctx.finalize();
  if (daemon_owner) daemon_owner->stop(); // every posted switch has been applied (the queue is drained)
  for (const int g : plan.gpus)
  {
    P_CHECK(cudaSetDevice(g));
    P_CHECK(cudaDeviceSynchronize());
  }
  result.time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  for (const int g : plan.gpus)
  {
    result.clocks_end.push_back(nvml.clock_mhz(g));
    result.energy_mj[g] = static_cast<double>(nvml.energy_mj(g) - e0[g]);
    result.energy_total_mj += result.energy_mj[g];
  }
  // contains the legacy window [e0, energy reads]: init/shared_pull extras, compute, ctx.finalize(), device sync
  phases.mark("window", iteration);
  if (o.checksum)
  {
    // every batch's last layer ran on exactly one GPU, so its entry is non-zero in one GPU's array: add them up
    result.sums.assign(static_cast<std::size_t>(plan.batches), {0.0, 0.0});
    std::vector<double> host(2 * static_cast<std::size_t>(plan.batches));
    for (const int g : plan.gpus)
    {
      P_CHECK(cudaSetDevice(g));
      P_CHECK(cudaMemcpy(host.data(), gpus.at(g).sums, host.size() * sizeof(double), cudaMemcpyDeviceToHost));
      for (int b = 0; b < plan.batches; ++b)
      {
        result.sums[b][0] += host[2 * static_cast<std::size_t>(b)];
        result.sums[b][1] += host[2 * static_cast<std::size_t>(b) + 1];
      }
    }
    // each batch's samples are written by the one GPU that ran its last layer; the others hold zeros
    result.samples.assign(static_cast<std::size_t>(kSamples) * plan.batches, 0.0F);
    std::vector<float> host_samples(result.samples.size());
    for (const int g : plan.gpus)
    {
      P_CHECK(cudaSetDevice(g));
      P_CHECK(cudaMemcpy(host_samples.data(), gpus.at(g).samples, host_samples.size() * sizeof(float), cudaMemcpyDeviceToHost));
      for (std::size_t x = 0; x < host_samples.size(); ++x) result.samples[x] += host_samples[x];
    }
  }
  if (o.trace)
  {
    result.task_ms.resize(plan.tasks.size());
    for (std::size_t i = 0; i < plan.tasks.size(); ++i)
    {
      const int g = plan.tasks[i].gpu;
      P_CHECK(cudaSetDevice(g));
      float a = 0, b = 0;
      // events on green-context streams may be unsupported: report -1 instead of failing the run
      if (cudaEventElapsedTime(&a, gpus.at(g).base, ev_start[i]) != cudaSuccess) a = -1;
      if (cudaEventElapsedTime(&b, gpus.at(g).base, ev_end[i]) != cudaSuccess) b = -1;
      static_cast<void>(cudaGetLastError());
      result.task_ms[i] = {a, b};
      P_CHECK(cudaEventDestroy(ev_start[i]));
      P_CHECK(cudaEventDestroy(ev_end[i]));
    }
    for (std::size_t i = 0; i < ev_extra.size(); ++i)
    {
      extra_trace x = extra_meta[i];
      P_CHECK(cudaSetDevice(x.gpu));
      float a = 0, b = 0;
      if (cudaEventElapsedTime(&a, gpus.at(x.gpu).base, ev_extra[i][0]) != cudaSuccess) a = -1;
      if (cudaEventElapsedTime(&b, gpus.at(x.gpu).base, ev_extra[i][1]) != cudaSuccess) b = -1;
      static_cast<void>(cudaGetLastError());
      x.start_ms = a;
      x.end_ms = b;
      result.extra.push_back(x);
      P_CHECK(cudaEventDestroy(ev_extra[i][0]));
      P_CHECK(cudaEventDestroy(ev_extra[i][1]));
    }
  }
  P_CHECK(cudaSetDevice(buf.home));
  phases.mark("post_window_readback", iteration); // --checksum readback, --trace event readout (empty otherwise)
  static_cast<void>(timed);
  return result;
}
} // namespace

int main(int argc, char** argv)
{
  try
  {
    const options o = parse(argc, argv);
    P_CU(cuInit(0));
    const plan_file plan = read_plan(o.plan);
    validate_plan_options(o, plan);
    nvml_session nvml;
    // --phase-log: NVML handles are taken before the per-GPU setup so that it can be measured (add() is repeated, idempotent)
    if (o.phase_log)
      for (const int g : plan.gpus) nvml.add(g);
    phase_logger phases(o.phase_log, nvml, plan.gpus);
    std::map<int, gpu_state> gpus;
    for (const int g : plan.gpus)
    {
      P_CHECK(cudaSetDevice(g));
      P_CHECK(cudaFree(nullptr));
      nvml.add(g);
      gpu_state st;
      st.device = g;
      st.place = {exec_place::device(g), exec_place::device(g)};
      const int sms = plan.lane_sms.at(g);
      if (sms > 0)
      {
        st.parts = std::make_unique<partitions>(g, sms);
        st.sms_a = st.parts->sms_a;
        st.sms_b = st.parts->sms_b;
        st.view_a = std::make_unique<green_ctx_view>(st.parts->a, stream_pool(8), g);
        st.view_b = std::make_unique<green_ctx_view>(st.parts->b, stream_pool(8), g);
        st.place = {exec_place::green_ctx(*st.view_a), exec_place::green_ctx(*st.view_b)};
      }
      P_CUSPARSE(cusparseCreate(&st.cusparse));
      P_CUBLAS(cublasCreate(&st.cublas));
      P_CHECK(cudaEventCreate(&st.base));
      if (o.checksum) P_CHECK(cudaMalloc(&st.sums, 2 * sizeof(double) * static_cast<std::size_t>(plan.batches)));
      if (o.checksum) P_CHECK(cudaMalloc(&st.samples, sizeof(float) * kSamples * static_cast<std::size_t>(plan.batches)));
      gpus.emplace(g, std::move(st));
    }
    phases.mark("gpu_state", -1); // contexts, green contexts, cuSPARSE/cuBLAS handles, checksum buffers
    // DAG buffers on the home GPU (the first GPU of the plan); K initial inputs
    dag_buffers buf;
    buf.home = plan.gpus.front();
    P_CHECK(cudaSetDevice(buf.home));
    // per-batch graph shapes: the plan's rows/nnz columns, else the options
    std::map<std::pair<int, int>, int> graph_index;
    buf.graph_of.assign(plan.batches, -1);
    for (const plan_task& t : plan.tasks)
    {
      const std::pair<int, int> shape{t.rows > 0 ? t.rows : o.rows, t.nnz > 0 ? t.nnz : o.nnz};
      auto it = graph_index.find(shape);
      if (it == graph_index.end())
      {
        it = graph_index.emplace(shape, static_cast<int>(buf.graphs.size())).first;
        buf.graphs.push_back({shape.first, shape.second, nullptr, nullptr, nullptr});
      }
      if (buf.graph_of[t.batch] >= 0 && buf.graph_of[t.batch] != it->second) throw std::runtime_error("shape differs within one batch");
      buf.graph_of[t.batch] = it->second;
    }
    for (const csr_graph& gr : buf.graphs) buf.max_rows = std::max(buf.max_rows, gr.rows);
    const std::size_t dense = static_cast<std::size_t>(buf.max_rows) * o.features;
    // memory footprint: CUDASTF keeps an instance of every slot buffer on every GPU that touches the slot
    // (3 buffers of max_rows x features floats per slot), plus the graphs and W replicated on every GPU.
    // A plan that migrates batches across GPUs can exceed device memory; cudaMallocAsync then fails
    // inside CUDASTF and the context teardown segfaults, so refuse such plans up front.
    {
      const int K0 = plan.slots > 0 ? plan.slots : o.inflight;
      std::map<int, std::set<int>> slots_touched;
      for (const plan_task& t : plan.tasks) slots_touched[t.gpu].insert(plan.slots > 0 ? plan.slot_of[t.batch] : t.batch % K0);
      std::size_t graph_bytes = static_cast<std::size_t>(o.features) * o.features * sizeof(float);
      for (const csr_graph& gr : buf.graphs)
        graph_bytes += static_cast<std::size_t>(gr.rows + 1) * sizeof(int) + static_cast<std::size_t>(gr.rows) * gr.nnz_per_row * (sizeof(int) + sizeof(float));
      for (const auto& [g, slots] : slots_touched)
      {
        std::size_t free_bytes = 0, total_bytes = 0;
        P_CHECK(cudaSetDevice(g));
        P_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const std::size_t need = slots.size() * 3 * dense * sizeof(float) + graph_bytes + 2 * (512ull << 20); // + workspaces
        std::cout << "  gpu" << g << " touches " << slots.size() << " slots: needs ~" << (need >> 30) << " GB of " << (free_bytes >> 30) << " GB free\n";
        if (need > free_bytes)
          throw std::runtime_error("plan exceeds device memory on gpu " + std::to_string(g) + ": " + std::to_string(slots.size()) + " slots x 3 buffers of "
                                   + std::to_string((dense * sizeof(float)) >> 20) + " MB + graphs = " + std::to_string(need >> 20) + " MB, free "
                                   + std::to_string(free_bytes >> 20) + " MB (batches migrate across too many GPUs; keep a batch's chain on one GPU or use fewer slots)");
      }
      P_CHECK(cudaSetDevice(buf.home));
    }
    auto alloc = [&](float** p, std::size_t n, float scale) {
      P_CHECK(cudaMalloc(p, n * sizeof(float)));
      initialize_values<<<(n + 255) / 256, 256>>>(*p, n, scale);
      P_CHECK(cudaGetLastError());
    };
    const int K = plan.slots > 0 ? plan.slots : o.inflight;
    buf.h.resize(K);
    buf.t.resize(K);
    buf.hout.resize(K);
    buf.slot_home.assign(K, -1);
    for (const plan_task& t : plan.tasks)
    {
      const int k = plan.slots > 0 ? plan.slot_of[t.batch] : t.batch % K;
      if (t.spmm && t.layer == 0 && buf.slot_home[k] < 0) buf.slot_home[k] = t.gpu; // tasks are in start order
    }
    for (int& g : buf.slot_home)
      if (g < 0) g = buf.home;
    for (int k = 0; k < K; ++k)
    {
      P_CHECK(cudaSetDevice(buf.slot_home[k]));
      alloc(&buf.h[k], dense, 0.01F);
      alloc(&buf.t[k], dense, 0.0F);
      alloc(&buf.hout[k], dense, 0.0F);
    }
    P_CHECK(cudaSetDevice(buf.home));
    alloc(&buf.w, static_cast<std::size_t>(o.features) * o.features, 0.002F);
    for (csr_graph& gr : buf.graphs)
    {
      const long long nnz = static_cast<long long>(gr.rows) * gr.nnz_per_row;
      P_CHECK(cudaMalloc(&gr.rp, static_cast<std::size_t>(gr.rows + 1) * sizeof(int)));
      P_CHECK(cudaMalloc(&gr.ci, static_cast<std::size_t>(nnz) * sizeof(int)));
      P_CHECK(cudaMalloc(&gr.av, static_cast<std::size_t>(nnz) * sizeof(float)));
      initialize_csr<<<(std::max<long long>(gr.rows + 1, nnz) + 255) / 256, 256>>>(gr.rp, gr.ci, gr.av, gr.rows, gr.rows, gr.nnz_per_row);
      P_CHECK(cudaGetLastError());
    }
    P_CHECK(cudaDeviceSynchronize());
    // SpMM workspace: the largest over the shapes, one workspace per (gpu, lane)
    for (const csr_graph& gr : buf.graphs)
    {
      const long long nnz = static_cast<long long>(gr.rows) * gr.nnz_per_row;
      cusparseSpMatDescr_t mat;
      cusparseDnMatDescr_t bm, cm;
      P_CUSPARSE(cusparseCreateCsr(&mat, gr.rows, gr.rows, nnz, gr.rp, gr.ci, gr.av, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
      // bufferSize only inspects shapes: any device pointer of the right shape will do
      float* probe = buf.h[0];
      P_CUSPARSE(cusparseCreateDnMat(&bm, gr.rows, o.features, o.features, probe, CUDA_R_32F, CUSPARSE_ORDER_ROW));
      P_CUSPARSE(cusparseCreateDnMat(&cm, gr.rows, o.features, o.features, probe, CUDA_R_32F, CUSPARSE_ORDER_ROW));
      const float alpha = 1.0F, beta = 0.0F;
      std::size_t bytes = 0;
      P_CUSPARSE(cusparseSpMM_bufferSize(gpus.at(buf.home).cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat, bm,
                                         &beta, cm, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &bytes));
      buf.work_bytes = std::max(buf.work_bytes, bytes);
      std::cout << "  spmm_buffer " << gr.rows << "x" << gr.nnz_per_row << " = " << bytes << " bytes\n";
      cusparseDestroyDnMat(cm);
      cusparseDestroyDnMat(bm);
      cusparseDestroySpMat(mat);
    }
    if (o.shared_home == "host")
    {
      // generated on the home GPU above; moved to pinned host memory so that CUDASTF's copies to every GPU come from
      // the host instance (its first valid instance) instead of a device-to-device peer copy
      auto to_host = [&](auto** p, std::size_t bytes) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        T* h = nullptr;
        P_CHECK(cudaMallocHost(&h, bytes));
        P_CHECK(cudaMemcpy(h, *p, bytes, cudaMemcpyDeviceToHost));
        P_CHECK(cudaFree(*p));
        *p = h;
      };
      to_host(&buf.w, static_cast<std::size_t>(o.features) * o.features * sizeof(float));
      for (csr_graph& gr : buf.graphs)
      {
        const std::size_t nnz = static_cast<std::size_t>(gr.rows) * gr.nnz_per_row;
        to_host(&gr.rp, static_cast<std::size_t>(gr.rows + 1) * sizeof(int));
        to_host(&gr.ci, nnz * sizeof(int));
        to_host(&gr.av, nnz * sizeof(float));
      }
    }
    for (auto& [g, st] : gpus)
    {
      P_CHECK(cudaSetDevice(g));
      const int K_work = plan.slots > 0 ? plan.slots : o.inflight;
      st.work.assign(static_cast<std::size_t>(K_work), nullptr);
      for (int k = 0; k < K_work; ++k) P_CHECK(cudaMalloc(&st.work[k], std::max<std::size_t>(buf.work_bytes, 1)));
    }
    P_CHECK(cudaSetDevice(buf.home));
    if (o.phase_log)
      for (const int g : plan.gpus)
      {
        P_CHECK(cudaSetDevice(g));
        P_CHECK(cudaDeviceSynchronize()); // phase-log only: close the phase after the initialisation kernels
      }
    P_CHECK(cudaSetDevice(buf.home));
    phases.mark("dag_buffers", -1); // memory check, slot/graph/W allocation and initialisation, SpMM workspaces

    std::cout << "PLANNED_GCN_STF plan=" << o.plan_name << " gpus=" << plan.gpus.size() << " tasks=" << plan.tasks.size() << " batches=" << plan.batches
              << " layers=" << plan.layers << " slots=" << K << (plan.slots > 0 ? " (plan)" : " (batch % K)") << " clocks=" << (o.allow_clocks ? "plan" : "ignored") << " switch_mode=" << (o.switch_daemon ? "daemon" : "drain")
              << " input_mode=" << o.input_mode << " shared_home=" << o.shared_home << " mode=" << (o.checksum ? "verification" : "measurement") << '\n';
    for (const auto& [g, st] : gpus)
      std::cout << "  gpu" << g << " split=" << st.sms_a << "/" << st.sms_b << '\n';
    std::cout << "  graphs:";
    for (const csr_graph& gr : buf.graphs) std::cout << ' ' << gr.rows << "x" << gr.nnz_per_row;
    std::cout << "\n  slot homes:";
    for (const int g : buf.slot_home) std::cout << ' ' << g;
    std::cout << '\n';

    long long replay_index = 0; // phases.csv: iterations 0..warmup-1 are warm-up replays
    for (int w = 0; w < o.warmup; ++w) replay(o, plan, gpus, buf, nvml, false, phases, replay_index++);
    std::vector<run_result> results;
    for (int r = 0; r < o.repeats; ++r) results.push_back(replay(o, plan, gpus, buf, nvml, true, phases, replay_index++));
    if (o.allow_clocks)
      for (const int g : plan.gpus) nvml.set_clock(g, 0);
    phases.mark("clock_reset", -1);

    std::filesystem::create_directories(o.output);
    auto open_append = [&](const std::string& name, const std::string& header) {
      const auto path = o.output / name;
      const bool fresh = !std::filesystem::exists(path) || std::filesystem::file_size(path) == 0;
      std::ofstream out(path, std::ios::app);
      if (fresh) out << header << '\n';
      return out;
    };
    {
      auto out = open_append("raw_runs.csv", "plan,repeat,gpus,slots,batches,layers,rows,features,time_ms,energy_mj,per_gpu_energy_mj,switches,clocks_end_mhz,gpu_name");
      for (std::size_t i = 0; i < results.size(); ++i)
      {
        std::string per, clk;
        for (const int g : plan.gpus)
        {
          per += (per.empty() ? "" : ";") + std::to_string(g) + "=" + std::to_string(static_cast<long long>(results[i].energy_mj.at(g)));
        }
        for (const unsigned int c : results[i].clocks_end) clk += (clk.empty() ? "" : ";") + std::to_string(c);
        out << o.plan_name << ',' << i << ',' << plan.gpus.size() << ',' << K << ',' << plan.batches << ',' << plan.layers << ',' << buf.max_rows << ','
            << o.features << ',' << std::setprecision(17) << results[i].time_ms << ',' << results[i].energy_total_mj << ',' << per << ','
            << results[i].switches.size() << ',' << clk << ',' << nvml.name() << '\n';
      }
    }
    {
      auto out = open_append("switches.csv", "plan,repeat,gpu,t_ms,from_mhz,to_mhz,observed_mhz,cost_ms,applied_ms");
      for (std::size_t i = 0; i < results.size(); ++i)
        for (const switch_record& s : results[i].switches)
          out << o.plan_name << ',' << i << ',' << s.gpu << ',' << s.t_ms << ',' << s.from_mhz << ',' << s.to_mhz << ',' << s.observed_mhz << ',' << s.cost_ms << ',' << s.applied_ms << '\n';
    }
    if (o.checksum)
    {
      auto out = open_append("checksums.csv", "plan,repeat,batch,rows,sum,sum_of_squares");
      for (std::size_t i = 0; i < results.size(); ++i)
        for (int b = 0; b < plan.batches; ++b)
          out << o.plan_name << ',' << i << ',' << b << ',' << buf.graphs[buf.graph_of[b]].rows << ',' << std::setprecision(17) << results[i].sums[b][0] << ','
              << results[i].sums[b][1] << '\n';
      auto samp = open_append("samples.csv", "plan,repeat,batch,rows,index,row,feature,value");
      for (std::size_t i = 0; i < results.size(); ++i)
        for (int b = 0; b < plan.batches; ++b)
        {
          const int rows_b = buf.graphs[buf.graph_of[b]].rows;
          for (int j = 0; j < kSamples; ++j)
          {
            int row = 0, feature = 0;
            sample_position(j, rows_b, o.features, row, feature);
            samp << o.plan_name << ',' << i << ',' << b << ',' << rows_b << ',' << j << ',' << row << ',' << feature << ',' << std::setprecision(9)
                 << results[i].samples[static_cast<std::size_t>(kSamples) * b + j] << '\n';
          }
        }
    }
    if (o.trace)
    {
      auto out = open_append("task_trace.csv", "plan,repeat,task_id,kind,batch,layer,region_id,gpu,lane,start_ms,end_ms");
      for (std::size_t i = 0; i < results.size(); ++i)
        for (std::size_t j = 0; j < plan.tasks.size(); ++j)
        {
          const plan_task& t = plan.tasks[j];
          out << o.plan_name << ',' << i << ',' << t.task_id << ',' << (t.spmm ? "spmm" : "gemm") << ',' << t.batch << ',' << t.layer << ',' << t.region << ','
              << t.gpu << ',' << t.lane << ',' << results[i].task_ms[j][0] << ',' << results[i].task_ms[j][1] << '\n';
        }
      for (std::size_t i = 0; i < results.size(); ++i)
        for (const extra_trace& x : results[i].extra)
          out << o.plan_name << ',' << i << ",-1," << x.kind << ',' << x.batch << ",-1,-1," << x.gpu << ',' << x.lane << ',' << x.start_ms << ',' << x.end_ms << '\n';
    }
    {
      const auto metadata_path = o.output / (o.plan_name + ".execution.txt");
      const auto temporary_path = o.output / (o.plan_name + ".execution.txt.tmp");
      std::ofstream metadata(temporary_path);
      if (!metadata) throw std::runtime_error("cannot write execution metadata " + temporary_path.string());
      metadata << "schema_version=1\nstatus=PASS\nplan=" << o.plan_name
               << "\nmode=" << (o.checksum ? "verification" : "measurement")
               << "\nvalidation_scope=execution-completed; numerical outputs require compare_checksums.py"
               << "\ninput_mode=" << o.input_mode << "\nshared_home=" << o.shared_home << "\nshared_pull_prologue=1\ntrace_extra_kinds=init;shared_pull\ntrace_extra_events_created=before-window" 
               << "\ninitialization_timing=" << (o.input_mode == "batch-reset" ? "inside-window" : "not-per-batch")
               << "\nrows=" << buf.max_rows << "\nnnz_per_row=" << o.nnz << "\nfeatures=" << o.features
               << "\nbatches=" << plan.batches << "\nlayers=" << plan.layers << "\ntasks=" << plan.tasks.size() << "\nslots=" << K
               << "\nrepeats=" << o.repeats << "\nwarmup=" << o.warmup
               << "\ntrace=" << (o.trace ? 1 : 0) << "\nallow_clocks=" << (o.allow_clocks ? 1 : 0)
               << "\nswitch_mode=" << (o.switch_daemon ? "daemon" : "drain")
               << "\nsamples_per_batch=" << kSamples
               << "\nwarmup_outputs_recorded=0\nchecksum_gpu_work_in_window=" << (o.checksum ? 1 : 0)
               << "\nchecksum_readback_timing=" << (o.checksum ? "outside-window" : "absent")
               << "\nbatch_shapes=";
      for (int b = 0; b < plan.batches; ++b)
      {
        const auto& graph = buf.graphs[buf.graph_of[b]];
        metadata << (b ? ";" : "") << b << ':' << graph.rows << ':' << graph.nnz_per_row;
      }
      metadata << "\nbatch_slots=";
      for (int b = 0; b < plan.batches; ++b)
        metadata << (b ? ";" : "") << b << ':' << (plan.slots > 0 ? plan.slot_of[b] : b % K);
      metadata << "\nslot_homes=";
      for (int k = 0; k < K; ++k) metadata << (k ? ";" : "") << k << ':' << buf.slot_home[k];
      metadata << '\n';
      metadata.close();
      if (!metadata) throw std::runtime_error("failed to write execution metadata " + temporary_path.string());
      std::filesystem::rename(temporary_path, metadata_path);
    }
    phases.mark("result_export", -1);
    phases.write(o.output / "phases.csv", o.plan_name);
    std::cout << "PLANNED_GCN_STF_PASS plan=" << o.plan_name << " time_ms=" << results.front().time_ms << " energy_J=" << results.front().energy_total_mj / 1000
              << " switches=" << results.front().switches.size() << '\n';
    return 0;
  }
  catch (const std::exception& e)
  {
    std::cerr << "PLANNED_GCN_STF_FAIL: " << e.what() << '\n';
    return 1;
  }
}
