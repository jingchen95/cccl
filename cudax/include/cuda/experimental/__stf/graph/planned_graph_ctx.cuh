//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL___STF_GRAPH_PLANNED_GRAPH_CTX_CUH
#define _CUDA_EXPERIMENTAL___STF_GRAPH_PLANNED_GRAPH_CTX_CUH

#include <cuda/std/detail/__config>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/experimental/__stf/allocators/block_allocator.cuh>
#include <cuda/experimental/__stf/graph/graph_ctx.cuh>
#include <cuda/experimental/__stf/graph/logical_task_graph.cuh>
#include <cuda/experimental/__stf/utility/scope_guard.cuh>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::stf
{
template <typename... _Deps>
class planned_graph_task;

//! @brief Selects the transport used for deferred copies between independently launched GPU regions.
enum class region_peer_copy_mode
{
  staged,
  direct
};

namespace reserved
{
class __planned_graph_allocation_owner
{
  struct __buffer
  {
    void* __pointer_;
    ::std::size_t __size_;
    data_place __place_;
  };

public:
  _CCCL_HOST_API ~__planned_graph_allocation_owner()
  {
    ::cuda::experimental::stf::on_throw(::std::abort) << [this] {
      __clear();
    };
  }

  _CCCL_HOST_API void __remember(void* __pointer, const ::std::size_t __size, const data_place& __place)
  {
    __buffers_.push_back(__buffer{__pointer, __size, __place});
  }

  _CCCL_HOST_API void __clear()
  {
    if (__cleared_)
    {
      return;
    }
    for (auto __it = __buffers_.rbegin(); __it != __buffers_.rend(); ++__it)
    {
      if (__it->__place_.is_device())
      {
        const exec_place_scope __scope(exec_place::device(device_ordinal(__it->__place_)));
        ::cuda::experimental::stf::cuda_try(cudaFree(__it->__pointer_));
      }
      else
      {
        __it->__place_.deallocate(__it->__pointer_, __it->__size_);
      }
    }
    __buffers_.clear();
    __cleared_ = true;
  }

private:
  ::std::vector<__buffer> __buffers_;
  bool __cleared_ = false;
};

class __planned_graph_allocation_adapter
{
  using __owner = __planned_graph_allocation_owner;

  class __allocator final : public block_allocator_interface
  {
  public:
    _CCCL_HOST_API explicit __allocator(::std::shared_ptr<__owner> __owner)
        : __owner_(::std::move(__owner))
    {}

    _CCCL_HOST_API void* allocate(
      backend_ctx_untyped&, const data_place& __place, ::std::ptrdiff_t& __size, event_list&) override
    {
      void* __pointer = nullptr;
      if (__place.is_device())
      {
        const exec_place_scope __scope(exec_place::device(device_ordinal(__place)));
        ::cuda::experimental::stf::cuda_try(cudaMalloc(&__pointer, static_cast<::std::size_t>(__size)));
      }
      else
      {
        __pointer = __place.allocate(__size);
      }
      __owner_->__remember(__pointer, static_cast<::std::size_t>(__size), __place);
      return __pointer;
    }

    _CCCL_HOST_API void deallocate(
      backend_ctx_untyped&, const data_place&, event_list&, void*, ::std::size_t) override
    {}

    [[nodiscard]] _CCCL_HOST_API event_list deinit(backend_ctx_untyped&) override
    {
      return event_list();
    }

    [[nodiscard]] _CCCL_HOST_API ::std::string to_string() const override
    {
      return "planned graph multi-device allocation adapter";
    }

  private:
    ::std::shared_ptr<__owner> __owner_;
  };

public:
  template <typename _Context>
  _CCCL_HOST_API __planned_graph_allocation_adapter(_Context& __context, ::std::shared_ptr<__owner> __owner)
      : __owner_(::std::move(__owner))
      , __allocator_(block_allocator<__allocator>(__context, __owner_))
  {}

  [[nodiscard]] _CCCL_HOST_API block_allocator_untyped& __allocator_handle()
  {
    return __allocator_;
  }

private:
  ::std::shared_ptr<__owner> __owner_;
  block_allocator_untyped __allocator_;
};

class __planned_task_payload_base
{
public:
  _CCCL_HOST_API __planned_task_payload_base(exec_place __place,
                                             ::std::string __symbol,
                                             ::std::string __type,
                                             task_dep_vector_untyped __dependencies)
      : __place_(::std::move(__place))
      , __symbol_(::std::move(__symbol))
      , __type_(::std::move(__type))
      , __dependencies_(::std::move(__dependencies))
  {}

  _CCCL_HOST_API virtual ~__planned_task_payload_base() = default;

  [[nodiscard]] _CCCL_HOST_API const exec_place& __place() const noexcept
  {
    return __place_;
  }

  [[nodiscard]] _CCCL_HOST_API const task_dep_vector_untyped& __dependencies() const noexcept
  {
    return __dependencies_;
  }

  [[nodiscard]] _CCCL_HOST_API logical_task_node __metadata(const logical_task_id __id) const
  {
    logical_task_node __result;
    __result.id                   = __id;
    __result.symbol               = __symbol_.empty() ? "task " + ::std::to_string(__id) : __symbol_;
    __result.type                 = __type_;
    __result.requested_exec_place = __place_.to_string();
    __result.dependencies.reserve(__dependencies_.size());
    for (const auto& __dependency : __dependencies_)
    {
      const logical_data_untyped __data = __dependency.get_data();
      __result.dependencies.push_back(logical_task_dependency{
        __data.get_unique_id(),
        __data.get_symbol(),
        __dependency.get_access_mode(),
        __dependency.get_dplace().to_string()});
    }
    return __result;
  }

  _CCCL_HOST_API virtual cudaGraphNode_t
  __materialize(graph_task<>& __region_task,
                cudaGraph_t __region_graph,
                async_resources_handle& __resources,
                const ::std::vector<::std::size_t>& __dependency_indices,
                const ::std::vector<cudaGraphNode_t>& __predecessors) = 0;

private:
  exec_place __place_;
  ::std::string __symbol_;
  ::std::string __type_;
  task_dep_vector_untyped __dependencies_;
};

template <typename _Fun, typename... _Deps>
class __planned_task_payload final : public __planned_task_payload_base
{
public:
  _CCCL_HOST_API __planned_task_payload(exec_place __place,
                                        ::std::string __symbol,
                                        _Fun __fun,
                                        const task_dep<_Deps>&... __dependencies)
      : __planned_task_payload_base(
          ::std::move(__place), ::std::move(__symbol), "cuda_task", task_dep_vector_untyped{__dependencies...})
      , __fun_(::std::move(__fun))
  {}

  _CCCL_HOST_API cudaGraphNode_t __materialize(
    graph_task<>& __region_task,
    cudaGraph_t __region_graph,
    async_resources_handle& __resources,
    const ::std::vector<::std::size_t>& __dependency_indices,
    const ::std::vector<cudaGraphNode_t>& __predecessors) override
  {
    constexpr bool __stream_deps = ::cuda::std::is_invocable_v<_Fun, cudaStream_t, _Deps...>;
    constexpr bool __stream_non_void =
      is_applicable_v<_Fun, remove_void_interface_from_pack_t<cudaStream_t, _Deps...>>;
    constexpr bool __graph_deps = ::cuda::std::is_invocable_v<_Fun, cudaGraph_t, _Deps...>;
    constexpr bool __graph_non_void =
      is_applicable_v<_Fun, remove_void_interface_from_pack_t<cudaGraph_t, _Deps...>>;
    static_assert(
      __stream_deps || __stream_non_void || __graph_deps || __graph_non_void,
      "planned_graph_ctx task callable must match a graph_ctx stream or graph task signature");

    cudaGraph_t __task_graph = nullptr;
    if constexpr (__stream_deps || __stream_non_void)
    {
      const cudaStream_t __stream =
        __region_task.get_exec_place().getStream(__resources.get_place_resources(), true).stream;
      ::cuda::experimental::stf::cuda_try<cudaStreamBeginCapture>(__stream, cudaStreamCaptureModeRelaxed);
      SCOPE(fail)
      {
        cudaGraph_t __discarded = nullptr;
        cuda_safe_call(cudaStreamEndCapture(__stream, &__discarded));
        if (__discarded != nullptr)
        {
          cuda_safe_call(cudaGraphDestroy(__discarded));
        }
      };
      __invoke(__region_task, __stream, __dependency_indices);
      __task_graph = ::cuda::experimental::stf::cuda_try<cudaStreamEndCapture>(__stream);
    }
    else
    {
      __task_graph = ::cuda::experimental::stf::cuda_try<cudaGraphCreate>(0u);
      SCOPE(fail)
      {
        cuda_safe_call(cudaGraphDestroy(__task_graph));
      };
      __invoke(__region_task, __task_graph, __dependency_indices);
    }

    SCOPE(exit)
    {
      cuda_safe_call(cudaGraphDestroy(__task_graph));
    };

    cudaGraphNode_t __task_node = nullptr;
    cuda_safe_call(cudaGraphAddChildGraphNode(
      &__task_node, __region_graph, __predecessors.data(), __predecessors.size(), __task_graph));
    return __task_node;
  }

private:
  template <typename _Handle>
  _CCCL_HOST_API void __invoke(graph_task<>& __region_task,
                               _Handle __handle,
                               const ::std::vector<::std::size_t>& __dependency_indices)
  {
    if (__dependency_indices.size() != sizeof...(_Deps))
    {
      throw ::std::logic_error("planned task dependency mapping has the wrong size");
    }
    auto __typed_dependencies =
      ::cuda::experimental::stf::make_tuple_indexwise<sizeof...(_Deps)>([&](auto __index) {
        using __dependency_type = ::std::tuple_element_t<decltype(__index)::value, ::std::tuple<_Deps...>>;
        return __region_task.template get<__dependency_type>(__dependency_indices[decltype(__index)::value]);
      });

    if constexpr (::cuda::std::is_invocable_v<_Fun, _Handle, _Deps...>)
    {
      ::std::apply(
        __fun_, ::cuda::experimental::stf::tuple_prepend(__handle, ::std::move(__typed_dependencies)));
    }
    else
    {
      ::std::apply(
        __fun_,
        ::cuda::experimental::stf::tuple_prepend(
          __handle,
          ::cuda::experimental::stf::reserved::remove_void_interface(::std::move(__typed_dependencies))));
    }
  }

  _Fun __fun_;
};

struct __region_data_state
{
  _CCCL_HOST_API __region_data_state(const region_id __region, const task_dep_untyped& __dependency)
      : __dependency_(__dependency)
  {
    const logical_data_untyped __data = __dependency.get_data();
    __metadata_.region                = __region;
    __metadata_.data_id               = __data.get_unique_id();
    __metadata_.data_symbol           = __data.get_symbol();
  }

  task_dep_untyped __dependency_;
  region_data_dependency __metadata_;
  bool __produced_ = false;
  bool __wrote_    = false;
};

struct __region_materialization
{
  _CCCL_HOST_API explicit __region_materialization(exec_place __place)
      : __place_(::std::move(__place))
  {}

  exec_place __place_;
  ::std::vector<logical_task_id> __tasks_;
  task_dep_vector_untyped __boundary_dependencies_;
  ::std::unordered_map<logical_task_id, ::std::vector<::std::size_t>> __task_dependency_indices_;
  ::std::vector<region_data_dependency> __data_dependencies_;
  ::std::vector<graph_deferred_peer_copy> __peer_copies_;
};

class __planned_peer_copy_recorder final : public graph_peer_copy_recorder
{
public:
  _CCCL_HOST_API explicit __planned_peer_copy_recorder(::std::vector<graph_deferred_peer_copy>& __copies)
      : __copies_(__copies)
  {}

  _CCCL_HOST_API cudaGraphNode_t record(
    graph_deferred_peer_copy __copy,
    cudaGraph_t __graph,
    const cudaGraphNode_t* __input_nodes,
    ::std::size_t __input_count) override
  {
    __copies_.push_back(__copy);
    return ::cuda::experimental::stf::cuda_try<cudaGraphAddEmptyNode>(
      __graph, __input_nodes, __input_count);
  }

private:
  ::std::vector<graph_deferred_peer_copy>& __copies_;
};

class __planned_host_staging_owner
{
public:
  _CCCL_HOST_API ~__planned_host_staging_owner()
  {
    for (void* __pointer : __pointers_)
    {
      ::cuda::experimental::stf::cuda_safe_call(cudaFreeHost(__pointer));
    }
  }

  _CCCL_HOST_API void* __allocate(const ::std::size_t __bytes)
  {
    void* __pointer = nullptr;
    ::cuda::experimental::stf::cuda_try(cudaHostAlloc(&__pointer, __bytes, cudaHostAllocPortable));
    __pointers_.push_back(__pointer);
    return __pointer;
  }

private:
  ::std::vector<void*> __pointers_;
};

class __planned_staged_copy_recorder final : public graph_peer_copy_recorder
{
public:
  _CCCL_HOST_API explicit __planned_staged_copy_recorder(__planned_host_staging_owner& __owner)
      : __owner_(__owner)
  {}

  _CCCL_HOST_API cudaGraphNode_t record(
    graph_deferred_peer_copy __copy,
    cudaGraph_t __graph,
    const cudaGraphNode_t* __input_nodes,
    ::std::size_t __input_count) override
  {
    void* const __staging = __owner_.__allocate(__copy.bytes);
    cudaGraphNode_t __to_host = nullptr;
    ::cuda::experimental::stf::cuda_try(cudaGraphAddMemcpyNode1D(
      &__to_host,
      __graph,
      __input_nodes,
      __input_count,
      __staging,
      __copy.src,
      __copy.bytes,
      cudaMemcpyDeviceToHost));
    cudaGraphNode_t __to_device = nullptr;
    ::cuda::experimental::stf::cuda_try(cudaGraphAddMemcpyNode1D(
      &__to_device,
      __graph,
      &__to_host,
      1,
      __copy.dst,
      __staging,
      __copy.bytes,
      cudaMemcpyHostToDevice));
    return __to_device;
  }

private:
  __planned_host_staging_owner& __owner_;
};

[[nodiscard]] _CCCL_HOST_API inline ::std::uint64_t __region_timestamp_ns() noexcept
{
  return static_cast<::std::uint64_t>(
    ::std::chrono::duration_cast<::std::chrono::nanoseconds>(::std::chrono::steady_clock::now().time_since_epoch())
      .count());
}

struct __region_execution_resources
{
  ::std::shared_ptr<__planned_graph_allocation_owner> __allocation_owner_;
  ::std::vector<logical_data_untyped> __logical_data_;
  async_resources_handle __async_resources_;
};

class __region_peer_copy_state
{
public:
  _CCCL_HOST_API explicit __region_peer_copy_state(
    graph_deferred_peer_copy __copy, const region_peer_copy_mode __mode)
      : __copy_(::std::move(__copy))
      , __mode_(__mode)
  {
    if (__mode_ == region_peer_copy_mode::staged)
    {
      ::cuda::experimental::stf::cuda_try(cudaHostAlloc(&__staging_, __copy_.bytes, cudaHostAllocPortable));
      const exec_place_scope __scope(exec_place::device(__copy_.src_device));
      ::cuda::experimental::stf::cuda_try(cudaStreamCreateWithFlags(&__source_stream_, cudaStreamNonBlocking));
      ::cuda::experimental::stf::cuda_try(
        cudaEventCreateWithFlags(&__source_copy_complete_, cudaEventDisableTiming));
      return;
    }

    const exec_place_scope __scope(exec_place::device(__copy_.dst_device));
    int __can_access = 0;
    ::cuda::experimental::stf::cuda_try(
      cudaDeviceCanAccessPeer(&__can_access, __copy_.dst_device, __copy_.src_device));
    if (__can_access == 0)
    {
      throw ::std::runtime_error("direct region peer-copy mode is unavailable for a requested GPU pair");
    }
    const cudaError_t __status = cudaDeviceEnablePeerAccess(__copy_.src_device, 0);
    if (__status == cudaErrorPeerAccessAlreadyEnabled)
    {
      static_cast<void>(cudaGetLastError());
    }
    else
    {
      ::cuda::experimental::stf::cuda_try(__status);
    }
    ::cuda::experimental::stf::cuda_try(cudaEventCreate(&__copy_start_));
    ::cuda::experimental::stf::cuda_try(cudaEventCreate(&__copy_end_));
  }

  _CCCL_HOST_API ~__region_peer_copy_state()
  {
    if (__source_stream_ != nullptr)
    {
      const exec_place_scope __scope(exec_place::device(__copy_.src_device));
      ::cuda::experimental::stf::cuda_safe_call(cudaStreamDestroy(__source_stream_));
      ::cuda::experimental::stf::cuda_safe_call(cudaEventDestroy(__source_copy_complete_));
    }
    if (__copy_end_ != nullptr)
    {
      const exec_place_scope __scope(exec_place::device(__copy_.dst_device));
      ::cuda::experimental::stf::cuda_safe_call(cudaEventDestroy(__copy_end_));
      ::cuda::experimental::stf::cuda_safe_call(cudaEventDestroy(__copy_start_));
    }
    if (__staging_ != nullptr)
    {
      ::cuda::experimental::stf::cuda_safe_call(cudaFreeHost(__staging_));
    }
  }

  __region_peer_copy_state(const __region_peer_copy_state&)            = delete;
  __region_peer_copy_state& operator=(const __region_peer_copy_state&) = delete;

  graph_deferred_peer_copy __copy_;
  region_peer_copy_mode __mode_       = region_peer_copy_mode::staged;
  void* __staging_                    = nullptr;
  cudaStream_t __source_stream_       = nullptr;
  cudaEvent_t __source_copy_complete_ = nullptr;
  cudaEvent_t __copy_start_          = nullptr;
  cudaEvent_t __copy_end_            = nullptr;
};

struct __region_execution_state
{
  _CCCL_HOST_API __region_execution_state(
    const region_id __region,
    exec_place __place,
    ::std::shared_ptr<cudaGraph_t> __graph,
    ::std::shared_ptr<cudaGraphExec_t> __executable,
    ::std::shared_ptr<__region_execution_resources> __resources,
    ::std::vector<graph_deferred_peer_copy> __peer_copies,
    const region_peer_copy_mode __peer_copy_mode,
    const ::std::optional<unsigned int> __target_core_clock_mhz,
    const ::std::uint64_t __created_at_ns,
    const ::std::uint64_t __instantiated_at_ns)
      : __region_(__region)
      , __place_(::std::move(__place))
      , __graph_(::std::move(__graph))
      , __executable_(::std::move(__executable))
      , __resources_(::std::move(__resources))
      , __target_core_clock_mhz_(__target_core_clock_mhz)
      , __created_at_ns_(__created_at_ns)
      , __instantiated_at_ns_(__instantiated_at_ns)
  {
    __peer_copies_.reserve(__peer_copies.size());
    for (graph_deferred_peer_copy& __copy : __peer_copies)
    {
      __peer_copies_.push_back(
        ::std::make_shared<__region_peer_copy_state>(::std::move(__copy), __peer_copy_mode));
    }
    const exec_place_scope __scope(__place_);
    ::cuda::experimental::stf::cuda_try(cudaEventCreate(&__start_));
    ::cuda::experimental::stf::cuda_try(cudaEventCreate(&__completion_));
  }

  _CCCL_HOST_API ~__region_execution_state()
  {
    if (__completion_ != nullptr)
    {
      const exec_place_scope __scope(__place_);
      if (__launch_count_.load() != 0)
      {
        ::cuda::experimental::stf::cuda_safe_call(cudaEventSynchronize(__completion_));
      }
      ::cuda::experimental::stf::cuda_safe_call(cudaEventDestroy(__completion_));
    }
    if (__start_ != nullptr)
    {
      const exec_place_scope __scope(__place_);
      ::cuda::experimental::stf::cuda_safe_call(cudaEventDestroy(__start_));
    }
  }

  region_id __region_;
  exec_place __place_;
  ::std::shared_ptr<cudaGraph_t> __graph_;
  ::std::shared_ptr<cudaGraphExec_t> __executable_;
  ::std::shared_ptr<__region_execution_resources> __resources_;
  ::std::vector<::std::shared_ptr<__region_peer_copy_state>> __peer_copies_;
  ::std::optional<unsigned int> __target_core_clock_mhz_;
  cudaEvent_t __start_ = nullptr;
  cudaEvent_t __completion_ = nullptr;
  ::std::uint64_t __created_at_ns_;
  ::std::uint64_t __instantiated_at_ns_;
  ::std::atomic<::std::size_t> __launch_count_{0};
};

enum class __planned_materialization_mode
{
  none,
  whole_plan,
  independent_regions
};

struct __planned_graph_state
{
  _CCCL_HOST_API explicit __planned_graph_state(
    ::std::shared_ptr<const region_planner> __planner, const region_peer_copy_mode __peer_copy_mode)
      : __planner_(::std::move(__planner))
      , __peer_copy_mode_(__peer_copy_mode)
  {
    if (__planner_ == nullptr)
    {
      throw ::std::invalid_argument("planned_graph_ctx requires a region planner");
    }
  }

  _CCCL_HOST_API void __add_task(::std::unique_ptr<__planned_task_payload_base> __task)
  {
    if (__materialized_)
    {
      throw ::std::logic_error("cannot submit a planned task after region materialization");
    }
    __tasks_.push_back(::std::move(__task));
    __logical_graph_.reset();
  }

  [[nodiscard]] _CCCL_HOST_API const logical_task_graph& __logical_graph()
  {
    if (__logical_graph_ == nullptr)
    {
      ::std::vector<logical_task_node> __nodes;
      __nodes.reserve(__tasks_.size());
      for (logical_task_id __id = 0; __id < __tasks_.size(); ++__id)
      {
        __nodes.push_back(__tasks_[__id]->__metadata(__id));
      }
      __logical_graph_ = ::std::make_unique<logical_task_graph>(::std::move(__nodes));
    }
    return *__logical_graph_;
  }

  ::std::shared_ptr<const region_planner> __planner_;
  region_peer_copy_mode __peer_copy_mode_ = region_peer_copy_mode::staged;
  ::std::vector<::std::unique_ptr<__planned_task_payload_base>> __tasks_;
  ::std::unique_ptr<logical_task_graph> __logical_graph_;
  ::std::unique_ptr<region_plan> __selected_plan_;
  ::std::vector<region_data_dependency> __selected_region_data_;
  ::std::shared_ptr<__planned_graph_allocation_adapter> __allocation_adapter_;
  ::std::shared_ptr<__planned_graph_allocation_owner> __allocation_owner_;
  ::std::shared_ptr<__planned_host_staging_owner> __host_staging_owner_;
  ::std::shared_ptr<__region_execution_resources> __execution_resources_;
  ::std::vector<::std::shared_ptr<__region_execution_state>> __region_executions_;
  ::std::vector<::std::pair<region_id, region_id>> __region_edges_;
  cudaStream_t __allocation_stream_ = nullptr;
  bool __adapter_cleared_           = false;
  bool __submitted_                 = false;
  bool __materialized_              = false;
  __planned_materialization_mode __mode_ = __planned_materialization_mode::none;
};
} // namespace reserved

//! @brief Reusable execution object for one planner-selected region.
class region_execution_handle
{
public:
  _CCCL_HOST_API region_execution_handle() = default;

  _CCCL_HOST_API explicit region_execution_handle(
    ::std::shared_ptr<reserved::__region_execution_state> __state)
      : __state_(::std::move(__state))
  {}

  [[nodiscard]] _CCCL_HOST_API explicit operator bool() const noexcept
  {
    return __state_ != nullptr;
  }

  [[nodiscard]] _CCCL_HOST_API region_id id() const
  {
    return __get_state().__region_;
  }

  [[nodiscard]] _CCCL_HOST_API const exec_place& place() const
  {
    return __get_state().__place_;
  }

  [[nodiscard]] _CCCL_HOST_API cudaGraph_t graph() const
  {
    return *__get_state().__graph_;
  }

  [[nodiscard]] _CCCL_HOST_API cudaGraphExec_t executable() const
  {
    return *__get_state().__executable_;
  }

  [[nodiscard]] _CCCL_HOST_API cudaEvent_t completion_event() const
  {
    return __get_state().__completion_;
  }

  [[nodiscard]] _CCCL_HOST_API bool complete() const
  {
    if (launch_count() == 0)
    {
      return false;
    }
    const cudaError_t __status = cudaEventQuery(completion_event());
    if (__status == cudaErrorNotReady)
    {
      return false;
    }
    ::cuda::experimental::stf::cuda_try(__status);
    return true;
  }

  [[nodiscard]] _CCCL_HOST_API float last_execution_ms() const
  {
    float __elapsed_ms = 0.0F;
    const exec_place_scope __scope(__get_state().__place_);
    ::cuda::experimental::stf::cuda_try(
      cudaEventElapsedTime(&__elapsed_ms, __get_state().__start_, __get_state().__completion_));
    return __elapsed_ms;
  }

  [[nodiscard]] _CCCL_HOST_API ::std::size_t launch_count() const noexcept
  {
    return __state_ == nullptr ? 0 : __state_->__launch_count_.load();
  }

  [[nodiscard]] _CCCL_HOST_API ::std::uint64_t created_at_ns() const
  {
    return __get_state().__created_at_ns_;
  }

  [[nodiscard]] _CCCL_HOST_API ::std::uint64_t instantiated_at_ns() const
  {
    return __get_state().__instantiated_at_ns_;
  }

  [[nodiscard]] _CCCL_HOST_API const void* resource_identity() const
  {
    return __get_state().__resources_.get();
  }

  [[nodiscard]] _CCCL_HOST_API ::std::optional<unsigned int> target_core_clock_mhz() const
  {
    return __get_state().__target_core_clock_mhz_;
  }

  [[nodiscard]] _CCCL_HOST_API ::std::size_t peer_copy_count() const
  {
    return __get_state().__peer_copies_.size();
  }

  [[nodiscard]] _CCCL_HOST_API ::std::size_t peer_copy_bytes() const
  {
    ::std::size_t __bytes = 0;
    for (const auto& __copy : __get_state().__peer_copies_)
    {
      __bytes += __copy->__copy_.bytes;
    }
    return __bytes;
  }

  struct peer_copy_timing
  {
    int src_device;
    int dst_device;
    ::std::size_t bytes;
    cudaEvent_t start_event;
    cudaEvent_t end_event;
    ::std::optional<float> elapsed_ms;
  };

  // Query only after completion, before the next replay re-records these events.
  // The recorder does not retain logical object IDs or a common GPU time origin.
  [[nodiscard]] _CCCL_HOST_API ::std::vector<peer_copy_timing> last_peer_copy_timings() const
  {
    ::std::vector<peer_copy_timing> __result;
    for (const auto& __copy : __get_state().__peer_copies_)
    {
      ::std::optional<float> __elapsed;
      if (__copy->__copy_start_ != nullptr && __copy->__copy_end_ != nullptr)
      {
        float __ms = 0.0F;
        const exec_place_scope __scope(__get_state().__place_);
        ::cuda::experimental::stf::cuda_try(
          cudaEventElapsedTime(&__ms, __copy->__copy_start_, __copy->__copy_end_));
        __elapsed = __ms;
      }
      __result.push_back({__copy->__copy_.src_device, __copy->__copy_.dst_device, __copy->__copy_.bytes,
                         __copy->__copy_start_, __copy->__copy_end_, __elapsed});
    }
    return __result;
  }

  [[nodiscard]] _CCCL_HOST_API float last_peer_copy_ms() const
  {
    float __elapsed_ms = 0.0F;
    for (const auto& __copy : __get_state().__peer_copies_)
    {
      if (__copy->__copy_start_ == nullptr || __copy->__copy_end_ == nullptr)
      {
        continue;
      }
      float __copy_ms = 0.0F;
      const exec_place_scope __scope(__get_state().__place_);
      ::cuda::experimental::stf::cuda_try(
        cudaEventElapsedTime(&__copy_ms, __copy->__copy_start_, __copy->__copy_end_));
      __elapsed_ms += __copy_ms;
    }
    return __elapsed_ms;
  }

  [[nodiscard]] _CCCL_HOST_API ::std::vector<::std::pair<int, int>> peer_copy_directions() const
  {
    ::std::vector<::std::pair<int, int>> __directions;
    __directions.reserve(__get_state().__peer_copies_.size());
    for (const auto& __copy : __get_state().__peer_copies_)
    {
      __directions.emplace_back(__copy->__copy_.src_device, __copy->__copy_.dst_device);
    }
    return __directions;
  }

  _CCCL_HOST_API void wait_for_predecessor(const cudaEvent_t __event) const
  {
    for (const auto& __copy : __get_state().__peer_copies_)
    {
      if (__copy->__mode_ == region_peer_copy_mode::direct)
      {
        continue;
      }
      const exec_place_scope __scope(exec_place::device(__copy->__copy_.src_device));
      ::cuda::experimental::stf::cuda_try(
        cudaStreamWaitEvent(__copy->__source_stream_, __event, 0));
    }
  }

  _CCCL_HOST_API void launch(const cudaStream_t __stream) const
  {
    auto& __state = __get_state();
    for (const auto& __peer_copy : __state.__peer_copies_)
    {
      if (__peer_copy->__mode_ == region_peer_copy_mode::direct)
      {
        const exec_place_scope __destination_scope(exec_place::device(__peer_copy->__copy_.dst_device));
        ::cuda::experimental::stf::cuda_try(cudaEventRecord(__peer_copy->__copy_start_, __stream));
        ::cuda::experimental::stf::cuda_try(cudaMemcpyPeerAsync(
          __peer_copy->__copy_.dst,
          __peer_copy->__copy_.dst_device,
          __peer_copy->__copy_.src,
          __peer_copy->__copy_.src_device,
          __peer_copy->__copy_.bytes,
          __stream));
        ::cuda::experimental::stf::cuda_try(cudaEventRecord(__peer_copy->__copy_end_, __stream));
        continue;
      }
      {
        const exec_place_scope __source_scope(exec_place::device(__peer_copy->__copy_.src_device));
        ::cuda::experimental::stf::cuda_try(
          cudaMemcpyAsync(
            __peer_copy->__staging_,
            __peer_copy->__copy_.src,
            __peer_copy->__copy_.bytes,
            cudaMemcpyDeviceToHost,
            __peer_copy->__source_stream_));
        ::cuda::experimental::stf::cuda_try(
          cudaEventRecord(__peer_copy->__source_copy_complete_, __peer_copy->__source_stream_));
      }
      {
        const exec_place_scope __destination_scope(exec_place::device(__peer_copy->__copy_.dst_device));
        ::cuda::experimental::stf::cuda_try(
          cudaStreamWaitEvent(__stream, __peer_copy->__source_copy_complete_, 0));
        ::cuda::experimental::stf::cuda_try(
          cudaMemcpyAsync(
            __peer_copy->__copy_.dst,
            __peer_copy->__staging_,
            __peer_copy->__copy_.bytes,
            cudaMemcpyHostToDevice,
            __stream));
      }
    }
    const exec_place_scope __scope(__state.__place_);
    ::cuda::experimental::stf::cuda_try(cudaEventRecord(__state.__start_, __stream));
    ::cuda::experimental::stf::cuda_try(cudaGraphLaunch(*__state.__executable_, __stream));
    ::cuda::experimental::stf::cuda_try(cudaEventRecord(__state.__completion_, __stream));
    ++__state.__launch_count_;
  }

private:
  [[nodiscard]] _CCCL_HOST_API reserved::__region_execution_state& __get_state() const
  {
    if (__state_ == nullptr)
    {
      throw ::std::logic_error("empty region execution handle");
    }
    return *__state_;
  }

  ::std::shared_ptr<reserved::__region_execution_state> __state_;
};

//! @brief Host diagnostic recorded for one region launch.
struct region_launch_record
{
  ::std::size_t iteration = 0;
  region_id region        = 0;
  ::std::size_t level     = 0;
  ::std::size_t predecessor_count = 0;
  ::std::uint64_t ready_at_ns      = 0;
  ::std::uint64_t launched_at_ns   = 0;
  float execution_ms               = 0.0F;
  float peer_copy_ms               = 0.0F;
};

//! @brief Injectable interface for controlling and observing one CUDA device's GPU core clock.
class region_clock_controller
{
public:
  _CCCL_HOST_API virtual ~region_clock_controller() = default;

  [[nodiscard]] _CCCL_HOST_API virtual ::std::optional<unsigned int>
  observed_core_clock_mhz(int __cuda_device) = 0;

  _CCCL_HOST_API virtual void set_core_clock_mhz(int __cuda_device, unsigned int __frequency_mhz) = 0;

  _CCCL_HOST_API virtual void reset_core_clock(int __cuda_device) = 0;
};

//! @brief Diagnostic for one requested GPU core-clock transition.
struct region_clock_transition_record
{
  ::std::size_t iteration = 0;
  region_id triggering_region = 0;
  int cuda_device              = -1;
  ::std::optional<unsigned int> old_frequency_mhz;
  unsigned int new_frequency_mhz = 0;
  ::std::optional<unsigned int> observed_before_mhz;
  ::std::optional<unsigned int> observed_after_mhz;
  ::std::size_t synchronized_region_count = 0;
  ::std::size_t incomplete_same_gpu_region_count = 0;
  ::std::size_t incomplete_other_gpu_region_count = 0;
  ::std::uint64_t wait_started_at_ns       = 0;
  ::std::uint64_t transition_started_at_ns = 0;
  ::std::uint64_t transition_ended_at_ns   = 0;
};

//! @brief Diagnostic for restoring one GPU's default core-clock policy.
struct region_clock_reset_record
{
  int cuda_device = -1;
  ::std::optional<unsigned int> old_frequency_mhz;
  ::std::optional<unsigned int> observed_after_mhz;
  ::std::uint64_t reset_started_at_ns = 0;
  ::std::uint64_t reset_ended_at_ns   = 0;
};

//! @brief Fixed-plan executor that orders reusable region graphs with CUDA events.
class region_dag_executor
{
  struct __stream_state
  {
    _CCCL_HOST_API explicit __stream_state(const exec_place& __place)
        : __place_(__place)
    {
      const exec_place_scope __scope(__place_);
      ::cuda::experimental::stf::cuda_try(cudaStreamCreateWithFlags(&__stream_, cudaStreamNonBlocking));
    }

    _CCCL_HOST_API ~__stream_state()
    {
      if (__stream_ != nullptr)
      {
        const exec_place_scope __scope(__place_);
        ::cuda::experimental::stf::cuda_safe_call(cudaStreamDestroy(__stream_));
      }
    }

    exec_place __place_;
    cudaStream_t __stream_ = nullptr;
  };

  struct __gpu_frequency_state
  {
    ::std::optional<unsigned int> __current_frequency_mhz_;
    ::std::vector<::std::size_t> __in_flight_regions_;
    bool __clock_modified_ = false;
  };

public:
  _CCCL_HOST_API region_dag_executor(
    ::std::vector<region_execution_handle> __regions,
    const ::std::vector<::std::pair<region_id, region_id>>& __edges,
    ::std::shared_ptr<region_clock_controller> __clock_controller = nullptr)
      : __regions_(::std::move(__regions))
      , __clock_controller_(::std::move(__clock_controller))
  {
    for (::std::size_t __index = 0; __index < __regions_.size(); ++__index)
    {
      if (!__indices_.emplace(__regions_[__index].id(), __index).second)
      {
        throw ::std::invalid_argument("region DAG executor received a duplicate region ID");
      }
      const data_place __data_place = __regions_[__index].place().affine_data_place();
      const int __device =
        __data_place.is_device() ? ::cuda::experimental::stf::device_ordinal(__data_place) : -1;
      if (__device >= 0)
      {
        const auto [__stream, __inserted] =
          __device_streams_.try_emplace(__device, ::std::shared_ptr<__stream_state>{});
        if (__inserted)
        {
          __stream->second = ::std::make_shared<__stream_state>(__regions_[__index].place());
        }
        __streams_.push_back(__stream->second);
      }
      else
      {
        __streams_.push_back(::std::make_shared<__stream_state>(__regions_[__index].place()));
      }
      if (__regions_[__index].target_core_clock_mhz().has_value() && __device < 0)
      {
        throw ::std::invalid_argument("a region with a target GPU core clock must execute on one CUDA device");
      }
      if (__regions_[__index].target_core_clock_mhz().has_value() && __clock_controller_ == nullptr)
      {
        throw ::std::invalid_argument("a region frequency plan requires a clock controller");
      }
      __devices_.push_back(__device);
      if (__device >= 0)
      {
        __gpu_states_.try_emplace(__device);
      }
    }

    ::std::vector<::std::size_t> __indegrees(__regions_.size(), 0);
    __predecessors_.resize(__regions_.size());
    __successors_.resize(__regions_.size());
    for (const auto& [__from, __to] : __edges)
    {
      const ::std::size_t __from_index = __index_of(__from);
      const ::std::size_t __to_index   = __index_of(__to);
      __predecessors_[__to_index].push_back(__from_index);
      __successors_[__from_index].push_back(__to_index);
      ++__indegrees[__to_index];
    }

    ::std::set<::std::pair<region_id, ::std::size_t>> __ready;
    __levels_.resize(__regions_.size(), 0);
    for (::std::size_t __index = 0; __index < __regions_.size(); ++__index)
    {
      if (__indegrees[__index] == 0)
      {
        __ready.emplace(__regions_[__index].id(), __index);
      }
    }
    while (!__ready.empty())
    {
      const ::std::size_t __index = __ready.begin()->second;
      __ready.erase(__ready.begin());
      __order_.push_back(__index);
      for (const ::std::size_t __successor : __successors_[__index])
      {
        __levels_[__successor] = ::std::max(__levels_[__successor], __levels_[__index] + 1);
        if (--__indegrees[__successor] == 0)
        {
          __ready.emplace(__regions_[__successor].id(), __successor);
        }
      }
    }
    if (__order_.size() != __regions_.size())
    {
      throw ::std::invalid_argument("region DAG executor received a cyclic graph");
    }
  }

  _CCCL_HOST_API ~region_dag_executor()
  {
    ::cuda::experimental::stf::on_throw(::std::abort) << [this] {
      reset_clocks();
    };
  }

  region_dag_executor(const region_dag_executor&)            = delete;
  region_dag_executor& operator=(const region_dag_executor&) = delete;

  _CCCL_HOST_API void execute()
  {
    if (__in_flight_)
    {
      throw ::std::logic_error("wait for the previous region DAG iteration before replaying it");
    }
    try
    {
      for (const ::std::size_t __index : __order_)
      {
        const region_execution_handle& __region = __regions_[__index];
        const exec_place_scope __scope(__region.place());
        const cudaStream_t __stream = __streams_[__index]->__stream_;
        for (const ::std::size_t __predecessor : __predecessors_[__index])
        {
          __region.wait_for_predecessor(__regions_[__predecessor].completion_event());
          ::cuda::experimental::stf::cuda_try(
            cudaStreamWaitEvent(__stream, __regions_[__predecessor].completion_event(), 0));
        }
        __prepare_frequency(__index);
        const ::std::uint64_t __ready_at_ns = reserved::__region_timestamp_ns();
        __region.launch(__stream);
        if (__devices_[__index] >= 0)
        {
          __gpu_states_.at(__devices_[__index]).__in_flight_regions_.push_back(__index);
        }
        __records_.push_back(region_launch_record{
          __iteration_,
          __region.id(),
          __levels_[__index],
          __predecessors_[__index].size(),
          __ready_at_ns,
          reserved::__region_timestamp_ns()});
      }
      __in_flight_ = true;
    }
    catch (...)
    {
      __synchronize_all_device_work();
      __reset_modified_clocks();
      throw;
    }
  }

  _CCCL_HOST_API void wait()
  {
    if (!__in_flight_)
    {
      return;
    }
    for (::std::size_t __index = 0; __index < __regions_.size(); ++__index)
    {
      if (__successors_[__index].empty())
      {
        const exec_place_scope __scope(__regions_[__index].place());
        ::cuda::experimental::stf::cuda_try(cudaEventSynchronize(__regions_[__index].completion_event()));
      }
    }
    for (const ::std::size_t __index : __order_)
    {
      for (auto __record = __records_.rbegin(); __record != __records_.rend(); ++__record)
      {
        if (__record->iteration == __iteration_ && __record->region == __regions_[__index].id())
        {
          __record->execution_ms = __regions_[__index].last_execution_ms();
          __record->peer_copy_ms = __regions_[__index].last_peer_copy_ms();
          break;
        }
      }
    }
    for (auto& __entry : __gpu_states_)
    {
      __entry.second.__in_flight_regions_.clear();
    }
    __in_flight_ = false;
    ++__iteration_;
  }

  _CCCL_HOST_API void reset_clocks()
  {
    if (__in_flight_)
    {
      wait();
    }
    else
    {
      __synchronize_all_device_work();
    }
    __reset_modified_clocks();
  }

  [[nodiscard]] _CCCL_HOST_API const ::std::vector<region_launch_record>& records() const noexcept
  {
    return __records_;
  }

  [[nodiscard]] _CCCL_HOST_API const ::std::vector<region_clock_transition_record>&
  clock_transitions() const noexcept
  {
    return __clock_transitions_;
  }

  [[nodiscard]] _CCCL_HOST_API const ::std::vector<region_clock_reset_record>& clock_resets() const noexcept
  {
    return __clock_resets_;
  }

private:
  _CCCL_HOST_API void __prepare_frequency(const ::std::size_t __index)
  {
    const ::std::optional<unsigned int> __target = __regions_[__index].target_core_clock_mhz();
    if (!__target.has_value())
    {
      return;
    }

    const int __device = __devices_[__index];
    auto& __state      = __gpu_states_.at(__device);
    if (__state.__current_frequency_mhz_ == __target)
    {
      return;
    }

    const ::std::optional<unsigned int> __observed_before =
      __clock_controller_->observed_core_clock_mhz(__device);
    const ::std::optional<unsigned int> __old_frequency =
      __state.__current_frequency_mhz_.has_value() ? __state.__current_frequency_mhz_ : __observed_before;
    const ::std::size_t __synchronized_region_count = __state.__in_flight_regions_.size();
    const ::std::size_t __incomplete_same_gpu_region_count = __incomplete_region_count(__device, true);
    const ::std::size_t __incomplete_other_gpu_region_count = __incomplete_region_count(__device, false);
    const ::std::uint64_t __wait_started_at_ns       = reserved::__region_timestamp_ns();
    __synchronize_device_work(__state);
    const ::std::uint64_t __transition_started_at_ns = reserved::__region_timestamp_ns();
    __clock_controller_->set_core_clock_mhz(__device, *__target);
    const ::std::uint64_t __transition_ended_at_ns = reserved::__region_timestamp_ns();
    __state.__current_frequency_mhz_               = __target;
    __state.__clock_modified_                      = true;
    const ::std::optional<unsigned int> __observed_after =
      __clock_controller_->observed_core_clock_mhz(__device);
    __clock_transitions_.push_back(region_clock_transition_record{
      __iteration_,
      __regions_[__index].id(),
      __device,
      __old_frequency,
      *__target,
      __observed_before,
      __observed_after,
      __synchronized_region_count,
      __incomplete_same_gpu_region_count,
      __incomplete_other_gpu_region_count,
      __wait_started_at_ns,
      __transition_started_at_ns,
      __transition_ended_at_ns});
  }

  [[nodiscard]] _CCCL_HOST_API ::std::size_t
  __incomplete_region_count(const int __transition_device, const bool __same_device) const
  {
    ::std::size_t __result = 0;
    for (const auto& [__device, __state] : __gpu_states_)
    {
      if ((__device == __transition_device) != __same_device)
      {
        continue;
      }
      for (const ::std::size_t __index : __state.__in_flight_regions_)
      {
        const exec_place_scope __scope(__regions_[__index].place());
        __result += __regions_[__index].complete() ? 0 : 1;
      }
    }
    return __result;
  }

  _CCCL_HOST_API void __synchronize_device_work(__gpu_frequency_state& __state)
  {
    for (const ::std::size_t __index : __state.__in_flight_regions_)
    {
      const exec_place_scope __scope(__regions_[__index].place());
      ::cuda::experimental::stf::cuda_try(cudaEventSynchronize(__regions_[__index].completion_event()));
    }
    __state.__in_flight_regions_.clear();
  }

  _CCCL_HOST_API void __synchronize_all_device_work()
  {
    for (auto& __entry : __gpu_states_)
    {
      __synchronize_device_work(__entry.second);
    }
    __in_flight_ = false;
  }

  _CCCL_HOST_API void __reset_modified_clocks()
  {
    if (__clock_controller_ == nullptr)
    {
      return;
    }
    for (auto& [__device, __state] : __gpu_states_)
    {
      if (!__state.__clock_modified_)
      {
        continue;
      }
      const ::std::uint64_t __reset_started_at_ns = reserved::__region_timestamp_ns();
      __clock_controller_->reset_core_clock(__device);
      const ::std::uint64_t __reset_ended_at_ns = reserved::__region_timestamp_ns();
      const ::std::optional<unsigned int> __old_frequency = __state.__current_frequency_mhz_;
      __state.__current_frequency_mhz_.reset();
      __state.__clock_modified_ = false;
      const ::std::optional<unsigned int> __observed_after =
        __clock_controller_->observed_core_clock_mhz(__device);
      __clock_resets_.push_back(region_clock_reset_record{
        __device, __old_frequency, __observed_after, __reset_started_at_ns, __reset_ended_at_ns});
    }
  }

  [[nodiscard]] _CCCL_HOST_API ::std::size_t __index_of(const region_id __region) const
  {
    const auto __found = __indices_.find(__region);
    if (__found == __indices_.end())
    {
      throw ::std::invalid_argument("region DAG edge refers to an unknown region");
    }
    return __found->second;
  }

  ::std::vector<region_execution_handle> __regions_;
  ::std::shared_ptr<region_clock_controller> __clock_controller_;
  ::std::unordered_map<region_id, ::std::size_t> __indices_;
  ::std::map<int, ::std::shared_ptr<__stream_state>> __device_streams_;
  ::std::vector<::std::shared_ptr<__stream_state>> __streams_;
  ::std::vector<::std::vector<::std::size_t>> __predecessors_;
  ::std::vector<::std::vector<::std::size_t>> __successors_;
  ::std::vector<::std::size_t> __levels_;
  ::std::vector<::std::size_t> __order_;
  ::std::vector<region_launch_record> __records_;
  ::std::vector<int> __devices_;
  ::std::map<int, __gpu_frequency_state> __gpu_states_;
  ::std::vector<region_clock_transition_record> __clock_transitions_;
  ::std::vector<region_clock_reset_record> __clock_resets_;
  ::std::size_t __iteration_ = 0;
  bool __in_flight_          = false;
};

//! @brief Opt-in graph context that plans regions before materializing CUDA Graph nodes.
class planned_graph_ctx : public graph_ctx
{
public:
  _CCCL_HOST_API explicit planned_graph_ctx(
    ::std::shared_ptr<const region_planner> __planner,
    async_resources_handle __resources = async_resources_handle(nullptr),
    const region_peer_copy_mode __peer_copy_mode = region_peer_copy_mode::staged)
      : graph_ctx(::std::move(__resources))
      , __planned_state_(
          ::std::make_shared<reserved::__planned_graph_state>(::std::move(__planner), __peer_copy_mode))
  {}

  _CCCL_HOST_API ~planned_graph_ctx()
  {
    if (__planned_state_->__mode_ != reserved::__planned_materialization_mode::independent_regions)
    {
      __clear_allocation_adapter();
    }
  }

  template <typename... _Deps>
  _CCCL_HOST_API planned_graph_task<_Deps...> task(exec_place __place, task_dep<_Deps>... __dependencies)
  {
    return planned_graph_task<_Deps...>(
      __planned_state_, ::std::move(__place), ::std::move(__dependencies)...);
  }

  template <typename... _Deps>
  _CCCL_HOST_API planned_graph_task<_Deps...> task(task_dep<_Deps>... __dependencies)
  {
    return task(exec_place::current_device(), ::std::move(__dependencies)...);
  }

  [[nodiscard]] _CCCL_HOST_API const logical_task_graph& logical_graph()
  {
    return __planned_state_->__logical_graph();
  }

  [[nodiscard]] _CCCL_HOST_API const region_plan& selected_plan() const
  {
    if (__planned_state_->__selected_plan_ == nullptr)
    {
      throw ::std::logic_error("region plan is unavailable before materialization");
    }
    return *__planned_state_->__selected_plan_;
  }

  [[nodiscard]] _CCCL_HOST_API const ::std::vector<region_data_dependency>& region_data_dependencies() const
  {
    if (!__planned_state_->__materialized_)
    {
      throw ::std::logic_error("region data dependencies are unavailable before materialization");
    }
    return __planned_state_->__selected_region_data_;
  }

  _CCCL_HOST_API void materialize()
  {
    auto& __state = *__planned_state_;
    if (__state.__materialized_)
    {
      if (__state.__mode_ != reserved::__planned_materialization_mode::whole_plan)
      {
        throw ::std::logic_error("planned graph was already materialized as independent regions");
      }
      return;
    }

    const logical_task_graph& __dag = __state.__logical_graph();
    region_plan __plan              = __state.__planner_->plan(__dag);
    const ::std::vector<region_id> __region_order = __validate_plan(__dag, __plan);
    const ::std::vector<logical_task_id> __task_order = __dag.topological_order();
    __state.__host_staging_owner_ = ::std::make_shared<reserved::__planned_host_staging_owner>();
    if (__uses_multiple_places(__plan))
    {
      __state.__allocation_stream_  = pick_stream();
      __state.__allocation_owner_   = ::std::make_shared<reserved::__planned_graph_allocation_owner>();
      __state.__allocation_adapter_ = ::std::make_shared<reserved::__planned_graph_allocation_adapter>(
        *this, __state.__allocation_owner_);
      update_uncached_allocator(__state.__allocation_adapter_->__allocator_handle());
    }

    for (const region_id __region : __region_order)
    {
      reserved::__region_materialization __materialization =
        __materialize_region(__dag, __plan, __region, __task_order, false, __uses_multiple_places(__plan));
      __state.__selected_region_data_.insert(
        __state.__selected_region_data_.end(),
        __materialization.__data_dependencies_.begin(),
        __materialization.__data_dependencies_.end());
    }

    __state.__selected_plan_ = ::std::make_unique<region_plan>(::std::move(__plan));
    __state.__materialized_  = true;
    __state.__mode_          = reserved::__planned_materialization_mode::whole_plan;
  }

  [[nodiscard]] _CCCL_HOST_API ::std::vector<region_execution_handle> materialize_regions()
  {
    auto& __state = *__planned_state_;
    if (__state.__materialized_)
    {
      if (__state.__mode_ != reserved::__planned_materialization_mode::independent_regions)
      {
        throw ::std::logic_error("planned graph was already materialized in whole-plan mode");
      }
      return __region_execution_handles();
    }

    const logical_task_graph& __dag = __state.__logical_graph();
    region_plan __plan              = __state.__planner_->plan(__dag);
    const ::std::vector<region_id> __region_order = __validate_plan(__dag, __plan);
    const ::std::vector<logical_task_id> __task_order = __dag.topological_order();
    __state.__region_edges_ = __make_region_edges(__dag, __plan);
    __validate_independent_sink(__region_order, __state.__region_edges_);

    __state.__allocation_owner_   = ::std::make_shared<reserved::__planned_graph_allocation_owner>();
    __state.__host_staging_owner_ = ::std::make_shared<reserved::__planned_host_staging_owner>();
    __state.__allocation_adapter_ = ::std::make_shared<reserved::__planned_graph_allocation_adapter>(
      *this, __state.__allocation_owner_);
    update_uncached_allocator(__state.__allocation_adapter_->__allocator_handle());

    __state.__execution_resources_ = ::std::make_shared<reserved::__region_execution_resources>();
    __state.__execution_resources_->__allocation_owner_ = __state.__allocation_owner_;
    __state.__execution_resources_->__async_resources_   = async_resources();
    ::std::set<int> __retained_data;
    for (const auto& __task : __state.__tasks_)
    {
      for (const auto& __dependency : __task->__dependencies())
      {
        logical_data_untyped __data = __dependency.get_data();
        if (__retained_data.insert(__data.get_unique_id()).second)
        {
          __state.__execution_resources_->__logical_data_.push_back(::std::move(__data));
        }
      }
    }

    struct __uninstantiated_region
    {
      region_id __region_;
      exec_place __place_;
      ::std::shared_ptr<cudaGraph_t> __graph_;
      ::std::vector<graph_deferred_peer_copy> __peer_copies_;
      ::std::uint64_t __created_at_ns_;
    };
    ::std::vector<__uninstantiated_region> __graphs;
    __graphs.reserve(__region_order.size());
    for (const region_id __region : __region_order)
    {
      ::std::shared_ptr<cudaGraph_t> __graph = __make_independent_graph();
      const ::std::uint64_t __created_at_ns  = reserved::__region_timestamp_ns();
      reserved::__region_materialization __materialization =
        __materialize_region(__dag, __plan, __region, __task_order, true);
      __state.__selected_region_data_.insert(
        __state.__selected_region_data_.end(),
        __materialization.__data_dependencies_.begin(),
        __materialization.__data_dependencies_.end());
      __graphs.push_back(__uninstantiated_region{
        __region,
        __materialization.__place_,
        ::std::move(__graph),
        ::std::move(__materialization.__peer_copies_),
        __created_at_ns});
    }

    static_cast<void>(graph_ctx::finalize_as_graph());
    for (auto& __region : __graphs)
    {
      ::std::shared_ptr<cudaGraphExec_t> __executable =
        __instantiate_independent_graph(*__region.__graph_);
      const ::std::uint64_t __instantiated_at_ns = reserved::__region_timestamp_ns();
      __state.__region_executions_.push_back(::std::make_shared<reserved::__region_execution_state>(
        __region.__region_,
        ::std::move(__region.__place_),
        ::std::move(__region.__graph_),
        ::std::move(__executable),
        __state.__execution_resources_,
        ::std::move(__region.__peer_copies_),
        __state.__peer_copy_mode_,
        __plan.target_core_clock_mhz(__region.__region_),
        __region.__created_at_ns_,
        __instantiated_at_ns));
    }

    __state.__selected_plan_ = ::std::make_unique<region_plan>(::std::move(__plan));
    __state.__materialized_  = true;
    __state.__mode_          = reserved::__planned_materialization_mode::independent_regions;
    return __region_execution_handles();
  }

  [[nodiscard]] _CCCL_HOST_API const ::std::vector<::std::pair<region_id, region_id>>& region_edges() const
  {
    if (__planned_state_->__mode_ != reserved::__planned_materialization_mode::independent_regions)
    {
      throw ::std::logic_error("independent region edges are unavailable before region materialization");
    }
    return __planned_state_->__region_edges_;
  }

  [[nodiscard]] _CCCL_HOST_API region_dag_executor
  make_region_executor(::std::shared_ptr<region_clock_controller> __clock_controller = nullptr)
  {
    return region_dag_executor(
      materialize_regions(), __planned_state_->__region_edges_, ::std::move(__clock_controller));
  }

  _CCCL_HOST_API void submit(cudaStream_t __stream = nullptr)
  {
    materialize();
    auto& __state = *__planned_state_;
    if (__state.__allocation_adapter_ != nullptr)
    {
      if (__stream != nullptr && __stream != __state.__allocation_stream_)
      {
        throw ::std::invalid_argument("multi-place planned graph must use its allocation stream");
      }
      __stream = __state.__allocation_stream_;
    }
    graph_ctx::submit(__stream);
    __state.__submitted_ = true;
  }

  _CCCL_HOST_API void finalize()
  {
    materialize();
    if (__planned_state_->__allocation_adapter_ != nullptr && !__planned_state_->__submitted_)
    {
      graph_ctx::submit(__planned_state_->__allocation_stream_);
      __planned_state_->__submitted_ = true;
    }
    graph_ctx::finalize();
    __clear_allocation_adapter();
  }

  [[nodiscard]] _CCCL_HOST_API ::std::shared_ptr<cudaGraph_t> finalize_as_graph()
  {
    materialize();
    return graph_ctx::finalize_as_graph();
  }

  [[nodiscard]] _CCCL_HOST_API ::std::shared_ptr<cudaGraphExec_t> instantiate()
  {
    materialize();
    return graph_ctx::instantiate();
  }

  _CCCL_HOST_API void print_to_dot(const ::std::string& __filename,
                                   enum cudaGraphDebugDotFlags __flags = cudaGraphDebugDotFlags(0))
  {
    materialize();
    graph_ctx::print_to_dot(__filename, __flags);
  }

private:
  [[nodiscard]] _CCCL_HOST_API ::std::vector<region_execution_handle> __region_execution_handles() const
  {
    ::std::vector<region_execution_handle> __result;
    __result.reserve(__planned_state_->__region_executions_.size());
    for (const auto& __execution : __planned_state_->__region_executions_)
    {
      __result.emplace_back(__execution);
    }
    return __result;
  }

  [[nodiscard]] _CCCL_HOST_API reserved::__region_materialization __materialize_region(
    const logical_task_graph& __dag,
    const region_plan& __plan,
    const region_id __region,
    const ::std::vector<logical_task_id>& __task_order,
    const bool __defer_peer_copies = false,
    const bool __stage_peer_copies = false)
  {
    reserved::__region_materialization __materialization =
      __build_region_materialization(__plan, __region, __task_order);
    const exec_place_scope __scope(__materialization.__place_);
    reserved::__planned_peer_copy_recorder __peer_copy_recorder(__materialization.__peer_copies_);
    reserved::__planned_staged_copy_recorder __staged_copy_recorder(*__planned_state_->__host_staging_owner_);
    graph_peer_copy_recorder* const __previous_peer_copy_recorder = active_graph_peer_copy_recorder;
    if (__defer_peer_copies)
    {
      active_graph_peer_copy_recorder = &__peer_copy_recorder;
    }
    else if (__stage_peer_copies)
    {
      active_graph_peer_copy_recorder = &__staged_copy_recorder;
    }
    SCOPE(exit)
    {
      active_graph_peer_copy_recorder = __previous_peer_copy_recorder;
    };
    graph_task<> __region_task = graph_ctx::task(__materialization.__place_);
    __region_task.set_symbol("region " + ::std::to_string(__region));
    __region_task.add_deps(__materialization.__boundary_dependencies_);

    __region_task.start();
    const cudaGraph_t __region_graph = __region_task.get_graph();
    ::std::unordered_map<logical_task_id, cudaGraphNode_t> __task_nodes;
    for (const logical_task_id __task : __materialization.__tasks_)
    {
      ::std::vector<cudaGraphNode_t> __predecessor_nodes;
      for (const logical_task_id __predecessor : __dag.node(__task).predecessors)
      {
        if (__plan.region_of(__predecessor) == __region)
        {
          __predecessor_nodes.push_back(__task_nodes.at(__predecessor));
        }
      }
      const cudaGraphNode_t __task_node = __planned_state_->__tasks_[__task]->__materialize(
        __region_task,
        __region_graph,
        async_resources(),
        __materialization.__task_dependency_indices_.at(__task),
        __predecessor_nodes);
      __task_nodes.emplace(__task, __task_node);
    }
    __region_task.end();
    return __materialization;
  }

  [[nodiscard]] _CCCL_HOST_API static ::std::vector<::std::pair<region_id, region_id>> __make_region_edges(
    const logical_task_graph& __dag, const region_plan& __plan)
  {
    ::std::set<::std::pair<region_id, region_id>> __edges;
    for (const auto& [__from, __to] : __dag.edges())
    {
      const region_id __from_region = __plan.region_of(__from);
      const region_id __to_region   = __plan.region_of(__to);
      if (__from_region != __to_region)
      {
        __edges.emplace(__from_region, __to_region);
      }
    }
    return ::std::vector<::std::pair<region_id, region_id>>(__edges.begin(), __edges.end());
  }

  _CCCL_HOST_API static void __validate_independent_sink(
    const ::std::vector<region_id>& __regions,
    const ::std::vector<::std::pair<region_id, region_id>>& __edges)
  {
    ::std::set<region_id> __sinks(__regions.begin(), __regions.end());
    for (const auto& __edge : __edges)
    {
      __sinks.erase(__edge.first);
    }
    if (__sinks.size() != 1)
    {
      throw ::std::invalid_argument(
        "independent region materialization currently requires one terminal region for final write-back");
    }
  }

  _CCCL_HOST_API void __clear_allocation_adapter()
  {
    auto& __state = *__planned_state_;
    if (__state.__allocation_owner_ != nullptr && !__state.__adapter_cleared_)
    {
      __state.__allocation_owner_->__clear();
      __state.__adapter_cleared_ = true;
    }
  }

  [[nodiscard]] _CCCL_HOST_API static bool __uses_multiple_places(const region_plan& __plan)
  {
    const auto& __places = __plan.region_places();
    if (__places.empty())
    {
      return false;
    }
    const data_place __first = __places.begin()->second.affine_data_place();
    return ::std::any_of(__places.begin(), __places.end(), [&](const auto& __entry) {
      return __entry.second.affine_data_place() != __first;
    });
  }

  _CCCL_HOST_API static bool __reads_existing(const access_mode __mode) noexcept
  {
    return __mode == access_mode::read || __mode == access_mode::rw;
  }

  _CCCL_HOST_API static bool __writes_value(const access_mode __mode) noexcept
  {
    return __mode == access_mode::write || __mode == access_mode::rw || __mode == access_mode::reduce
        || __mode == access_mode::reduce_no_init;
  }

  [[nodiscard]] _CCCL_HOST_API reserved::__region_materialization __build_region_materialization(
    const region_plan& __plan,
    const region_id __region,
    const ::std::vector<logical_task_id>& __task_order) const
  {
    reserved::__region_materialization __result(__plan.place_of(__region));
    ::std::vector<reserved::__region_data_state> __data_states;
    ::std::unordered_map<int, ::std::size_t> __data_indices;

    for (const logical_task_id __task : __task_order)
    {
      if (__plan.region_of(__task) != __region)
      {
        continue;
      }

      __result.__tasks_.push_back(__task);
      const auto& __dependencies = __planned_state_->__tasks_[__task]->__dependencies();
      auto& __dependency_indices = __result.__task_dependency_indices_[__task];
      __dependency_indices.reserve(__dependencies.size());
      ::std::map<int, ::std::pair<bool, bool>> __task_accesses;

      for (const auto& __dependency : __dependencies)
      {
        const int __data_id = __dependency.get_data().get_unique_id();
        auto [__found, __inserted] = __data_indices.try_emplace(__data_id, __data_states.size());
        if (__inserted)
        {
          __data_states.emplace_back(__region, __dependency);
        }
        const ::std::size_t __data_index = __found->second;
        __dependency_indices.push_back(__data_index);
        auto& __access = __task_accesses[__data_id];
        __access.first = __access.first || __reads_existing(__dependency.get_access_mode());
        __access.second = __access.second || __writes_value(__dependency.get_access_mode());
      }

      for (const auto& [__data_id, __access] : __task_accesses)
      {
        auto& __data_state = __data_states[__data_indices.at(__data_id)];
        if (__access.first)
        {
          if (__data_state.__produced_)
          {
            __data_state.__metadata_.internal = true;
          }
          else
          {
            __data_state.__metadata_.live_in = true;
          }
        }
        if (__access.second)
        {
          __data_state.__produced_ = true;
          __data_state.__wrote_    = true;
        }
      }
    }

    for (auto& __data_state : __data_states)
    {
      __data_state.__metadata_.live_out = __data_state.__wrote_;
      if (__data_state.__metadata_.live_in && __data_state.__wrote_)
      {
        __data_state.__metadata_.boundary_mode = access_mode::rw;
      }
      else if (__data_state.__wrote_)
      {
        __data_state.__metadata_.boundary_mode = access_mode::write;
      }
      else
      {
        __data_state.__metadata_.boundary_mode = access_mode::read;
      }
      __result.__boundary_dependencies_.push_back(
        __data_state.__dependency_.as_mode(__data_state.__metadata_.boundary_mode));
      __result.__data_dependencies_.push_back(::std::move(__data_state.__metadata_));
    }
    return __result;
  }

  [[nodiscard]] _CCCL_HOST_API ::std::vector<region_id> __validate_plan(const logical_task_graph& __dag,
                                                                        const region_plan& __plan) const
  {
    if (__plan.task_regions().size() != __dag.nodes().size())
    {
      throw ::std::invalid_argument("region plan size does not match the logical task graph");
    }

    ::std::map<region_id, ::std::set<region_id>> __successors;
    ::std::map<region_id, ::std::size_t> __indegrees;
    for (const auto& __node : __dag.nodes())
    {
      const region_id __region = __plan.region_of(__node.id);
      if (__region == region_plan::unassigned_region)
      {
        throw ::std::invalid_argument("region plan leaves a logical task unassigned");
      }
      __indegrees.try_emplace(__region, 0);
    }

    if (__plan.region_places().size() != __indegrees.size())
    {
      throw ::std::invalid_argument("region plan must provide exactly one execution place per used region");
    }
    for (const auto& __entry : __indegrees)
    {
      if (!__plan.has_place(__entry.first))
      {
        throw ::std::invalid_argument("region plan leaves a used region without an execution place");
      }
    }
    for (const auto& [__region, __frequency] : __plan.region_target_core_clocks_mhz())
    {
      if (__indegrees.find(__region) == __indegrees.end())
      {
        throw ::std::invalid_argument("region plan assigns a target GPU core clock to an unused region");
      }
      if (__frequency == 0)
      {
        throw ::std::invalid_argument("region plan target GPU core clock must be greater than zero");
      }
    }

    for (const auto& [__from, __to] : __dag.edges())
    {
      const region_id __from_region = __plan.region_of(__from);
      const region_id __to_region   = __plan.region_of(__to);
      if (__from_region != __to_region && __successors[__from_region].insert(__to_region).second)
      {
        ++__indegrees[__to_region];
      }
    }

    ::std::set<region_id> __ready;
    for (const auto& [__region, __indegree] : __indegrees)
    {
      if (__indegree == 0)
      {
        __ready.insert(__region);
      }
    }

    ::std::vector<region_id> __result;
    __result.reserve(__indegrees.size());
    while (!__ready.empty())
    {
      const region_id __region = *__ready.begin();
      __ready.erase(__ready.begin());
      __result.push_back(__region);
      for (const region_id __successor : __successors[__region])
      {
        if (--__indegrees[__successor] == 0)
        {
          __ready.insert(__successor);
        }
      }
    }

    if (__result.size() != __indegrees.size())
    {
      throw ::std::invalid_argument("region plan produces a cyclic region dependency graph");
    }
    return __result;
  }

  template <typename...>
  friend class planned_graph_task;

  ::std::shared_ptr<reserved::__planned_graph_state> __planned_state_;
};

//! @brief Deferred task builder used by planned_graph_ctx.
template <typename... _Deps>
class planned_graph_task
{
public:
  _CCCL_HOST_API planned_graph_task(::std::shared_ptr<reserved::__planned_graph_state> __state,
                                    exec_place __place,
                                    task_dep<_Deps>... __dependencies)
      : __state_(::std::move(__state))
      , __place_(::std::move(__place))
      , __dependencies_(::std::move(__dependencies)...)
  {}

  _CCCL_HOST_API planned_graph_task& set_symbol(::std::string __symbol) &
  {
    __symbol_ = ::std::move(__symbol);
    return *this;
  }

  _CCCL_HOST_API planned_graph_task&& set_symbol(::std::string __symbol) &&
  {
    __symbol_ = ::std::move(__symbol);
    return ::std::move(*this);
  }

  template <typename _Fun>
  _CCCL_HOST_API void operator->*(_Fun&& __fun)
  {
    if (__state_ == nullptr)
    {
      throw ::std::logic_error("planned graph task body was already submitted");
    }

    using __payload_type = reserved::__planned_task_payload<::std::decay_t<_Fun>, _Deps...>;
    auto __payload       = ::std::apply(
      [&](const auto&... __dependencies) {
        return ::std::make_unique<__payload_type>(
          __place_, __symbol_, ::std::forward<_Fun>(__fun), __dependencies...);
      },
      __dependencies_);
    __state_->__add_task(::std::move(__payload));
    __state_.reset();
  }

private:
  ::std::shared_ptr<reserved::__planned_graph_state> __state_;
  exec_place __place_;
  ::std::tuple<task_dep<_Deps>...> __dependencies_;
  ::std::string __symbol_;
};
} // namespace cuda::experimental::stf

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL___STF_GRAPH_PLANNED_GRAPH_CTX_CUH
