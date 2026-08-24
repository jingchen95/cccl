//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL___STF_GRAPH_LOGICAL_TASK_GRAPH_CUH
#define _CUDA_EXPERIMENTAL___STF_GRAPH_LOGICAL_TASK_GRAPH_CUH

#include <cuda/std/detail/__config>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/experimental/__stf/internal/constants.cuh>
#include <cuda/experimental/__stf/internal/stf_places_into_stf_core.cuh>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <optional>
#include <ostream>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::stf
{
using logical_task_id = ::std::size_t;
using region_id       = ::std::size_t;

//! @brief Metadata for one logical-data dependency retained before graph materialization.
struct logical_task_dependency
{
  int data_id = -1;
  ::std::string data_symbol;
  access_mode mode = access_mode::none;
  ::std::string requested_data_place;
};

//! @brief Planner-visible metadata for one retained application task.
struct logical_task_node
{
  logical_task_id id = 0;
  ::std::string symbol;
  ::std::string type;
  ::std::string requested_exec_place;
  ::std::vector<logical_task_dependency> dependencies;
  ::std::vector<logical_task_id> predecessors;
  ::std::vector<logical_task_id> successors;
};

//! @brief Materializer-derived logical_data semantics at one region boundary.
struct region_data_dependency
{
  region_id region = 0;
  int data_id      = -1;
  ::std::string data_symbol;
  access_mode boundary_mode = access_mode::none;
  bool live_in              = false;
  bool live_out             = false;
  bool internal             = false;
};

//! @brief A retained application task DAG available before CUDA Graph materialization.
class logical_task_graph
{
public:
  _CCCL_HOST_API logical_task_graph() = default;

  _CCCL_HOST_API explicit logical_task_graph(::std::vector<logical_task_node> __nodes)
      : __nodes_(::std::move(__nodes))
  {
    __build_edges();
  }

  [[nodiscard]] _CCCL_HOST_API const ::std::vector<logical_task_node>& nodes() const noexcept
  {
    return __nodes_;
  }

  [[nodiscard]] _CCCL_HOST_API const ::std::vector<::std::pair<logical_task_id, logical_task_id>>&
  edges() const noexcept
  {
    return __edges_;
  }

  [[nodiscard]] _CCCL_HOST_API const logical_task_node& node(const logical_task_id __id) const
  {
    if (__id >= __nodes_.size())
    {
      throw ::std::out_of_range("logical task ID is outside the retained DAG");
    }
    return __nodes_[__id];
  }

  [[nodiscard]] _CCCL_HOST_API logical_task_id find_task(const ::std::string& __symbol) const
  {
    for (const auto& __node : __nodes_)
    {
      if (__node.symbol == __symbol)
      {
        return __node.id;
      }
    }
    throw ::std::out_of_range("logical task symbol was not found: " + __symbol);
  }

  [[nodiscard]] _CCCL_HOST_API ::std::vector<logical_task_id> topological_order() const
  {
    ::std::vector<::std::size_t> __indegrees(__nodes_.size(), 0);
    ::std::set<logical_task_id> __ready;
    for (const auto& __node : __nodes_)
    {
      __indegrees[__node.id] = __node.predecessors.size();
      if (__node.predecessors.empty())
      {
        __ready.insert(__node.id);
      }
    }

    ::std::vector<logical_task_id> __result;
    __result.reserve(__nodes_.size());
    while (!__ready.empty())
    {
      const logical_task_id __id = *__ready.begin();
      __ready.erase(__ready.begin());
      __result.push_back(__id);
      for (const logical_task_id __successor : __nodes_[__id].successors)
      {
        if (--__indegrees[__successor] == 0)
        {
          __ready.insert(__successor);
        }
      }
    }

    if (__result.size() != __nodes_.size())
    {
      throw ::std::invalid_argument("logical task graph contains a cycle");
    }
    return __result;
  }

  _CCCL_HOST_API void dump_dot(::std::ostream& __out) const
  {
    __out << "digraph logical_task_graph {\n";
    for (const auto& __node : __nodes_)
    {
      __out << "  task_" << __node.id << " [label=\"" << __escape_dot(__node.symbol) << "\\n"
            << __escape_dot(__node.type) << "\\n" << __escape_dot(__node.requested_exec_place) << "\"];\n";
    }
    for (const auto& [__from, __to] : __edges_)
    {
      __out << "  task_" << __from << " -> task_" << __to << ";\n";
    }
    __out << "}\n";
  }

private:
  _CCCL_HOST_API static ::std::string __escape_dot(const ::std::string& __input)
  {
    ::std::string __result;
    __result.reserve(__input.size());
    for (const char __character : __input)
    {
      if (__character == '\\' || __character == '"')
      {
        __result.push_back('\\');
      }
      __result.push_back(__character);
    }
    return __result;
  }

  _CCCL_HOST_API static bool __is_write_like(const access_mode __mode) noexcept
  {
    return __mode == access_mode::write || __mode == access_mode::rw || __mode == access_mode::reduce
        || __mode == access_mode::reduce_no_init;
  }

  _CCCL_HOST_API void __add_edge(const logical_task_id __from,
                                 const logical_task_id __to,
                                 ::std::set<::std::pair<logical_task_id, logical_task_id>>& __unique_edges)
  {
    if (__from == __to || !__unique_edges.emplace(__from, __to).second)
    {
      return;
    }
    __nodes_[__from].successors.push_back(__to);
    __nodes_[__to].predecessors.push_back(__from);
  }

  _CCCL_HOST_API void __build_edges()
  {
    ::std::unordered_map<int, logical_task_id> __last_writers;
    ::std::unordered_map<int, ::std::set<logical_task_id>> __current_readers;
    ::std::set<::std::pair<logical_task_id, logical_task_id>> __unique_edges;

    for (auto& __node : __nodes_)
    {
      if (__node.id >= __nodes_.size())
      {
        throw ::std::invalid_argument("logical task IDs must be dense and zero-based");
      }
      for (const auto& __dependency : __node.dependencies)
      {
        const int __data_id = __dependency.data_id;
        const auto __writer = __last_writers.find(__data_id);
        if (__is_write_like(__dependency.mode))
        {
          if (__writer != __last_writers.end())
          {
            __add_edge(__writer->second, __node.id, __unique_edges);
          }
          if (const auto __readers = __current_readers.find(__data_id); __readers != __current_readers.end())
          {
            for (const logical_task_id __reader : __readers->second)
            {
              __add_edge(__reader, __node.id, __unique_edges);
            }
            __current_readers.erase(__readers);
          }
          __last_writers[__data_id] = __node.id;
        }
        else if (__dependency.mode == access_mode::read)
        {
          if (__writer != __last_writers.end())
          {
            __add_edge(__writer->second, __node.id, __unique_edges);
          }
          __current_readers[__data_id].insert(__node.id);
        }
        else
        {
          throw ::std::invalid_argument("unsupported logical task dependency access mode");
        }
      }
    }

    __edges_.assign(__unique_edges.begin(), __unique_edges.end());
    for (auto& __node : __nodes_)
    {
      ::std::sort(__node.predecessors.begin(), __node.predecessors.end());
      ::std::sort(__node.successors.begin(), __node.successors.end());
    }
    static_cast<void>(topological_order());
  }

  ::std::vector<logical_task_node> __nodes_;
  ::std::vector<::std::pair<logical_task_id, logical_task_id>> __edges_;
};

//! @brief A planner result mapping tasks to regions and regions to execution places.
class region_plan
{
public:
  inline static constexpr region_id unassigned_region = ::std::numeric_limits<region_id>::max();

  _CCCL_HOST_API explicit region_plan(const ::std::size_t __task_count)
      : __task_regions_(__task_count, unassigned_region)
  {}

  _CCCL_HOST_API void assign(const logical_task_id __task, const region_id __region)
  {
    if (__task >= __task_regions_.size())
    {
      throw ::std::out_of_range("region plan task ID is outside the retained DAG");
    }
    __task_regions_[__task] = __region;
  }

  [[nodiscard]] _CCCL_HOST_API region_id region_of(const logical_task_id __task) const
  {
    if (__task >= __task_regions_.size())
    {
      throw ::std::out_of_range("region plan task ID is outside the retained DAG");
    }
    return __task_regions_[__task];
  }

  [[nodiscard]] _CCCL_HOST_API const ::std::vector<region_id>& task_regions() const noexcept
  {
    return __task_regions_;
  }

  _CCCL_HOST_API void place(const region_id __region, exec_place __place)
  {
    __region_places_.insert_or_assign(__region, ::std::move(__place));
  }

  [[nodiscard]] _CCCL_HOST_API bool has_place(const region_id __region) const noexcept
  {
    return __region_places_.find(__region) != __region_places_.end();
  }

  [[nodiscard]] _CCCL_HOST_API const exec_place& place_of(const region_id __region) const
  {
    const auto __found = __region_places_.find(__region);
    if (__found == __region_places_.end())
    {
      throw ::std::out_of_range("region plan has no execution place for the requested region");
    }
    return __found->second;
  }

  [[nodiscard]] _CCCL_HOST_API const ::std::map<region_id, exec_place>& region_places() const noexcept
  {
    return __region_places_;
  }

  _CCCL_HOST_API void target_core_clock_mhz(const region_id __region, const unsigned int __frequency_mhz)
  {
    if (__frequency_mhz == 0)
    {
      throw ::std::invalid_argument("region target GPU core clock must be greater than zero");
    }
    __region_target_core_clocks_mhz_.insert_or_assign(__region, __frequency_mhz);
  }

  [[nodiscard]] _CCCL_HOST_API ::std::optional<unsigned int>
  target_core_clock_mhz(const region_id __region) const noexcept
  {
    const auto __found = __region_target_core_clocks_mhz_.find(__region);
    if (__found == __region_target_core_clocks_mhz_.end())
    {
      return ::std::nullopt;
    }
    return __found->second;
  }

  [[nodiscard]] _CCCL_HOST_API const ::std::map<region_id, unsigned int>&
  region_target_core_clocks_mhz() const noexcept
  {
    return __region_target_core_clocks_mhz_;
  }

  [[nodiscard]] _CCCL_HOST_API ::std::size_t region_count() const
  {
    ::std::unordered_set<region_id> __regions;
    for (const region_id __region : __task_regions_)
    {
      if (__region != unassigned_region)
      {
        __regions.insert(__region);
      }
    }
    return __regions.size();
  }

private:
  ::std::vector<region_id> __task_regions_;
  ::std::map<region_id, exec_place> __region_places_;
  ::std::map<region_id, unsigned int> __region_target_core_clocks_mhz_;
};

//! @brief Minimal interface for assigning retained logical tasks to regions.
class region_planner
{
public:
  _CCCL_HOST_API virtual ~region_planner() = default;

  [[nodiscard]] _CCCL_HOST_API virtual region_plan plan(const logical_task_graph& __dag) const = 0;
};
} // namespace cuda::experimental::stf

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL___STF_GRAPH_LOGICAL_TASK_GRAPH_CUH
