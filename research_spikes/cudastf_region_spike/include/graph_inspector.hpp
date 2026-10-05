//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include "cuda_check.hpp"
#include "result_writer.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cudastf_region_spike
{
inline std::string handle_string(const void* handle)
{
  std::ostringstream out;
  out << "0x" << std::hex << reinterpret_cast<std::uintptr_t>(handle);
  return out.str();
}

inline const char* node_type_name(cudaGraphNodeType type)
{
  switch (type)
  {
    case cudaGraphNodeTypeKernel:
      return "kernel";
    case cudaGraphNodeTypeMemcpy:
      return "memcpy";
    case cudaGraphNodeTypeMemset:
      return "memset";
    case cudaGraphNodeTypeHost:
      return "host";
    case cudaGraphNodeTypeGraph:
      return "child_graph";
    case cudaGraphNodeTypeEmpty:
      return "empty";
    case cudaGraphNodeTypeWaitEvent:
      return "event_wait";
    case cudaGraphNodeTypeEventRecord:
      return "event_record";
    case cudaGraphNodeTypeExtSemaphoreSignal:
      return "external_semaphore_signal";
    case cudaGraphNodeTypeExtSemaphoreWait:
      return "external_semaphore_wait";
#if CUDART_VERSION >= 11040
    case cudaGraphNodeTypeMemAlloc:
      return "memory_allocation";
    case cudaGraphNodeTypeMemFree:
      return "memory_free";
#endif
#if CUDART_VERSION >= 13000
    case cudaGraphNodeTypeBatchMemOp:
      return "batch_memory_operation";
#endif
#if CUDART_VERSION >= 12040
    case cudaGraphNodeTypeConditional:
      return "conditional";
#endif
    default:
      return "unknown";
  }
}

struct graph_snapshot
{
  std::vector<cudaGraphNode_t> nodes;
  std::vector<cudaGraphNode_t> edge_sources;
  std::vector<cudaGraphNode_t> edge_destinations;
  std::unordered_map<int, std::size_t> type_counts;

  [[nodiscard]] std::size_t count(cudaGraphNodeType type) const
  {
    const auto found = type_counts.find(static_cast<int>(type));
    return found == type_counts.end() ? 0 : found->second;
  }
};

inline graph_snapshot inspect_graph(cudaGraph_t graph)
{
  graph_snapshot snapshot;
  std::size_t node_count = 0;
  CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));
  snapshot.nodes.resize(node_count);
  if (node_count != 0)
  {
    CUDA_CHECK(cudaGraphGetNodes(graph, snapshot.nodes.data(), &node_count));
    snapshot.nodes.resize(node_count);
  }

  for (const cudaGraphNode_t node : snapshot.nodes)
  {
    cudaGraphNodeType type{};
    CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    ++snapshot.type_counts[static_cast<int>(type)];
  }

  std::size_t edge_count = 0;
#if CUDART_VERSION >= 13000
  CUDA_CHECK(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edge_count));
#else
  CUDA_CHECK(cudaGraphGetEdges(graph, nullptr, nullptr, &edge_count));
#endif
  snapshot.edge_sources.resize(edge_count);
  snapshot.edge_destinations.resize(edge_count);
  if (edge_count != 0)
  {
#if CUDART_VERSION >= 13000
    CUDA_CHECK(cudaGraphGetEdges(
      graph, snapshot.edge_sources.data(), snapshot.edge_destinations.data(), nullptr, &edge_count));
#else
    CUDA_CHECK(
      cudaGraphGetEdges(graph, snapshot.edge_sources.data(), snapshot.edge_destinations.data(), &edge_count));
#endif
    snapshot.edge_sources.resize(edge_count);
    snapshot.edge_destinations.resize(edge_count);
  }
  return snapshot;
}

inline void write_graph_csv(
  cudaGraph_t graph,
  const std::filesystem::path& nodes_path,
  const std::filesystem::path& edges_path,
  std::string_view graph_label)
{
  const graph_snapshot snapshot = inspect_graph(graph);
  ensure_directory(nodes_path.parent_path());

  std::ofstream nodes(nodes_path);
  nodes << "graph_label,node_index,node_handle,node_type,child_graph_handle\n";
  for (std::size_t index = 0; index < snapshot.nodes.size(); ++index)
  {
    const cudaGraphNode_t node = snapshot.nodes[index];
    cudaGraphNodeType type{};
    CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    cudaGraph_t child = nullptr;
    if (type == cudaGraphNodeTypeGraph)
    {
      CUDA_CHECK(cudaGraphChildGraphNodeGetGraph(node, &child));
    }
    nodes << csv_escape(graph_label) << ',' << index << ',' << handle_string(node) << ',' << node_type_name(type) << ','
          << handle_string(child) << '\n';
  }

  std::ofstream edges(edges_path);
  edges << "graph_label,edge_index,source_handle,destination_handle\n";
  for (std::size_t index = 0; index < snapshot.edge_sources.size(); ++index)
  {
    edges << csv_escape(graph_label) << ',' << index << ',' << handle_string(snapshot.edge_sources[index]) << ','
          << handle_string(snapshot.edge_destinations[index]) << '\n';
  }
}

inline void write_dot(cudaGraph_t graph, const std::filesystem::path& path)
{
  ensure_directory(path.parent_path());
  CUDA_CHECK(cudaGraphDebugDotPrint(graph, path.string().c_str(), cudaGraphDebugDotFlagsVerbose));
}
} // namespace cudastf_region_spike
