//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
void check(cudaError_t status, const char* expression)
{
  if (status != cudaSuccess)
  {
    throw std::runtime_error(std::string(expression) + ": " + cudaGetErrorString(status));
  }
}

#define CONTROL_CUDA_CHECK(expression) check((expression), #expression)

__global__ void write_value(int* output, int value)
{
  *output = value;
}

__global__ void increment_value(int* value)
{
  ++*value;
}

int run_transfer(cudaStream_t launch_stream, int* device_zero, int* device_one)
{
  cudaGraph_t graph = nullptr;
  CONTROL_CUDA_CHECK(cudaGraphCreate(&graph, 0));
  CONTROL_CUDA_CHECK(cudaSetDevice(0));
  int value = 30;
  void* write_arguments[] = {&device_zero, &value};
  cudaKernelNodeParams write_parameters{};
  write_parameters.func = reinterpret_cast<void*>(write_value);
  write_parameters.gridDim = dim3(1);
  write_parameters.blockDim = dim3(1);
  write_parameters.kernelParams = write_arguments;
  cudaGraphNode_t write_node = nullptr;
  CONTROL_CUDA_CHECK(cudaGraphAddKernelNode(&write_node, graph, nullptr, 0, &write_parameters));
  cudaGraphNode_t done_node = nullptr;
  CONTROL_CUDA_CHECK(cudaGraphAddEmptyNode(&done_node, graph, &write_node, 1));

  CONTROL_CUDA_CHECK(cudaSetDevice(1));
  cudaMemcpy3DParms copy_parameters{};
  copy_parameters.srcPtr = make_cudaPitchedPtr(device_zero, sizeof(int), 1, 1);
  copy_parameters.dstPtr = make_cudaPitchedPtr(device_one, sizeof(int), 1, 1);
  copy_parameters.extent = make_cudaExtent(sizeof(int), 1, 1);
  copy_parameters.kind = cudaMemcpyDefault;
  cudaGraphNode_t copy_node = nullptr;
  CONTROL_CUDA_CHECK(cudaGraphAddMemcpyNode(&copy_node, graph, &done_node, 1, &copy_parameters));

  void* increment_arguments[] = {&device_one};
  cudaKernelNodeParams increment_parameters{};
  increment_parameters.func = reinterpret_cast<void*>(increment_value);
  increment_parameters.gridDim = dim3(1);
  increment_parameters.blockDim = dim3(1);
  increment_parameters.kernelParams = increment_arguments;
  cudaGraphNode_t increment_node = nullptr;
  CONTROL_CUDA_CHECK(cudaGraphAddKernelNode(&increment_node, graph, &copy_node, 1, &increment_parameters));

  CONTROL_CUDA_CHECK(cudaSetDevice(0));
  cudaGraphExec_t executable = nullptr;
  CONTROL_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  CONTROL_CUDA_CHECK(cudaGraphLaunch(executable, launch_stream));
  CONTROL_CUDA_CHECK(cudaStreamSynchronize(launch_stream));
  CONTROL_CUDA_CHECK(cudaSetDevice(1));
  int observed = -1;
  CONTROL_CUDA_CHECK(cudaMemcpy(&observed, device_one, sizeof(int), cudaMemcpyDeviceToHost));
  CONTROL_CUDA_CHECK(cudaGraphExecDestroy(executable));
  CONTROL_CUDA_CHECK(cudaGraphDestroy(graph));
  return observed;
}

std::pair<int, int> run_explicit(cudaStream_t launch_stream, int* device_zero, int* device_one)
{
  cudaGraph_t graph = nullptr;
  CONTROL_CUDA_CHECK(cudaGraphCreate(&graph, 0));
  cudaGraphNode_t previous = nullptr;
  for (int device = 0; device < 2; ++device)
  {
    CONTROL_CUDA_CHECK(cudaSetDevice(device));
    int* pointer = device == 0 ? device_zero : device_one;
    int value = 10 + device;
    void* arguments[] = {&pointer, &value};
    cudaKernelNodeParams parameters{};
    parameters.func = reinterpret_cast<void*>(write_value);
    parameters.gridDim = dim3(1);
    parameters.blockDim = dim3(1);
    parameters.kernelParams = arguments;
    cudaGraphNode_t node = nullptr;
    CONTROL_CUDA_CHECK(cudaGraphAddKernelNode(&node, graph, previous == nullptr ? nullptr : &previous,
                                              previous == nullptr ? 0 : 1, &parameters));
    previous = node;
  }

  CONTROL_CUDA_CHECK(cudaSetDevice(0));
  cudaGraphExec_t executable = nullptr;
  CONTROL_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  CONTROL_CUDA_CHECK(cudaGraphLaunch(executable, launch_stream));
  CONTROL_CUDA_CHECK(cudaStreamSynchronize(launch_stream));
  int observed_zero = -1;
  int observed_one = -1;
  CONTROL_CUDA_CHECK(cudaMemcpy(&observed_zero, device_zero, sizeof(int), cudaMemcpyDeviceToHost));
  CONTROL_CUDA_CHECK(cudaSetDevice(1));
  CONTROL_CUDA_CHECK(cudaMemcpy(&observed_one, device_one, sizeof(int), cudaMemcpyDeviceToHost));
  CONTROL_CUDA_CHECK(cudaGraphExecDestroy(executable));
  CONTROL_CUDA_CHECK(cudaGraphDestroy(graph));
  return {observed_zero, observed_one};
}

std::pair<int, int> run_capture(
  cudaStream_t stream_zero, cudaStream_t stream_one, int* device_zero, int* device_one)
{
  cudaGraph_t graph = nullptr;
  CONTROL_CUDA_CHECK(cudaGraphCreate(&graph, 0));
  cudaGraphNode_t previous = nullptr;
  for (int device = 0; device < 2; ++device)
  {
    CONTROL_CUDA_CHECK(cudaSetDevice(device));
    const cudaStream_t stream = device == 0 ? stream_zero : stream_one;
    CONTROL_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
      stream, graph, previous == nullptr ? nullptr : &previous, nullptr, previous == nullptr ? 0 : 1,
      cudaStreamCaptureModeRelaxed));
    write_value<<<1, 1, 0, stream>>>(device == 0 ? device_zero : device_one, 20 + device);
    CONTROL_CUDA_CHECK(cudaPeekAtLastError());
    cudaGraph_t captured = nullptr;
    CONTROL_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
    std::size_t node_count = 0;
    CONTROL_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));
    std::vector<cudaGraphNode_t> nodes(node_count);
    CONTROL_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));
    previous = nodes.back();
  }

  CONTROL_CUDA_CHECK(cudaSetDevice(0));
  cudaGraphExec_t executable = nullptr;
  CONTROL_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  CONTROL_CUDA_CHECK(cudaGraphLaunch(executable, stream_zero));
  CONTROL_CUDA_CHECK(cudaStreamSynchronize(stream_zero));
  int observed_zero = -1;
  int observed_one = -1;
  CONTROL_CUDA_CHECK(cudaMemcpy(&observed_zero, device_zero, sizeof(int), cudaMemcpyDeviceToHost));
  CONTROL_CUDA_CHECK(cudaSetDevice(1));
  CONTROL_CUDA_CHECK(cudaMemcpy(&observed_one, device_one, sizeof(int), cudaMemcpyDeviceToHost));
  CONTROL_CUDA_CHECK(cudaGraphExecDestroy(executable));
  CONTROL_CUDA_CHECK(cudaGraphDestroy(graph));
  return {observed_zero, observed_one};
}
} // namespace

int main()
{
  try
  {
    int device_count = 0;
    CONTROL_CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count < 2)
    {
      std::cout << "NATIVE_MULTIDEVICE_STATUS=SKIP\n";
      return 0;
    }

    int* device_zero = nullptr;
    int* device_one = nullptr;
    cudaStream_t stream_zero = nullptr;
    cudaStream_t stream_one = nullptr;
    CONTROL_CUDA_CHECK(cudaSetDevice(0));
    CONTROL_CUDA_CHECK(cudaMalloc(&device_zero, sizeof(int)));
    CONTROL_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_zero, cudaStreamNonBlocking));
    CONTROL_CUDA_CHECK(cudaSetDevice(1));
    CONTROL_CUDA_CHECK(cudaMalloc(&device_one, sizeof(int)));
    CONTROL_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_one, cudaStreamNonBlocking));

    const auto explicit_values = run_explicit(stream_zero, device_zero, device_one);
    const auto capture_values = run_capture(stream_zero, stream_one, device_zero, device_one);
    const int transfer_value = run_transfer(stream_zero, device_zero, device_one);
    std::cout << "explicit=" << explicit_values.first << ',' << explicit_values.second << '\n';
    std::cout << "capture=" << capture_values.first << ',' << capture_values.second << '\n';
    std::cout << "transfer=" << transfer_value << '\n';
    const bool passed = explicit_values == std::pair<int, int>{10, 11}
                     && capture_values == std::pair<int, int>{20, 21} && transfer_value == 31;
    std::cout << "NATIVE_MULTIDEVICE_STATUS=" << (passed ? "PASS" : "FAIL") << '\n';

    CONTROL_CUDA_CHECK(cudaSetDevice(0));
    CONTROL_CUDA_CHECK(cudaStreamDestroy(stream_zero));
    CONTROL_CUDA_CHECK(cudaFree(device_zero));
    CONTROL_CUDA_CHECK(cudaSetDevice(1));
    CONTROL_CUDA_CHECK(cudaStreamDestroy(stream_one));
    CONTROL_CUDA_CHECK(cudaFree(device_one));
    return passed ? 0 : 1;
  }
  catch (const std::exception& error)
  {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
