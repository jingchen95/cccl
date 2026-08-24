//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <cuda_runtime.h>

#include <cublas_v2.h>
#include <cusolverDn.h>

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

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

void check_cusolver(const cusolverStatus_t status, const char* const expression)
{
  if (status != CUSOLVER_STATUS_SUCCESS)
  {
    throw std::runtime_error(std::string(expression) + ": cuSOLVER status " + std::to_string(status));
  }
}

#define CHECK_CUDA(call) check_cuda((call), #call)
#define CHECK_CUBLAS(call) check_cublas((call), #call)
#define CHECK_CUSOLVER(call) check_cusolver((call), #call)

__global__ void initialize(double* const a, double* const b, double* const c, const int n)
{
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= n * n)
  {
    return;
  }
  const int row = index % n;
  const int col = index / n;
  a[index]      = row == col ? static_cast<double>(2 * n) : 1.0 / static_cast<double>(row + col + 1);
  b[index]      = row == col ? 1.0 : 0.001 * static_cast<double>((row + col) % 17);
  c[index]      = row == col ? 1.0 : 0.0;
}

template <typename Submit>
void capture_child_and_launch(const char* const label, const cudaStream_t stream, Submit submit)
{
  cudaGraph_t child = nullptr;
  cudaGraph_t parent = nullptr;
  cudaGraphExec_t executable = nullptr;
  bool capture_active = false;
  try
  {
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    capture_active = true;
    submit();
    CHECK_CUDA(cudaStreamEndCapture(stream, &child));
    capture_active = false;
    CHECK_CUDA(cudaGraphCreate(&parent, 0));
    cudaGraphNode_t child_node = nullptr;
    CHECK_CUDA(cudaGraphAddChildGraphNode(&child_node, parent, nullptr, 0, child));
    CHECK_CUDA(cudaGraphInstantiate(&executable, parent, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphLaunch(executable, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::cout << "CAPTURE_PASS," << label << '\n';
  }
  catch (...)
  {
    if (capture_active)
    {
      cudaGraph_t discarded = nullptr;
      static_cast<void>(cudaStreamEndCapture(stream, &discarded));
      if (discarded != nullptr)
      {
        static_cast<void>(cudaGraphDestroy(discarded));
      }
    }
    if (executable != nullptr)
    {
      static_cast<void>(cudaGraphExecDestroy(executable));
    }
    if (parent != nullptr)
    {
      static_cast<void>(cudaGraphDestroy(parent));
    }
    if (child != nullptr)
    {
      static_cast<void>(cudaGraphDestroy(child));
    }
    throw;
  }
  CHECK_CUDA(cudaGraphExecDestroy(executable));
  CHECK_CUDA(cudaGraphDestroy(parent));
  CHECK_CUDA(cudaGraphDestroy(child));
}
}

int main(int argc, char** argv)
{
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  const int n      = argc > 2 ? std::atoi(argv[2]) : 128;
  const int trsm_rows = argc > 3 ? std::atoi(argv[3]) : n;
  if (n <= 0 || trsm_rows <= 0 || trsm_rows > n)
  {
    std::cerr << "tile size and TRSM rows must be positive, with TRSM rows no larger than the tile\n";
    return 2;
  }

  try
  {
    CHECK_CUDA(cudaSetDevice(device));
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;
    CHECK_CUBLAS(cublasCreate(&cublas));
    CHECK_CUSOLVER(cusolverDnCreate(&cusolver));
    CHECK_CUBLAS(cublasSetStream(cublas, stream));
    CHECK_CUSOLVER(cusolverDnSetStream(cusolver, stream));

    const std::size_t bytes = static_cast<std::size_t>(n) * n * sizeof(double);
    double* a = nullptr;
    double* b = nullptr;
    double* c = nullptr;
    int* info = nullptr;
    CHECK_CUDA(cudaMalloc(&a, bytes));
    CHECK_CUDA(cudaMalloc(&b, bytes));
    CHECK_CUDA(cudaMalloc(&c, bytes));
    CHECK_CUDA(cudaMalloc(&info, sizeof(int)));
    initialize<<<(n * n + 255) / 256, 256, 0, stream>>>(a, b, c, n);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaStreamSynchronize(stream));

    const double one = 1.0;
    const double minus_one = -1.0;
    capture_child_and_launch("GEMM", stream, [&] {
      CHECK_CUBLAS(cublasDgemm(
        cublas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &minus_one, a, n, b, n, &one, c, n));
    });
    capture_child_and_launch("SYRK", stream, [&] {
      CHECK_CUBLAS(cublasDsyrk(
        cublas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &minus_one, a, n, &one, c, n));
    });
    capture_child_and_launch("TRSM", stream, [&] {
      CHECK_CUBLAS(cublasDtrsm(
        cublas,
        CUBLAS_SIDE_RIGHT,
        CUBLAS_FILL_MODE_LOWER,
        CUBLAS_OP_T,
        CUBLAS_DIAG_NON_UNIT,
        trsm_rows,
        n,
        &one,
        a,
        n,
        b,
        n));
    });

    initialize<<<(n * n + 255) / 256, 256, 0, stream>>>(a, b, c, n);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaStreamSynchronize(stream));
    int workspace_elements = 0;
    CHECK_CUSOLVER(cusolverDnDpotrf_bufferSize(
      cusolver, CUBLAS_FILL_MODE_LOWER, n, a, n, &workspace_elements));
    double* workspace = nullptr;
    CHECK_CUDA(cudaMalloc(&workspace, static_cast<std::size_t>(workspace_elements) * sizeof(double)));
    capture_child_and_launch("POTRF", stream, [&] {
      CHECK_CUSOLVER(cusolverDnDpotrf(
        cusolver,
        CUBLAS_FILL_MODE_LOWER,
        n,
        a,
        n,
        workspace,
        workspace_elements,
        info));
    });
    int host_info = -1;
    CHECK_CUDA(cudaMemcpy(&host_info, info, sizeof(int), cudaMemcpyDeviceToHost));
    if (host_info != 0)
    {
      throw std::runtime_error("captured POTRF returned devInfo=" + std::to_string(host_info));
    }

    CHECK_CUDA(cudaFree(workspace));
    CHECK_CUDA(cudaFree(info));
    CHECK_CUDA(cudaFree(c));
    CHECK_CUDA(cudaFree(b));
    CHECK_CUDA(cudaFree(a));
    CHECK_CUSOLVER(cusolverDnDestroy(cusolver));
    CHECK_CUBLAS(cublasDestroy(cublas));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::cout << "CHOLESKY_GRAPH_CAPTURE_SMOKE_PASS\n";
    return 0;
  }
  catch (const std::exception& error)
  {
    std::cerr << "CHOLESKY_GRAPH_CAPTURE_SMOKE_FAIL: " << error.what() << '\n';
    return 1;
  }
}
