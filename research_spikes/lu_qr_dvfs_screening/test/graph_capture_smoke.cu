//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <cuda_runtime.h>

#include <cublas_v2.h>
#include <cusolverDn.h>

#include <algorithm>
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
  const int column = index / n;
  a[index] = row == column ? static_cast<double>(2 * n) : 1.0 / static_cast<double>(row + column + 1);
  b[index] = row == column ? 1.0 : 0.0001 * static_cast<double>((row + 3 * column) % 29);
  c[index] = row == column ? 1.0 : 0.0002 * static_cast<double>((3 * row + column) % 31);
}
} // namespace

int main(int argc, char** argv)
{
  if (argc != 4)
  {
    std::cerr << "usage: lu_qr_graph_capture_smoke TASK DEVICE TILE_SIZE\n";
    return 2;
  }
  const std::string task = argv[1];
  const int device = std::atoi(argv[2]);
  const int n = std::atoi(argv[3]);
  if (n <= 0)
  {
    std::cerr << "tile size must be positive\n";
    return 2;
  }

  try
  {
    CHECK_CUDA(cudaSetDevice(device));
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUBLAS(cublasCreate(&cublas));
    CHECK_CUSOLVER(cusolverDnCreate(&cusolver));
    CHECK_CUBLAS(cublasSetStream(cublas, stream));
    CHECK_CUSOLVER(cusolverDnSetStream(cusolver, stream));

    const std::size_t bytes = static_cast<std::size_t>(n) * n * sizeof(double);
    double* a = nullptr;
    double* b = nullptr;
    double* c = nullptr;
    double* tau = nullptr;
    double* workspace = nullptr;
    int* pivots = nullptr;
    int* info = nullptr;
    CHECK_CUDA(cudaMalloc(&a, bytes));
    CHECK_CUDA(cudaMalloc(&b, bytes));
    CHECK_CUDA(cudaMalloc(&c, bytes));
    CHECK_CUDA(cudaMalloc(&tau, static_cast<std::size_t>(n) * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&pivots, static_cast<std::size_t>(n) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&info, sizeof(int)));
    initialize<<<(n * n + 255) / 256, 256, 0, stream>>>(a, b, c, n);
    CHECK_CUDA(cudaGetLastError());

    int getrf_workspace = 0;
    int geqrf_workspace = 0;
    int ormqr_workspace = 0;
    CHECK_CUSOLVER(cusolverDnDgetrf_bufferSize(cusolver, n, n, a, n, &getrf_workspace));
    CHECK_CUSOLVER(cusolverDnDgeqrf_bufferSize(cusolver, n, n, a, n, &geqrf_workspace));
    CHECK_CUSOLVER(cusolverDnDormqr_bufferSize(
      cusolver,
      CUBLAS_SIDE_LEFT,
      CUBLAS_OP_T,
      n,
      n,
      n,
      a,
      n,
      tau,
      c,
      n,
      &ormqr_workspace));
    const int workspace_elements = std::max({getrf_workspace, geqrf_workspace, ormqr_workspace});
    CHECK_CUDA(cudaMalloc(&workspace, static_cast<std::size_t>(workspace_elements) * sizeof(double)));

    if (task == "QR_ORMQR")
    {
      CHECK_CUSOLVER(cusolverDnDgeqrf(
        cusolver, n, n, a, n, tau, workspace, workspace_elements, info));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    constexpr double one = 1.0;
    constexpr double minus_one = -1.0;
    cudaGraph_t child = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    if (task == "LU_GETRF")
    {
      CHECK_CUSOLVER(cusolverDnDgetrf(
        cusolver, n, n, a, n, workspace, pivots, info));
    }
    else if (task == "LU_TRSM")
    {
      CHECK_CUBLAS(cublasDtrsm(
        cublas,
        CUBLAS_SIDE_LEFT,
        CUBLAS_FILL_MODE_LOWER,
        CUBLAS_OP_N,
        CUBLAS_DIAG_UNIT,
        n,
        n,
        &one,
        a,
        n,
        b,
        n));
    }
    else if (task == "LU_GEMM")
    {
      CHECK_CUBLAS(cublasDgemm(
        cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &minus_one, a, n, b, n, &one, c, n));
    }
    else if (task == "QR_GEQRF")
    {
      CHECK_CUSOLVER(cusolverDnDgeqrf(
        cusolver, n, n, a, n, tau, workspace, workspace_elements, info));
    }
    else if (task == "QR_ORMQR")
    {
      CHECK_CUSOLVER(cusolverDnDormqr(
        cusolver,
        CUBLAS_SIDE_LEFT,
        CUBLAS_OP_T,
        n,
        n,
        n,
        a,
        n,
        tau,
        c,
        n,
        workspace,
        workspace_elements,
        info));
    }
    else
    {
      throw std::invalid_argument("unknown task: " + task);
    }
    CHECK_CUDA(cudaStreamEndCapture(stream, &child));

    cudaGraph_t parent = nullptr;
    cudaGraphExec_t executable = nullptr;
    cudaGraphNode_t child_node = nullptr;
    CHECK_CUDA(cudaGraphCreate(&parent, 0));
    CHECK_CUDA(cudaGraphAddChildGraphNode(&child_node, parent, nullptr, 0, child));
    CHECK_CUDA(cudaGraphInstantiate(&executable, parent, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphLaunch(executable, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    CHECK_CUDA(cudaGraphExecDestroy(executable));
    CHECK_CUDA(cudaGraphDestroy(parent));
    CHECK_CUDA(cudaGraphDestroy(child));
    CHECK_CUDA(cudaFree(workspace));
    CHECK_CUDA(cudaFree(info));
    CHECK_CUDA(cudaFree(pivots));
    CHECK_CUDA(cudaFree(tau));
    CHECK_CUDA(cudaFree(c));
    CHECK_CUDA(cudaFree(b));
    CHECK_CUDA(cudaFree(a));
    CHECK_CUSOLVER(cusolverDnDestroy(cusolver));
    CHECK_CUBLAS(cublasDestroy(cublas));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::cout << "LU_QR_CAPTURE_PASS task=" << task << " tile_size=" << n << '\n';
    return 0;
  }
  catch (const std::exception& error)
  {
    std::cerr << "LU_QR_CAPTURE_FAIL task=" << task << " tile_size=" << n << ": "
              << error.what() << '\n';
    return 1;
  }
}
