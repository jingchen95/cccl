// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Inserted inside the snapshot's anonymous namespace. The full application always
// runs batch-reset after this diagnostic. Never add these counters to app energy.
void profile_check(const options& o, gpu_state& st, dag_buffers& buf, nvml_session& nvml, unsigned int target)
{
  if (!o.allow_clocks || !o.checksum || o.features != 256 || buf.home != 0 || buf.slot_home.at(0) != 0
      || buf.graphs.size() != 3 || o.input_mode != "batch-reset" || (target != 1410 && target != 1005))
  {
    throw std::runtime_error("profile requires mixed verification on GPU 0");
  }

  P_CHECK(cudaSetDevice(0));
  P_CHECK(cudaDeviceSynchronize());
  nvml.set_clock(0, target);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  std::filesystem::create_directories(o.output);
  std::ofstream out(o.output / ("profiles_" + std::to_string(target) + ".csv"));
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << "uuid,n,d,op,freq,rep,iterations,total_ms,total_mj,samples,matching\n";
  cudaEvent_t start{}, stop{};
  P_CHECK(cudaEventCreate(&start));
  P_CHECK(cudaEventCreate(&stop));
  P_CUSPARSE(cusparseSetStream(st.cusparse, nullptr));
  P_CUBLAS(cublasSetStream(st.cublas, nullptr));

  for (const auto& gr : buf.graphs)
  {
    cusparseSpMatDescr_t mat{};
    cusparseDnMatDescr_t b{}, c{};
    const int f         = o.features;
    const long long nnz = static_cast<long long>(gr.rows) * gr.nnz_per_row;
    P_CUSPARSE(cusparseCreateCsr(
      &mat,
      gr.rows,
      gr.rows,
      nnz,
      gr.rp,
      gr.ci,
      gr.av,
      CUSPARSE_INDEX_32I,
      CUSPARSE_INDEX_32I,
      CUSPARSE_INDEX_BASE_ZERO,
      CUDA_R_32F));
    P_CUSPARSE(cusparseCreateDnMat(&b, gr.rows, f, f, buf.h.at(0), CUDA_R_32F, CUSPARSE_ORDER_ROW));
    P_CUSPARSE(cusparseCreateDnMat(&c, gr.rows, f, f, buf.t.at(0), CUDA_R_32F, CUSPARSE_ORDER_ROW));
    for (bool sparse : {true, false})
    {
      auto launch = [&]() {
        const float alpha = 1.0F, beta = 0.0F;
        if (sparse)
        {
          P_CUSPARSE(cusparseSpMM(
            st.cusparse,
            CUSPARSE_OPERATION_NON_TRANSPOSE,
            CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha,
            mat,
            b,
            &beta,
            c,
            CUDA_R_32F,
            CUSPARSE_SPMM_ALG_DEFAULT,
            st.work.at(0)));
        }
        else
        {
          P_CUBLAS(cublasSgemm(
            st.cublas,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            f,
            gr.rows,
            f,
            &alpha,
            buf.w,
            f,
            buf.t.at(0),
            f,
            &beta,
            buf.hout.at(0),
            f));
        }
      };
      launch();
      P_CHECK(cudaEventRecord(start));
      launch();
      P_CHECK(cudaEventRecord(stop));
      P_CHECK(cudaEventSynchronize(stop));
      float ms = 0;
      P_CHECK(cudaEventElapsedTime(&ms, start, stop));
      if (!(ms > 0))
      {
        throw std::runtime_error("invalid profile pilot");
      }
      const int count = static_cast<int>(std::ceil(2000.0 / ms));
      for (int rep = 0; rep < 3; ++rep)
      {
        const auto before = nvml.energy_mj(0);
        P_CHECK(cudaEventRecord(start));
        for (int i = 0; i < count; ++i)
        {
          launch();
        }
        P_CHECK(cudaEventRecord(stop));
        int samples = 0, matching = 0;
        while (cudaEventQuery(stop) == cudaErrorNotReady)
        {
          ++samples;
          if (std::abs(static_cast<int>(nvml.clock_mhz(0)) - static_cast<int>(target)) <= 7)
          {
            ++matching;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        P_CHECK(cudaEventSynchronize(stop));
        const auto after = nvml.energy_mj(0);
        P_CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (after <= before)
        {
          throw std::runtime_error("invalid profile counter");
        }
        out << nvml.uuid(0) << ',' << gr.rows << ',' << gr.nnz_per_row << ',' << (sparse ? "spmm" : "gemm") << ','
            << target << ',' << rep << ',' << count << ',' << std::setprecision(10) << ms << ',' << (after - before)
            << ',' << samples << ',' << matching << '\n';
      }
    }
    P_CUSPARSE(cusparseDestroyDnMat(c));
    P_CUSPARSE(cusparseDestroyDnMat(b));
    P_CUSPARSE(cusparseDestroySpMat(mat));
  }
  out.close();
  P_CHECK(cudaEventDestroy(stop));
  P_CHECK(cudaEventDestroy(start));
}
