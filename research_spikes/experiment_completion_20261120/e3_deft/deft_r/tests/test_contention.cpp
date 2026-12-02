// CPU check of the DEFT-R contention header (2026-11-28). Build: c++ -std=c++17 -I../overlay test_contention.cpp
//  part 1: ready count / cap on a synthetic DAG, branches below, at and above the 4-GPU threshold
//  part 2: per-candidate classification and the frequency the energy objective would request, on the real L40S
//          profile (argv[1]), for each kernel with cap off and cap on; transition cost is not modelled here
#include <cuda/experimental/__stf/internal/deft_r_contention.cuh>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(cond, msg)                                    \
  do                                                        \
  {                                                         \
    if (!(cond)) { ++failures; std::printf("FAIL %s\n", msg); } \
    else std::printf("ok   %s\n", msg);                     \
  } while (0)

int main(int argc, char** argv)
{
  using namespace deft_r;
  // DAG: INIT(100, unprofiled) -> A(0) -> B1..B6 (1..6) -> C(7); E(8) independent entry; X(200) unprofiled isolated
  contention_state s;
  for (int v = 0; v <= 8; ++v) s.schedulable.insert(v);
  s.predecessors[0] = {100};
  for (int b = 1; b <= 6; ++b) s.predecessors[b] = {0};
  s.predecessors[7] = {1, 2, 3, 4, 5, 6};
  // nothing scheduled yet: A and E are ready at t = 0 (INIT counts as available), Bs wait for A
  CHECK(ready_count(s, 0, 0.0) == 2, "t=0: A (self) and E ready; unprofiled INIT/X not counted");
  CHECK(!cap_active(2, 4), "2 ready <= 4 GPUs -> cap off");
  // A scheduled [0,10), E scheduled [0,5)
  s.start_ms[0] = 0; s.finish_ms[0] = 10; s.start_ms[8] = 0; s.finish_ms[8] = 5;
  CHECK(ready_count(s, 1, 5.0) == 0 + 0, "t=5: A still running, so no B is ready (self B1 not ready either)");
  CHECK(ready_count(s, 1, 10.0) == 6, "t=10: B1..B6 ready (5 not yet submitted counted via scheduled A)");
  CHECK(cap_active(6, 4), "6 ready > 4 GPUs -> cap on");
  // schedule B1..B4 starting at 10 on the 4 GPUs, B5/B6 later at 20
  for (int b = 1; b <= 4; ++b) { s.start_ms[b] = 10; s.finish_ms[b] = 20; }
  CHECK(ready_count(s, 5, 10.0) == 2, "t=10 after B1..B4 started: B5 (self) and B6 ready");
  CHECK(!cap_active(4, 4), "exactly 4 ready -> cap off (strict >)");
  s.start_ms[5] = 20; s.finish_ms[5] = 30;
  CHECK(ready_count(s, 6, 20.0) == 1, "t=20: only B6 (self); C waits for B5/B6");
  s.start_ms[6] = 20; s.finish_ms[6] = 30;
  CHECK(ready_count(s, 7, 30.0) == 1, "t=30: C ready");
  // effective slack and classification
  CHECK(std::fabs(effective_slack(50.0, 15.238, true, 0.02) - 0.30476) < 1e-9, "cap on: min(50, 2% x 15.238 ms)");
  CHECK(effective_slack(50.0, 15.238, false, 0.02) == 50.0, "cap off: slack");
  CHECK(effective_slack(0.1, 15.238, true, 0.02) == 0.1, "cap on, slack smaller than cap: slack");
  CHECK(classify(0.2, 50.0, 0.30476) == rejection::none, "dT within cap -> feasible");
  CHECK(classify(1.0, 50.0, 0.30476) == rejection::cap, "dT over cap but within slack -> rejected by cap");
  CHECK(classify(60.0, 50.0, 0.30476) == rejection::slack, "dT over slack -> rejected by slack");

  if (argc > 1)
  {
    std::ifstream in(argv[1]);
    std::map<std::string, std::vector<std::tuple<int, double, double>>> prof; // kernel -> (MHz, ms, W), device 0
    std::string line;
    while (std::getline(in, line))
    {
      std::stringstream ss(line);
      std::string k, dev, f, m, t, w;
      std::getline(ss, k, ','); std::getline(ss, dev, ','); std::getline(ss, f, ','); std::getline(ss, m, ',');
      std::getline(ss, t, ','); std::getline(ss, w, ',');
      if (dev == "0") prof[k].emplace_back(std::stoi(f), std::stod(t), std::stod(w));
    }
    std::printf("\nkernel   cap  slack_ms  feasible  rej_cap  rej_slack  requested_MHz(energy objective)\n");
    for (auto& [k, v] : prof)
    {
      double tb = 0; int fmax = 0;
      for (auto& [f, t, w] : v) if (f > fmax) { fmax = f; tb = t; }
      for (double slack : {0.0, 1.0, 50.0})
      {
        for (bool cap : {false, true})
        {
          const double eff = effective_slack(slack, tb, cap, 0.02);
          int nf = 0, nc = 0, ns = 0, best_f = -1; double best_e = 1e300;
          for (auto& [f, t, w] : v)
          {
            const double dt = std::max(0.0, t - tb);
            switch (classify(dt, slack, eff)) { case rejection::none: ++nf; break; case rejection::cap: ++nc; break; case rejection::slack: ++ns; break; }
            if (dt <= eff && t * w < best_e) { best_e = t * w; best_f = f; }
          }
          std::printf("%-7s  %-3s  %8.1f  %8d  %7d  %9d  %d\n", k.c_str(), cap ? "on" : "off", slack, nf, nc, ns, best_f);
        }
      }
    }
  }
  std::printf("\n%d failure(s)\n", failures);
  return failures ? 1 : 0;
}
