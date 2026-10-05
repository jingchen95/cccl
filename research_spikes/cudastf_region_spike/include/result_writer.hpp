//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cudastf_region_spike
{
inline std::string json_escape(std::string_view value)
{
  std::ostringstream out;
  for (const char c : value)
  {
    switch (c)
    {
      case '\\':
        out << "\\\\";
        break;
      case '"':
        out << "\\\"";
        break;
      case '\n':
        out << "\\n";
        break;
      case '\r':
        out << "\\r";
        break;
      case '\t':
        out << "\\t";
        break;
      default:
        out << c;
        break;
    }
  }
  return out.str();
}

inline void ensure_directory(const std::filesystem::path& directory)
{
  std::error_code error;
  std::filesystem::create_directories(directory, error);
  if (error)
  {
    throw std::runtime_error("cannot create result directory " + directory.string() + ": " + error.message());
  }
}

inline void write_text(const std::filesystem::path& path, const std::string& contents)
{
  ensure_directory(path.parent_path());
  std::ofstream out(path);
  if (!out)
  {
    throw std::runtime_error("cannot open " + path.string());
  }
  out << contents;
}

inline void append_json_summary(
  const std::filesystem::path& directory,
  std::string_view test,
  std::string_view status,
  std::string_view detail)
{
  ensure_directory(directory);
  std::ofstream out(directory / "summary.jsonl", std::ios::app);
  if (!out)
  {
    throw std::runtime_error("cannot open summary.jsonl");
  }
  out << "{\"test\":\"" << json_escape(test) << "\",\"status\":\"" << json_escape(status)
      << "\",\"detail\":\"" << json_escape(detail) << "\"}\n";
  write_text(directory / "status.txt", std::string(status) + "\n");
}

struct latency_stats
{
  double mean_us   = 0.0;
  double median_us = 0.0;
  double min_us    = 0.0;
  double max_us    = 0.0;
};

inline latency_stats summarize_latencies(std::vector<double> samples)
{
  if (samples.empty())
  {
    return {};
  }

  std::sort(samples.begin(), samples.end());
  latency_stats result;
  result.mean_us = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
  const std::size_t middle = samples.size() / 2;
  result.median_us = samples.size() % 2 == 0 ? (samples[middle - 1] + samples[middle]) / 2.0 : samples[middle];
  result.min_us = samples.front();
  result.max_us = samples.back();
  return result;
}

template <typename Function>
double elapsed_us(Function&& function)
{
  const auto begin = std::chrono::steady_clock::now();
  function();
  const auto end = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(end - begin).count();
}

inline std::string csv_escape(std::string_view value)
{
  if (value.find_first_of(",\"\n") == std::string_view::npos)
  {
    return std::string(value);
  }

  std::string result{"\""};
  for (const char c : value)
  {
    result += c == '"' ? "\"\"" : std::string(1, c);
  }
  result += '"';
  return result;
}

inline std::filesystem::path parse_results_dir(int argc, char** argv, std::string_view default_directory)
{
  std::filesystem::path result(default_directory);
  for (int index = 1; index < argc; ++index)
  {
    const std::string_view argument(argv[index]);
    if (argument == "--results-dir" && index + 1 < argc)
    {
      result = argv[++index];
    }
  }
  return result;
}

inline int parse_integer_argument(int argc, char** argv, std::string_view name, int default_value)
{
  for (int index = 1; index < argc; ++index)
  {
    if (std::string_view(argv[index]) == name && index + 1 < argc)
    {
      return std::stoi(argv[++index]);
    }
  }
  return default_value;
}
} // namespace cudastf_region_spike
