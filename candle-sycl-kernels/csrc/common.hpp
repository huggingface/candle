// Shared helpers for the elementwise SYCL kernels.
#pragma once
#include "candle_sycl.h"
#include <sycl/sycl.hpp>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

using bf16 = sycl::ext::oneapi::bfloat16;
using f16 = sycl::half;

// Real definition of the handle that candle_sycl.h forward-declares for C.
//
// Besides the in-order queue it owns the host-side bookkeeping that lets
// copies and frees run without waiting for the device: device buffers whose
// free waits on a queued barrier (`retired`), and pinned host buffers that
// stage small uploads (`staging_busy` until their copy completes, then
// `staging_free`). Both lists complete in queue order, so they are polled
// from the front. `mu` guards them: a queue may be shared across threads.
struct CandleSyclQueue {
  struct Retired {
    sycl::event ev;
    std::vector<void *> ptrs;
  };
  struct Staging {
    sycl::event ev;
    void *ptr;
    size_t bytes;
  };

  sycl::queue q;
  // While a graph is being recorded on `q` (`candle_sycl_capture_begin`):
  // the graph, and the pinned host buffers that stage its uploads. Those
  // stay alive with the finished graph, which replays the copies.
  std::unique_ptr<sycl::ext::oneapi::experimental::command_graph<
      sycl::ext::oneapi::experimental::graph_state::modifiable>>
      recording;
  std::vector<void *> recording_host;
  std::mutex mu;
  std::deque<Retired> retired;
  std::deque<Staging> staging_busy;
  std::vector<std::pair<size_t, void *>> staging_free;

  // `profiling` records device timestamps on every command (for
  // `candle_sycl_marker`), at a small cost per submission.
  CandleSyclQueue(const sycl::device &d, bool profiling)
      : q(d, profiling ? sycl::property_list{sycl::property::queue::in_order{},
                                             sycl::property::queue::enable_profiling{}}
                       : sycl::property_list{sycl::property::queue::in_order{}}) {}
  ~CandleSyclQueue();

  // Release what the device has finished with; `all` after a full wait.
  // Callers hold `mu`.
  void reclaim(bool all);
};

// Compute the flat index into a strided source for dense output position `i`.
inline int64_t strided_index(int64_t i, const CandleSyclLayout &l) {
  if (l.num_dims == 0) {
    return i;
  }
  int64_t idx = l.offset;
  for (int d = (int)l.num_dims - 1; d >= 0; --d) {
    int64_t dim = l.dims[d];
    int64_t coord = i % dim;
    i /= dim;
    idx += coord * l.strides[d];
  }
  return idx;
}

inline bool is_dense(const CandleSyclLayout &l) { return l.num_dims == 0; }

// Accumulator type for elementwise math: widen fp16/bf16 to float.
template <typename T> struct Acc {
  using type = float;
};
template <> struct Acc<double> {
  using type = double;
};
template <typename T> inline auto to_acc(T v) {
  return static_cast<typename Acc<T>::type>(v);
}

// Dispatch a templated functor over the runtime dtype. F is a generic lambda
// `[&]<typename T>() { ... }`.
template <typename F>
int dispatch_dtype(CandleSyclDType dt, F &&f) {
  switch (dt) {
  case CANDLE_SYCL_U8: return f.template operator()<uint8_t>();
  case CANDLE_SYCL_U32: return f.template operator()<uint32_t>();
  case CANDLE_SYCL_I64: return f.template operator()<int64_t>();
  case CANDLE_SYCL_F16: return f.template operator()<f16>();
  case CANDLE_SYCL_BF16: return f.template operator()<bf16>();
  case CANDLE_SYCL_F32: return f.template operator()<float>();
  case CANDLE_SYCL_F64: return f.template operator()<double>();
  default: return CANDLE_SYCL_ERR_UNSUPPORTED_DTYPE;
  }
}

// Float-only dispatch (for ops undefined on integers).
template <typename F>
int dispatch_float(CandleSyclDType dt, F &&f) {
  switch (dt) {
  case CANDLE_SYCL_F16: return f.template operator()<f16>();
  case CANDLE_SYCL_BF16: return f.template operator()<bf16>();
  case CANDLE_SYCL_F32: return f.template operator()<float>();
  case CANDLE_SYCL_F64: return f.template operator()<double>();
  default: return CANDLE_SYCL_ERR_UNSUPPORTED_DTYPE;
  }
}
