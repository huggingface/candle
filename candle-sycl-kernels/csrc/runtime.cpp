// Host-side SYCL runtime: queue, USM, memcpy, device info.
#include "common.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <vector>

using sycl::queue;

namespace {
std::vector<sycl::device> gpu_devices() {
  std::vector<sycl::device> out;
  for (const auto &p : sycl::platform::get_platforms()) {
    for (const auto &d : p.get_devices(sycl::info::device_type::gpu)) {
      out.push_back(d);
    }
  }
  return out;
}
} // namespace

extern "C" {

int candle_sycl_device_count(void) {
  try {
    return (int)gpu_devices().size();
  } catch (...) {
    return 0;
  }
}

CandleSyclQueue *candle_sycl_queue_new(int ordinal) {
  try {
    auto devs = gpu_devices();
    if (ordinal < 0 || (size_t)ordinal >= devs.size()) {
      return nullptr;
    }
    // CANDLE_SYCL_PROFILE=1: device timestamps for `candle_sycl_marker`.
    const char *prof = std::getenv("CANDLE_SYCL_PROFILE");
    const bool profiling = prof && *prof && std::strcmp(prof, "0") != 0;
    return new CandleSyclQueue(devs[ordinal], profiling);
  } catch (...) {
    return nullptr;
  }
}

void candle_sycl_queue_free(CandleSyclQueue *q) { delete q; }

void *candle_sycl_queue_native(CandleSyclQueue *q) { return &q->q; }

int candle_sycl_synchronize(CandleSyclQueue *q) {
  try {
    if (q->recording) return CANDLE_SYCL_ERR_INVALID;
    q->q.wait_and_throw();
    std::lock_guard<std::mutex> lock(q->mu);
    q->reclaim(true);
    return CANDLE_SYCL_OK;
  } catch (...) {
    return CANDLE_SYCL_ERR_EXCEPTION;
  }
}

int candle_sycl_device_info(CandleSyclQueue *q, CandleSyclDeviceInfo *out) {
  try {
    auto d = q->q.get_device();
    auto name = d.get_info<sycl::info::device::name>();
    std::memset(out, 0, sizeof(*out));
    std::strncpy(out->name, name.c_str(), sizeof(out->name) - 1);
    out->global_mem_bytes = d.get_info<sycl::info::device::global_mem_size>();
    out->max_compute_units = d.get_info<sycl::info::device::max_compute_units>();
    out->max_clock_khz = d.get_info<sycl::info::device::max_clock_frequency>() * 1000u;
    out->is_integrated = d.get_info<sycl::info::device::host_unified_memory>() ? 1 : 0;
    out->supports_fp16 = d.has(sycl::aspect::fp16) ? 1 : 0;
    out->supports_fp64 = d.has(sycl::aspect::fp64) ? 1 : 0;
    return CANDLE_SYCL_OK;
  } catch (...) {
    return CANDLE_SYCL_ERR_EXCEPTION;
  }
}

namespace {
// Uploads up to this size are staged through pinned host memory and do not
// wait; larger ones (weights at load time) copy synchronously.
constexpr size_t kStagingMax = 8u << 20;

bool complete(const sycl::event &ev) {
  return ev.get_info<sycl::info::event::command_execution_status>() ==
         sycl::info::event_command_status::complete;
}
} // namespace

CandleSyclQueue::~CandleSyclQueue() {
  try {
    q.wait();
  } catch (...) {
  }
  std::lock_guard<std::mutex> lock(mu);
  reclaim(true);
  for (auto &[bytes, ptr] : staging_free) {
    sycl::free(ptr, q);
  }
}

void CandleSyclQueue::reclaim(bool all) {
  while (!retired.empty() && (all || complete(retired.front().ev))) {
    for (void *p : retired.front().ptrs) {
      sycl::free(p, q);
    }
    retired.pop_front();
  }
  while (!staging_busy.empty() && (all || complete(staging_busy.front().ev))) {
    staging_free.emplace_back(staging_busy.front().bytes, staging_busy.front().ptr);
    staging_busy.pop_front();
  }
}

void *candle_sycl_malloc(CandleSyclQueue *q, size_t bytes) {
  try {
    if (bytes == 0) {
      bytes = 1;
    }
    return sycl::malloc_device(bytes, q->q);
  } catch (...) {
    return nullptr;
  }
}

void candle_sycl_free(CandleSyclQueue *q, void *ptr) {
  if (ptr) {
    sycl::free(ptr, q->q);
  }
}

// Free `ptrs` once every kernel already enqueued has run, without waiting:
// a barrier marks that point, and the pointers are freed when a later call
// finds it complete (or at the next synchronize).
int candle_sycl_free_deferred(CandleSyclQueue *q, void *const *ptrs, size_t n) {
  try {
    if (n == 0) return CANDLE_SYCL_OK;
    if (q->recording) return CANDLE_SYCL_ERR_INVALID;
    CandleSyclQueue::Retired r{q->q.ext_oneapi_submit_barrier(),
                               std::vector<void *>(ptrs, ptrs + n)};
    std::lock_guard<std::mutex> lock(q->mu);
    q->retired.push_back(std::move(r));
    q->reclaim(false);
    return CANDLE_SYCL_OK;
  } catch (...) {
    return CANDLE_SYCL_ERR_EXCEPTION;
  }
}

// Device-side copies and fills are ordered by the in-order queue like any
// kernel, so they are only enqueued.
int candle_sycl_memcpy_dtod(CandleSyclQueue *q, void *dst, const void *src, size_t bytes) {
  try {
    if (bytes) q->q.memcpy(dst, src, bytes);
    return CANDLE_SYCL_OK;
  } catch (...) {
    return CANDLE_SYCL_ERR_EXCEPTION;
  }
}

// The caller's buffer (a Vec, an mmap'd file) may go away as soon as this
// returns, so a small upload is first copied into a pinned staging buffer that
// stays alive until the device has read it; the host does not wait. A large
// one copies straight from the caller's memory and waits for that copy.
int candle_sycl_memcpy_htod(CandleSyclQueue *q, void *dst, const void *src, size_t bytes) {
  try {
    if (!bytes) return CANDLE_SYCL_OK;
    if (q->recording) {
      // A recorded copy has no event to poll, and the graph replays it from
      // this buffer, so the buffer lives as long as the graph.
      void *stage = sycl::malloc_host(bytes, q->q);
      if (!stage) return CANDLE_SYCL_ERR_ALLOC;
      std::memcpy(stage, src, bytes);
      q->recording_host.push_back(stage);
      q->q.memcpy(dst, stage, bytes);
      return CANDLE_SYCL_OK;
    }
    if (bytes > kStagingMax) {
      q->q.memcpy(dst, src, bytes).wait_and_throw();
      return CANDLE_SYCL_OK;
    }
    std::lock_guard<std::mutex> lock(q->mu);
    q->reclaim(false);
    void *stage = nullptr;
    size_t stage_bytes = 0;
    // Smallest free buffer that fits; few distinct sizes are in flight.
    size_t best = q->staging_free.size();
    for (size_t i = 0; i < q->staging_free.size(); ++i) {
      if (q->staging_free[i].first >= bytes &&
          (best == q->staging_free.size() ||
           q->staging_free[i].first < q->staging_free[best].first)) {
        best = i;
      }
    }
    if (best < q->staging_free.size()) {
      std::tie(stage_bytes, stage) = q->staging_free[best];
      q->staging_free[best] = q->staging_free.back();
      q->staging_free.pop_back();
    } else {
      stage_bytes = 4096;
      while (stage_bytes < bytes) stage_bytes <<= 1;
      stage = sycl::malloc_host(stage_bytes, q->q);
      if (!stage) return CANDLE_SYCL_ERR_EXCEPTION;
    }
    std::memcpy(stage, src, bytes);
    q->staging_busy.push_back({q->q.memcpy(dst, stage, bytes), stage, stage_bytes});
    return CANDLE_SYCL_OK;
  } catch (...) {
    return CANDLE_SYCL_ERR_EXCEPTION;
  }
}

// The host needs the data, so this waits, for the copy and therefore (in-order
// queue) for everything enqueued before it.
int candle_sycl_memcpy_dtoh(CandleSyclQueue *q, void *dst, const void *src, size_t bytes) {
  try {
    if (q->recording) return CANDLE_SYCL_ERR_INVALID;
    if (bytes) q->q.memcpy(dst, src, bytes).wait_and_throw();
    return CANDLE_SYCL_OK;
  } catch (...) {
    return CANDLE_SYCL_ERR_EXCEPTION;
  }
}

namespace sycl_exp = sycl::ext::oneapi::experimental;

} // extern "C"

struct CandleSyclGraph {
  sycl_exp::command_graph<sycl_exp::graph_state::executable> exec;
  std::vector<void *> host;
};

extern "C" {

int candle_sycl_capture_begin(CandleSyclQueue *q) {
  try {
    if (q->recording) return CANDLE_SYCL_ERR_INVALID;
    q->recording = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::modifiable>>(
        q->q.get_context(), q->q.get_device());
    q->recording->begin_recording(q->q);
    return CANDLE_SYCL_OK;
  } catch (const std::exception &e) {
    fprintf(stderr, "[candle_sycl_capture_begin] %s\n", e.what());
    q->recording.reset();
    return CANDLE_SYCL_ERR_EXCEPTION;
  }
}

CandleSyclGraph *candle_sycl_capture_end(CandleSyclQueue *q, int finalize) {
  if (!q->recording) return nullptr;
  auto graph = std::move(q->recording);
  auto host = std::move(q->recording_host);
  q->recording_host.clear();
  CandleSyclGraph *out = nullptr;
  try {
    graph->end_recording();
    if (finalize) out = new CandleSyclGraph{graph->finalize(), host};
  } catch (const std::exception &e) {
    fprintf(stderr, "[candle_sycl_capture_end] %s\n", e.what());
  }
  if (!out) {
    // Nothing recorded ever ran, so the staging buffers are idle.
    for (void *p : host) sycl::free(p, q->q);
  }
  return out;
}

int candle_sycl_graph_launch(CandleSyclQueue *q, CandleSyclGraph *g) {
  try {
    if (q->recording) return CANDLE_SYCL_ERR_INVALID;
    q->q.ext_oneapi_graph(g->exec);
    return CANDLE_SYCL_OK;
  } catch (const std::exception &e) {
    fprintf(stderr, "[candle_sycl_graph_launch] %s\n", e.what());
    return CANDLE_SYCL_ERR_LAUNCH;
  }
}

void candle_sycl_graph_free(CandleSyclQueue *q, CandleSyclGraph *g) {
  if (!g) return;
  for (void *p : g->host) sycl::free(p, q->q);
  delete g;
}

void *candle_sycl_marker(CandleSyclQueue *q) {
  try {
    if (q->recording) return nullptr;
    return new sycl::event(q->q.ext_oneapi_submit_barrier());
  } catch (...) {
    return nullptr;
  }
}

uint64_t candle_sycl_marker_ns(void *marker) {
  try {
    return static_cast<sycl::event *>(marker)
        ->get_profiling_info<sycl::info::event_profiling::command_end>();
  } catch (...) {
    return 0;
  }
}

void candle_sycl_marker_free(void *marker) { delete static_cast<sycl::event *>(marker); }

int candle_sycl_memset(CandleSyclQueue *q, void *dst, int value, size_t bytes) {
  try {
    if (bytes) q->q.memset(dst, value, bytes);
    return CANDLE_SYCL_OK;
  } catch (...) {
    return CANDLE_SYCL_ERR_EXCEPTION;
  }
}

} // extern "C"
