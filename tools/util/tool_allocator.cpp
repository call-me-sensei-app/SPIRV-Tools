// Copyright (c) 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// A size-class arena behind the global operator new/delete of the command
// line tools.
//
// The tools are short-lived processes that make a very large number of small
// allocations (instructions, operand lists, analysis tables).  On Apple
// platforms the system allocator dominates their run time, and replacing it
// the usual way (exporting operator new/delete from the executable, as
// mimalloc does) makes dyld patch every use in the shared cache at launch,
// which costs more than the whole optimization pipeline for a small shader.
//
// Instead the tools are linked with only |main| exported, so the operators
// below stay private to the executable, and the arena is registered as a
// malloc zone.  Registration is what keeps the two allocators interoperable:
//
//  * A block handed out here and released by a system library (libc++
//    releasing a string buffer through its own operator delete, say) reaches
//    free(), which asks each registered zone for the owner and finds the
//    arena.
//  * A block obtained from the system and released by the tool reaches
//    operator delete below, fails the address-range test, and goes to free().
//
// Blocks are never returned to the system; they are recycled through
// per-size-class free lists.  Requests above |kMaxArenaAlloc| go straight to
// malloc.

#if defined(__APPLE__)

#include <malloc/malloc.h>
#include <pthread.h>
#include <sys/mman.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>

namespace {

// Address space reserved for the arena.  Pages are committed on first touch.
constexpr size_t kArenaBytes = size_t{1} << 34;
// Granule at which the arena is handed to size classes.
constexpr size_t kChunkShift = 16;
constexpr size_t kChunkBytes = size_t{1} << kChunkShift;
constexpr size_t kNumChunks = kArenaBytes >> kChunkShift;
// Largest request served from the arena.
constexpr size_t kMaxArenaAlloc = 32768;
constexpr unsigned kNumClasses = 87;

struct SizeClass {
  void* free_list;
  char* bump_cur;
  char* bump_end;
  uint32_t size;
};

struct Arena {
  malloc_zone_t zone;
  malloc_introspection_t introspect;
  std::atomic_flag lock;
  char* base;
  char* top;
  char* limit;
  SizeClass classes[kNumClasses];
  // Size class of the blocks in each chunk.
  uint8_t chunk_class[kNumChunks];
};

enum State : int { kUninitialized, kReady, kDisabled, kInitializing };

// Zero-initialized, so usable from static initializers in any order.
Arena g_arena;
std::atomic<int> g_state{kUninitialized};

// Size classes are spaced 16 bytes apart up to 512, then 64, 256 and 4096
// bytes apart up to 2048, 8192 and 32768 respectively.
inline unsigned ClassIndex(size_t size) {
  if (size <= 512) return static_cast<unsigned>((size + 15) >> 4);
  if (size <= 2048) return 32 + static_cast<unsigned>((size - 512 + 63) >> 6);
  if (size <= 8192) return 56 + static_cast<unsigned>((size - 2048 + 255) >> 8);
  return 80 + static_cast<unsigned>((size - 8192 + 4095) >> 12);
}

inline uint32_t ClassSize(unsigned index) {
  if (index <= 32) return index << 4;
  if (index <= 56) return 512 + ((index - 32) << 6);
  if (index <= 80) return 2048 + ((index - 56) << 8);
  return 8192 + ((index - 80) << 12);
}

inline bool InArena(const void* p) {
  return static_cast<size_t>(static_cast<const char*>(p) - g_arena.base) <
         static_cast<size_t>(g_arena.top - g_arena.base);
}

inline size_t ChunkOf(const void* p) {
  return static_cast<size_t>(static_cast<const char*>(p) - g_arena.base) >>
         kChunkShift;
}

// The tools are single threaded, so the lock is only taken once the process
// has started a second thread; until then nothing can race with the caller.
// It keeps the zone entry points well defined should a system library ever
// release a block from a thread of its own.
struct LockGuard {
  LockGuard() : locked_(pthread_is_threaded_np() != 0) {
    if (locked_) {
      while (g_arena.lock.test_and_set(std::memory_order_acquire)) {
      }
    }
  }
  ~LockGuard() {
    if (locked_) g_arena.lock.clear(std::memory_order_release);
  }

 private:
  const bool locked_;
};

// Gives |sc| a fresh run of chunks and returns its first block, or null if the
// arena is exhausted.  Called with the lock held.
void* RefillClass(SizeClass* sc, unsigned index) {
  const size_t run =
      sc->size <= kChunkBytes / 8 ? kChunkBytes : kChunkBytes * 4;
  if (static_cast<size_t>(g_arena.limit - g_arena.top) < run) return nullptr;
  char* start = g_arena.top;
  const size_t first = ChunkOf(start);
  for (size_t i = 0; i < (run >> kChunkShift); ++i) {
    g_arena.chunk_class[first + i] = static_cast<uint8_t>(index);
  }
  g_arena.top += run;
  sc->bump_cur = start + sc->size;
  sc->bump_end = start + (run / sc->size) * sc->size;
  return start;
}

inline void* ArenaAllocate(size_t size) {
  const unsigned index = ClassIndex(size ? size : 1);
  SizeClass* sc = &g_arena.classes[index];
  LockGuard guard;
  void* p = sc->free_list;
  if (p != nullptr) {
    sc->free_list = *static_cast<void**>(p);
    return p;
  }
  if (sc->bump_cur != sc->bump_end) {
    p = sc->bump_cur;
    sc->bump_cur += sc->size;
    return p;
  }
  return RefillClass(sc, index);
}

inline void ArenaRelease(void* p) {
  const size_t chunk = ChunkOf(p);
  LockGuard guard;
  SizeClass* sc = &g_arena.classes[g_arena.chunk_class[chunk]];
  *static_cast<void**>(p) = sc->free_list;
  sc->free_list = p;
}

// Zone entry points.  Only |size|, |free| and |realloc| are reached in
// practice, through free(), realloc() and malloc_size() on an arena block.
// Nothing allocates from the zone by name, so those entries defer to malloc.

size_t ZoneSize(malloc_zone_t*, const void* p) {
  if (!InArena(p)) return 0;
  return g_arena.classes[g_arena.chunk_class[ChunkOf(p)]].size;
}

void* ZoneMalloc(malloc_zone_t*, size_t size) { return malloc(size); }

void* ZoneCalloc(malloc_zone_t*, size_t count, size_t size) {
  return calloc(count, size);
}

void* ZoneValloc(malloc_zone_t*, size_t size) { return valloc(size); }

void* ZoneMemalign(malloc_zone_t*, size_t alignment, size_t size) {
  void* p = nullptr;
  if (posix_memalign(&p, alignment, size) != 0) return nullptr;
  return p;
}

void ZoneFree(malloc_zone_t*, void* p) {
  if (p != nullptr) ArenaRelease(p);
}

void ZoneFreeDefiniteSize(malloc_zone_t*, void* p, size_t) {
  if (p != nullptr) ArenaRelease(p);
}

void* ZoneRealloc(malloc_zone_t* zone, void* p, size_t size) {
  void* q = malloc(size);
  if (q == nullptr) return nullptr;
  if (p != nullptr) {
    const size_t old_size = ZoneSize(zone, p);
    memcpy(q, p, old_size < size ? old_size : size);
    ArenaRelease(p);
  }
  return q;
}

void ZoneDestroy(malloc_zone_t*) {}

unsigned ZoneBatchMalloc(malloc_zone_t*, size_t, void**, unsigned) {
  return 0;
}

void ZoneBatchFree(malloc_zone_t*, void** blocks, unsigned count) {
  for (unsigned i = 0; i < count; ++i) {
    if (blocks[i] != nullptr) ArenaRelease(blocks[i]);
  }
}

size_t ZonePressureRelief(malloc_zone_t*, size_t) { return 0; }

boolean_t ZoneClaimedAddress(malloc_zone_t*, void* p) { return InArena(p); }

kern_return_t IntrospectEnumerator(task_t, void*, unsigned, vm_address_t,
                                   memory_reader_t, vm_range_recorder_t) {
  return KERN_SUCCESS;
}

size_t IntrospectGoodSize(malloc_zone_t*, size_t size) { return size; }

boolean_t IntrospectCheck(malloc_zone_t*) { return true; }

void IntrospectPrint(malloc_zone_t*, boolean_t) {}

void IntrospectLog(malloc_zone_t*, void*) {}

void IntrospectForceLock(malloc_zone_t*) {}

void IntrospectForceUnlock(malloc_zone_t*) {}

void IntrospectStatistics(malloc_zone_t*, malloc_statistics_t* stats) {
  memset(stats, 0, sizeof(*stats));
}

boolean_t IntrospectZoneLocked(malloc_zone_t*) { return false; }

void IntrospectReinitLock(malloc_zone_t*) {}

bool InitializeArena() {
  void* mem = mmap(nullptr, kArenaBytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANON, -1, 0);
  if (mem == MAP_FAILED) return false;

  Arena* arena = &g_arena;
  arena->base = arena->top = static_cast<char*>(mem);
  arena->limit = arena->base + kArenaBytes;
  for (unsigned i = 0; i < kNumClasses; ++i) {
    arena->classes[i].size = ClassSize(i);
  }

  arena->introspect.enumerator = IntrospectEnumerator;
  arena->introspect.good_size = IntrospectGoodSize;
  arena->introspect.check = IntrospectCheck;
  arena->introspect.print = IntrospectPrint;
  arena->introspect.log = IntrospectLog;
  arena->introspect.force_lock = IntrospectForceLock;
  arena->introspect.force_unlock = IntrospectForceUnlock;
  arena->introspect.statistics = IntrospectStatistics;
  arena->introspect.zone_locked = IntrospectZoneLocked;
  arena->introspect.reinit_lock = IntrospectReinitLock;

  arena->zone.size = ZoneSize;
  arena->zone.malloc = ZoneMalloc;
  arena->zone.calloc = ZoneCalloc;
  arena->zone.valloc = ZoneValloc;
  arena->zone.free = ZoneFree;
  arena->zone.realloc = ZoneRealloc;
  arena->zone.destroy = ZoneDestroy;
  arena->zone.zone_name = "spirv-tools-arena";
  arena->zone.batch_malloc = ZoneBatchMalloc;
  arena->zone.batch_free = ZoneBatchFree;
  arena->zone.introspect = &arena->introspect;
  // Version 10 covers every entry up to |claimed_address|.
  arena->zone.version = 10;
  arena->zone.memalign = ZoneMemalign;
  arena->zone.free_definite_size = ZoneFreeDefiniteSize;
  arena->zone.pressure_relief = ZonePressureRelief;
  arena->zone.claimed_address = ZoneClaimedAddress;
  malloc_zone_register(&arena->zone);
  return true;
}

__attribute__((noinline)) bool EnsureInitialized() {
  int expected = kUninitialized;
  if (g_state.compare_exchange_strong(expected, kInitializing)) {
    g_state.store(InitializeArena() ? kReady : kDisabled);
  } else {
    while (g_state.load() == kInitializing) {
    }
  }
  return g_state.load() == kReady;
}

inline void* Allocate(size_t size) {
  if (size <= kMaxArenaAlloc &&
      (g_state.load(std::memory_order_relaxed) == kReady ||
       EnsureInitialized())) {
    void* p = ArenaAllocate(size);
    if (p != nullptr) return p;
  }
  return malloc(size ? size : 1);
}

inline void Deallocate(void* p) {
  if (p == nullptr) return;
  if (InArena(p)) {
    ArenaRelease(p);
  } else {
    free(p);
  }
}

}  // namespace

// The over-aligned forms are left to the C++ runtime: they are consistent
// with each other and never mix with the forms below.

void* operator new(size_t size) {
  void* p = Allocate(size);
  if (p == nullptr) abort();
  return p;
}

void* operator new[](size_t size) {
  void* p = Allocate(size);
  if (p == nullptr) abort();
  return p;
}

void* operator new(size_t size, const std::nothrow_t&) noexcept {
  return Allocate(size);
}

void* operator new[](size_t size, const std::nothrow_t&) noexcept {
  return Allocate(size);
}

void operator delete(void* p) noexcept { Deallocate(p); }

void operator delete[](void* p) noexcept { Deallocate(p); }

void operator delete(void* p, size_t) noexcept { Deallocate(p); }

void operator delete[](void* p, size_t) noexcept { Deallocate(p); }

void operator delete(void* p, const std::nothrow_t&) noexcept {
  Deallocate(p);
}

void operator delete[](void* p, const std::nothrow_t&) noexcept {
  Deallocate(p);
}

#endif  // defined(__APPLE__)
