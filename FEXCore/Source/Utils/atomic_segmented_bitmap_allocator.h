// SPDX-License-Identifier: MIT
#pragma once
#include <FEXCore/Utils/TypeDefines.h>
#include "Utils/atomic_bitset.h"

#include <array>
#include <optional>

namespace FEXCore::Utils {
struct bitmap_allocator_settings {
  std::array<uint32_t, 3> bucket_sizes;
  std::array<uint32_t, 3> bucket_allocation_percentages;
};

// Default allocation settings passed through template for easy tinkering.
constexpr static bitmap_allocator_settings fex_default_allocator_settings = {
  .bucket_sizes =
    {
      16,   // 16B - 1KB
      512,  // 512B - 32KB
      2048, // 2KB - 128KB
    },
  .bucket_allocation_percentages =
    {
      // 16B bucket special cased to allocate remaining space left over from other buckets.
      100,
      // 40% in the 512B bucket.
      40,
      // 10% in the 2KB bucket.
      10,
    },
};

/**
 * A bitmap allocator that is segmented in to three partitioned buckets, with atomic memory allocation.
 *
 * This class is strongly coupled with FEXCore::Utils::atomic_bitset to have fast and relatively efficient bitmap allocation in a lock-free
 * fashion. The bucket granule sizes are roughly calculated to match FEX's needs for typical allocation ranges in a single atomic word. It
 * supports allocating larger than an atomic word worth of granules with the expectation that those are relatively uncommon. Once a bucket
 * is full, the allocation has a chance to be allocated in to another bucket at a slightly less efficient space usage This is with the
 * expectation that we want to keep a buffer around as long as possible, without allocating a new one as buffer migrating is expensive.
 *
 * TODO: In the future this will support scaling bucket percentages based on which ones filled first. This is currently disabled.
 */
template<bitmap_allocator_settings settings = fex_default_allocator_settings>
class atomic_segmented_bitmap_allocator final {
public:
  ~atomic_segmented_bitmap_allocator() {
    deinit();
  }

  // Initialize segmented allocator asking for a specific arena size.
  // Bitset tracking arena allocations will allocate an independent buffer independent of arena size.
  void init(size_t arena_size) {
    deinit();

    // Align up to page.
    arena_size = FEXCore::AlignUpPowerOf2(arena_size, FEXCore::Utils::FEX_PAGE_SIZE);

    const auto total_bitset_tracking_memory = calculate_bucket_granules_and_bitset_sizes(arena_size);

    // RWX for JIT buffer
    arena_base = reinterpret_cast<uint8_t*>(FEXCore::Allocator::VirtualAlloc(arena_size, true));
    arena_base_size = arena_size;

    // RW for bitset buffer
    const auto bitset_size_aligned_to_page = FEXCore::AlignUpPowerOf2(total_bitset_tracking_memory, FEXCore::Utils::FEX_PAGE_SIZE);
    bitset_base = reinterpret_cast<uint8_t*>(FEXCore::Allocator::VirtualAlloc(bitset_size_aligned_to_page, false));
    bitset_base_size = bitset_size_aligned_to_page;

    // Name the buffer. This is only going to be used for the JIT right now.
    FEXCore::Allocator::VirtualName("FEXMemJIT", arena_base, arena_size);
    FEXCore::Allocator::VirtualName("FEXMem_Misc", bitset_base, bitset_base_size);

    // THP enabled for both buffers.
    FEXCore::Allocator::VirtualTHPControl(arena_base, arena_size, FEXCore::Allocator::THPControl::Enable);
    FEXCore::Allocator::VirtualTHPControl(bitset_base, bitset_base_size, FEXCore::Allocator::THPControl::Enable);

    initialize_bitsets_for_buckets();
  }

  void deinit() {
    if (arena_base) {
      FEXCore::Allocator::VirtualFree(arena_base, arena_base_size);
    }

    if (bitset_base) {
      FEXCore::Allocator::VirtualFree(bitset_base, bitset_base_size);
    }

    arena_base = nullptr;
    bitset_base = nullptr;
  }

  // Allocate memory.
  // Returns nullptr on failure to allocate.
  void* allocate(size_t size) {
    if (size == 0 || size > arena_base_size) [[unlikely]] {
      return nullptr;
    }

    const auto allocation_order = find_allocation_order(size);
    for (size_t i = 0; i < num_bitset_buckets; ++i) {
      const auto bitset_index = get_bitset_index_from_allocation_order(allocation_order, i);
      auto& bucket = bitset_buckets[bitset_index];

      if (size > bucket.bucket_allocation_size) [[unlikely]] {
        continue;
      }

      const uint8_t shift = bucket_granule_shifts[bitset_index];
      const size_t bits_to_allocate = ((size - 1) >> shift) + 1;
      if (bits_to_allocate > bucket.atomic_bitset.size_in_bits()) [[unlikely]] {
        continue;
      }

      const auto allocated_bitset_index = bucket.atomic_bitset.allocate(bits_to_allocate);

      if (allocated_bitset_index == bucket.atomic_bitset.invalid()) [[unlikely]] {
        // Mark that the bucket might be full and continue going.
        mark_bucket_potentially_full(bucket, bitset_index);
        continue;
      }

      // Bitset range allocated, get the pointer.
      return bucket.bucket_allocation_base + (allocated_bitset_index << shift);
    }

    return nullptr;
  }

  // Free memory.
  void free(void* ptr, size_t size) {
    if (!ptr || size == 0) [[unlikely]] {
      return;
    }

    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    for (size_t i = 0; i < num_bitset_buckets; ++i) {
      auto& bucket = bitset_buckets[i];
      const auto base = reinterpret_cast<uintptr_t>(bucket.bucket_allocation_base);
      const size_t offset = addr - base;
      if (offset < bucket.bucket_allocation_size) {
        const size_t granule_size = bucket_granule_sizes[i];
        const uint8_t shift = bucket_granule_shifts[i];
        // Pointer base must be aligned to granule size, but size doesn't need to be.
        // User could have asked for a smaller size and we rounded up to the larger granule.
        LOGMAN_THROW_A_FMT((offset & (granule_size - 1)) == 0, "Pointer was not aligned to bucket granule size!");

        const size_t bitset_index = offset >> shift;
        const size_t bitset_count = ((size - 1) >> shift) + 1;
        bucket.atomic_bitset.free(bitset_index, bitset_count);
        return;
      }
    }

    LogMan::Msg::AFmt("Attempted to free a pointer that isn't tracked in the bitmap?");
  }

  // Completely clear the allocator.
  // Not thread safe!
  void clear() {
    if (!arena_base || !bitset_base) {
      return;
    }

    // VirtualDontNeed replaces pages with zero page.
    FEXCore::Allocator::VirtualDontNeed(arena_base, arena_base_size);
    FEXCore::Allocator::VirtualDontNeed(bitset_base, bitset_base_size);

    // Reinitialize the bitsets.
    initialize_bitsets_for_buckets();
    bucket_filled_order = ~0ULL;
  }

  // Reevaluate bucket allocation capacity percentages.
  // Not thread safe!
  void reevaluate_bucket_allocations_percentages() {
    if (bucket_filled_order.load() == ~0ULL) {
      // Buckets never claimed that they could be full.
      return;
    }

    // TODO: Adjust `bitset_allocation_percentages` based on fill order.
    // TODO: Reallocate bitsets with `calculate_bucket_granules_and_bitset_sizes`
    // Statistically for a Denuvo game, likely bucket[0] will be the first to fill, which will consume additional resources from the larger buckets.
    // Statistically for any other game, likely bucket[1] will be the first to fill, which will consume additional resources from bucket[0].
    // TODO: Gather growth statistics from a variety of titles to determine trends.

    // Reset bucket fill order.
    bucket_filled_order = ~0ULL;
  }

  // Debugger routines.
  // Returns a bucket index if the pointer exists in it.
  ssize_t find_bucket_index(void* ptr) const {
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    for (size_t i = 0; i < bitset_buckets.size(); ++i) {
      const auto& bucket = bitset_buckets[i];
      const auto base = reinterpret_cast<uintptr_t>(bucket.bucket_allocation_base);
      if ((addr - base) < bucket.bucket_allocation_size) {
        return i;
      }
    }
    return -1;
  }

  // Returns the number of buckets.
  // Although they may be empty without the ability to allocate.
  size_t num_buckets() const {
    return bitset_buckets.size();
  }

  struct bucket_alloc_information {
    size_t granule_size {};
    size_t allocated {};
    size_t free {};
  };

  // Returns information about a bucket's granule allocations.
  std::optional<bucket_alloc_information> get_granule_information(size_t bucket_index) const {
    if (bucket_index >= bitset_buckets.size()) {
      return std::nullopt;
    }

    const auto& bucket = bitset_buckets[bucket_index];
    const auto count = bucket.atomic_bitset.popcount();

    return bucket_alloc_information {
      .granule_size = bucket.bucket_granule_size,
      .allocated = count,
      .free = bucket.atomic_bitset.size_in_bits() - count,
    };
  }

private:
  // Arena base.
  uint8_t* arena_base {};
  size_t arena_base_size {};

  // Bitset tracking.
  uint8_t* bitset_base {};
  size_t bitset_base_size {};

  // Bucket sizes are important for how much can be allocated in a single 64-bit atomic operation.
  // Ensure these two buffers are sorted by size.
  constexpr static std::array<uint32_t, 3> bucket_granule_sizes = settings.bucket_sizes;

  // These must be power of two.
  static_assert(std::has_single_bit(bucket_granule_sizes[0]));
  static_assert(std::has_single_bit(bucket_granule_sizes[1]));
  static_assert(std::has_single_bit(bucket_granule_sizes[2]));

  // Ordered by size.
  static_assert(bucket_granule_sizes[0] < bucket_granule_sizes[1]);
  static_assert(bucket_granule_sizes[1] < bucket_granule_sizes[2]);

  constexpr static std::array<uint8_t, 3> bucket_granule_shifts = {
    static_cast<uint8_t>(std::countr_zero(bucket_granule_sizes[0])),
    static_cast<uint8_t>(std::countr_zero(bucket_granule_sizes[1])),
    static_cast<uint8_t>(std::countr_zero(bucket_granule_sizes[2])),
  };

  constexpr static size_t num_bitset_buckets = bucket_granule_sizes.size();
  constexpr static size_t bitset_index_shift = 2;
  constexpr static size_t bitset_index_mask = (1U << bitset_index_shift) - 1;

  // 128-byte aligned to prevent Apple Silicon cache-line false sharing across buckets.
  struct alignas(128) bucket_information {
    // Memory that the bitset is controlling
    uint8_t* bucket_allocation_base {};
    size_t bucket_allocation_size {};

    // Memory backing the bitset itself.
    uint8_t* bitset_memory_base {};
    size_t bitset_memory_size {};

    // The allocation granule of the bitset.
    size_t bucket_granule_size {};

    // std::atomic<bool>::fetch_or isn't required to be implemented, so use uint8_t instead.
    std::atomic<uint8_t> marked_potentially_full {};
    FEXCore::Utils::atomic_bitset<true, false> atomic_bitset {};
  };

  // Order in which the buckets filled for heuristic scaling of bucket sizes.
  std::atomic<uint64_t> bucket_filled_order {~0ULL};
  std::array<bucket_information, num_bitset_buckets> bitset_buckets {};

  // TODO: Support scaling bitset bucket percentages by order in which they filled.
  // Currently this is const and can't change when the buckets run out of space.
  constexpr static std::array<uint64_t, num_bitset_buckets> bitset_allocation_percentages {
    settings.bucket_allocation_percentages[0],
    settings.bucket_allocation_percentages[1],
    settings.bucket_allocation_percentages[2],
  };

  // bucket[0] is special cased to catch everything remaining.
  static_assert(settings.bucket_allocation_percentages[0] == 100);

  // Calculate bitset sizes based on percentages of the arena size.
  // eg - split at 50+40+10:
  //   - 16MB:  8MB + 6.4MB + 1.6MB
  //   - 128MB: 64MB + 51.2MB + 12.8MB
  size_t calculate_bucket_granules_and_bitset_sizes(size_t arena_size) {
    size_t total_bitset_range {};
    size_t total_bitset_tracking_memory {};

    for (size_t inverse_i = bucket_granule_sizes.size(); inverse_i > 0; --inverse_i) {
      const auto i = inverse_i - 1;
      const size_t bucket_granule_size = bucket_granule_sizes[i];
      const auto allocation_percentage = bitset_allocation_percentages[i];
      auto& bucket = bitset_buckets[i];

      // Set the bucket granule size.
      bucket.bucket_granule_size = bucket_granule_size;

      // Calculate the amount of space this bitset tracks.
      // If each bucket is tracking data at all it must track at least one 64-bit atomic word of bits.
      // 16B bucket:  1KB minimum
      // 512B bucket: 32KB minimum
      // 2KB bucket:  128KB minimum
      // Total: 161KB to reach minimums.
      //
      // If minimum of each bucket isn't reached, that bucket allocates **ZERO**
      size_t bucket_track_size {};
      if (allocation_percentage == 100) {
        // Use the remaining size to allocate in special case.
        bucket_track_size = FEXCore::AlignDown(arena_size - total_bitset_range, bucket_granule_size * WORD_SIZE_BITS);
      } else {
        bucket_track_size = FEXCore::AlignDown(arena_size * allocation_percentage / 100, bucket_granule_size * WORD_SIZE_BITS);
      }

      const auto tracked_bits = FEXCore::DividePow2(bucket_track_size, bucket_granule_size);
      const auto bitset_memory_size = tracked_bits / 8;
      bucket.bucket_allocation_size = bucket_track_size;
      bucket.bitset_memory_size = bitset_memory_size;

      // Mark the bucket as empty if it has no size.
      bucket.marked_potentially_full.store(bucket_track_size == 0, std::memory_order_relaxed);
      total_bitset_range += bucket_track_size;
      total_bitset_tracking_memory += bitset_memory_size;

      LOGMAN_THROW_A_FMT(tracked_bits % WORD_SIZE_BITS == 0, "Wasn't aligned to 64-bits!");
    }

    LOGMAN_THROW_A_FMT((arena_size - total_bitset_range) == 0, "Still had {} bytes remaining in bitmap allocator init",
                       (arena_size - total_bitset_range));

    return total_bitset_tracking_memory;
  }

  void initialize_bitsets_for_buckets() {
    uint8_t* current_base_arena = arena_base;
    uint8_t* current_base_bitset = bitset_base;
    for (auto& bucket : bitset_buckets) {
      if (!bucket.bucket_allocation_size) {
        continue;
      }

      const auto tracked_bits = FEXCore::DividePow2(bucket.bucket_allocation_size, bucket.bucket_granule_size);

      bucket.bucket_allocation_base = current_base_arena;
      bucket.atomic_bitset.init(current_base_bitset, tracked_bits);

      current_base_arena += bucket.bucket_allocation_size;
      current_base_bitset += bucket.bitset_memory_size;
    }

    current_base_bitset =
      reinterpret_cast<uint8_t*>(FEXCore::AlignUpPowerOf2(reinterpret_cast<uint64_t>(current_base_bitset), FEXCore::Utils::FEX_PAGE_SIZE));
    LogMan::Throw::AFmt(current_base_arena == (arena_base + arena_base_size), "Failed arena math: 0x{:x} != expected 0x{:x}",
                        (uint64_t)current_base_arena, (uint64_t)arena_base + arena_base_size);
    LogMan::Throw::AFmt(current_base_bitset == (bitset_base + bitset_base_size), "Failed bitset math: 0x{:x} != expected 0x{:x}",
                        (uint64_t)current_base_bitset, (uint64_t)bitset_base + bitset_base_size);
  }

  // Marking a bucket as potentially being full.
  // Doesn't necessarily mean it is actually full, just allocations have started failing.
  // Which this could mean high fragmentation or actually full.
  // Regardless mark the buffer based on order of allocations failing.
  [[gnu::noinline, gnu::cold]] void mark_bucket_potentially_full(bucket_information& bucket, size_t bitset_index) {
    if (bucket.marked_potentially_full.load(std::memory_order_relaxed)) {
      return;
    }

    // fetch_or is faster than CAS here.
    bool previous_full = bucket.marked_potentially_full.fetch_or(1, std::memory_order_relaxed);
    if (previous_full) {
      // Another thread already marking it as full. Minor race.
      return;
    }

    uint64_t expected = bucket_filled_order.load(std::memory_order_relaxed);
    uint64_t desired;

    do {
      desired = (expected << bitset_index_shift) | bitset_index;
    } while (!bucket_filled_order.compare_exchange_weak(expected, desired, std::memory_order_relaxed, std::memory_order_relaxed));
  }

  // Returns an ordered list of bitsets for which bitsets we should allocate from.
  // Always returns all the bitsets but fitment of the heuristic may change the order.
  // LSB is highest priority, MSB is lowest priority.
  constexpr static uint64_t find_allocation_order(size_t size) noexcept {
    // Align up by the smallest bucket granule size (power of two).
    constexpr size_t g0 = bucket_granule_sizes[0];
    constexpr size_t g1 = bucket_granule_sizes[1];
    constexpr size_t g2 = bucket_granule_sizes[2];
    size = (size + (g0 - 1)) & ~(g0 - 1);

    // Exact match has highest priority, then smallest bucket where `size` fits in a single
    // 64-bit atomic word (with `size >= granule_size`), then remaining buckets sorted smallest->largest.
    // Encode the 6 permutations of {0, 1, 2} directly from compile-time thresholds.
    constexpr auto pack = [](uint64_t a, uint64_t b, uint64_t c) constexpr noexcept -> uint64_t {
      return a | (b << bitset_index_shift) | (c << (2 * bitset_index_shift));
    };

    if (size == g0) {
      return pack(0, 1, 2);
    }
    if (size == g1) {
      return pack(1, 0, 2);
    }
    if (size == g2) {
      if (size <= g0 * WORD_SIZE_BITS) {
        return pack(2, 0, 1);
      }
      if (size <= g1 * WORD_SIZE_BITS) {
        return pack(2, 1, 0);
      }
      return pack(2, 0, 1);
    }

    if (size <= g0 * WORD_SIZE_BITS) {
      return pack(0, 1, 2);
    }
    if (size >= g1 && size <= g1 * WORD_SIZE_BITS) {
      return pack(1, 0, 2);
    }
    if (size >= g2 && size <= g2 * WORD_SIZE_BITS) {
      return pack(2, 0, 1);
    }
    return pack(0, 1, 2);
  }

  constexpr static size_t get_bitset_index_from_allocation_order(uint64_t allocation_order, size_t index) {
    return (allocation_order >> (index * bitset_index_shift)) & bitset_index_mask;
  }

  constexpr static size_t WORD_SIZE_BITS = sizeof(uint64_t) * 8;
};
} // namespace FEXCore::Utils
