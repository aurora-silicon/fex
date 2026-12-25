// SPDX-License-Identifier: MIT
#pragma once
#include "Interface/Core/JIT/Relocations.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/CPUBackend.h"

#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Config/Config.h>
#include <FEXCore/Utils/File.h>
#include <FEXCore/Utils/WorkQueueThread.h>
#include <FEXCore/fextl/deque.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/unordered_set.h>
#include <FEXCore/fextl/robin_map.h>
#include <FEXCore/fextl/map.h>
#include <FEXCore/fextl/vector.h>
#include <stdint.h>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <optional>
#include <span>
#include <xxhash.h>

namespace FEXCore {

namespace Context {
  class ContextImpl;
}

namespace DiskCache {

  namespace MesaFOZ {

#define FOSSILIZE_BLOB_HASH_LENGTH 40 /* SHA1 hexadecimal string length */

    struct __attribute__((packed)) foz_payload_key {
      uint8_t bytes[FOSSILIZE_BLOB_HASH_LENGTH];
    };

    struct __attribute__((packed)) foz_payload_header {
      uint32_t payload_size;
      uint32_t format;
      uint32_t crc;
      uint32_t uncompressed_size;
    };

    struct __attribute__((packed)) mesa_index_db_file_entry {
      uint64_t hash;
      uint32_t size;
      uint64_t last_access_time;
      uint64_t cache_db_file_offset;
    };

  } // namespace MesaFOZ

  class IndexedDB;

  struct MemoryLRUKey {
    uint64_t LookupKey;
    XXH128_hash_t GuestHash;
    uint64_t GuestFootprint;
    uint32_t Size;
  };

  struct IndexEntry {
    IndexedDB* DB;
    uint64_t Offset;
    uint32_t Size;
    uint32_t GuestSize;
    XXH128_hash_t GuestHash;
    fextl::shared_ptr<fextl::vector<uint8_t>> MemoryBlob;
    // Empty when the entire guest block is one extent, [0, GuestSize).
    fextl::vector<uint32_t> SparseGuestExtents;
    std::optional<fextl::list<MemoryLRUKey>::iterator> LRUEntry;
  };

  struct IndexCacheHead {
    struct IndexEntry MainEntry;
    uint64_t MainEntryFootprint;
    fextl::unique_ptr<fextl::multimap<uint64_t, IndexEntry>> MoreEntries; // sorted by guest footprint
  };

  struct __attribute__((packed)) BlobFixedHeader {
    uint32_t GuestSize;
    uint32_t HostSize;
    uint32_t EntryPointCount;
    uint32_t SmallRelocCount;
    uint32_t ThunkRelocCount;
    XXH128_hash_t GuestHash;
  };

  // packed struct for types 0, 2 and 3. type 1 is bigger and separate below
  struct __attribute__((packed)) BlobSmallRelocation {
    uint32_t Offset;
    uint8_t Type;
    union {
      struct __attribute__((packed)) {
        uint32_t Symbol;
      } Named;
      struct __attribute__((packed)) {
        uint64_t GuestRIP;
      } RIPLiteral;
      struct __attribute__((packed)) {
        uint8_t RegisterIndex;
        uint64_t GuestRIP;
      } RIPMove;
      struct __attribute__((packed)) {
        uint8_t RegisterIndex;
        uint8_t ValueSize;
        uint32_t SiteOffset;
      } PatchableData;
    };
  };

  // type 1, implicit
  struct __attribute__((packed)) BlobThunkRelocation {
    uint32_t Offset;
    uint8_t RegisterIndex;
    uint8_t SymbolHash[32]; // sha256sum in the real RelocNamedThunkMove
  };

  struct CodeHitData {
    fextl::vector<uint8_t> Blob;
    std::span<uint8_t> HostCode;
    std::span<const uint64_t> GuestPages;
    std::span<uint64_t> EntryPointRIPs;
    std::span<const uint32_t> EntryPointHostOffsets;

    // the spans above point to memory owned by the Blob vec, so it's important this can't be copied
    CodeHitData() = default;
    CodeHitData(CodeHitData&&) = default;
    CodeHitData& operator=(CodeHitData&&) = default;
    CodeHitData(const CodeHitData&) = delete;
    CodeHitData& operator=(const CodeHitData&) = delete;
  };

  using Index = fextl::robin_map<uint64_t, IndexCacheHead>;

  class FOZFile {
  public:
    bool Open(const fextl::string& CacheFileName, bool ReadOnly);
    // Whether the last Open failed because the start of the file isn't what FEX writes there.
    bool IsDamaged() const {
      return Damaged;
    }
    bool Lock(uint32_t TimeoutMS) {
      if (!FD) {
        return false;
      }
      return FD->Lock(TimeoutMS);
    }
    bool Unlock() {
      if (!FD) {
        return false;
      }
      return FD->Unlock();
    }
    File::File::FileHandleType GetHandle() {
      return FD ? FD->GetHandle() : (File::File::FileHandleType)-1;
    }
    ssize_t Size();
    bool ReadBlob(uint64_t Offset, std::span<uint8_t> OutBlob);
    // Adds a record to Records, for WriteRecords. Returns where its blob starts in there.
    static size_t AppendRecord(fextl::vector<uint8_t>& Records, const MesaFOZ::foz_payload_key& Key,
                               std::span<const std::span<const uint8_t>> BlobChunks);
    bool WriteRecords(uint64_t Offset, std::span<const uint8_t> Records);

  private:
    static constexpr uint32_t OPEN_LOCK_TIMEOUT_MS = 100;

    fextl::string FileName;
    fextl::unique_ptr<File::File> FD;
    bool ReadOnly = false;
    bool Damaged = false;
  };

  // A block for IndexedDB::StoreCacheBlobs, which fills in IndexEntry and Stored.
  struct StoreRequest {
    const MesaFOZ::foz_payload_key* UniqueKey;
    uint64_t LookupKey;
    std::span<const uint8_t> Blob;
    std::span<const uint8_t> IndexBlob;
    MesaFOZ::mesa_index_db_file_entry IndexEntry {};
    bool Stored {};
  };

  class IndexedDB {
  public:
    ~IndexedDB();
    bool Open(const fextl::string& CacheDBName, bool ReadOnly, bool AllowMapping = true);
    // Whether Open failed because one of the files is damaged. No process can use them again then.
    bool IsDamaged() const {
      return CacheFOZ.IsDamaged() || IndexFOZ.IsDamaged() || OnlyIndex;
    }
    // Finds the records of the index file. LoadEntries has to be called for a key before looking it up in CacheIndex.
    void ReadIndex(bool& FoundMetadata);
    void LoadEntries(Index& CacheIndex, uint64_t LookupKey);
    // One for each record that isn't loaded yet.
    fextl::vector<uint64_t> GetIndexedKeys() const;
    bool ReadCacheBlob(uint64_t Offset, std::span<uint8_t> OutBlob);
    bool StoreCacheBlob(const MesaFOZ::foz_payload_key& UniqueKey, uint64_t LookupKey, std::span<const uint8_t> Blob,
                        MesaFOZ::mesa_index_db_file_entry& IndexEntry, std::span<const uint8_t> IndexBlob);
    // Appends the blobs in order, taking each file's lock and writing to it only once.
    // Returns how many of the requests are dealt with, stored or not.
    // If that isn't all of them, either this file is full (Full() is true) or locking failed (returns 0 with Full() false).
    size_t StoreCacheBlobs(std::span<StoreRequest> Requests);
    bool Full() const {
      return MaxSizeReached;
    }
    // Of the file with the blobs
    uint64_t Size() {
      return std::max<ssize_t>(CacheFOZ.Size(), 0);
    }

  private:
    // stores run on the Writer, so returning quick isn't as important
    static constexpr uint32_t STORE_LOCK_TIMEOUT_MS = 1000;
    static constexpr uint64_t BIG_MAPPING_SIZE = 1ULL << 33;

    FOZFile CacheFOZ;
    uint8_t* CacheFileMapping = nullptr;
    uint64_t MappingSize {};
    void (*Unmap)(void*, uint64_t) {};
    std::atomic<uint64_t> CacheFileSize;
    FOZFile IndexFOZ;

    // The file has the blocks of every program that shares the cache, and most programs use few of them.
    // So only this is kept for a record until its key is looked up.
    struct IndexRecord {
      uint64_t LookupKey;
      uint64_t Offset; // in IndexData
    };
    static constexpr uint64_t LOADED_RECORD = ~0ULL;
    fextl::vector<IndexRecord> IndexRecords; // sorted by key, then in the order of the file
    uint64_t IndexedCacheSize {};
    std::span<const uint8_t> IndexData; // the records of the index file, in IndexFileMapping or IndexCopy
    uint8_t* IndexFileMapping = nullptr;
    uint64_t IndexMappingSize {};
    fextl::vector<uint8_t> IndexCopy;
    bool AllowMapping = false;

    bool OnlyIndex = false;
    bool ReadOnly = false;
    bool MaxSizeReached = false;

    FEX_CONFIG_OPT(MaxFileSize, DISKCACHEMAXFILESIZE);
  };

  class DiskCache {
  public:
    void Init(FEXCore::Context::ContextImpl* CTX);
    void Shutdown();
    void Reinit(FEXCore::Context::ContextImpl* CTX);

    void PauseBeforeFork();
    void ResumeAfterFork(bool Child);
    // Does the stores that wait for the Writer and ends it. Later ones are dropped. Doesn't open another file, so stores that don't fit
    // the current one are dropped too. If the Writer hasn't ended at Deadline, lookups find nothing any more. Else they still work.
    void StopStoring(std::chrono::steady_clock::time_point Deadline);

    // Callers hold the code invalidation mutex shared until the last use of the cached entry.
    std::optional<CodeHitData> Lookup(Core::InternalThreadState* Thread, std::optional<ExecutableFileSectionInfo> Region, uint64_t GuestRIP,
                                      std::optional<uint64_t>& GuestCodeKey);
    void Validate(uint64_t GuestCodeKey, const CodeHitData& Hit, const CPU::CPUBackend::CompiledCode& CompiledCode,
                  std::optional<ExecutableFileSectionInfo> Region);
    bool Store(Core::InternalThreadState* Thread, std::optional<ExecutableFileSectionInfo> Region, uint64_t GuestRIP, uint64_t GuestCodeKey,
               std::span<const uint8_t> GuestCode, const CPU::CPUBackend::CompiledCode& CompiledCode,
               std::span<const FEXCore::CPU::Relocation> Relocations, const Frontend::Decoder::DecodedBlockInformation* DecodedBlockInfo);

    bool IsInitialized() const {
      return Initialized;
    }
    XXH128_hash_t GetBucketHash() const {
      return BucketHash;
    }
    // Also selects relocatable code generation, which each emitter fixes when it is created. So this stays true in a forked child,
    // although that has no Writer and stores nothing.
    bool IsWritingDiskCache() const {
      return WritingDiskCache;
    }
    bool IsReadingDiskCache() const {
      return ReadingDiskCache;
    }
    bool IsValidating() const {
      return Validation;
    }
    // Whether the cache looks for the code of a block, or stores it.
    bool CanHaveBlock(bool IsFileBacked) const {
      return (IsReadingDiskCache() || IsWritingDiskCache()) && (IsFileBacked || IsAnonCachingEnabled());
    }
    bool IsAnonCachingEnabled() const {
      return AnonCaching;
    }
    void Flush();
    uint64_t GetStoreBatchCount() const {
      return StoreBatches.load(std::memory_order_acquire);
    }

  private:
    bool OpenCacheDB(const fextl::string& CacheDBName, bool PreviousGeneration = false);
    void RetireGeneration(IndexedDB* Expired);
    // Makes Generation of the read-write cache the one stores go to.
    bool OpenRWGeneration(uint32_t Generation);
    bool OpenNextRWGeneration();
    // Limits what all caches need on the disk. Runs for a new cache, once a day, and on the Writer each time the cache has grown by a step.
    void CleanUp();
    uint64_t CleanUpStep() const {
      constexpr uint64_t MAX_STEP = 64 * 1024 * 1024;
      return MaxTotalSize == 0 ? MAX_STEP : std::clamp<uint64_t>(MaxTotalSize / 16, 1, MAX_STEP);
    }

    struct PendingStore {
      MesaFOZ::foz_payload_key UniqueKey;
      uint64_t LookupKey;
      fextl::shared_ptr<fextl::vector<uint8_t>> BlobRef;
      fextl::vector<uint8_t> IndexBlob;
    };
    // These run on the Writer.
    void StoreToRWCacheDB(std::span<PendingStore> Stores);
    void PublishStores(std::span<PendingStore> Stores, std::span<const StoreRequest> Requests);
    uint64_t MakeLookupKey(Core::InternalThreadState* Thread, const uint64_t ModuleOffset, bool Writable, bool MonoBackpatcher);
    Index::iterator FindLocked(uint64_t LookupKey);
    IndexEntry* LookupLocked(const uint64_t LookupKey, const XXH128_hash_t& GuestHash, const uint64_t GuestFootprint);

    bool Initialized {};
    std::atomic<bool> ReadingDiskCache {};
    bool WritingDiskCache {};
    std::atomic<bool> StoringStopped {};
    FEXCore::Context::ContextImpl* CTX;
    XXH128_hash_t BucketHash;
    fextl::vector<fextl::unique_ptr<IndexedDB>> ROCacheDBs;
    // After Init, only the Writer changes these, and the pointers only while it holds IndexLock: FindLocked uses them.
    fextl::unique_ptr<IndexedDB> RWCacheDB;
    fextl::unique_ptr<IndexedDB> PreviousRWCacheDB;
    uint32_t RWGeneration {};
    uint64_t CleanUpSteps {};
    fextl::string CacheBasePath;
    fextl::string RWDBBasePath;
    fextl::vector<uint8_t> MetadataBlob;
    Index Index;
    std::mutex IndexLock;

    // Each of these has a CacheStoreWorkItem in the Writer's queue. An item takes as many as fit a batch, so that a burst of compiles
    // doesn't lock and write the files for every block: on Wine, each lock and unlock is a request to the wineserver, which all of
    // the process' threads share. Later items then find nothing left to do. Bounded, as a fork waits for the item that runs.
    static constexpr size_t STORE_BATCH_SIZE = 256 * 1024;
    std::mutex PendingStoresLock;
    fextl::deque<PendingStore> PendingStores;
    std::atomic<uint64_t> StoreBatches {};
    struct CacheStoreWorkItem;

    struct PruneMemoryLRUWorkItem;
    std::atomic<uint64_t> MemoryLRUCurrentSize {};
    std::mutex MemoryLRULock;
    fextl::list<MemoryLRUKey> MemoryLRU;

    // the Writer holds references to all this stuff above and needs to be last
    fextl::unique_ptr<WorkQueueThread> Writer;

    FEX_CONFIG_OPT(EnableDiskCache, DISKCACHE);
    FEX_CONFIG_OPT(Validation, DISKCACHEVALIDATION);
    FEX_CONFIG_OPT(MapDiskCacheFiles, DISKCACHEFILEMAPPING);
    FEX_CONFIG_OPT(RelocationFilter, DISKCACHERELOCATIONFILTER);
    FEX_CONFIG_OPT(AnonCaching, DISKCACHEANONCACHING);
    FEX_CONFIG_OPT(BasePathOverride, DISKCACHEPATH);
    FEX_CONFIG_OPT(RODBNames, DISKCACHERODBNAMES);
    FEX_CONFIG_OPT(MemoryLRUMaxSize, DISKCACHEMEMORYSIZE);
    FEX_CONFIG_OPT(MaxTotalSize, DISKCACHEMAXTOTALSIZE);

    uint64_t MemoryLRUEvictThreshold = MemoryLRUMaxSize / 25;
  };

  static constexpr uint16_t AnonPrefixGuestBytes = 64;
  // GetFormatVersion() is the current version of the disk cache. Nobody has to raise it: the build computes it from the sources that
  // decide what the cache stores, see DISKCACHE_VERSION_INPUTS in FEXCore/Source/CMakeLists.txt. Any edit of these files makes all
  // older caches invalid, also one of a comment.

  static constexpr uint32_t LOOKUP_KEY_MAX_BUCKET_DEPTH = 500;

} // namespace DiskCache

} // namespace FEXCore
