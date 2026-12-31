// SPDX-License-Identifier: MIT

#define XXH_STATIC_LINKING_ONLY

#include "Interface/Core/Frontend.h"
#include "Interface/Context/Context.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/DiskCache.h>
#include <FEXCore/Core/DiskCacheFileMapper.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/FaultSafeGuestRead.h>
#include <FEXCore/Utils/File.h>
#include <FEXCore/Utils/FileUtils.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXHeaderUtils/Filesystem.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <atomic>

namespace FEXCore {

namespace DiskCache {

  namespace MesaFOZ {

    enum { FOSSILIZE_COMPRESSION_NONE = 1, FOSSILIZE_COMPRESSION_DEFLATE = 2 };

    enum { FOSSILIZE_FORMAT_VERSION = 6, FOSSILIZE_FORMAT_MIN_COMPAT_VERSION = 5 };

#define FOZ_REF_MAGIC_SIZE 16

    static const uint8_t stream_reference_magic_and_version[FOZ_REF_MAGIC_SIZE] = {
      0x81, 'F', 'O', 'S', 'S', 'I', 'L', 'I', 'Z', 'E', 'D', 'B', 0, 0, 0, FOSSILIZE_FORMAT_VERSION, /* 4 bytes to use for versioning. */
    };

  } // namespace MesaFOZ

  static FileMapperFunc FileMapper = nullptr;
  static FileUnmapperFunc FileUnmapper = nullptr;
  static FileRandomAccessFunc FileRandomAccess = nullptr;

  IndexedDB::~IndexedDB() {
    if (CacheFileMapping) {
      Unmap(CacheFileMapping, MappingSize);
    }
    if (IndexFileMapping) {
      Unmap(IndexFileMapping, IndexMappingSize);
    }
  }

  bool FOZFile::Open(const fextl::string& FOZFileName, bool ReadOnly) {
    FileName = FOZFileName;
    this->ReadOnly = ReadOnly;
    Damaged = false;

    File::FileModes Modes = File::FileModes::READ;
    if (!ReadOnly) {
      Modes = Modes | File::FileModes::WRITE | File::FileModes::CREATE | File::FileModes::PRIVATE;
    }
    FD = fextl::make_unique<File::File>(FileName.c_str(), Modes, false);
    // The host code in it runs with the rights of this process.
    if (!FD->IsTrusted()) {
      if (FD->IsValid()) {
        LogMan::Msg::IFmt("Disk Cache: not using {}, as another user can write to it", FileName);
      }
      FD.reset();
      return false;
    }
    // Until here, another thread of the guest could close the file and open one of its own with the same number. The blocks must not go
    // into that one.
    if (!FD->KeepFromGuest() || !FD->IsFileAt(FileName.c_str())) {
      LogMan::Msg::IFmt("Disk Cache: not using {}, as the guest could put a file of its own in its place", FileName);
      FD.reset();
      return false;
    }

    bool Valid = false;
    bool TookLock = false;
    ssize_t Size = FD->Size();

    if (Size < FOZ_REF_MAGIC_SIZE && !ReadOnly) {
      if (!FD->Lock(OPEN_LOCK_TIMEOUT_MS)) {
        FD.reset();
        return false;
      }
      TookLock = true;
      // check size again in case someone else made it while we waited
      Size = FD->Size();
    }

    if (Size >= 0 && Size < FOZ_REF_MAGIC_SIZE && !ReadOnly) {
      // New, or a full disk or a killed process cut the header off. Nothing else is in the file then.
      Valid = FD->PWrite(MesaFOZ::stream_reference_magic_and_version, FOZ_REF_MAGIC_SIZE, 0) == FOZ_REF_MAGIC_SIZE;
    } else {
      uint8_t magic[FOZ_REF_MAGIC_SIZE];
      if (FD->PRead(magic, FOZ_REF_MAGIC_SIZE, 0) == FOZ_REF_MAGIC_SIZE) {
        int version = magic[FOZ_REF_MAGIC_SIZE - 1];
        Valid = memcmp(magic, MesaFOZ::stream_reference_magic_and_version, FOZ_REF_MAGIC_SIZE - 1) == 0 &&
                version <= MesaFOZ::FOSSILIZE_FORMAT_VERSION && version >= MesaFOZ::FOSSILIZE_FORMAT_MIN_COMPAT_VERSION;
        Damaged = !Valid;
      }
    }

    if (TookLock) {
      FD->Unlock();
    }

    if (!Valid) {
      FD.reset();
    }
    return Valid;
  }

  ssize_t FOZFile::Size() {
    return FD ? FD->Size() : -1;
  }

  bool FOZFile::ReadBlob(uint64_t Offset, std::span<uint8_t> OutBlob) {
    if (FD->PRead(OutBlob.data(), OutBlob.size(), Offset) != (ssize_t)OutBlob.size()) {
      return false;
    }
    return true;
  }

  size_t FOZFile::AppendRecord(fextl::vector<uint8_t>& Records, const MesaFOZ::foz_payload_key& Key,
                               std::span<const std::span<const uint8_t>> BlobChunks) {
    uint64_t TotalBlobSize = 0;
    for (const std::span<const uint8_t>& Chunk : BlobChunks) {
      TotalBlobSize += Chunk.size();
    }

    const MesaFOZ::foz_payload_header Header {.payload_size = (uint32_t)TotalBlobSize,
                                              .format = MesaFOZ::FOSSILIZE_COMPRESSION_NONE,
                                              .crc = 0, // todo? maybe
                                              .uncompressed_size = (uint32_t)TotalBlobSize};

    const size_t OldSize = Records.size();
    const size_t HeaderTotal = sizeof(Key.bytes) + sizeof(Header);
    Records.resize(OldSize + HeaderTotal + TotalBlobSize);
    uint8_t* Dst = Records.data() + OldSize;
    memcpy(Dst, Key.bytes, sizeof(Key.bytes));
    Dst += sizeof(Key.bytes);
    memcpy(Dst, &Header, sizeof(Header));
    Dst += sizeof(Header);
    const size_t BlobStart = OldSize + HeaderTotal;
    for (const std::span<const uint8_t>& Chunk : BlobChunks) {
      if (!Chunk.empty()) {
        memcpy(Dst, Chunk.data(), Chunk.size());
        Dst += Chunk.size();
      }
    }
    return BlobStart;
  }

  bool FOZFile::WriteRecords(uint64_t Offset, std::span<const uint8_t> Records) {
    // One write for everything: a process killed between separate writes left a partial record, and the next store was
    // appended right after it.
    return FD->PWrite(Records.data(), Records.size(), Offset) == (ssize_t)Records.size();
  }

  // Entry keys contain 32 lowercase hex digits and zero padding. Only the all-0xFF metadata key has nonzero padding.
  static bool IsIndexRecordKey(const MesaFOZ::foz_payload_key& Key) {
    static_assert(sizeof(Key.bytes) == 40);
    uint64_t Tail {};
    memcpy(&Tail, Key.bytes + 32, sizeof(Tail));
    if (Tail != 0) {
      if (Tail != ~0ULL) {
        return false;
      }
      uint64_t AllOnes = ~0ULL;
      for (size_t Offset = 0; Offset < 32; Offset += sizeof(uint64_t)) {
        uint64_t Word {};
        memcpy(&Word, Key.bytes + Offset, sizeof(Word));
        AllOnes &= Word;
      }
      return AllOnes == ~0ULL;
    }

    // Carry-free SWAR validation of 32 ASCII lowercase hex digits ('0'-'9', 'a'-'f') across 4 64-bit words.
    constexpr uint64_t MSB = 0x8080808080808080ULL;
    uint64_t ValidMask = MSB;
    uint64_t HighBits = 0;
    for (size_t Offset = 0; Offset < 32; Offset += sizeof(uint64_t)) {
      uint64_t W {};
      memcpy(&W, Key.bytes + Offset, sizeof(W));
      HighBits |= W;
      const uint64_t IsDigit = (W + 0x5050505050505050ULL) & ~(W + 0x4646464646464646ULL);
      const uint64_t IsHex = (W + 0x1F1F1F1F1F1F1F1FULL) & ~(W + 0x1919191919191919ULL);
      ValidMask &= (IsDigit | IsHex);
    }
    return (HighBits & MSB) == 0 && ValidMask == MSB;
  }

  bool IndexedDB::Open(const fextl::string& CacheDBName, bool ReadOnly, bool AllowMapping) {
    if (!CacheFOZ.Open(CacheDBName + ".foz", ReadOnly)) {
      return false;
    }
    if (!IndexFOZ.Open(CacheDBName + "_idx.foz", ReadOnly)) {
      return false;
    }
    // Blobs are written before their index records. So if only the index has something in it, it belongs to a file that is gone.
    if (!ReadOnly && IndexFOZ.Size() > FOZ_REF_MAGIC_SIZE && CacheFOZ.Size() == FOZ_REF_MAGIC_SIZE) {
      OnlyIndex = true;
      return false;
    }

    this->AllowMapping = AllowMapping;
    File::File::FileHandleType CacheFileHandle = CacheFOZ.GetHandle();
    if (AllowMapping && FileMapper && FileUnmapper && CacheFileHandle != (File::File::FileHandleType)-1) {
      const auto Size = CacheFOZ.Size();
      if (Size > 0) {
        MappingSize = ReadOnly ? static_cast<uint64_t>(Size) : BIG_MAPPING_SIZE;
        Unmap = FileUnmapper;
        CacheFileMapping = reinterpret_cast<uint8_t*>(FileMapper(CacheFileHandle, MappingSize));
        // Blobs are read in guest execution order. Readahead there only evicts other pages and, on a
        // fragmented file, stalls the compiling thread for tens of milliseconds.
        if (CacheFileMapping && FileRandomAccess) {
          FileRandomAccess(CacheFileMapping, MappingSize);
        }
        CacheFileSize = Size;
      }
    }

    this->ReadOnly = ReadOnly;
    return true;
  }

  // Keep the common full-block range implicit. The on-disk list still contains every offset and length.
  static bool SetGuestExtents(IndexEntry& Entry, const void* Data, size_t Count) {
    if (Entry.GuestSize == 0 || Count == 0 || Count % 2 != 0) {
      return false;
    }

    // The index record may be unaligned after a partial write.
    const uint32_t WholeBlock[] {0, Entry.GuestSize};
    if (Count == 2 && memcmp(Data, WholeBlock, sizeof(WholeBlock)) == 0) {
      return true;
    }

    auto& Extents = Entry.SparseGuestExtents;
    Extents.resize(Count);
    memcpy(Extents.data(), Data, Count * sizeof(uint32_t));
    for (size_t i = 0; i < Count; i += 2) {
      if (uint64_t {Extents[i]} + Extents[i + 1] > Entry.GuestSize) {
        return false;
      }
    }
    return true;
  }

  // Callers have already matched the lookup key and guest footprint.
  // For an IndexEntry, or a copy of its fields.
  template<typename T>
  static bool SameBlock(const T& A, const T& B) {
    return A.Size == B.Size && A.GuestSize == B.GuestSize && XXH128_isEqual(A.GuestHash, B.GuestHash) &&
           std::ranges::equal(A.SparseGuestExtents, B.SparseGuestExtents) && std::ranges::equal(A.FoldedRanges, B.FoldedRanges);
  }

  static constexpr size_t INDEX_RECORD_HEADER_SIZE = sizeof(MesaFOZ::foz_payload_key) + sizeof(MesaFOZ::foz_payload_header);
  static constexpr size_t INDEX_BLOB_MIN_SIZE = sizeof(MesaFOZ::mesa_index_db_file_entry) + sizeof(IndexExtraBlobHeader);
  static constexpr size_t INDEX_RECORD_MIN_SIZE = INDEX_RECORD_HEADER_SIZE + INDEX_BLOB_MIN_SIZE;

  // The size of the record that Data starts with, or 0 if it isn't one. Data has at least INDEX_RECORD_MIN_SIZE bytes.
  static size_t IndexRecordSize(const uint8_t* Data) {
    const auto* FOZKey = reinterpret_cast<const MesaFOZ::foz_payload_key*>(Data);
    const auto* FOZHeader = reinterpret_cast<const MesaFOZ::foz_payload_header*>(Data + sizeof(*FOZKey));
    const auto* IndexBlobExtra =
      reinterpret_cast<const IndexExtraBlobHeader*>(Data + INDEX_RECORD_HEADER_SIZE + sizeof(MesaFOZ::mesa_index_db_file_entry));
    if (!IsIndexRecordKey(*FOZKey) || FOZHeader->format != MesaFOZ::FOSSILIZE_COMPRESSION_NONE ||
        FOZHeader->uncompressed_size != FOZHeader->payload_size ||
        FOZHeader->payload_size != INDEX_BLOB_MIN_SIZE + uint64_t {IndexBlobExtra->GuestExtentsCount} * sizeof(uint32_t) +
                                     uint64_t {IndexBlobExtra->FoldedRangeCount} * sizeof(FoldedRange)) {
      return 0;
    }
    return INDEX_RECORD_HEADER_SIZE + FOZHeader->payload_size;
  }

  void IndexedDB::ReadIndex(bool& FoundMetadata) {
    const ssize_t IndexFileSize = IndexFOZ.Size();
    if (IndexFileSize <= FOZ_REF_MAGIC_SIZE) {
      return;
    }
    const ssize_t CacheFOZSize = CacheFOZ.Size();
    if (CacheFOZSize < 0) {
      return;
    }

    // Processes share the memory of a mapping. LoadEntries runs while a block is compiled, where reading a file can deadlock on Windows.
    // So without a mapping, read all of it now. Either way ignore what another process appends later.
    if (AllowMapping && FileMapper && FileUnmapper) {
      IndexMappingSize = IndexFileSize;
      Unmap = FileUnmapper;
      IndexFileMapping = reinterpret_cast<uint8_t*>(FileMapper(IndexFOZ.GetHandle(), IndexMappingSize));
    }
    if (IndexFileMapping) {
      IndexData = std::span {IndexFileMapping, IndexMappingSize}.subspan(FOZ_REF_MAGIC_SIZE);
    } else {
      IndexCopy.resize(IndexFileSize - FOZ_REF_MAGIC_SIZE);
      if (!IndexFOZ.ReadBlob(FOZ_REF_MAGIC_SIZE, IndexCopy)) {
        return;
      }
      IndexData = IndexCopy;
    }
    IndexedCacheSize = CacheFOZSize;

    // Most blocks have one extent; partition directly into shards so each shard sorts and searches 64x fewer records.
    const size_t EstimatedPerShard = (IndexData.size() / (INDEX_RECORD_MIN_SIZE + 2 * sizeof(uint32_t))) / NUM_INDEX_SHARDS;
    if (EstimatedPerShard > 0) {
      for (auto& Shard : ShardedRecords) {
        Shard.Records.reserve(EstimatedPerShard);
      }
    }

    std::array<bool, NUM_INDEX_SHARDS> ShardSorted;
    ShardSorted.fill(true);

    size_t ReadOffset = 0;
    while (ReadOffset + INDEX_RECORD_MIN_SIZE <= IndexData.size()) {
      const auto* Record = IndexData.data() + ReadOffset;

      // A store cut short by a killed process leaves a partial record, with the next store appended right after it.
      // Resume at the next well-formed record instead of dropping every record that follows.
      const size_t RecordSize = IndexRecordSize(Record);
      if (RecordSize == 0 || RecordSize > IndexData.size() - ReadOffset) {
        ++ReadOffset;
        continue;
      }

      const auto* FOZKey = reinterpret_cast<const MesaFOZ::foz_payload_key*>(Record);
      const auto* IndexBlobCommon = reinterpret_cast<const MesaFOZ::mesa_index_db_file_entry*>(Record + INDEX_RECORD_HEADER_SIZE);
      if (FOZKey->bytes[39] != 0xFF) {
        const uint64_t Key = IndexBlobCommon->hash;
        const size_t ShardIdx = ShardForKey(Key);
        auto& Shard = ShardedRecords[ShardIdx];
        if (!Shard.Records.empty()) {
          const auto& Prev = Shard.Records.back();
          if (Key < Prev.LookupKey || (Key == Prev.LookupKey && ReadOffset < Prev.Offset)) {
            ShardSorted[ShardIdx] = false;
          }
        }
        Shard.Records.push_back({Key, ReadOffset});
        ++Shard.UnloadedCount;
      } else if (IndexBlobCommon->cache_db_file_offset <= IndexedCacheSize &&
                 IndexBlobCommon->size <= IndexedCacheSize - IndexBlobCommon->cache_db_file_offset) {
        FoundMetadata = true;
      }
      ReadOffset += RecordSize;
    }

    // The order by offset makes the newest of several copies of a block win.
    // ReadOffset strictly increases during the scan, so already-monotonic shards skip std::sort.
    for (size_t i = 0; i < NUM_INDEX_SHARDS; ++i) {
      if (!ShardSorted[i]) {
        auto& Shard = ShardedRecords[i];
        std::sort(Shard.Records.begin(), Shard.Records.end(), [](const IndexRecord& A, const IndexRecord& B) {
          return A.LookupKey != B.LookupKey ? A.LookupKey < B.LookupKey : A.Offset < B.Offset;
        });
      }
    }

    // The scan above wants readahead. LoadEntries reads single records from here on.
    if (IndexFileMapping && FileRandomAccess) {
      FileRandomAccess(IndexFileMapping, IndexMappingSize);
    }
  }

  bool IndexedDB::LoadEntries(Index& CacheIndex, uint64_t LookupKey) {
    auto& Shard = ShardedRecords[ShardForKey(LookupKey)];
    if (Shard.UnloadedCount == 0 || LookupKey < Shard.Records.front().LookupKey || LookupKey > Shard.Records.back().LookupKey) {
      return false;
    }
    auto Record = std::lower_bound(Shard.Records.begin(), Shard.Records.end(), LookupKey,
                                   [](const IndexRecord& A, uint64_t Key) { return A.LookupKey < Key; });
    bool LoadedAny = false;
    auto It = CacheIndex.end();
    bool LookedUp = false;
    for (; Record != Shard.Records.end() && Record->LookupKey == LookupKey && Record->Offset != LOADED_RECORD; ++Record) {
      const auto* Data = IndexData.data() + std::exchange(Record->Offset, LOADED_RECORD);
      --Shard.UnloadedCount;
      const auto* IndexBlobCommon = reinterpret_cast<const MesaFOZ::mesa_index_db_file_entry*>(Data + INDEX_RECORD_HEADER_SIZE);
      const auto* IndexBlobExtra = reinterpret_cast<const IndexExtraBlobHeader*>(IndexBlobCommon + 1);

      // skip corrupt (carefully) so we don't have to figure that out in the hot path later
      if (IndexBlobCommon->cache_db_file_offset > IndexedCacheSize ||
          IndexBlobCommon->size > IndexedCacheSize - IndexBlobCommon->cache_db_file_offset ||
          uint64_t {IndexBlobExtra->GuestSize} + sizeof(BlobFixedHeader) > IndexBlobCommon->size) {
        continue;
      }
      IndexEntry NewEntry {this, IndexBlobCommon->cache_db_file_offset, IndexBlobCommon->size, IndexBlobExtra->GuestSize,
                           IndexBlobExtra->GuestHash};
      const auto* GuestExtents = reinterpret_cast<const uint8_t*>(IndexBlobExtra + 1);
      if (!SetGuestExtents(NewEntry, GuestExtents, IndexBlobExtra->GuestExtentsCount)) {
        continue;
      }
      const auto* FoldedRanges = reinterpret_cast<const FoldedRange*>(GuestExtents + IndexBlobExtra->GuestExtentsCount * sizeof(uint32_t));
      NewEntry.FoldedRanges.assign(FoldedRanges, FoldedRanges + IndexBlobExtra->FoldedRangeCount);
      if (!LookedUp) {
        It = CacheIndex.find(LookupKey);
        LookedUp = true;
      }
      if (It == CacheIndex.end()) {
        It = CacheIndex.emplace(LookupKey, IndexCacheHead {std::move(NewEntry), IndexBlobExtra->GuestFootprint, nullptr}).first;
        LoadedAny = true;
      } else {
        // Processes can compile the same block before either sees the other's write. Lookup tries a secondary
        // entry first, but promotes a matching hash to the main entry. Keep one copy so the next hit can use it.
        // Entries in different databases must still retire independently.
        auto& Main = It->second.MainEntry;
        if (!It->second.MoreEntries && Main.DB == this && It->second.MainEntryFootprint == IndexBlobExtra->GuestFootprint &&
            SameBlock(Main, NewEntry)) {
          Main.Offset = NewEntry.Offset;
          LoadedAny = true;
          continue;
        }
        if (!It->second.MoreEntries.get()) {
          It->second.MoreEntries = fextl::make_unique<fextl::multimap<uint64_t, IndexEntry>>();
        }
        It->second.MoreEntries->insert({IndexBlobExtra->GuestFootprint, std::move(NewEntry)});
        LoadedAny = true;
      }
    }
    return LoadedAny;
  }

  fextl::vector<uint64_t> IndexedDB::GetIndexedKeys() const {
    fextl::vector<uint64_t> Keys;
    for (const auto& Shard : ShardedRecords) {
      if (Shard.UnloadedCount == 0) {
        continue;
      }
      for (const auto& Record : Shard.Records) {
        if (Record.Offset != LOADED_RECORD) {
          Keys.push_back(Record.LookupKey);
        }
      }
    }
    return Keys;
  }

  bool IndexedDB::ReadCacheBlob(uint64_t Offset, std::span<uint8_t> OutBlob) {
    if (CacheFileMapping) {
      const uint64_t MappedBytes = std::min(MappingSize, CacheFileSize.load());
      if (Offset <= MappedBytes && OutBlob.size() <= MappedBytes - Offset) {
        memcpy(OutBlob.data(), CacheFileMapping + Offset, OutBlob.size());
        return true;
      }
    }
    // Another process can append a complete record between Open and ReadIndex.
    // Use a positioned read when the index covers more data than this mapping.
    return CacheFOZ.ReadBlob(Offset, OutBlob);
  }

  bool IndexedDB::StoreCacheBlob(const MesaFOZ::foz_payload_key& UniqueKey, uint64_t LookupKey, std::span<const uint8_t> Blob,
                                 MesaFOZ::mesa_index_db_file_entry& IndexEntry, std::span<const uint8_t> IndexBlob) {
    StoreRequest Request {.UniqueKey = &UniqueKey, .LookupKey = LookupKey, .Blob = Blob, .IndexBlob = IndexBlob};
    StoreCacheBlobs({&Request, 1});
    if (Request.Stored) {
      IndexEntry = Request.IndexEntry;
    }
    return Request.Stored;
  }

  size_t IndexedDB::StoreCacheBlobs(std::span<StoreRequest> Requests) {
    if (ReadOnly) {
      // shouldn't happen
      return Requests.size();
    }
    if (MaxSizeReached) {
      return 0;
    }

    if (!CacheFOZ.Lock(STORE_LOCK_TIMEOUT_MS) || !IndexFOZ.Lock(STORE_LOCK_TIMEOUT_MS)) {
      CacheFOZ.Unlock();
      IndexFOZ.Unlock();
      return 0;
    }

    // Every process using these files appends to them, so check the sizes they have now.
    // Both files stay locked, so these are also the append offsets.
    const ssize_t CacheSize = CacheFOZ.Size();
    const ssize_t IndexSize = IndexFOZ.Size();
    if (CacheSize < 0 || IndexSize < 0) {
      CacheFOZ.Unlock();
      IndexFOZ.Unlock();
      return Requests.size();
    }

    auto& CacheRecords = CacheRecordsScratch;
    auto& IndexRecords = IndexRecordsScratch;
    CacheRecords.clear();
    IndexRecords.clear();
    if ((uint64_t)CacheSize < MaxFileSize) {
      size_t CacheReserve = 0;
      size_t IndexReserve = 0;
      const uint64_t RemainingFileSpace = MaxFileSize - (uint64_t)CacheSize;
      for (const auto& Request : Requests) {
        const uint64_t RecordSize = sizeof(*Request.UniqueKey) + sizeof(MesaFOZ::foz_payload_header) + Request.Blob.size();
        if (FOZ_REF_MAGIC_SIZE + RecordSize > MaxFileSize) {
          continue;
        }
        if (RecordSize > RemainingFileSpace - CacheReserve) {
          break;
        }
        CacheReserve += RecordSize;
        IndexReserve +=
          sizeof(*Request.UniqueKey) + sizeof(MesaFOZ::foz_payload_header) + sizeof(Request.IndexEntry) + Request.IndexBlob.size();
      }
      if (CacheRecords.capacity() < CacheReserve) {
        CacheRecords.reserve(CacheReserve);
      }
      if (IndexRecords.capacity() < IndexReserve) {
        IndexRecords.reserve(IndexReserve);
      }
    }
    size_t Done = 0;
    for (auto& Request : Requests) {
      const uint64_t RecordSize = sizeof(*Request.UniqueKey) + sizeof(MesaFOZ::foz_payload_header) + Request.Blob.size();
      if (FOZ_REF_MAGIC_SIZE + RecordSize > MaxFileSize) {
        // A blob that doesn't fit even an empty file doesn't make this one full.
        ++Done;
        continue;
      }
      if ((uint64_t)CacheSize + CacheRecords.size() + RecordSize > MaxFileSize) {
        MaxSizeReached = true;
        break;
      }

      const std::span<const uint8_t> BlobChunks[] = {Request.Blob};
      const size_t BlobStart = FOZFile::AppendRecord(CacheRecords, *Request.UniqueKey, BlobChunks);
      Request.IndexEntry = {.hash = Request.LookupKey,
                            .size = (uint32_t)Request.Blob.size(),
                            .last_access_time = 0, // todo..
                            .cache_db_file_offset = (uint64_t)CacheSize + BlobStart};
      const std::span<const uint8_t> IndexBlobChunks[] = {
        {reinterpret_cast<const uint8_t*>(&Request.IndexEntry), sizeof(Request.IndexEntry)},
        Request.IndexBlob,
      };
      FOZFile::AppendRecord(IndexRecords, *Request.UniqueKey, IndexBlobChunks);
      Request.Stored = true;
      ++Done;
    }

    // The blobs go first, so that the index never refers to one that isn't there.
    const bool Written =
      CacheRecords.empty() || (CacheFOZ.WriteRecords(CacheSize, CacheRecords) && IndexFOZ.WriteRecords(IndexSize, IndexRecords));

    CacheFOZ.Unlock();
    IndexFOZ.Unlock();

    if (!Written) {
      for (auto& Request : Requests.first(Done)) {
        Request.Stored = false;
      }
    } else if (CacheFileMapping && !CacheRecords.empty()) {
      // publish new file size for memory-mapped reads
      CacheFileSize = (uint64_t)CacheSize + CacheRecords.size();
    }

    constexpr size_t MaxRetainedScratchCapacity = 1024 * 1024;
    CacheRecords.clear();
    if (CacheRecords.capacity() > MaxRetainedScratchCapacity) {
      CacheRecords.shrink_to_fit();
    }
    IndexRecords.clear();
    if (IndexRecords.capacity() > MaxRetainedScratchCapacity) {
      IndexRecords.shrink_to_fit();
    }

    return Done;
  }

  bool DiskCache::OpenCacheDB(const fextl::string& CacheDBName, bool PreviousGeneration) {
    auto CurDB = fextl::make_unique<IndexedDB>();
    if (!CurDB->Open(CacheDBName, true, !!MapDiskCacheFiles)) {
      return false;
    }

    bool FoundMetadata = false;
    CurDB->ReadIndex(FoundMetadata);
    if (PreviousGeneration) {
      PreviousRWCacheDB = std::move(CurDB);
    } else {
      ROCacheDBs.push_back(std::move(CurDB));
    }
    return true;
  }

  // The read-write cache is kept in generations, so a full one doesn't stop caching: once it is full, stores go to the
  // next one. Processes open the newest generation for writing and the one before it for reading, so with each new
  // generation, the ones before the previous one go away. Generation 0 has no suffix, as caches from before
  // generations are generation 0.
  static fextl::string RWGenerationPath(const fextl::string& RWDBBasePath, uint32_t Generation) {
    return Generation ? fextl::fmt::format("{}.{}", RWDBBasePath, Generation) : RWDBBasePath;
  }

  static uint32_t NewestRWGeneration(const fextl::string& RWDBBasePath) {
    const auto DirEnd = RWDBBasePath.find_last_of("/\\") + 1;
    const std::string_view Name = std::string_view(RWDBBasePath).substr(DirEnd);
    struct Search {
      std::string_view Name;
      uint32_t Newest;
    } Search {Name, 0};
    FEXCore::FileUtils::WalkDirectory(
      std::string_view(RWDBBasePath).substr(0, DirEnd),
      [](std::string_view File, bool IsDir, const void* UserData) {
        auto* Search = const_cast<struct Search*>(static_cast<const struct Search*>(UserData));
        // The cache file of a generation: <Name>.<Generation>.foz
        if (IsDir || !File.starts_with(Search->Name) || !File.ends_with(".foz")) {
          return;
        }
        File = File.substr(Search->Name.size(), File.size() - Search->Name.size() - 4);
        uint32_t Generation {};
        if (File.size() > 1 && File[0] == '.') {
          const auto [End, Error] = std::from_chars(File.data() + 1, File.data() + File.size(), Generation);
          if (Error == std::errc {} && End == File.data() + File.size()) {
            Search->Newest = std::max(Search->Newest, Generation);
          }
        }
      },
      &Search);
    return Search.Newest;
  }

  // Path has no endings of files, see RWGenerationPath. Returns whether both files are gone.
  static bool RemoveCacheFiles(const fextl::string& Path) {
    // Processes that still have it open keep using it. The index goes last: if another process opens the cache in between, its new file
    // with the blobs stays, and not a new index next to a file that is about to go.
    for (const auto& File : {Path + ".foz", Path + "_idx.foz"}) {
      if (!FEXCore::FileUtils::RemoveFile(File) && FEXCore::FileUtils::GetPathInfo(File)) {
        return false;
      }
    }
    return true;
  }

  static void PruneOldRWGenerations(const fextl::string& RWDBBasePath, uint32_t KeepFromGeneration) {
    if (KeepFromGeneration == 0) {
      return;
    }
    const auto LastSep = RWDBBasePath.find_last_of("/\\");
    const size_t DirEnd = LastSep == fextl::string::npos ? 0 : LastSep + 1;
    const std::string_view Name = std::string_view(RWDBBasePath).substr(DirEnd);
    struct Search {
      std::string_view Name;
      uint32_t KeepFromGeneration;
      fextl::vector<uint32_t> ToRemove;
    } Search {Name, KeepFromGeneration, {}};
    FEXCore::FileUtils::WalkDirectory(
      std::string_view(RWDBBasePath).substr(0, DirEnd),
      [](std::string_view File, bool IsDir, const void* UserData) {
        auto* S = const_cast<struct Search*>(static_cast<const struct Search*>(UserData));
        if (IsDir || !File.starts_with(S->Name) || !File.ends_with(".foz")) {
          return;
        }
        File = File.substr(S->Name.size(), File.size() - S->Name.size() - 4);
        if (File.ends_with("_idx")) {
          File.remove_suffix(4);
        }
        uint32_t Generation = 0;
        if (!File.empty()) {
          if (File.size() <= 1 || File[0] != '.') {
            return;
          }
          const auto [End, Error] = std::from_chars(File.data() + 1, File.data() + File.size(), Generation);
          if (Error != std::errc {} || End != File.data() + File.size()) {
            return;
          }
        }
        if (Generation < S->KeepFromGeneration) {
          S->ToRemove.push_back(Generation);
        }
      },
      &Search);
    std::sort(Search.ToRemove.begin(), Search.ToRemove.end());
    Search.ToRemove.erase(std::unique(Search.ToRemove.begin(), Search.ToRemove.end()), Search.ToRemove.end());
    for (uint32_t Generation : Search.ToRemove) {
      RemoveCacheFiles(RWGenerationPath(RWDBBasePath, Generation));
    }
  }

  // The writer has exclusive access to the generations and holds AllShardsLock.
  // Remove only entries backed by this DB. Pending stores have no DB yet.
  void DiskCache::RetireGeneration(IndexedDB* Expired) {
    std::lock_guard Guard(MemoryLRULock);
    auto Retire = [&](IndexEntry& Entry) {
      if (Entry.DB != Expired) {
        return false;
      }
      if (Entry.LRUEntry) {
        MemoryLRUCurrentSize -= (*Entry.LRUEntry)->Size;
        MemoryLRU.erase(*Entry.LRUEntry);
      }
      return true;
    };
    for (auto& Shard : IndexShards) {
      auto& ShardIndex = Shard.Map;
      for (auto It = ShardIndex.begin(); It != ShardIndex.end();) {
        auto& Head = It->second;
        if (Head.MoreEntries) {
          std::erase_if(*Head.MoreEntries, [&](auto& Item) { return Retire(Item.second); });
        }
        if (Retire(Head.MainEntry)) {
          if (!Head.MoreEntries || Head.MoreEntries->empty()) {
            It = ShardIndex.erase(It);
            continue;
          }
          auto First = Head.MoreEntries->begin();
          Head.MainEntryFootprint = First->first;
          Head.MainEntry = std::move(First->second);
          Head.MoreEntries->erase(First);
        }
        ++It;
      }
    }
  }

  bool DiskCache::OpenRWGeneration(uint32_t Generation) {
    const auto Path = RWGenerationPath(RWDBBasePath, Generation);
    auto DB = fextl::make_unique<IndexedDB>();
    if (!DB->Open(Path, false, !!MapDiskCacheFiles)) {
      if (!DB->IsDamaged()) {
        return false;
      }
      // Otherwise this cache would stay off until someone deletes the files. New ones take their place, because a process that has
      // the old ones open may still read them. If another process does the same, one of the two stores to files that nobody finds.
      LogMan::Msg::IFmt("Disk Cache: {} is damaged, so it starts anew", Path);
      RemoveCacheFiles(Path);
      DB = fextl::make_unique<IndexedDB>();
      if (!DB->Open(Path, false, !!MapDiskCacheFiles)) {
        return false;
      }
    }

    bool FoundMetadata = false;
    DB->ReadIndex(FoundMetadata);

    if (!FoundMetadata) {
      // we just opened a fresh cache, add a metadata blob
      MesaFOZ::foz_payload_key MetadataKey;
      memset(MetadataKey.bytes, 0xFF, sizeof(MetadataKey));
      IndexExtraBlobHeader MetaDataHeader = {};
      MesaFOZ::mesa_index_db_file_entry IndexEntry = {};
      DB->StoreCacheBlob(MetadataKey, ~0, MetadataBlob, IndexEntry, {reinterpret_cast<uint8_t*>(&MetaDataHeader), sizeof(MetaDataHeader)});
    }

    fextl::unique_ptr<IndexedDB> RetiredPreviousDB;
    fextl::unique_ptr<IndexedDB> RetiredCurrentDB;
    if (RWCacheDB) {
      // CompileBlock holds this shared across Lookup, including reads after dropping shard lock.
      // Fork already takes it exclusively. Never retire an entry under either operation.
      std::unique_lock Readers(CTX->GetCodeInvalidationMutex());
      AllShardsLock Guard(IndexShards);
      if (PreviousRWCacheDB) {
        RetireGeneration(PreviousRWCacheDB.get());
        RetiredPreviousDB = std::move(PreviousRWCacheDB);
      }
      if (Generation == RWGeneration + 1) {
        PreviousRWCacheDB = std::move(RWCacheDB);
      } else {
        // Another process advanced by multiple generations.
        RetireGeneration(RWCacheDB.get());
        RetiredCurrentDB = std::move(RWCacheDB);
      }
      RWCacheDB = std::move(DB);
      if (++DBGenerationEpoch == 0) {
        DBGenerationEpoch = 1;
      }
    } else {
      AllShardsLock Guard(IndexShards);
      RWCacheDB = std::move(DB);
      if (++DBGenerationEpoch == 0) {
        DBGenerationEpoch = 1;
      }
    }
    RetiredPreviousDB.reset();
    RetiredCurrentDB.reset();
    RWGeneration = Generation;
    CleanUpSteps = RWCacheDB->Size() / CleanUpStep();
    return true;
  }

  bool DiskCache::OpenNextRWGeneration() {
    // On Windows, the thread that ends the process can hold the PEB lock while it waits for the Writer. Opening a file needs that lock.
    if (StoringStopped) {
      return false;
    }

    // Another process may have started the next generation, or a later one, already.
    const auto Previous = RWGeneration;
    const uint32_t NextMin = Previous < std::numeric_limits<uint32_t>::max() ? Previous + 1 : Previous;
    const uint32_t NextGeneration = std::max(NextMin, NewestRWGeneration(RWDBBasePath));
    if (NextGeneration == Previous || !OpenRWGeneration(NextGeneration)) {
      return false;
    }
    if (RWGeneration >= 2) {
      PruneOldRWGenerations(RWDBBasePath, RWGeneration - 1);
    }
    CleanUp();
    return true;
  }

  void DiskCache::StoreToRWCacheDB(std::span<PendingStore> Stores) {
    if (Stores.empty()) {
      return;
    }
    StoreBatches.fetch_add(1, std::memory_order_release);

    fextl::vector<StoreRequest> AllRequests;
    AllRequests.reserve(Stores.size());
    for (const auto& Store : Stores) {
      AllRequests.push_back({.UniqueKey = &Store.UniqueKey, .LookupKey = Store.LookupKey, .Blob = *Store.BlobRef, .IndexBlob = Store.IndexBlob});
    }

    std::span<StoreRequest> Requests = AllRequests;
    uint32_t FullGenerations = 0;
    while (!Requests.empty()) {
      size_t Done = RWCacheDB->StoreCacheBlobs(Requests);
      if (Done == 0) {
        if (!RWCacheDB->Full()) {
          // Locking timed out: give up on the first store only and put the rest back at the front of PendingStores.
          PublishStores(Stores.first(1), Requests.first(1));
          const auto Remaining = Stores.subspan(1);
          if (!Remaining.empty()) {
            std::lock_guard Guard(PendingStoresLock);
            for (auto It = Remaining.rbegin(); It != Remaining.rend(); ++It) {
              PendingWorkBytes += It->BlobRef->size();
              PendingStores.push_front(std::move(*It));
            }
          }
          return;
        }
        // Another process may already have filled the generation that this opens, so try twice before giving up on a store.
        // If opening the next generation itself failed, give up on the batch instead of retrying it for every store.
        if (FullGenerations < 2 && OpenNextRWGeneration()) {
          ++FullGenerations;
          continue;
        }
        Done = FullGenerations < 2 ? Requests.size() : 1;
      }
      // Before another generation opens: that deletes the DB of the one before the previous, with the entries that refer to it.
      PublishStores(Stores.first(Done), Requests.first(Done));
      Stores = Stores.subspan(Done);
      Requests = Requests.subspan(Done);
      FullGenerations = 0;
    }

    if (const uint64_t Steps = RWCacheDB->Size() / CleanUpStep(); Steps > CleanUpSteps) {
      CleanUpSteps = Steps;
      CleanUp();
    }
  }

  FEX_DEFAULT_VISIBILITY void SetFileMapper(FileMapperFunc Func, FileUnmapperFunc Release, FileRandomAccessFunc RandomAccess) {
    FileMapper = Func;
    FileUnmapper = Release;
    FileRandomAccess = RandomAccess;
  }

  static bool IsHash(std::string_view Name) {
    return Name.size() == 16 && Name.find_first_not_of("0123456789abcdef") == std::string_view::npos;
  }

  // The files FEX itself creates in a bucket: RWCacheDB_<ProcessBucketHash>[.<Generation>], then .foz or _idx.foz
  // Returns the name without the ending, or nothing for another file.
  static std::string_view RWCacheName(std::string_view File) {
    constexpr std::string_view Prefix = "RWCacheDB_";
    constexpr size_t HashSize = 16;
    if (!File.starts_with(Prefix) || !IsHash(File.substr(Prefix.size(), HashSize))) {
      return {};
    }
    std::string_view Ending = File.substr(Prefix.size() + HashSize);
    if (Ending.starts_with('.')) {
      const auto Digits = Ending.find_first_not_of("0123456789", 1);
      if (Digits != std::string_view::npos && Digits > 1) {
        Ending.remove_prefix(Digits);
      }
    }
    if (Ending != ".foz" && Ending != "_idx.foz") {
      return {};
    }
    return File.substr(0, File.size() - Ending.size());
  }

  // Another version of FEX may still use its bucket, also right now. Neither the access time (noatime) nor the write time (a full
  // cache isn't written) tells, so each process sets the write time of its cache at the start, see MarkUsed.
  static constexpr int64_t SECONDS_PER_DAY = 24 * 60 * 60;
  static constexpr int64_t UNUSED_BUCKET_SECONDS = 14 * SECONDS_PER_DAY;

  static void MarkUsed(const fextl::string& CacheFile) {
    const auto Info = FEXCore::FileUtils::GetPathInfo(CacheFile);
    if (Info && Info->SecondsSinceWrite >= SECONDS_PER_DAY) {
      FEXCore::FileUtils::SetWriteTimeToNow(CacheFile);
    }
  }

  // Returns whether no process did the daily clean-up in the last 24 hours, and notes that this one does.
  static bool StartDailyCleanUp(const fextl::string& CacheBasePath) {
    const auto TimeFile = CacheBasePath + "last-cleanup";
    const auto Info = FEXCore::FileUtils::GetPathInfo(TimeFile);
    if (Info && Info->SecondsSinceWrite >= 0 && Info->SecondsSinceWrite < SECONDS_PER_DAY) {
      return false;
    }
    if (!Info) {
      const File::File NewFile {TimeFile.c_str(), File::FileModes::WRITE | File::FileModes::CREATE | File::FileModes::PRIVATE};
    }
    FEXCore::FileUtils::SetWriteTimeToNow(TimeFile);
    return true;
  }

  // A generation of a cache. The path has no endings of files.
  struct StoredCache {
    fextl::string Path;
    uint64_t Size;
    // Since the last write to any of its files
    int64_t SecondsSinceUse;
  };

  // RODBNames is the value of the option. Its names can have folders in front, but a cache with the same name is already reason enough.
  static bool IsNamedByUser(std::string_view RODBNames, std::string_view Cache) {
    while (!RODBNames.empty()) {
      const auto Delim = std::min(RODBNames.find(','), RODBNames.size());
      if (RODBNames.substr(0, Delim).ends_with(Cache)) {
        return true;
      }
      RODBNames.remove_prefix(std::min(Delim + 1, RODBNames.size()));
    }
    return false;
  }

  // Adds the caches of this user in this folder to Caches. Returns false if there is anything else in it than caches, or one that the user
  // has named as a read-only database. Those of other users are passed over.
  static bool FindCaches(const fextl::string& Bucket, std::string_view RODBNames, fextl::vector<StoredCache>& Caches) {
    struct Search {
      const fextl::string& Bucket;
      std::string_view RODBNames;
      fextl::vector<StoredCache>& Caches;
      size_t First;
      bool OnlyCaches;
    } Search {Bucket, RODBNames, Caches, Caches.size(), true};
    FEXCore::FileUtils::WalkDirectory(
      Bucket,
      [](std::string_view File, bool, const void* UserData) {
        using PathType = FEXCore::FileUtils::PathInfo::PathType;
        auto& [Bucket, RODBNames, Caches, First, OnlyCaches] = *const_cast<struct Search*>(static_cast<const struct Search*>(UserData));
        const auto Name = RWCacheName(File);
        const auto Info = FEXCore::FileUtils::GetPathInfo(fextl::fmt::format("{}/{}", Bucket, File));
        if (Name.empty() || !Info || Info->Type != PathType::Regular || IsNamedByUser(RODBNames, Name)) {
          OnlyCaches = false;
          return;
        }
        if (!Info->BelongsToUser) {
          return;
        }
        const auto Path = fextl::fmt::format("{}/{}", Bucket, Name);
        const auto It = std::ranges::find(Caches.begin() + First, Caches.end(), Path, &StoredCache::Path);
        if (It == Caches.end()) {
          Caches.push_back({Path, Info->Size, Info->SecondsSinceWrite});
        } else {
          It->Size += Info->Size;
          It->SecondsSinceUse = std::min(It->SecondsSinceUse, Info->SecondsSinceWrite);
        }
      },
      &Search);
    return Search.OnlyCaches;
  }

  static bool IsUnused(const fextl::string& Bucket, std::span<const StoredCache> Caches) {
    const auto Info = FEXCore::FileUtils::GetPathInfo(Bucket);
    return Info && Info->Type == FEXCore::FileUtils::PathInfo::PathType::Directory && Info->SecondsSinceWrite >= UNUSED_BUCKET_SECONDS &&
           std::ranges::all_of(Caches, [](const auto& Cache) { return Cache.SecondsSinceUse >= UNUSED_BUCKET_SECONDS; });
  }

  // Removes the caches of other builds that weren't used for two weeks, then those that weren't used for the longest time until the rest is
  // within the limit. The path can be set by the user, so it may have other things in it than caches. Those stay. In the folders of other
  // builds, the caches next to them stay as well.
  void DiskCache::CleanUp() {
    // On Windows, the thread that ends the process can hold the PEB lock while it waits for the Writer. Walking folders needs that lock.
    if (StoringStopped) {
      return;
    }
    FEXCORE_PROFILE_SCOPED("DiskCache::CleanUp");
    FEX_CONFIG_OPT(PruneStaleEntries, DISKCACHEPRUNESTALEENTRIES);
    if (!PruneStaleEntries && MaxTotalSize == 0) {
      return;
    }

    struct Search {
      const fextl::string& CacheBasePath;
      fextl::vector<fextl::string> Buckets;
    } Search {CacheBasePath, {}};
    FEXCore::FileUtils::WalkDirectory(
      CacheBasePath,
      [](std::string_view Name, bool IsDir, const void* UserData) {
        auto* Search = const_cast<struct Search*>(static_cast<const struct Search*>(UserData));
        if (IsDir && IsHash(Name)) {
          Search->Buckets.push_back(fextl::fmt::format("{}{}", Search->CacheBasePath, Name));
        }
      },
      &Search);

    fextl::vector<StoredCache> Caches;
    for (const auto& Bucket : Search.Buckets) {
      const size_t First = Caches.size();
      const bool OnlyCaches = FindCaches(Bucket, RODBNames(), Caches);
      if (RWDBBasePath.starts_with(Bucket)) {
        // It can have read-only databases of the user in it, see DiskCacheRODBNames.
        continue;
      }
      if (!OnlyCaches) {
        Caches.resize(First);
        continue;
      }
      if (PruneStaleEntries && IsUnused(Bucket, std::span {Caches}.subspan(First))) {
        Caches.erase(std::remove_if(Caches.begin() + First, Caches.end(), [](const auto& Cache) { return RemoveCacheFiles(Cache.Path); }),
                     Caches.end());
        FEXCore::FileUtils::RemoveEmptyDirectory(Bucket);
      }
    }

    if (MaxTotalSize == 0) {
      return;
    }
    uint64_t TotalSize = 0;
    for (const auto& Cache : Caches) {
      TotalSize += Cache.Size;
    }
    std::ranges::sort(Caches, std::ranges::greater {}, &StoredCache::SecondsSinceUse);
    for (const auto& Cache : Caches) {
      if (TotalSize <= MaxTotalSize) {
        break;
      }
      if (Cache.Path == RWGenerationPath(RWDBBasePath, RWGeneration) ||
          (RWGeneration > 0 && Cache.Path == RWGenerationPath(RWDBBasePath, RWGeneration - 1))) {
        continue;
      }
      if (!RemoveCacheFiles(Cache.Path)) {
        // For example in a folder that this user can't write to
        continue;
      }
      // Does nothing if there is another cache in it
      FEXCore::FileUtils::RemoveEmptyDirectory(Cache.Path.substr(0, Cache.Path.find_last_of('/')));
      TotalSize -= Cache.Size;
    }
  }

  void DiskCache::Shutdown() {
    {
      std::scoped_lock Lock(PendingStoresLock);
      ShuttingDown = true;
    }
    StoreDebounceEvent.Set();
    Writer.reset();

    {
      AllShardsLock Lock(IndexShards);
      for (auto& Shard : IndexShards) {
        Shard.Map.clear();
      }
      ROCacheDBs.clear();
      PreviousRWCacheDB.reset();
      RWCacheDB.reset();
      DBGenerationEpoch = 1;
    }
    {
      std::scoped_lock Lock(PendingStoresLock);
      PendingStores.clear();
      PendingWorkBytes = 0;
      QueuedStoreItems = 0;
      FlushRequested = 0;
      PauseRequested = 0;
      ShuttingDown = false;
    }
    {
      std::scoped_lock Lock(MemoryLRULock);
      MemoryLRU.clear();
      MemoryLRUCurrentSize.store(0, std::memory_order_relaxed);
      PruneLRUQueued.store(false, std::memory_order_relaxed);
    }

    BucketHash = {};
    StoreBatches.store(0, std::memory_order_relaxed);
    ReadingDiskCache = false;
    WritingDiskCache = false;
    StoringStopped = false;
    Initialized = false;
  }

  struct DiskCache::CacheStoreWorkItem final : WorkQueueThread::WorkItem {
    DiskCache* Self;
    WorkQueueThread* Queue;
    CacheStoreWorkItem(DiskCache* Self, WorkQueueThread* Queue)
      : Self(Self)
      , Queue(Queue) {}
    void Run() override {
      const auto Deadline = std::chrono::steady_clock::now() + STORE_DEBOUNCE_WINDOW;
      fextl::vector<PendingStore> Batch;
      while (true) {
        {
          std::lock_guard Guard(Self->PendingStoresLock);
          if (Self->PendingStores.empty() || Self->PauseRequested > 0) {
            if (Self->QueuedStoreItems > 0) {
              --Self->QueuedStoreItems;
            }
            return;
          }
          if (Self->PendingWorkBytes >= STORE_BATCH_SIZE || Self->FlushRequested > 0 || Self->ShuttingDown ||
              Self->StoringStopped.load(std::memory_order_acquire) || std::chrono::steady_clock::now() >= Deadline) {
            if (Self->QueuedStoreItems > 0) {
              --Self->QueuedStoreItems;
            }
            auto& Pending = Self->PendingStores;
            for (size_t Size = 0; !Pending.empty() && Size < STORE_BATCH_SIZE; Pending.pop_front()) {
              const size_t EntrySize = Pending.front().BlobRef->size();
              Size += EntrySize;
              Self->PendingWorkBytes -= EntrySize;
              Batch.push_back(std::move(Pending.front()));
            }
            break;
          }
        }
        // Hold no locks and permit guest SuspendThread while debouncing incoming compiles.
        FEXCore::Threads::Thread::AllowSuspend();
        Self->StoreDebounceEvent.Wait(Deadline);
        FEXCore::Threads::Thread::DeferSuspend();
      }
      if (!Batch.empty()) {
        Self->StoreToRWCacheDB(Batch);
      }
      bool Requeue = false;
      {
        std::lock_guard Guard(Self->PendingStoresLock);
        if (!Self->PendingStores.empty() && Self->QueuedStoreItems == 0 && Self->PauseRequested == 0) {
          Self->QueuedStoreItems = 1;
          Requeue = true;
        }
      }
      if (Requeue) {
        Queue->QueueWork(fextl::make_unique<CacheStoreWorkItem>(Self, Queue));
      }
    }
  };

  void DiskCache::Flush() {
    if (!Writer || StoringStopped) {
      return;
    }
    {
      std::lock_guard Guard(PendingStoresLock);
      ++FlushRequested;
    }
    StoreDebounceEvent.Set();
    auto Done = fextl::make_shared<std::atomic<bool>>(false);
    struct BarrierWorkItem final : WorkQueueThread::WorkItem {
      DiskCache* Self;
      WorkQueueThread* Queue;
      fextl::shared_ptr<std::atomic<bool>> Done;
      BarrierWorkItem(DiskCache* Self, WorkQueueThread* Queue, fextl::shared_ptr<std::atomic<bool>> Done)
        : Self(Self)
        , Queue(Queue)
        , Done(std::move(Done)) {}
      void Run() override {
        bool NeedWaitMore = false;
        bool NeedQueueStore = false;
        if (!Self->StoringStopped.load(std::memory_order_acquire)) {
          std::lock_guard Guard(Self->PendingStoresLock);
          if (!Self->PendingStores.empty()) {
            NeedWaitMore = true;
            if (Self->QueuedStoreItems == 0) {
              Self->QueuedStoreItems = 1;
              NeedQueueStore = true;
            }
          }
        }
        if (NeedQueueStore) {
          Queue->QueueWork(fextl::make_unique<CacheStoreWorkItem>(Self, Queue));
        }
        if (NeedWaitMore) {
          Queue->QueueWork(fextl::make_unique<BarrierWorkItem>(Self, Queue, std::move(Done)));
          return;
        }
        Done->store(true, std::memory_order_release);
        Done->notify_one();
      }
    };
    Writer->QueueWork(fextl::make_unique<BarrierWorkItem>(this, Writer.get(), Done));
    Done->wait(false, std::memory_order_acquire);
    {
      std::lock_guard Guard(PendingStoresLock);
      if (FlushRequested > 0) {
        --FlushRequested;
      }
    }
  }

  void DiskCache::StopStoring(std::chrono::steady_clock::time_point Deadline) {
    StoringStopped = true;
    StoreDebounceEvent.Set();
    // Writer itself stays, as another thread can be in Store or Lookup.
    if (Writer && !Writer->Finish(Deadline)) {
      // It can get killed while it holds one of the locks that a lookup needs.
      ReadingDiskCache = false;
    }
  }

  void DiskCache::Reinit(FEXCore::Context::ContextImpl* CTX) {
    Shutdown();
    Init(CTX);
  }

  void DiskCache::PauseBeforeFork() {
    if (Writer) {
      {
        std::lock_guard Guard(PendingStoresLock);
        ++PauseRequested;
      }
      StoreDebounceEvent.Set();
      Writer->Pause();
    }
  }

  void DiskCache::ResumeAfterFork(bool Child) {
    if (Child) {
      // The writer thread only exists in the parent, which also does the queued stores. It can't be joined here.
      (void)Writer.release();
      // Neither the writer nor a compiling thread was in the middle of using these: see PauseBeforeFork and CompileBlock.
      PendingStores.clear();
      PendingWorkBytes = 0;
      QueuedStoreItems = 0;
      FlushRequested = 0;
      PauseRequested = 0;
      ShuttingDown = false;
      StoreBatches.store(0, std::memory_order_relaxed);
    } else if (Writer) {
      bool QueueWork = false;
      {
        std::lock_guard Guard(PendingStoresLock);
        if (PauseRequested > 0) {
          --PauseRequested;
        }
        if (PauseRequested == 0 && !PendingStores.empty() && QueuedStoreItems == 0) {
          QueuedStoreItems = 1;
          QueueWork = true;
        }
      }
      if (QueueWork) {
        Writer->QueueWork(fextl::make_unique<CacheStoreWorkItem>(this, Writer.get()));
      }
      Writer->Resume();
    }
  }

  void DiskCache::Init(FEXCore::Context::ContextImpl* CTX) {
    this->CTX = CTX;
    Initialized = true;

    if (!EnableDiskCache) {
      return;
    }

    if (BasePathOverride().empty() && FEXCore::Config::GetCacheDirectory().empty()) {
      LogMan::Msg::IFmt("Disk Cache: this user has no place for it");
      return;
    }

    fextl::string SerializedConfig = FEXCore::Config::SerializeForCache();
    // RDTSC shifts the counter by this number. It depends on the counter's frequency, which isn't one of the HostFeatures.
    SerializedConfig += fextl::fmt::format("TSCScale={}", CTX->Config.TSCScale);

    const auto HostFeatureHash = CTX->HostFeatures.HashForCaching();

    const uint64_t FormatVersion = GetFormatVersion();
    struct __attribute__((packed)) {
      uint64_t FormatVersion;
      uint64_t HostFeaturesHash;
    } MachineBucketData = {FormatVersion, HostFeatureHash.HostFeaturesHash};

    uint8_t ProcessFeaturesHash {};
    memcpy(&ProcessFeaturesHash, &HostFeatureHash.ProcessFeaturesHash, sizeof(ProcessFeaturesHash));
    LogMan::Msg::IFmt("Disk Cache features:");
    LogMan::Msg::IFmt("Version: 0x{:016x}", FormatVersion);
    LogMan::Msg::IFmt("HostFeatures Hash: 0x{:016x}", HostFeatureHash.HostFeaturesHash);
    LogMan::Msg::IFmt("ProcessFeaturesHash: 0x{:02x}", ProcessFeaturesHash);

    fextl::vector<uint8_t> BucketBytes(sizeof(MachineBucketData) + sizeof(HostFeatureHash.ProcessFeaturesHash) + SerializedConfig.size());
    memcpy(BucketBytes.data(), &MachineBucketData, sizeof(MachineBucketData));

    // 64-bit mode and HostType is in the ProcessBucket hash only instead of the MachineBucketHash
    // These effect code-gen, but they aren't part of the MachineBucketHash, as it comes from Process state.
    memcpy(&BucketBytes[sizeof(MachineBucketData)], &HostFeatureHash.ProcessFeaturesHash, sizeof(HostFeatureHash.ProcessFeaturesHash));
    memcpy(BucketBytes.data() + sizeof(MachineBucketData) + sizeof(HostFeatureHash.ProcessFeaturesHash), SerializedConfig.data(),
           SerializedConfig.size());

    uint64_t MachineBucketHash = XXH3_64bits(BucketBytes.data(), sizeof(MachineBucketData));
    uint64_t ProcessBucketHash =
      XXH3_64bits(BucketBytes.data() + sizeof(MachineBucketData), sizeof(HostFeatureHash.ProcessFeaturesHash) + SerializedConfig.size());
    BucketHash.high64 = MachineBucketHash;
    BucketHash.low64 = ProcessBucketHash;

    fextl::string BasePath = BasePathOverride();
    if (BasePath.empty()) {
      BasePath = FEXCore::Config::GetCacheDirectory() + "DiskCache/";
    } else if (!BasePath.ends_with('/') && !BasePath.ends_with('\\')) {
      BasePath += '/';
    }

    CacheBasePath = BasePath;
    BasePath += fextl::fmt::format("{:016x}/", MachineBucketHash);
    if (FEXCore::FileUtils::IsRootInFolderOfUser(BasePath)) {
      // For example with sudo -E. The user couldn't read files of root, and their programs would run without a cache from then on.
      LogMan::Msg::IFmt("Disk Cache: root doesn't use the cache of another user");
    } else {
      FHU::Filesystem::CreateDirectories(BasePath);

      RWDBBasePath = fextl::fmt::format("{}RWCacheDB_{:016x}", BasePath, ProcessBucketHash);
      MetadataBlob = std::move(BucketBytes);
      const auto Newest = NewestRWGeneration(RWDBBasePath);
      const auto IndexFile = RWGenerationPath(RWDBBasePath, Newest) + "_idx.foz";
      const bool IsNew = !FEXCore::FileUtils::GetPathInfo(IndexFile);
      if (OpenRWGeneration(Newest)) {
        MarkUsed(IndexFile);
        if (StartDailyCleanUp(CacheBasePath) || IsNew) {
          CleanUp();
        }
      }
      if (Newest > 0) {
        const auto Previous = RWGenerationPath(RWDBBasePath, Newest - 1);
        if (OpenCacheDB(Previous, true)) {
          MarkUsed(Previous + "_idx.foz");
        }
      }
    }

    std::string_view RONames = RODBNames();
    while (!RONames.empty()) {
      const auto Delim = RONames.find(',');
      const std::string_view ROName = RONames.substr(0, Delim);
      if (!ROName.empty()) {
        fextl::string RODBBasePath = BasePath;
        RODBBasePath += ROName;
        OpenCacheDB(RODBBasePath);
      }
      if (Delim == std::string_view::npos) {
        break;
      }
      // advance to next
      RONames.remove_prefix(Delim + 1);
    }

    WritingDiskCache = (bool)RWCacheDB;
    ReadingDiskCache = !ROCacheDBs.empty() || PreviousRWCacheDB || RWCacheDB;

    if (IsWritingDiskCache()) {
      FEXCore::Threads::Flags WriterThreadFlags = {.LowPriority = true, .Internal = true};
      Writer = fextl::make_unique<WorkQueueThread>(WriterThreadFlags, "FEX:DiskCache");
    }
  }

  uint64_t DiskCache::MakeLookupKey(Core::InternalThreadState* Thread, const uint64_t CodeKey, bool Writable, bool MonoBackpatcher) {
    struct __attribute__((packed)) {
      uint64_t CodeKey;
      XXH128_hash_t BucketHash;
      uint8_t Flags;
    } BlobKeyBytes = {CodeKey, BucketHash, 0};

    if (Writable) {
      BlobKeyBytes.Flags |= 1 << 0;
    }
    if (CTX->AreMonoHacksActive()) {
      BlobKeyBytes.Flags |= 1 << 1;
    }
    if (Thread->CurrentFrame->State.flags[X86State::RFLAG_TF_RAW_LOC]) {
      BlobKeyBytes.Flags |= 1 << 2;
    }
    if (MonoBackpatcher) {
      BlobKeyBytes.Flags |= 1 << 3;
    }

    return XXH3_64bits(&BlobKeyBytes, sizeof(BlobKeyBytes));
  }

  struct DiskCache::PruneMemoryLRUWorkItem final : WorkQueueThread::WorkItem {
    DiskCache* Self;
    bool FromQueue;
    PruneMemoryLRUWorkItem(DiskCache* Self, bool FromQueue = false)
      : Self(Self)
      , FromQueue(FromQueue) {}
    void Run() override {
      if (FromQueue) {
        Self->PruneLRUQueued.store(false, std::memory_order_release);
      }
      if (Self->MemoryLRUCurrentSize <= Self->MemoryLRUMaxSize + Self->MemoryLRUEvictThreshold) {
        return;
      }
      // Snapshot tail candidates under MemoryLRULock, then evict per-shard while strictly respecting
      // lock order (IndexShard::Lock -> MemoryLRULock) without blocking unrelated shards.
      size_t SkipFromBack = 0;
      std::array<MemoryLRUKey, 32> Candidates;
      while (Self->MemoryLRUCurrentSize.load(std::memory_order_relaxed) > Self->MemoryLRUMaxSize) {
        size_t CandidateCount = 0;
        {
          std::lock_guard LRUGuard(Self->MemoryLRULock);
          if (Self->MemoryLRUCurrentSize <= Self->MemoryLRUMaxSize || SkipFromBack >= Self->MemoryLRU.size()) {
            return;
          }
          auto It = Self->MemoryLRU.rbegin();
          std::advance(It, SkipFromBack);
          while (It != Self->MemoryLRU.rend() && CandidateCount < Candidates.size()) {
            Candidates[CandidateCount++] = *It++;
          }
        }
        if (CandidateCount == 0) {
          return;
        }
        size_t Evicted = 0;
        size_t Skipped = 0;
        for (size_t i = 0; i < CandidateCount; ++i) {
          if (Self->MemoryLRUCurrentSize.load(std::memory_order_relaxed) <= Self->MemoryLRUMaxSize) {
            return;
          }
          const auto& Key = Candidates[i];
          auto& Shard = Self->IndexShards[ShardForKey(Key.LookupKey)];
          std::lock_guard IndexGuard(Shard.Lock);
          std::lock_guard LRUGuard(Self->MemoryLRULock);
          auto Entry = Self->LookupLocked(Shard, Key.LookupKey, Key.GuestHash, Key.GuestFootprint);
          if (!Entry || !Entry->LRUEntry) {
            ++Skipped;
            continue;
          }
          if (Entry->MemoryBlob.use_count() > 1) {
            ++Skipped;
            continue;
          }
          Self->MemoryLRU.erase(*Entry->LRUEntry);
          Entry->MemoryBlob.reset();
          Entry->LRUEntry.reset();
          Self->MemoryLRUCurrentSize -= Key.Size;
          ++Evicted;
        }
        if (Evicted == 0) {
          SkipFromBack += Skipped;
        }
      }
    }
  };

  static bool FaultSafeXXH3_64bits_update(XXH3_state_t* HashState, const uint8_t* Src, size_t Len) {
    uint8_t Buf[4096];
    while (Len > 0) {
      const size_t Chunk = std::min(Len, sizeof(Buf));
      if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf, Src, Chunk) != Chunk) [[unlikely]] {
        return false;
      }
      XXH3_64bits_update(HashState, Buf, Chunk);
      Src += Chunk;
      Len -= Chunk;
    }
    return true;
  }

  static bool FaultSafeXXH3_128bits_update(XXH3_state_t* HashState, const uint8_t* Src, size_t Len) {
    uint8_t Buf[4096];
    while (Len > 0) {
      const size_t Chunk = std::min(Len, sizeof(Buf));
      if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf, Src, Chunk) != Chunk) [[unlikely]] {
        return false;
      }
      XXH3_128bits_update(HashState, Buf, Chunk);
      Src += Chunk;
      Len -= Chunk;
    }
    return true;
  }

  // Adds the pages from the byte at First to the one at Last. A page with only data isn't protected here, see TrackReadOnlyRange.
  static void TrackPages(Core::InternalThreadState* Thread, uint64_t First, uint64_t Last, bool IsCode, Frontend::FlatOrderedSet& Pages) {
    const uint64_t LastPage = Last & Utils::FEX_PAGE_MASK;
    for (uint64_t Page = First & Utils::FEX_PAGE_MASK;; Page += Utils::FEX_PAGE_SIZE) {
      if (IsCode) {
        // Also if it is in Pages already: a page with a table isn't protected like this.
        Thread->FrontendDecoder->ProtectCodePage(Page);
      }
      Pages.insert(Page);
      if (Page == LastPage) {
        break;
      }
    }
  }

  // Whether the decoder could fold these ranges into a block at GuestRIP now. RangeInfo is the executable range of that block. Adds the
  // pages of the ranges, and from now on a write to one of them drops the blocks that have it. So read the bytes after this.
  static bool TrackFoldedRanges(const Context::ContextImpl* CTX, Core::InternalThreadState* Thread, uint64_t GuestRIP,
                                const HLE::ExecutableRangeInfo& RangeInfo, std::span<const FoldedRange> Ranges, Frontend::FlatOrderedSet& Pages) {
    for (const auto& Range : Ranges) {
      const uint64_t Address = GuestRIP + Range.Offset;
      const uint64_t End = Address + Range.Size;
      if (Range.IsCode) {
        if (End <= Address || Address < RangeInfo.Base || End > RangeInfo.Base + RangeInfo.Size) {
          return false;
        }
      } else if (CTX->TrackReadOnlyRange(Thread, Address, Range.Size, GuestRIP) != Context::ReadOnlyState::SameImage) {
        return false;
      }
      TrackPages(Thread, Address, End - 1, Range.IsCode, Pages);
    }
    return true;
  }

  // Like TrackFoldedRanges, for the code of the block itself
  static void TrackExtents(Core::InternalThreadState* Thread, uint64_t GuestRIP, uint64_t GuestSize, std::span<const uint32_t> Extents,
                           Frontend::FlatOrderedSet& Pages) {
    // Without a page, nothing could drop the block.
    TrackPages(Thread, GuestRIP, GuestRIP, /*IsCode=*/true, Pages);
    for (size_t i = 0; i < Extents.size(); i += 2) {
      if (Extents[i + 1] != 0) {
        // Up to 8 bytes behind it can be left out, like the target of a branch: a relocation reads them.
        const uint64_t Last = std::min(uint64_t {Extents[i]} + Extents[i + 1] + 7, GuestSize - 1);
        TrackPages(Thread, GuestRIP + Extents[i], GuestRIP + Last, /*IsCode=*/true, Pages);
      }
    }
  }

  static bool HashFoldedRanges(XXH3_state_t* HashState, uint64_t GuestRIP, std::span<const FoldedRange> Ranges) {
    return std::ranges::all_of(Ranges, [&](const FoldedRange& Range) {
      return FaultSafeXXH3_128bits_update(HashState, reinterpret_cast<const uint8_t*>(GuestRIP + Range.Offset), Range.Size);
    });
  }

  static bool HasInstructionBreakpoint(const Core::CPUState& State) {
    if (!State.Dr7) [[likely]] {
      return false;
    }
    for (size_t i = 0; i < Core::CPUState::NUM_DEBUG_ADDRESSES; ++i) {
      if (Core::CPUState::IsInstructionBPEnabled(i, State.Dr7)) {
        return true;
      }
    }
    return false;
  }

  std::optional<CodeHitData> DiskCache::Lookup(Core::InternalThreadState* Thread, const std::optional<ExecutableFileSectionInfo>& Region,
                                               uint64_t GuestRIP, std::optional<uint64_t>& GuestCodeKey,
                                               std::optional<HLE::ExecutableRangeInfo>* CachedExecRange) {
    if (!IsReadingDiskCache()) {
      return std::nullopt;
    }

    const bool IsFileBacked = Region && Region->FileStartVA != 0;
    if (!IsFileBacked && !AnonCaching) {
      return std::nullopt;
    }

    // A stored block knows nothing of this thread's breakpoints and would run past them. Without a key, the block isn't stored either.
    if (HasInstructionBreakpoint(Thread->CurrentFrame->State)) [[unlikely]] {
      return std::nullopt;
    }

    HLE::ExecutableRangeInfo RangeInfo;
    if (CachedExecRange && *CachedExecRange) {
      RangeInfo = **CachedExecRange;
    } else {
      RangeInfo = CTX->SyscallHandler->QueryGuestExecutableRange(Thread, GuestRIP);
      if (CachedExecRange) {
        *CachedExecRange = RangeInfo;
      }
    }
    if (RangeInfo.Size == 0 || RangeInfo.Base > GuestRIP || RangeInfo.NeedsInlineSMCChecks) {
      return std::nullopt;
    }
    uint64_t Available = RangeInfo.Base + RangeInfo.Size - GuestRIP;

    if (IsFileBacked) {
      struct __attribute__((packed)) {
        uint64_t GuestOffset;
        uint64_t FileId;
      } FileBackedKey = {GuestRIP - Region->FileStartVA, Region->FileInfo.FileId};
      GuestCodeKey = XXH3_64bits(&FileBackedKey, sizeof(FileBackedKey));
    } else {
      Thread->FrontendDecoder->DecodeLoop(reinterpret_cast<const uint8_t*>(GuestRIP), AnonPrefixGuestBytes);
      const auto* BlockInfo = Thread->FrontendDecoder->GetDecodedBlockInfo();

      if (BlockInfo->Blocks.size() == 1) [[likely]] {
        const auto& SubBlock = BlockInfo->Blocks[0];
        if (SubBlock.BlockStatus != Frontend::Decoder::DecodedBlockStatus::SUCCESS || SubBlock.ForceFullSMCDetection) {
          return std::nullopt;
        }
        if (SubBlock.DataMasks.empty() && SubBlock.Size <= 4096) [[likely]] {
          uint8_t Buf[4096];
          if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf, reinterpret_cast<const uint8_t*>(SubBlock.Entry), SubBlock.Size) != SubBlock.Size)
            [[unlikely]] {
            return std::nullopt;
          }
          GuestCodeKey = XXH3_64bits(Buf, SubBlock.Size);
        } else {
          XXH3_state_t HashState;
          XXH3_64bits_reset(&HashState);
          uint64_t HashStart = SubBlock.Entry;
          for (const auto& DataMask : SubBlock.DataMasks) {
            if (!FaultSafeXXH3_64bits_update(&HashState, reinterpret_cast<const uint8_t*>(HashStart), DataMask.FieldAddress - HashStart)) {
              return std::nullopt;
            }
            HashStart = DataMask.FieldAddress + DataMask.ValueSize;
          }
          if (HashStart != SubBlock.Entry + SubBlock.Size) {
            if (!FaultSafeXXH3_64bits_update(&HashState, reinterpret_cast<const uint8_t*>(HashStart), SubBlock.Size - (HashStart - SubBlock.Entry))) {
              return std::nullopt;
            }
          }
          GuestCodeKey = XXH3_64bits_digest(&HashState);
        }
      } else {
        XXH3_state_t HashState;
        XXH3_64bits_reset(&HashState);
        for (const auto& SubBlock : BlockInfo->Blocks) {
          if (SubBlock.BlockStatus != Frontend::Decoder::DecodedBlockStatus::SUCCESS || SubBlock.ForceFullSMCDetection) {
            return std::nullopt;
          }
          uint64_t HashStart = SubBlock.Entry;
          // skip over masked in-block data and data/etc gaps between blocks
          for (const auto& DataMask : SubBlock.DataMasks) {
            if (!FaultSafeXXH3_64bits_update(&HashState, reinterpret_cast<const uint8_t*>(HashStart), DataMask.FieldAddress - HashStart)) {
              return std::nullopt;
            }
            HashStart = DataMask.FieldAddress + DataMask.ValueSize;
          }
          if (HashStart != SubBlock.Entry + SubBlock.Size) {
            if (!FaultSafeXXH3_64bits_update(&HashState, reinterpret_cast<const uint8_t*>(HashStart), SubBlock.Size - (HashStart - SubBlock.Entry))) {
              return std::nullopt;
            }
          }
        }
        GuestCodeKey = XXH3_64bits_digest(&HashState);
      }
    }

    uint64_t LookupKey =
      MakeLookupKey(Thread, *GuestCodeKey, RangeInfo.Writable, GuestRIP == CTX->GetMonoBackPatcherBlock().load(std::memory_order_relaxed));

    XXH128_hash_t LiveGuestHash;
    uint64_t LastFootprintHashed = 0;
    uint32_t LastGuestSize = 0;
    // Whether LiveGuestHash and GuestPages are those of LastFootprintHashed and LastGuestSize
    bool HasLiveHash = false;
    bool TriedMainEntry = false;
    struct CandidateSnapshot {
      IndexedDB* DB {};
      uint64_t Offset {};
      uint32_t Size {};
      uint32_t GuestSize {};
      XXH128_hash_t GuestHash {};
      // Safe to view the live IndexEntry's vector without copying: nodes are only erased in
      // RetireGeneration, which takes CodeInvalidationMutex exclusively while Lookup holds it shared.
      std::span<const uint32_t> SparseGuestExtents;
      std::span<const FoldedRange> FoldedRanges;
      bool Valid {};
    };
    auto SnapshotEntry = [](const IndexEntry& Entry) -> CandidateSnapshot {
      return {
        .DB = Entry.DB,
        .Offset = Entry.Offset,
        .Size = Entry.Size,
        .GuestSize = Entry.GuestSize,
        .GuestHash = Entry.GuestHash,
        .SparseGuestExtents = Entry.SparseGuestExtents,
        .FoldedRanges = Entry.FoldedRanges,
        .Valid = true,
      };
    };

    // Avoid heap-allocating a copy of MainEntry.SparseGuestExtents under the shard lock in the common case.
    std::array<uint32_t, 16> MainExtentsInline;
    fextl::vector<uint32_t> MainExtentsOverflow;
    // Most blocks have none.
    fextl::vector<FoldedRange> MainFoldedRanges;
    CandidateSnapshot MainSnapshot {};
    fextl::shared_ptr<fextl::vector<uint8_t>> MainMemoryBlob;
    std::optional<fextl::list<MemoryLRUKey>::iterator> MainLRUEntry;
    uint64_t MainEntryFootprint {};
    fextl::multimap<uint64_t, IndexEntry>::iterator MoreEntriesIt;
    fextl::multimap<uint64_t, IndexEntry>* MapPointer = nullptr;
    CandidateSnapshot Candidate {};
    fextl::shared_ptr<fextl::vector<uint8_t>> BlobRef;
    std::optional<fextl::list<MemoryLRUKey>::iterator> LRUIter;
    uint64_t CurrentFootprint = 0;
    auto& Shard = IndexShards[ShardForKey(LookupKey)];
    {
      std::lock_guard Guard(Shard.Lock);
      auto It = FindLocked(Shard, LookupKey);
      if (It == Shard.Map.end()) {
        // definite miss
        return std::nullopt;
      }

      const auto& LiveMain = It->second.MainEntry;
      std::span<const uint32_t> CopiedMainExtents;
      if (!LiveMain.SparseGuestExtents.empty()) {
        const size_t Count = LiveMain.SparseGuestExtents.size();
        if (Count <= MainExtentsInline.size()) {
          memcpy(MainExtentsInline.data(), LiveMain.SparseGuestExtents.data(), Count * sizeof(uint32_t));
          CopiedMainExtents = {MainExtentsInline.data(), Count};
        } else {
          MainExtentsOverflow = LiveMain.SparseGuestExtents;
          CopiedMainExtents = MainExtentsOverflow;
        }
      }
      MainFoldedRanges = LiveMain.FoldedRanges;
      MainSnapshot = {
        .DB = LiveMain.DB,
        .Offset = LiveMain.Offset,
        .Size = LiveMain.Size,
        .GuestSize = LiveMain.GuestSize,
        .GuestHash = LiveMain.GuestHash,
        .SparseGuestExtents = CopiedMainExtents,
        .FoldedRanges = MainFoldedRanges,
        .Valid = true,
      };
      MainLRUEntry = LiveMain.LRUEntry;
      MainEntryFootprint = It->second.MainEntryFootprint;
      MapPointer = It->second.MoreEntries.get();
      if (MapPointer) {
        MoreEntriesIt = It->second.MoreEntries->begin();
      }
      if (MapPointer && MoreEntriesIt != It->second.MoreEntries->end()) {
        MainMemoryBlob = LiveMain.MemoryBlob;
        Candidate = SnapshotEntry(MoreEntriesIt->second);
        BlobRef = MoreEntriesIt->second.MemoryBlob;
        LRUIter = MoreEntriesIt->second.LRUEntry;
        CurrentFootprint = MoreEntriesIt->first;
      } else {
        Candidate = MainSnapshot;
        BlobRef = LiveMain.MemoryBlob;
        LRUIter = MainLRUEntry;
        CurrentFootprint = MainEntryFootprint;
        TriedMainEntry = true;
      }
    }
    // found a lookup key match, check for guest hash match now
    Frontend::FlatOrderedSet GuestPages;
    std::array<uint32_t, 2> WholeBlock;
    std::span<const uint32_t> GuestExtents;
    bool FoundMatchingHash = false;
    bool Advance = false;
    while (!FoundMatchingHash) {
      if (Advance) {
        std::lock_guard Guard(Shard.Lock);

        Candidate = {};
        if (MapPointer && MoreEntriesIt != MapPointer->end()) {
          // if the current footprint is also the main entry's footprint, give main entry a shot next
          if (!TriedMainEntry && MoreEntriesIt->first == MainEntryFootprint) {
            Candidate = MainSnapshot;
            BlobRef = std::move(MainMemoryBlob);
            LRUIter = MainLRUEntry;
            CurrentFootprint = MainEntryFootprint;
            TriedMainEntry = true;
          } else {
            MoreEntriesIt++;
          }
        }
        if (!MapPointer || MoreEntriesIt == MapPointer->end()) {
          if (TriedMainEntry) {
            // ran out
            break;
          } else {
            Candidate = MainSnapshot;
            BlobRef = std::move(MainMemoryBlob);
            LRUIter = MainLRUEntry;
            CurrentFootprint = MainEntryFootprint;
            TriedMainEntry = true;
          }
        }
        if (!Candidate.Valid && MapPointer && MoreEntriesIt != MapPointer->end()) {
          Candidate = SnapshotEntry(MoreEntriesIt->second);
          BlobRef = MoreEntriesIt->second.MemoryBlob;
          LRUIter = MoreEntriesIt->second.LRUEntry;
          CurrentFootprint = MoreEntriesIt->first;
        }
      }

      Advance = true;

      // entry not backed by anything right now - todo prune..
      if (!Candidate.DB && !BlobRef) {
        continue;
      }

      // Verify every guest extent lies within the current executable VMA range before hashing.
      // Entry.GuestSize alone does not guarantee every extent stays within [RangeInfo.Base, RangeEnd).
      if (Available < Candidate.GuestSize) {
        continue;
      }
      GuestExtents = Candidate.SparseGuestExtents;
      if (GuestExtents.empty()) {
        // Whole-block extent [0, Candidate.GuestSize) is already verified in-range by
        // RangeInfo.Base <= GuestRIP and Available >= Candidate.GuestSize.
        WholeBlock = {0, Candidate.GuestSize};
        GuestExtents = WholeBlock;
      } else {
        bool ExtentsInRange = true;
        const uint64_t RangeEnd = RangeInfo.Base + RangeInfo.Size;
        for (size_t i = 0; i < GuestExtents.size(); i += 2) {
          const uint64_t ExtStart = GuestRIP + GuestExtents[i];
          const uint64_t ExtLen = GuestExtents[i + 1];
          if (ExtStart < GuestRIP || ExtStart < RangeInfo.Base || ExtStart + ExtLen < ExtStart || ExtStart + ExtLen > RangeEnd) {
            ExtentsInRange = false;
            break;
          }
        }
        if (!ExtentsInRange) {
          continue;
        }
      }

      {
        const CandidateSnapshot& Entry = Candidate;
        // only renew the hash and the pages if the candidate footprint or size is different than previous
        if (!HasLiveHash || LastFootprintHashed != CurrentFootprint || LastGuestSize != Entry.GuestSize) {
          // Before the bytes are read: a write between the two wouldn't fault, and the block would run although its code has changed.
          // A write after this faults, and its invalidation waits until the block is in the lookup tables.
          GuestPages.clear();
          HasLiveHash = TrackFoldedRanges(CTX, Thread, GuestRIP, RangeInfo, Entry.FoldedRanges, GuestPages);
          if (!HasLiveHash) {
            continue;
          }
          TrackExtents(Thread, GuestRIP, Entry.GuestSize, GuestExtents, GuestPages);

          if (GuestExtents.size() == 2 && GuestExtents[1] <= 4096 && Entry.FoldedRanges.empty()) [[likely]] {
            uint8_t Buf[4096];
            const size_t Len = GuestExtents[1];
            if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf, reinterpret_cast<const uint8_t*>(GuestRIP) + GuestExtents[0], Len) != Len)
              [[unlikely]] {
              return std::nullopt;
            }
            LiveGuestHash = XXH3_128bits(Buf, Len);
          } else {
            XXH3_state_t HashState;
            XXH3_128bits_reset(&HashState);
            for (uint32_t i = 0; i < GuestExtents.size(); i += 2) {
              if (!FaultSafeXXH3_128bits_update(&HashState, reinterpret_cast<const uint8_t*>(GuestRIP) + GuestExtents[i], GuestExtents[i + 1])) {
                return std::nullopt;
              }
            }
            if (!HashFoldedRanges(&HashState, GuestRIP, Entry.FoldedRanges)) {
              return std::nullopt;
            }
            LiveGuestHash = XXH3_128bits_digest(&HashState);
          }
          LastFootprintHashed = CurrentFootprint;
          LastGuestSize = Entry.GuestSize;
        }

        if (XXH128_isEqual(LiveGuestHash, Entry.GuestHash)) {
          FoundMatchingHash = true;
          break;
        } else if (Validation) {
          fextl::vector<uint8_t> GuestCode(Entry.GuestSize);
          if (Entry.Size >= Entry.GuestSize && Entry.DB && Entry.DB->ReadCacheBlob(Entry.Offset + Entry.Size - Entry.GuestSize, GuestCode)) {
            fextl::vector<uint8_t> LiveCopy(Entry.GuestSize);
            for (uint32_t i = 0; i < GuestExtents.size(); i += 2) {
              const uint32_t Begin = GuestExtents[i];
              const uint32_t Len = GuestExtents[i + 1];
              const auto* LivePtr = reinterpret_cast<const uint8_t*>(GuestRIP) + Begin;
              if (Begin > Entry.GuestSize || Len > Entry.GuestSize - Begin ||
                  FEXCore::FaultSafeGuestRead::CopyGuestBytes(LiveCopy.data() + Begin, LivePtr, Len) != Len) {
                return std::nullopt;
              }
            }
            const uint8_t* CachedGuest = GuestCode.data();
            const uint8_t* LiveGuest = LiveCopy.data();
            uint64_t DiffCount = 0;
            uint64_t DiffOffset = 0;
            for (uint32_t i = 0; i < GuestExtents.size(); i += 2) {
              uint32_t Begin = GuestExtents[i];
              uint32_t End = Begin + GuestExtents[i + 1];
              bool PreviousByteDiff = false;
              for (uint32_t Offset = Begin; Offset < End; Offset++) {
                if (LiveGuest[Offset] != CachedGuest[Offset]) {
                  if (DiffCount == 0) {
                    DiffOffset = Offset;
                  }
                  if (!PreviousByteDiff) {
                    DiffCount++;
                  }
                  PreviousByteDiff = true;
                } else {
                  PreviousByteDiff = false;
                }
              }
            }
            if (DiffCount) {
              uint64_t DiffStart = DiffOffset >= 8 ? DiffOffset - 8 : 0;
              uint64_t DiffContextBytes = std::min<uint64_t>(16, Entry.GuestSize - DiffStart);
              auto LiveDump = fmt::join(std::span<const uint8_t> {LiveGuest + DiffStart, DiffContextBytes}, " ");
              auto CacheDump = fmt::join(std::span<const uint8_t> {CachedGuest + DiffStart, DiffContextBytes}, " ");
              auto KeyPrefix = (Region && Region->FileStartVA) ? "file" : "anon";
              LogMan::Msg::IFmt("DiskCache: lookup guest hash mismatch key={}-{:x} gsize={}, ndiff={}, first diff: offset={} "
                                "live=[{:02x}] "
                                "cached=[{:02x}]",
                                KeyPrefix, *GuestCodeKey, Entry.GuestSize, DiffCount, DiffOffset, LiveDump, CacheDump);
            } else {
              LogMan::Msg::IFmt("DiskCache: guest hash mismatch but no diff, {} folded ranges", Entry.FoldedRanges.size());
            }
          }
        }
      }
    }

    if (!FoundMatchingHash || !Candidate.Valid) {
      return std::nullopt;
    }

    const CandidateSnapshot& Entry = Candidate;

    if (Entry.Size < Entry.GuestSize) {
      return std::nullopt;
    }

    // The page list belongs to this lookup. The reusable record starts at the fixed header and excludes the guest bytes.
    CodeHitData HitData;
    const uint32_t EntrySizeWithoutGuestCode = Entry.Size - Entry.GuestSize;
    const size_t PageBytes = GuestPages.size() * sizeof(uint64_t);
    HitData.Blob.resize(PageBytes + EntrySizeWithoutGuestCode);
    memcpy(HitData.Blob.data(), GuestPages.data(), PageBytes);
    const auto Record = std::span {HitData.Blob}.subspan(PageBytes);
    // Separate generations can contain the same block. Lookup tries the secondary entry first,
    // but LookupLocked promotes the matching block to the main entry. Reuse its cached copy.
    if (!BlobRef && MainMemoryBlob && MainLRUEntry && MainEntryFootprint == CurrentFootprint && SameBlock(MainSnapshot, Entry)) {
      BlobRef = std::move(MainMemoryBlob);
      LRUIter = MainLRUEntry;
    }
    const bool FoundInLRU = BlobRef && BlobRef->size() >= Record.size();
    if (FoundInLRU) {
      memcpy(Record.data(), BlobRef->data(), Record.size());
      if (LRUIter) {
        std::lock_guard Guard(MemoryLRULock);
        // avoided disk by nabbing from lru, bump to front
        if (*LRUIter != MemoryLRU.begin()) {
          MemoryLRU.splice(MemoryLRU.begin(), MemoryLRU, *LRUIter);
        }
      }
    } else if (!Entry.DB || !Entry.DB->ReadCacheBlob(Entry.Offset, Record)) {
      return std::nullopt;
    }

    if (EntrySizeWithoutGuestCode < sizeof(BlobFixedHeader)) {
      return std::nullopt;
    }
    BlobFixedHeader Header;
    memcpy(&Header, Record.data(), sizeof(Header));

    const uint64_t SizeNeeded = uint64_t {sizeof(Header)} + Header.HostSize +
                                uint64_t {Header.EntryPointCount} * (sizeof(uint64_t) + sizeof(uint32_t)) +
                                uint64_t {Header.SmallRelocCount} * sizeof(BlobSmallRelocation) +
                                uint64_t {Header.ThunkRelocCount} * sizeof(BlobThunkRelocation);
    if (EntrySizeWithoutGuestCode != SizeNeeded) {
      return std::nullopt;
    }

    if (Entry.GuestSize != Header.GuestSize || !XXH128_isEqual(Header.GuestHash, Entry.GuestHash)) {
      return std::nullopt;
    }

    if (Header.HostSize == 0 || Header.EntryPointCount == 0) {
      return std::nullopt;
    }

    const size_t EntryPointRIPsOffset = sizeof(Header) + Header.HostSize;
    const size_t EntryPointHostOffsetsOffset = EntryPointRIPsOffset + Header.EntryPointCount * sizeof(uint64_t);
    bool FoundPrimaryEntry = false;
    for (uint32_t i = 0; i < Header.EntryPointCount; ++i) {
      uint64_t RelativeRIP {};
      uint32_t HostOffset {};
      memcpy(&RelativeRIP, Record.data() + EntryPointRIPsOffset + i * sizeof(uint64_t), sizeof(RelativeRIP));
      memcpy(&HostOffset, Record.data() + EntryPointHostOffsetsOffset + i * sizeof(uint32_t), sizeof(HostOffset));
      if (HostOffset >= Header.HostSize) {
        return std::nullopt;
      }
      FoundPrimaryEntry |= (RelativeRIP == 0);
    }
    if (!FoundPrimaryEntry) {
      return std::nullopt;
    }

    const bool StoreInMemory = !FoundInLRU && EntrySizeWithoutGuestCode <= MemoryLRUMaxSize;
    if (StoreInMemory) {
      // Save relative entry points and unpatched code. Each caller relocates its own copy below.
      auto NewBlobRef = fextl::make_shared<fextl::vector<uint8_t>>(Record.begin(), Record.end());
      std::lock_guard Guard(Shard.Lock);
      auto CurrentIndexEntry = LookupLocked(Shard, LookupKey, Header.GuestHash, LastFootprintHashed);
      if (CurrentIndexEntry && !CurrentIndexEntry->MemoryBlob) {
        std::lock_guard LRUGuard(MemoryLRULock);
        MemoryLRU.push_front({LookupKey, Header.GuestHash, LastFootprintHashed, EntrySizeWithoutGuestCode});
        CurrentIndexEntry->LRUEntry = MemoryLRU.begin();
        CurrentIndexEntry->MemoryBlob = std::move(NewBlobRef);
        MemoryLRUCurrentSize += EntrySizeWithoutGuestCode;
      }
    }

    if (StoreInMemory && MemoryLRUCurrentSize > MemoryLRUMaxSize + MemoryLRUEvictThreshold) {
      if (Writer && !StoringStopped) {
        if (!PruneLRUQueued.exchange(true, std::memory_order_acq_rel)) {
          Writer->QueueWork(fextl::make_unique<PruneMemoryLRUWorkItem>(this, true));
        }
      } else {
        // A forked child, a cache with only read-only databases, or a process that ends has no writer thread.
        PruneMemoryLRUWorkItem {this}.Run();
      }
    }

    size_t BlobOffset = PageBytes + sizeof(Header);
    HitData.HostCode = {HitData.Blob.data() + BlobOffset, Header.HostSize};
    BlobOffset += Header.HostSize;
    HitData.EntryPointRIPs = {reinterpret_cast<uint64_t*>(HitData.Blob.data() + BlobOffset), Header.EntryPointCount};
    BlobOffset += Header.EntryPointCount * sizeof(uint64_t);
    HitData.EntryPointHostOffsets = {reinterpret_cast<const uint32_t*>(HitData.Blob.data() + BlobOffset), Header.EntryPointCount};
    BlobOffset += Header.EntryPointCount * sizeof(uint32_t);
    std::span<const BlobSmallRelocation> SmallRelocs = {reinterpret_cast<const BlobSmallRelocation*>(HitData.Blob.data() + BlobOffset),
                                                        Header.SmallRelocCount};
    BlobOffset += Header.SmallRelocCount * sizeof(BlobSmallRelocation);
    std::span<const BlobThunkRelocation> ThunkRelocs = {reinterpret_cast<const BlobThunkRelocation*>(HitData.Blob.data() + BlobOffset),
                                                        Header.ThunkRelocCount};
    BlobOffset += Header.ThunkRelocCount * sizeof(BlobThunkRelocation);

    HitData.GuestPages = {reinterpret_cast<uint64_t*>(HitData.Blob.data()), GuestPages.size()};

    for (auto& EntryPointRip : HitData.EntryPointRIPs) {
      EntryPointRip += GuestRIP;
    }

    if (!CTX->CodeCache.ApplyPackedCodeRelocations(GuestRIP, std::as_writable_bytes(HitData.HostCode), SmallRelocs, ThunkRelocs)) {
      return std::nullopt;
    }

    return HitData;
  }

  void DiskCache::Validate(uint64_t GuestCodeKey, const CodeHitData& Hit, const CPU::CPUBackend::CompiledCode& CompiledCode,
                           const std::optional<ExecutableFileSectionInfo>& Region) {
    if (!Validation) {
      return;
    }

    auto KeyPrefix = (Region && Region->FileStartVA) ? "file" : "anon";

    if (Hit.HostCode.size() != CompiledCode.Size) {
      LogMan::Msg::EFmt("DiskCache: validate host size mismatch key={}-{:x} cached={} live={}", KeyPrefix, GuestCodeKey,
                        Hit.HostCode.size(), CompiledCode.Size);
    } else if (memcmp(Hit.HostCode.data(), CompiledCode.BlockBegin, CompiledCode.Size) != 0) {
      bool PreviousByteDiff = false;
      size_t FirstDiff = 0;
      size_t DiffCount = 0;
      for (size_t i = 0; i < CompiledCode.Size; i++) {
        if (Hit.HostCode[i] != CompiledCode.BlockBegin[i]) {
          if (DiffCount == 0) {
            FirstDiff = i;
          }
          if (!PreviousByteDiff) {
            DiffCount++;
          }
          PreviousByteDiff = true;
        } else {
          PreviousByteDiff = false;
        }
      }

      // align to 4 bytes to read host arm easier
      const size_t DiffStart = (FirstDiff & ~3ULL) >= 8 ? (FirstDiff & ~3ULL) - 8 : 0;
      const size_t ContextBytes = std::min<size_t>(16, CompiledCode.Size - DiffStart);
      LogMan::Msg::EFmt("DiskCache: validate host code mismatch key={}-{:x} size={} firstoffset={} ndiff={} cached=[{:02x}] live=[{:02x}]",
                        KeyPrefix, GuestCodeKey, CompiledCode.Size, FirstDiff, DiffCount,
                        fmt::join(std::span<const uint8_t> {Hit.HostCode.data() + DiffStart, ContextBytes}, " "),
                        fmt::join(std::span<const uint8_t> {CompiledCode.BlockBegin + DiffStart, ContextBytes}, " "));
    }
  }

  Index::iterator DiskCache::FindLocked(IndexShard& Shard, uint64_t LookupKey) {
    auto It = Shard.Map.find(LookupKey);
    if (It != Shard.Map.end() && It->second.LoadedDBEpoch == DBGenerationEpoch) {
      return It;
    }
    bool LoadedAny = false;
    for (auto* DB : {RWCacheDB.get(), PreviousRWCacheDB.get()}) {
      if (DB) {
        LoadedAny |= DB->LoadEntries(Shard.Map, LookupKey);
      }
    }
    for (auto& DB : ROCacheDBs) {
      LoadedAny |= DB->LoadEntries(Shard.Map, LookupKey);
    }
    if (LoadedAny) {
      It = Shard.Map.find(LookupKey);
    }
    if (It != Shard.Map.end()) {
      It->second.LoadedDBEpoch = DBGenerationEpoch;
    }
    return It;
  }

  IndexEntry* DiskCache::LookupLocked(IndexShard& Shard, const uint64_t LookupKey, const XXH128_hash_t& GuestHash,
                                      const uint64_t GuestFootprint) {
    auto It = FindLocked(Shard, LookupKey);
    if (It != Shard.Map.end()) {
      if (It->second.MainEntryFootprint == GuestFootprint && XXH128_isEqual(It->second.MainEntry.GuestHash, GuestHash)) {
        return &It->second.MainEntry;
      }
      if (It->second.MoreEntries.get()) {
        auto Range = It->second.MoreEntries->equal_range(GuestFootprint);
        for (auto MoreEntriesIt = Range.first; MoreEntriesIt != Range.second; MoreEntriesIt++) {
          if (XXH128_isEqual(MoreEntriesIt->second.GuestHash, GuestHash)) {
            return &MoreEntriesIt->second;
          }
        }
      }
    }
    return nullptr;
  }

  void DiskCache::PublishStores(std::span<PendingStore> Stores, std::span<const StoreRequest> Requests) {
    bool AddedToLRU = false;
    for (size_t i = 0; i < Stores.size(); ++i) {
      const auto& Store = Stores[i];
      const auto& Request = Requests[i];
      const uint64_t BlobSize = Request.Blob.size();
      const auto* IndexAfterHeader = reinterpret_cast<const IndexExtraBlobHeader*>(Store.IndexBlob.data());

      auto& Shard = IndexShards[ShardForKey(Store.LookupKey)];
      std::lock_guard Guard(Shard.Lock);
      auto IndexEntry = LookupLocked(Shard, Store.LookupKey, IndexAfterHeader->GuestHash, IndexAfterHeader->GuestFootprint);
      LOGMAN_THROW_A_FMT(IndexEntry != nullptr, "Stored Index entry not found?");
      if (!IndexEntry) {
        continue;
      }
      if (Request.Stored) {
        IndexEntry->DB = RWCacheDB.get();
        IndexEntry->Offset = Request.IndexEntry.cache_db_file_offset;
      }
      if (BlobSize > MemoryLRUMaxSize) {
        IndexEntry->MemoryBlob.reset();
      } else if (!IndexEntry->LRUEntry) {
        std::lock_guard LRUGuard(MemoryLRULock);
        MemoryLRU.push_front({Store.LookupKey, IndexAfterHeader->GuestHash, IndexAfterHeader->GuestFootprint, (uint32_t)BlobSize});
        IndexEntry->LRUEntry = MemoryLRU.begin();
        MemoryLRUCurrentSize += BlobSize;
        AddedToLRU = true;
      }
    }

    // Pruning takes a blob with another reference for one that is being read.
    for (auto& Store : Stores) {
      Store.BlobRef.reset();
    }

    if (AddedToLRU) {
      // Already on the writer. Shutdown may have reset Writer while draining these stores.
      PruneMemoryLRUWorkItem {this}.Run();
    }
  }

  bool DiskCache::Store(Core::InternalThreadState* Thread, const std::optional<ExecutableFileSectionInfo>& Region, uint64_t GuestRIP,
                        uint64_t GuestCodeKey, std::span<const uint8_t> GuestCode, const CPU::CPUBackend::CompiledCode& CompiledCode,
                        std::span<const FEXCore::CPU::Relocation> Relocations,
                        const Frontend::Decoder::DecodedBlockInformation* DecodedBlockInfo, const HLE::ExecutableRangeInfo* CachedExecRange) {
    // A forked child has no writer.
    if (!Writer || StoringStopped || CompiledCode.SkipDiskCache) {
      return false;
    }
    if (!DecodedBlockInfo || DecodedBlockInfo->HasNonDiskCacheableInline) {
      return false;
    }
    for (const auto& SubBlock : DecodedBlockInfo->Blocks) {
      if (SubBlock.ForceFullSMCDetection) {
        return false;
      }
    }
    // check for any reloc targets outside of our jurisdiction
    // todo what are they exactly? caching those blocks is great when it works, so need to figure this out and make finer-grained if we can
    if (RelocationFilter && Region) {
      for (const auto& Reloc : Relocations) {
        if (Reloc.Header.Type != CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL && Reloc.Header.Type != CPU::RelocationTypes::RELOC_GUEST_RIP_MOVE) {
          continue;
        }
        uint64_t Target = Reloc.GuestRIP.GuestRIP;
        if (Target >= Region->BeginVA && Target < Region->EndVA) {
          continue;
        }
        // let it through if it's inside the same ELF image? (like bss)
        if (Region->FileInfo.MappedSize && Target >= Region->FileStartVA && Target < Region->FileStartVA + Region->FileInfo.MappedSize) {
          continue;
        }

        auto TargetSection = CTX->SyscallHandler->LookupExecutableFileSection(Thread, Target);
        if (!TargetSection || TargetSection->FileInfo.FileId != Region->FileInfo.FileId) {
          // we don't know where it's pointing, so we don't know how to encode the offset, so we can't cache atm
          return false;
        }
      }
    }

    uint32_t SmallRelocCount = 0;
    uint32_t ThunkRelocCount = 0;
    for (const auto& Reloc : Relocations) {
      if (Reloc.Header.Type == CPU::RelocationTypes::RELOC_NAMED_THUNK_MOVE) {
        ThunkRelocCount++;
      } else {
        SmallRelocCount++;
      }
    }

    const uint32_t EntryPointCount = (uint32_t)CompiledCode.EntryPoints.size();

    const size_t HeaderOffset = 0;
    const size_t HostCodeOffset = HeaderOffset + sizeof(BlobFixedHeader);
    const size_t EntryPointRIPsOffset = HostCodeOffset + CompiledCode.Size;
    const size_t EntryPointHostOffsetsOffset = EntryPointRIPsOffset + EntryPointCount * sizeof(uint64_t);
    const size_t SmallRelocsOffset = EntryPointHostOffsetsOffset + EntryPointCount * sizeof(uint32_t);
    const size_t ThunkRelocsOffset = SmallRelocsOffset + SmallRelocCount * sizeof(BlobSmallRelocation);
    const size_t GuestCodeOffset = ThunkRelocsOffset + ThunkRelocCount * sizeof(BlobThunkRelocation);
    const size_t TotalSize = GuestCodeOffset + GuestCode.size();

    // we'll copy everything into here and pass it to the Writer, then return to caller quickly
    auto BlobRef = fextl::make_shared<fextl::vector<uint8_t>>(TotalSize);
    uint8_t* BlobData = BlobRef->data();

    BlobFixedHeader Header {
      .GuestSize = (uint32_t)GuestCode.size(),
      .HostSize = (uint32_t)CompiledCode.Size,
      .EntryPointCount = EntryPointCount,
      .SmallRelocCount = SmallRelocCount,
      .ThunkRelocCount = ThunkRelocCount,
    };

    memcpy(BlobData + HostCodeOffset, CompiledCode.BlockBegin, CompiledCode.Size);

    // pack and relocate entrypoints
    auto* EntryRIPs = reinterpret_cast<uint64_t*>(BlobData + EntryPointRIPsOffset);
    auto* EntryHostOffsets = reinterpret_cast<uint32_t*>(BlobData + EntryPointHostOffsetsOffset);
    uint32_t EntryIdx = 0;
    for (auto [GuestAddr, HostAddr] : CompiledCode.EntryPoints) {
      EntryRIPs[EntryIdx] = GuestAddr - GuestRIP;
      EntryHostOffsets[EntryIdx] = uint32_t(HostAddr - CompiledCode.BlockBegin);
      EntryIdx++;
    }

    struct SmallAddressSet {
      std::array<uint64_t, 16> Inline {};
      size_t InlineCount {};
      fextl::unordered_set<uint64_t> Overflow;

      void Insert(uint64_t Value) {
        if (InlineCount < Inline.size()) {
          for (size_t i = 0; i < InlineCount; ++i) {
            if (Inline[i] == Value) {
              return;
            }
          }
          Inline[InlineCount++] = Value;
          return;
        }
        if (Overflow.empty()) {
          Overflow.reserve(32);
          for (size_t i = 0; i < InlineCount; ++i) {
            Overflow.insert(Inline[i]);
          }
        }
        Overflow.insert(Value);
      }

      bool Contains(uint64_t Value) const {
        if (Overflow.empty()) {
          for (size_t i = 0; i < InlineCount; ++i) {
            if (Inline[i] == Value) {
              return true;
            }
          }
          return false;
        }
        return Overflow.contains(Value);
      }
    } DataMasksConsumed;

    // pack relocations
    auto* SmallRelocs = reinterpret_cast<BlobSmallRelocation*>(BlobData + SmallRelocsOffset);
    auto* ThunkRelocs = reinterpret_cast<BlobThunkRelocation*>(BlobData + ThunkRelocsOffset);
    uint32_t SmallIdx = 0;
    uint32_t ThunkIdx = 0;
    for (const auto& Reloc : Relocations) {
      switch (Reloc.Header.Type) {
      // it's important to zero-init the element completely so we don't have garbage in unused fields
      // this way, the caches stay deterministic across machines
      case CPU::RelocationTypes::RELOC_NAMED_SYMBOL_LITERAL: {
        BlobSmallRelocation SmallReloc = {};
        SmallReloc.Offset = Reloc.Header.Offset;
        SmallReloc.Type = uint8_t(Reloc.Header.Type);
        SmallReloc.Named.Symbol = uint32_t(Reloc.NamedSymbolLiteral.Symbol);
        SmallRelocs[SmallIdx++] = SmallReloc;
        break;
      }
      case CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL: {
        BlobSmallRelocation SmallReloc = {};
        SmallReloc.Offset = Reloc.Header.Offset;
        SmallReloc.Type = uint8_t(Reloc.Header.Type);
        SmallReloc.RIPLiteral.GuestRIP = Reloc.GuestRIP.GuestRIP - GuestRIP;
        SmallRelocs[SmallIdx++] = SmallReloc;
        break;
      }
      case CPU::RelocationTypes::RELOC_GUEST_RIP_MOVE: {
        BlobSmallRelocation SmallReloc = {};
        SmallReloc.Offset = Reloc.Header.Offset;
        SmallReloc.Type = uint8_t(Reloc.Header.Type);
        SmallReloc.RIPMove.RegisterIndex = Reloc.GuestRIP.RegisterIndex;
        SmallReloc.RIPMove.GuestRIP = Reloc.GuestRIP.GuestRIP - GuestRIP;
        SmallRelocs[SmallIdx++] = SmallReloc;
        break;
      }
      case CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE:
      case CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE:
      case CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_LITERAL:
      case CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_CRC_MOVE: {
        // same data for all, relative vs. not and register vs. literal will depend on type on apply
        BlobSmallRelocation SmallReloc = {};
        SmallReloc.Offset = Reloc.Header.Offset;
        SmallReloc.Type = uint8_t(Reloc.Header.Type);
        SmallReloc.PatchableData.RegisterIndex = Reloc.GuestPatchableData.RegisterIndex;
        SmallReloc.PatchableData.ValueSize = Reloc.GuestPatchableData.ValueSize;
        SmallReloc.PatchableData.SiteOffset = uint32_t(Reloc.GuestPatchableData.SiteAddress - GuestRIP);
        SmallRelocs[SmallIdx++] = SmallReloc;

        // mark the corresponding data mask consumed
        DataMasksConsumed.Insert(Reloc.GuestPatchableData.SiteAddress);

        break;
      }
      case CPU::RelocationTypes::RELOC_NAMED_THUNK_MOVE: {
        BlobThunkRelocation BigReloc = {};
        BigReloc.Offset = Reloc.Header.Offset;
        BigReloc.RegisterIndex = Reloc.NamedThunkMove.RegisterIndex;
        memcpy(BigReloc.SymbolHash, &Reloc.NamedThunkMove.Symbol, sizeof(BigReloc.SymbolHash));
        ThunkRelocs[ThunkIdx++] = BigReloc;
        break;
      }
      }
    }

    struct SmallExtentList {
      std::array<uint32_t, 16> Inline {};
      size_t InlineCount {};
      fextl::vector<uint32_t> Overflow;

      void push_back(uint32_t Val) {
        if (Overflow.empty()) {
          if (InlineCount < Inline.size()) {
            Inline[InlineCount++] = Val;
            return;
          }
          Overflow.reserve(Inline.size() * 2);
          Overflow.insert(Overflow.end(), Inline.begin(), Inline.end());
        }
        Overflow.push_back(Val);
      }

      bool empty() const {
        return size() == 0;
      }

      size_t size() const {
        return Overflow.empty() ? InlineCount : Overflow.size();
      }

      const uint32_t* data() const {
        return Overflow.empty() ? Inline.data() : Overflow.data();
      }

      const uint32_t& operator[](size_t Idx) const {
        return Overflow.empty() ? Inline[Idx] : Overflow[Idx];
      }
    } ExactGuestCodeExtents;
    // The case targets are only right for one table, so the hash needs the displacement that names it. 32-bit code can name it with an
    // immediate, but has no data masks, so all its bytes are in the hash.
    const bool HasSwitch = !DecodedBlockInfo->SwitchTables.empty();
    uint64_t CurStartExtent = 0, CurEndExtent = 0;
    const Frontend::Decoder::DecodedBlocks* LastBlock = nullptr;
    for (auto& SubBlock : DecodedBlockInfo->Blocks) {
      if (SubBlock.BlockStatus != Frontend::Decoder::DecodedBlockStatus::SUCCESS) {
        return false;
      }
      if (!CurStartExtent) {
        CurStartExtent = SubBlock.Entry;
        CurEndExtent = SubBlock.Entry + SubBlock.Size;
      } else {
        LOGMAN_THROW_A_FMT(SubBlock.Entry >= CurEndExtent, "DecodedBlocks not sorted or overlapping?");
        if (SubBlock.Entry == CurEndExtent) {
          CurEndExtent = SubBlock.Entry + SubBlock.Size;
        } else {
          ExactGuestCodeExtents.push_back(CurStartExtent - GuestRIP);
          ExactGuestCodeExtents.push_back(CurEndExtent - CurStartExtent);
          CurStartExtent = SubBlock.Entry;
          CurEndExtent = SubBlock.Entry + SubBlock.Size;
        }
      }
      // split extents according to data masks as well
      for (auto& Mask : SubBlock.DataMasks) {
        const bool CanNameTable = HasSwitch && Mask.Type == Frontend::Decoder::DataMaskType::DISP;
        if (Mask.Type == Frontend::Decoder::DataMaskType::NOP || (!CanNameTable && DataMasksConsumed.Contains(Mask.FieldAddress))) {
          if (Mask.FieldAddress > CurStartExtent) {
            ExactGuestCodeExtents.push_back(CurStartExtent - GuestRIP);
            ExactGuestCodeExtents.push_back(Mask.FieldAddress - CurStartExtent);
          }
          CurStartExtent = Mask.FieldAddress + Mask.ValueSize;
        }
      }
      LastBlock = &SubBlock;
    }
    if (LastBlock && (CurStartExtent != GuestRIP || CurEndExtent != GuestRIP + GuestCode.size())) {
      ExactGuestCodeExtents.push_back(CurStartExtent - GuestRIP);
      ExactGuestCodeExtents.push_back(CurEndExtent - CurStartExtent);
    }

    if (ExactGuestCodeExtents.empty()) {
      ExactGuestCodeExtents.push_back(0);
      ExactGuestCodeExtents.push_back(GuestCode.size());
    }

    const auto& FoldedRanges = DecodedBlockInfo->FoldedRanges;
    const uint64_t ExtentsHash = XXH3_64bits(ExactGuestCodeExtents.data(), ExactGuestCodeExtents.size() * sizeof(uint32_t));
    const uint64_t GuestFootprint = XXH3_64bits_withSeed(FoldedRanges.data(), FoldedRanges.size() * sizeof(FoldedRange), ExtentsHash);

    // Copy only the decoded extents fault-safely into BlobData BEFORE hashing or publishing:
    // a multiblock can branch over bytes it never decoded, and a concurrent mprotect/munmap
    // may revoke read permission while CodeInvalidationMutex is held shared.
    for (uint32_t i = 0; i < ExactGuestCodeExtents.size(); i += 2) {
      const size_t ExtentLen = ExactGuestCodeExtents[i + 1];
      if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(BlobData + GuestCodeOffset + ExactGuestCodeExtents[i],
                                                      GuestCode.data() + ExactGuestCodeExtents[i], ExtentLen) != ExtentLen) [[unlikely]] {
        return false;
      }
    }
    if (ExactGuestCodeExtents.size() == 2 && FoldedRanges.empty()) [[likely]] {
      Header.GuestHash = XXH3_128bits(BlobData + GuestCodeOffset + ExactGuestCodeExtents[0], ExactGuestCodeExtents[1]);
    } else {
      XXH3_state_t HashState;
      XXH3_128bits_reset(&HashState);
      for (uint32_t i = 0; i < ExactGuestCodeExtents.size(); i += 2) {
        XXH3_128bits_update(&HashState, BlobData + GuestCodeOffset + ExactGuestCodeExtents[i], ExactGuestCodeExtents[i + 1]);
      }
      if (!HashFoldedRanges(&HashState, GuestRIP, FoldedRanges)) [[unlikely]] {
        return false;
      }
      Header.GuestHash = XXH3_128bits_digest(&HashState);
    }
    memcpy(BlobData + HeaderOffset, &Header, sizeof(Header));

    const auto RangeInfo = CachedExecRange ? *CachedExecRange : CTX->SyscallHandler->QueryGuestExecutableRange(Thread, GuestRIP);
    if (RangeInfo.Size == 0 || RangeInfo.Base > GuestRIP || RangeInfo.NeedsInlineSMCChecks) {
      return false;
    }
    uint64_t LookupKey =
      MakeLookupKey(Thread, GuestCodeKey, RangeInfo.Writable, GuestRIP == CTX->GetMonoBackPatcherBlock().load(std::memory_order_relaxed));

    // blob done, publish to index as in-memory for now, flush to disk below
    struct IndexEntry NewEntry {nullptr, 0, (uint32_t)TotalSize, Header.GuestSize, Header.GuestHash, BlobRef};
    if (!SetGuestExtents(NewEntry, ExactGuestCodeExtents.data(), ExactGuestCodeExtents.size())) {
      return false;
    }
    NewEntry.FoldedRanges = FoldedRanges;
    {
      auto& Shard = IndexShards[ShardForKey(LookupKey)];
      std::lock_guard Guard(Shard.Lock);
      auto It = FindLocked(Shard, LookupKey);
      if (It == Shard.Map.end()) {
        Shard.Map.emplace(LookupKey, IndexCacheHead {std::move(NewEntry), GuestFootprint, nullptr, DBGenerationEpoch});
      } else {
        IndexEntry* Existing = nullptr;
        if (It->second.MainEntryFootprint == GuestFootprint && XXH128_isEqual(It->second.MainEntry.GuestHash, Header.GuestHash)) {
          Existing = &It->second.MainEntry;
        }
        if (!Existing && It->second.MoreEntries.get()) {
          auto Range = It->second.MoreEntries->equal_range(GuestFootprint);
          for (auto MoreIt = Range.first; MoreIt != Range.second; ++MoreIt) {
            if (XXH128_isEqual(MoreIt->second.GuestHash, Header.GuestHash)) {
              Existing = &MoreIt->second;
              break;
            }
          }
        }
        // could happen if it's seen again while in flight in the store queue
        if (Existing) {
          if (!Existing->DB && !Existing->MemoryBlob && SameBlock(*Existing, NewEntry)) {
            // Revive an unbacked entry left behind after a failed disk store + LRU drop.
            Existing->MemoryBlob = BlobRef;
          } else {
            return true;
          }
        } else {
          if (!It->second.MoreEntries.get()) {
            It->second.MoreEntries = fextl::make_unique<fextl::multimap<uint64_t, struct IndexEntry>>();
          } else if (It->second.MoreEntries->size() >= LOOKUP_KEY_MAX_BUCKET_DEPTH) {
            return false;
          }
          It->second.MoreEntries->insert({GuestFootprint, std::move(NewEntry)});
        }
      }
    }

    // Decoded extents were already copied fault-safely into BlobData + GuestCodeOffset above.

    MesaFOZ::foz_payload_key Key = {};
    {
      struct __attribute__((packed)) {
        XXH128_hash_t GuestHash;
        uint64_t LookupKey;
      } UniqueInput = {Header.GuestHash, LookupKey};
      const XXH128_hash_t UniqueKey = XXH3_128bits(&UniqueInput, sizeof(UniqueInput));
      static constexpr char HexDigits[16] = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'};
      auto EncodeHex64 = [](uint8_t* Dst, uint64_t Val) {
        for (int i = 15; i >= 0; --i) {
          Dst[i] = static_cast<uint8_t>(HexDigits[Val & 0xFU]);
          Val >>= 4;
        }
      };
      EncodeHex64(Key.bytes, UniqueKey.high64);
      EncodeHex64(Key.bytes + 16, UniqueKey.low64);
    }

    static_assert(InlineIndexBlob::INLINE_CAPACITY >= sizeof(IndexExtraBlobHeader) + 8 * sizeof(uint32_t) + 2 * sizeof(FoldedRange));
    InlineIndexBlob IndexBlob;
    const size_t ExtentsBytes = ExactGuestCodeExtents.size() * sizeof(uint32_t);
    const size_t FoldedBytes = FoldedRanges.size() * sizeof(FoldedRange);
    uint8_t* IndexBlobDst = IndexBlob.Allocate(sizeof(IndexExtraBlobHeader) + ExtentsBytes + FoldedBytes);

    IndexExtraBlobHeader IndexBlobHeader {Header.GuestHash, GuestFootprint, Header.GuestSize, (uint32_t)ExactGuestCodeExtents.size(),
                                          (uint32_t)FoldedRanges.size()};
    memcpy(IndexBlobDst, &IndexBlobHeader, sizeof(IndexExtraBlobHeader));
    memcpy(IndexBlobDst + sizeof(IndexExtraBlobHeader), ExactGuestCodeExtents.data(), ExtentsBytes);
    if (FoldedBytes != 0) {
      memcpy(IndexBlobDst + sizeof(IndexExtraBlobHeader) + ExtentsBytes, FoldedRanges.data(), FoldedBytes);
    }

    // Coalesce pending stores into bounded STORE_BATCH_SIZE batches on the Writer; keep at most one
    // CacheStoreWorkItem queued and wake its debounce wait immediately once STORE_BATCH_SIZE is reached.
    bool QueueWork = false;
    bool WakeWriter = false;
    {
      std::lock_guard Guard(PendingStoresLock);
      const size_t StoreBytes = BlobRef->size();
      PendingStores.push_back({Key, LookupKey, std::move(BlobRef), std::move(IndexBlob)});
      PendingWorkBytes += StoreBytes;
      if (QueuedStoreItems == 0) {
        QueuedStoreItems = 1;
        QueueWork = true;
      }
      if (PendingWorkBytes >= STORE_BATCH_SIZE) {
        WakeWriter = true;
      }
    }
    if (QueueWork) {
      Writer->QueueWork(fextl::make_unique<CacheStoreWorkItem>(this, Writer.get()));
    }
    if (WakeWriter) {
      StoreDebounceEvent.Set();
    }
    return true;
  }
} // namespace DiskCache

} // namespace FEXCore
