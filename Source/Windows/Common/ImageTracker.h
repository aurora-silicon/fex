// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>
#include <map>
#include <optional>
#include <shared_mutex>
#include <string_view>

#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/vector.h>

#include "Common/VolatileMetadata.h"
#include "Module.h"
#include "SharedMutex.h"

namespace FEXCore::Core {
struct InternalThreadState;
}

namespace FEXCore::Context {
class Context;
}

namespace FEX::Windows {
#ifdef ARCHITECTURE_arm64ec
using ArchImageNtHeaders = IMAGE_NT_HEADERS64;
using ArchImageLoadConfigDirectory = _IMAGE_LOAD_CONFIG_DIRECTORY64;
#else
using ArchImageNtHeaders = IMAGE_NT_HEADERS32;
using ArchImageLoadConfigDirectory = _IMAGE_LOAD_CONFIG_DIRECTORY32;
#endif

FEXCore::CodeMapFileId ComputeCodeMapId(std::string_view FileName, uint32_t TimeDateStamp, uint32_t SizeOfImage);

/**
 * @brief Tracks mapped PE code images and handles their volatile metadata
 */
class ImageTracker : public FEXCore::CodeMapOpener {
public:
  ImageTracker(FEXCore::Context::Context& CTX, bool IsGeneratingCache);
  std::optional<FEXCore::ExecutableFileSectionInfo> HandleImageMap(std::string_view Path, uint64_t Address, bool MainImage);
  void HandleImageUnmap(uint64_t Address, uint64_t Size);

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(uint64_t Address);

  int OpenCodeMapFile() override;

private:
  struct MappedImageInfo {
    FEXCore::ExecutableFileInfo Info;
    FEXCore::ExecutableFileSectionInfo SectionInfo;

    MappedImageInfo(std::string_view Path, uint64_t Address, ArchImageNtHeaders* Nt,
                    fextl::robin_map<uint32_t, FEXCore::GuestRelocationType> Relocations);
  };

  struct MappedImageEntry {
    uint64_t BeginVA;
    uint64_t EndVA;
    fextl::unique_ptr<MappedImageInfo> Info;
  };

  struct AOTImageInfo {
    fextl::unique_ptr<FEXCore::MappedCodeCacheFile> CacheFile;
  };

  struct alignas(64) HotCacheSlot {
    std::atomic<uint64_t> Seq {0};
    std::atomic<uint64_t> Gen {0};
    std::atomic<uint64_t> BeginVA {0};
    std::atomic<uint64_t> EndVA {0};
    std::atomic<uint64_t> FileStartVA {0};
    std::atomic<const FEXCore::ExecutableFileInfo*> FileInfo {nullptr};
  };

  static constexpr size_t HotCacheSize = 4;

  void LoadAOTImages(MappedImageInfo& Info);
  void UpdateMappedBoundsLocked();
  void PopulateHotCacheLocked(const MappedImageEntry& Entry, uint64_t CurGen);

  FEXCore::Context::Context& CTX;

  FEX_CONFIG_OPT(ExtendedVolatileMetadataConfig, EXTENDEDVOLATILEMETADATA);
  fextl::unordered_map<fextl::string, FEX::VolatileMetadata::ExtendedVolatileMetadata> ExtendedMetaData;

  SharedMutex ImagesLock;
  // Seqlock generation counter for lock-free LookupExecutableFileSection / HandleImageUnmap fast paths:
  // even = stable, odd = map/unmap mutation in progress under exclusive ImagesLock.
  std::atomic<uint64_t> MapGen {0};
  std::atomic<uint64_t> MinBeginVA {std::numeric_limits<uint64_t>::max()};
  std::atomic<uint64_t> MaxEndVA {0};
  std::array<HotCacheSlot, HotCacheSize> HotCache {};
  std::atomic<uint32_t> NextHotSlot {0};

  // Sorted strictly ascending by BeginVA; Info is heap-stable so ExecutableFileSectionInfo::FileInfo references remain valid.
  fextl::vector<MappedImageEntry> MappedImages;
  std::map<fextl::string, AOTImageInfo> AOTImages;
  std::atomic<bool> HasForceTSOInfo {false};

  std::string ActiveCodeMapPath;
  bool IsGeneratingCache;
};

} // namespace FEX::Windows
