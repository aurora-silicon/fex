// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <mutex>
#include <filesystem>
#include <optional>
#include <string_view>

#include <FEXCore/Core/Context.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SourcecodeResolver.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/WinRuntimeHelpers.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>
#include "Common/Config.h"

#include <fcntl.h>
#include <io.h>
#include <winternl.h>
#include <xxhash.h>

#include "Handle.h"
#include "Module.h"
#include "Priv.h"
#include "ImageTracker.h"

namespace FEX::Windows {
static fextl::string ToLower(std::string_view String) {
  fextl::string Res;
  Res.resize(String.size());
  for (size_t i = 0; i < String.size(); ++i) {
    Res[i] = static_cast<char>(FEXCore::WinRuntime::AsciiToLower(static_cast<unsigned char>(String[i])));
  }
  return Res;
}

FEXCore::CodeMapFileId ComputeCodeMapId(std::string_view FileName, uint32_t TimeDateStamp, uint32_t SizeOfImage) {
  const uint64_t MetaMix = (static_cast<uint64_t>(SizeOfImage) << 32) | TimeDateStamp;
  if (FileName.size() <= 256) {
    std::array<char, 256> StackBuf;
    for (size_t i = 0; i < FileName.size(); ++i) {
      StackBuf[i] = static_cast<char>(FEXCore::WinRuntime::AsciiToLower(static_cast<unsigned char>(FileName[i])));
    }
    return XXH3_64bits(StackBuf.data(), FileName.size()) ^ MetaMix;
  }
  const auto Norm {ToLower(FileName)};
  return XXH3_64bits(Norm.data(), Norm.size()) ^ MetaMix;
}

static void LoadImageVolatileMetadata(fextl::set<uint64_t>& VolatileInstructions, FEXCore::IntervalList<uint64_t>& VolatileValidRanges,
                                      HMODULE Module, ArchImageNtHeaders* Nt, uint64_t Address, uint64_t EndAddress) {
  ULONG Size = 0;

  const auto* LoadConfig =
    reinterpret_cast<ArchImageLoadConfigDirectory*>(RtlImageDirectoryEntryToData(Module, true, IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG, &Size));
  if (!LoadConfig || Size < sizeof(uint32_t) ||
      !FEXCore::WinRuntime::IsLoadConfigFieldPresent(Size, LoadConfig->Size, offsetof(ArchImageLoadConfigDirectory, VolatileMetadataPointer),
                                                     sizeof(LoadConfig->VolatileMetadataPointer))) {
    return;
  }

  if (!FEXCore::WinRuntime::IsAddressRangeWithinImage(Address, EndAddress, LoadConfig->VolatileMetadataPointer,
                                                      sizeof(IMAGE_VOLATILE_METADATA))) {
    return;
  }

  const uint64_t ImageSize = EndAddress - Address;
  const auto* VolatileMetadata = reinterpret_cast<IMAGE_VOLATILE_METADATA*>(LoadConfig->VolatileMetadataPointer);
  if (!VolatileMetadata ||
      !FEXCore::WinRuntime::IsRvaRangeWithinImage(ImageSize, VolatileMetadata->VolatileAccessTable,
                                                  VolatileMetadata->VolatileAccessTableSize) ||
      !FEXCore::WinRuntime::IsRvaRangeWithinImage(ImageSize, VolatileMetadata->VolatileInfoRangeTable,
                                                  VolatileMetadata->VolatileInfoRangeTableSize)) {
    return;
  }

  const auto* VolatileAccessTableBegin = reinterpret_cast<IMAGE_VOLATILE_RVA_METADATA*>(Address + VolatileMetadata->VolatileAccessTable);
  const auto* VolatileAccessTableEnd =
    VolatileAccessTableBegin + (VolatileMetadata->VolatileAccessTableSize / sizeof(IMAGE_VOLATILE_RVA_METADATA));
  for (auto It = VolatileAccessTableBegin; It != VolatileAccessTableEnd; It++) {
    if (It->Rva < ImageSize) {
      VolatileInstructions.emplace(Address + It->Rva);
    }
  }

  const auto* VolatileInfoRangeTableBegin = reinterpret_cast<IMAGE_VOLATILE_RANGE_METADATA*>(Address + VolatileMetadata->VolatileInfoRangeTable);
  const auto* VolatileInfoRangeTableEnd =
    VolatileInfoRangeTableBegin + (VolatileMetadata->VolatileInfoRangeTableSize / sizeof(IMAGE_VOLATILE_RANGE_METADATA));
  for (auto It = VolatileInfoRangeTableBegin; It != VolatileInfoRangeTableEnd; It++) {
    if (It->Size != 0 && FEXCore::WinRuntime::IsRvaRangeWithinImage(ImageSize, It->Rva, It->Size)) {
      VolatileValidRanges.Insert({Address + It->Rva, Address + It->Rva + It->Size});
    }
  }
}

static fextl::robin_map<uint32_t, FEXCore::GuestRelocationType> LoadImageRelocations(ArchImageNtHeaders* Nt, uint64_t Address) {
  const auto Module = reinterpret_cast<HMODULE>(Address);
  ULONG Size = 0;

  const auto RelocationBlocksBegin =
    reinterpret_cast<uint64_t>(RtlImageDirectoryEntryToData(Module, true, IMAGE_DIRECTORY_ENTRY_BASERELOC, &Size));
  if (!RelocationBlocksBegin || Size < sizeof(IMAGE_BASE_RELOCATION)) {
    return {};
  }

  size_t TotalEntries = 0;
  for (uint64_t Offset = 0; Offset + sizeof(IMAGE_BASE_RELOCATION) <= Size;) {
    const auto* Block = reinterpret_cast<const IMAGE_BASE_RELOCATION*>(RelocationBlocksBegin + Offset);
    uint32_t EntryCount = 0;
    uint64_t NextOffset = 0;
    if (!FEXCore::WinRuntime::ParseRelocationBlockHeader(Offset, Size, Block->SizeOfBlock, EntryCount, NextOffset)) {
      break;
    }
    TotalEntries += EntryCount;
    Offset = NextOffset;
  }

  fextl::robin_map<uint32_t, FEXCore::GuestRelocationType> Result;
  Result.reserve(TotalEntries);
  uint64_t Offset = 0;
  while (Offset + sizeof(IMAGE_BASE_RELOCATION) <= Size) {
    const auto* Block = reinterpret_cast<const IMAGE_BASE_RELOCATION*>(RelocationBlocksBegin + Offset);
    uint32_t EntryCount = 0;
    uint64_t NextOffset = 0;
    if (!FEXCore::WinRuntime::ParseRelocationBlockHeader(Offset, Size, Block->SizeOfBlock, EntryCount, NextOffset)) {
      break;
    }

    const auto* Entries = reinterpret_cast<const uint16_t*>(RelocationBlocksBegin + Offset + sizeof(IMAGE_BASE_RELOCATION));
    for (uint32_t i = 0; i < EntryCount; ++i) {
      const uint16_t PackedRelocation = Entries[i];
      const uint32_t RelocatedRVA = Block->VirtualAddress + (PackedRelocation & 0xfff);
      const uint8_t Type = PackedRelocation >> 12;

      switch (Type) {
      case IMAGE_REL_BASED_ABSOLUTE: break;
      case IMAGE_REL_BASED_HIGHLOW: Result[RelocatedRVA] = FEXCore::GuestRelocationType::Rel32; break;
      case IMAGE_REL_BASED_DIR64: Result[RelocatedRVA] = FEXCore::GuestRelocationType::Rel64; break;
      default: ERROR_AND_DIE_FMT("Unhandled relocation");
      }
    }

    Offset = NextOffset;
  }

  return Result;
}

ImageTracker::ImageTracker(FEXCore::Context::Context& CTX, bool IsGeneratingCache)
  : CTX {CTX}
  , ExtendedMetaData {FEX::VolatileMetadata::ParseExtendedVolatileMetadata(ExtendedVolatileMetadataConfig())}
  , IsGeneratingCache {IsGeneratingCache} {}

ImageTracker::MappedImageInfo::MappedImageInfo(std::string_view Path, uint64_t Address, ArchImageNtHeaders* Nt,
                                               fextl::robin_map<uint32_t, FEXCore::GuestRelocationType> Relocations)
  : Info {.FileId = ComputeCodeMapId(BaseName(Path), Nt->FileHeader.TimeDateStamp, Nt->OptionalHeader.SizeOfImage),
          .Filename = ToLower(Path), // Normalize path case as Windows paths are case-insensitive
          .Relocations = std::move(Relocations)}
  , SectionInfo {.FileInfo = Info, .FileStartVA = Address, .BeginVA = Address, .EndVA = Address + Nt->OptionalHeader.SizeOfImage} {}

void ImageTracker::UpdateMappedBoundsLocked() {
  if (MappedImages.empty()) {
    MinBeginVA.store(std::numeric_limits<uint64_t>::max(), std::memory_order_relaxed);
    MaxEndVA.store(0, std::memory_order_relaxed);
    return;
  }

  uint64_t MaxEnd = 0;
  for (const auto& Entry : MappedImages) {
    MaxEnd = std::max(MaxEnd, Entry.EndVA);
  }
  MinBeginVA.store(MappedImages.front().BeginVA, std::memory_order_relaxed);
  MaxEndVA.store(MaxEnd, std::memory_order_relaxed);
}

void ImageTracker::PopulateHotCacheLocked(const MappedImageEntry& Entry, uint64_t CurGen) {
  for (const auto& Slot : HotCache) {
    if (Slot.Gen.load(std::memory_order_relaxed) == CurGen && Slot.BeginVA.load(std::memory_order_relaxed) == Entry.BeginVA) {
      return;
    }
  }

  auto& Slot = HotCache[NextHotSlot.fetch_add(1, std::memory_order_relaxed) & (HotCacheSize - 1)];
  uint64_t Seq = Slot.Seq.load(std::memory_order_relaxed);
  if ((Seq & 1ULL) != 0 || !Slot.Seq.compare_exchange_strong(Seq, Seq + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
    return;
  }

  Slot.Gen.store(CurGen, std::memory_order_relaxed);
  Slot.BeginVA.store(Entry.BeginVA, std::memory_order_relaxed);
  Slot.EndVA.store(Entry.EndVA, std::memory_order_relaxed);
  Slot.FileStartVA.store(Entry.Info->SectionInfo.FileStartVA, std::memory_order_relaxed);
  Slot.FileInfo.store(&Entry.Info->Info, std::memory_order_relaxed);
  Slot.Seq.store(Seq + 2, std::memory_order_release);
}

std::optional<FEXCore::ExecutableFileSectionInfo> ImageTracker::HandleImageMap(std::string_view Path, uint64_t Address, bool MainImage) {
  std::scoped_lock Lock(CTX.GetCodeInvalidationMutex());
  const std::string_view ModuleName {BaseName(Path)};
  const auto Module = reinterpret_cast<HMODULE>(Address);
  auto* Nt = reinterpret_cast<ArchImageNtHeaders*>(RtlImageNtHeader(Module));
  if (!Nt) {
    LogMan::Msg::EFmt("Ignoring image map without valid PE headers: {} ({:X})", ModuleName, Address);
    return std::nullopt;
  }
  MappedImageInfo* ImageInfo = nullptr;
  {
    auto Relocations = [&]() {
      if (IsGeneratingCache) {
        return LoadImageRelocations(Nt, Address);
      }
      return fextl::robin_map<uint32_t, FEXCore::GuestRelocationType> {};
    }();
    std::unique_lock Lk {ImagesLock};
    auto It = std::lower_bound(MappedImages.begin(), MappedImages.end(), Address,
                               [](const MappedImageEntry& Entry, uint64_t Addr) { return Entry.BeginVA < Addr; });
    if (It != MappedImages.end() && It->BeginVA == Address) {
      return It->Info->SectionInfo;
    }

    auto NewInfo = fextl::make_unique<MappedImageInfo>(Path, Address, Nt, std::move(Relocations));
    ImageInfo = NewInfo.get();

    const uint64_t CurGen = MapGen.load(std::memory_order_relaxed);
    MapGen.store(CurGen + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);

    MappedImages.insert(It, MappedImageEntry {.BeginVA = Address, .EndVA = ImageInfo->SectionInfo.EndVA, .Info = std::move(NewInfo)});
    UpdateMappedBoundsLocked();

    MapGen.store(CurGen + 2, std::memory_order_release);
  }

  auto ID = FEXCore::CodeMap::GetBaseFilename(ImageInfo->Info, false);
  LogMan::Msg::DFmt("Load module {} ({}): {:X}", ModuleName, ID, Address);

  if (FEXCore::Config::Get_ENABLECODECACHINGWIP() && !IsGeneratingCache) {
    if (MainImage) {
      LARGE_INTEGER Time;
      NtQuerySystemTime(&Time);
      const auto CodeMapDir = fmt::format("{}codemap\\new\\", FEX::Config::GetCacheDirectory());
      std::error_code ec;
      if (!std::filesystem::exists(CodeMapDir, ec)) {
        std::filesystem::create_directories(CodeMapDir, ec);
      }
      if (!ec) {
        ActiveCodeMapPath = fmt::format("{}{}.{}.bin", CodeMapDir, ID, Time.QuadPart);

        auto Writer = fextl::make_unique<FEXCore::CodeMapWriter>(*this, false);
#ifdef _M_ARM64EC
        Writer->AppendSetMainExecutable(ImageInfo->Info, true);
#else
        Writer->AppendSetMainExecutable(ImageInfo->Info, false);
#endif
        CTX.SetCodeMapWriter(std::move(Writer));
      }
    }
    if (!ActiveCodeMapPath.empty()) {
      LoadAOTImages(*ImageInfo);
    }

    if (!AOTImages.empty()) {
      auto AOTImage = AOTImages.find(ID);
      if (AOTImage != AOTImages.end() && AOTImage->second.CacheFile) {
        CTX.GetCodeCache().EnableLoadedSection(nullptr, *AOTImage->second.CacheFile, ImageInfo->SectionInfo);
      }
    }
  }


  if (!CTX.IsHardwareTSOSupported() && FEXCore::Config::Get_VOLATILEMETADATA()) {
    uint64_t EndAddress = Address + Nt->OptionalHeader.SizeOfImage;
    fextl::set<uint64_t> VolatileInstructions {};
    FEXCore::IntervalList<uint64_t> VolatileValidRanges {};
    LoadImageVolatileMetadata(VolatileInstructions, VolatileValidRanges, Module, Nt, Address, EndAddress);
    if (!ExtendedMetaData.empty()) {
      if (auto It = ExtendedMetaData.find(ID); It != ExtendedMetaData.end()) {
        FEX::VolatileMetadata::ApplyFEXExtendedVolatileMetadata(It->second, VolatileInstructions, VolatileValidRanges, Address, EndAddress);
      }
      if (auto It = ExtendedMetaData.find(fextl::string {ModuleName}); It != ExtendedMetaData.end()) {
        FEX::VolatileMetadata::ApplyFEXExtendedVolatileMetadata(It->second, VolatileInstructions, VolatileValidRanges, Address, EndAddress);
      }
    }

    if (!VolatileInstructions.empty() || !VolatileValidRanges.Empty()) {
      LogMan::Msg::DFmt("Loaded volatile metadata for {:X}: {} entries", Address, VolatileInstructions.size());
      HasForceTSOInfo.store(true, std::memory_order_release);
      CTX.AddForceTSOInformation(VolatileValidRanges, std::move(VolatileInstructions));
    }
  }

  return ImageInfo->SectionInfo;
}

void ImageTracker::HandleImageUnmap(uint64_t Address, uint64_t Size) {
  const uint64_t UnmapEnd = FEXCore::WinRuntime::ComputeUnmapEnd(Address, Size);

  // Lock-free fast-reject for non-PE unmaps outside [MinBeginVA, MaxEndVA).
  const uint64_t Gen1 = MapGen.load(std::memory_order_acquire);
  if ((Gen1 & 1ULL) == 0) [[likely]] {
    const uint64_t MinVA = MinBeginVA.load(std::memory_order_relaxed);
    const uint64_t MaxVA = MaxEndVA.load(std::memory_order_relaxed);
    const bool Disjoint = (MinVA >= MaxVA) || (Address >= MaxVA) || (UnmapEnd <= MinVA);
    if (Disjoint) {
      std::atomic_thread_fence(std::memory_order_acquire);
      if (MapGen.load(std::memory_order_relaxed) == Gen1 && (CTX.IsHardwareTSOSupported() || !HasForceTSOInfo.load(std::memory_order_acquire))) {
        return;
      }
    }
  }

  const auto HasOverlapLocked = [&]() {
    if (MappedImages.empty()) {
      return false;
    }
    auto It = std::upper_bound(MappedImages.begin(), MappedImages.end(), Address,
                               [](uint64_t Addr, const MappedImageEntry& Entry) { return Addr < Entry.BeginVA; });
    if (It != MappedImages.begin()) {
      --It;
    }
    for (; It != MappedImages.end() && It->BeginVA < UnmapEnd; ++It) {
      if (It->EndVA > Address) {
        return true;
      }
    }
    return false;
  };

  {
    std::shared_lock Lk {ImagesLock};
    if (!HasOverlapLocked() && (CTX.IsHardwareTSOSupported() || !HasForceTSOInfo.load(std::memory_order_acquire))) {
      return;
    }
  }
  std::scoped_lock Lock(CTX.GetCodeInvalidationMutex());
  if (!CTX.IsHardwareTSOSupported() && HasForceTSOInfo.load(std::memory_order_acquire)) {
    CTX.RemoveForceTSOInformation(Address, Size);
  }

  std::unique_lock Lk {ImagesLock};
  if (MappedImages.empty()) {
    return;
  }
  auto First = std::upper_bound(MappedImages.begin(), MappedImages.end(), Address,
                                [](uint64_t Addr, const MappedImageEntry& Entry) { return Addr < Entry.BeginVA; });
  if (First != MappedImages.begin()) {
    --First;
  }
  auto Last =
    std::lower_bound(First, MappedImages.end(), UnmapEnd, [](const MappedImageEntry& Entry, uint64_t Addr) { return Entry.BeginVA < Addr; });
  const bool AnyOverlapping = std::any_of(First, Last, [Address](const MappedImageEntry& Entry) { return Entry.EndVA > Address; });
  if (AnyOverlapping) {
    const uint64_t CurGen = MapGen.load(std::memory_order_relaxed);
    MapGen.store(CurGen + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);

    for (auto& Slot : HotCache) {
      Slot.FileInfo.store(nullptr, std::memory_order_relaxed);
      Slot.Gen.store(0, std::memory_order_relaxed);
    }
    auto NewEnd = std::remove_if(First, Last, [Address](const MappedImageEntry& Entry) { return Entry.EndVA > Address; });
    MappedImages.erase(NewEnd, Last);
    UpdateMappedBoundsLocked();

    MapGen.store(CurGen + 2, std::memory_order_release);
  }
}

std::optional<FEXCore::ExecutableFileSectionInfo> ImageTracker::LookupExecutableFileSection(uint64_t Address) {
  // Lock-free seqlock + hot-module cache fast path: eliminates SRWLOCK traffic and binary search
  // for hot PE modules as well as anonymous/JIT code outside [MinBeginVA, MaxEndVA).
  const uint64_t Gen1 = MapGen.load(std::memory_order_acquire);
  if ((Gen1 & 1ULL) == 0) [[likely]] {
    if (Gen1 == 0) {
      return {};
    }

    for (const auto& Slot : HotCache) {
      const uint64_t Seq1 = Slot.Seq.load(std::memory_order_acquire);
      if ((Seq1 & 1ULL) != 0) {
        continue;
      }
      if (Slot.Gen.load(std::memory_order_relaxed) != Gen1) {
        continue;
      }
      const uint64_t BeginVA = Slot.BeginVA.load(std::memory_order_relaxed);
      const uint64_t EndVA = Slot.EndVA.load(std::memory_order_relaxed);
      if (Address < BeginVA || Address >= EndVA) {
        continue;
      }
      const uint64_t FileStartVA = Slot.FileStartVA.load(std::memory_order_relaxed);
      const auto* FileInfo = Slot.FileInfo.load(std::memory_order_relaxed);
      std::atomic_thread_fence(std::memory_order_acquire);
      if (FileInfo != nullptr && Slot.Seq.load(std::memory_order_relaxed) == Seq1 && MapGen.load(std::memory_order_relaxed) == Gen1) {
        return FEXCore::ExecutableFileSectionInfo {*FileInfo, FileStartVA, BeginVA, EndVA};
      }
      break;
    }

    const uint64_t MinVA = MinBeginVA.load(std::memory_order_relaxed);
    const uint64_t MaxVA = MaxEndVA.load(std::memory_order_relaxed);
    if (MinVA >= MaxVA || Address < MinVA || Address >= MaxVA) {
      std::atomic_thread_fence(std::memory_order_acquire);
      if (MapGen.load(std::memory_order_relaxed) == Gen1) {
        return {};
      }
    }
  }

  std::shared_lock Lk {ImagesLock};
  auto It = std::upper_bound(MappedImages.begin(), MappedImages.end(), Address,
                             [](uint64_t Addr, const MappedImageEntry& Entry) { return Addr < Entry.BeginVA; });
  if (It == MappedImages.begin()) {
    return {};
  }
  const auto& Entry = *std::prev(It);
  if (Entry.EndVA <= Address) {
    return {};
  }
  PopulateHotCacheLocked(Entry, MapGen.load(std::memory_order_relaxed));
  return Entry.Info->SectionInfo;
}

int ImageTracker::OpenCodeMapFile() {
  if (ActiveCodeMapPath.empty()) {
    return -1;
  }
  return _sopen(ActiveCodeMapPath.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_APPEND, _SH_DENYRW, 0644);
}

void ImageTracker::LoadAOTImages(MappedImageInfo& ImageInfo) {
  // Don't attempt cache loading for FEXOfflineCompiler itself
  static bool IsFOC32 = ImageInfo.Info.Filename.ends_with("fexofflinecompiler32.exe");
  static bool IsFOC64 = ImageInfo.Info.Filename.ends_with("fexofflinecompiler64.exe");
  if (IsFOC32 || IsFOC64) {
    return;
  }

  auto ID = FEXCore::CodeMap::GetBaseFilename(ImageInfo.Info, false);
  const uint64_t CodeCacheConfigId = 0; // TODO
  const auto AnsiPath = fmt::format("\\??\\{}cache\\{}-{:016x}", FEX::Config::GetCacheDirectory(), ID, CodeCacheConfigId);

  IO_STATUS_BLOCK IOSB;
  ScopedUnicodeString CurrentFileName(AnsiPath.c_str());

  OBJECT_ATTRIBUTES FileAttr;
  InitializeObjectAttributes(&FileAttr, &*CurrentFileName, OBJ_CASE_INSENSITIVE, nullptr, nullptr);

  ScopedHandle FileHandle;
  if (NT_SUCCESS(NtOpenFile(&*FileHandle, GENERIC_READ | SYNCHRONIZE, &FileAttr, &IOSB, FILE_SHARE_READ, FILE_SYNCHRONOUS_IO_NONALERT))) {
    ScopedHandle SectionHandle;
    if (NT_SUCCESS(NtCreateSection(&*SectionHandle, SECTION_MAP_EXECUTE | SECTION_MAP_READ, nullptr, nullptr, PAGE_EXECUTE_READ, SEC_COMMIT,
                                   *FileHandle))) {
      void* LoadAddress = nullptr;
      SIZE_T MappedSize = 0;
      // TODO: Consider NtMapViewOfSectionEx with MEM_EXTENDED_PARAMETER_EC_CODE;
      //       instead, we're eagerly copying all cache data to a dedicated buffer currently
      // MEM_EXTENDED_PARAMETER ECParam {};
      // ECParam.Type = MemExtendedParameterAttributeFlags;
      // ECParam.ULong64 = MEM_EXTENDED_PARAMETER_EC_CODE;
      if (NT_SUCCESS(NtMapViewOfSection(*SectionHandle, NtCurrentProcess(), &LoadAddress, 0, 0, nullptr, &MappedSize, ViewUnmap,
                                        MEM_RESERVE | MEM_TOP_DOWN, PAGE_EXECUTE_READ))) {

        auto CacheSpan = std::span {static_cast<std::byte*>(LoadAddress), MappedSize};
        auto MappedCache = CTX.GetCodeCache().LoadCache(CacheSpan, ImageInfo.Info, ImageInfo.SectionInfo.FileStartVA);
        if (MappedCache) {
          CTX.GetCodeCache().RegisterMappedCodeBuffer(*MappedCache);
          AOTImages[ID] = {.CacheFile = std::move(MappedCache)};
          LogMan::Msg::IFmt("Loaded cache: {}", ID);
        } else {
          NtUnmapViewOfSection(NtCurrentProcess(), LoadAddress);
          LogMan::Msg::EFmt("Failed to load cache: {}", ID);
        }
      }
    }
  }
}
} // namespace FEX::Windows
