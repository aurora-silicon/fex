// SPDX-License-Identifier: MIT
#include "Utils/crc32.h"
#include "FEXCore/Utils/LogManager.h"
#include "FEXCore/Utils/MathUtils.h"
#include "FEXCore/Utils/TypeDefines.h"
#include "FEXCore/fextl/memory.h"
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/Utils/SpinWaitLock.h>

#include <Interface/Context/Context.h>
#include <Interface/Core/ArchHelpers/Arm64Emitter.h>
#include <Interface/Core/Dispatcher/Dispatcher.h>
#include <Interface/Core/JIT/DebugData.h>
#include <Interface/Core/JIT/Relocations.h>
#include <Interface/Core/LookupCache.h>
#include <Interface/Core/OpcodeDispatcher.h>
#include <Interface/IR/PassManager.h>

#include <FEXCore/Core/Thunks.h>
#include <FEXCore/HLE/SourcecodeResolver.h>
#include <FEXCore/HLE/SyscallHandler.h>

#include <FEXHeaderUtils/Filesystem.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <git_version.h>
#include <limits>
#include <optional>

#include <span>
#include <xxhash.h>

#include <FEXCore/Utils/AllocatorHooks.h>

#include <fstream>

namespace FEXCore {

#if __clang_major__ < 16
ExecutableFileInfo::ExecutableFileInfo(fextl::unique_ptr<HLE::SourcecodeMap> Map, uint64_t FileId, fextl::string Filename)
  : SourcecodeMap(std::move(Map))
  , FileId(FileId)
  , Filename(Filename) {}
#endif
ExecutableFileInfo::~ExecutableFileInfo() = default;

namespace {
size_t GetEffectiveCodeCacheHostPageSize(size_t OverrideHostPageSize = 0) {
  size_t PageSize = OverrideHostPageSize;
  if (PageSize == 0) {
#ifndef _WIN32
    PageSize = FEXCore::Allocator::GetHostPageSize();
#else
    PageSize = FEXCore::Utils::FEX_PAGE_SIZE;
#endif
  }
  if (PageSize < FEXCore::Utils::FEX_PAGE_SIZE || !std::has_single_bit(PageSize)) {
    return FEXCore::Utils::FEX_PAGE_SIZE;
  }
  return PageSize;
}

size_t GetCodeRelocationWriteSize(FEXCore::CPU::RelocationTypes Type) {
  switch (Type) {
  case FEXCore::CPU::RelocationTypes::RELOC_NAMED_SYMBOL_LITERAL:
  case FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL: return sizeof(uint64_t);
  case FEXCore::CPU::RelocationTypes::RELOC_NAMED_THUNK_MOVE:
  case FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_MOVE: return 16;
  default: return 0;
  }
}
const MappedCodeCacheFile* FindMappedCodeBufferEntry(const fextl::vector<const MappedCodeCacheFile*>& Buffers, uintptr_t Address) {
  const size_t Count = Buffers.size();
  if (Count <= 4) {
    for (const auto* Entry : Buffers) {
      const auto Start = reinterpret_cast<uintptr_t>(Entry->CodeBuffer.data());
      if (Address - Start < Entry->CodeBuffer.size_bytes()) {
        return Entry;
      }
    }
    return nullptr;
  }
  auto It = std::upper_bound(Buffers.begin(), Buffers.end(), Address, [](uintptr_t Addr, const MappedCodeCacheFile* Entry) {
    return Addr < reinterpret_cast<uintptr_t>(Entry->CodeBuffer.data());
  });
  if (It == Buffers.begin()) {
    return nullptr;
  }
  const auto* Entry = *std::prev(It);
  const auto Start = reinterpret_cast<uintptr_t>(Entry->CodeBuffer.data());
  return (Address - Start < Entry->CodeBuffer.size_bytes()) ? Entry : nullptr;
}
} // namespace

MappedCodeCacheFile::~MappedCodeCacheFile() {
  if (CacheManager) {
    CacheManager->UnregisterMappedCodeBuffer(*this);
  }

#ifndef _WIN32
  if (!CodeBuffer.empty()) {
    const size_t HostPageSize = GetEffectiveCodeCacheHostPageSize();
    FEXCore::Allocator::munmap(CodeBuffer.data(), AlignUp(CodeBuffer.size_bytes(), HostPageSize));
  }
#elif defined(_M_ARM64EC)
  if (!CodeBuffer.empty()) {
    FEXCore::Allocator::VirtualFree(CodeBuffer.data(), CodeBuffer.size_bytes());
  }
#endif
}

void AbstractCodeCache::RegisterMappedCodeBuffer(MappedCodeCacheFile& Code) {
  const auto Key = std::pair {reinterpret_cast<uintptr_t>(Code.CodeBuffer.data()), Code.CodeBuffer.size_bytes()};
  auto Pos = std::lower_bound(
    MappedCodeBuffers.begin(), MappedCodeBuffers.end(), Key, [](const MappedCodeCacheFile* Entry, std::pair<uintptr_t, size_t> Target) {
      return std::pair {reinterpret_cast<uintptr_t>(Entry->CodeBuffer.data()), Entry->CodeBuffer.size_bytes()} < Target;
    });
  MappedCodeBuffers.insert(Pos, &Code);
  // Unregister on destruction of Code
  Code.CacheManager = this;
}

void AbstractCodeCache::UnregisterMappedCodeBuffer(MappedCodeCacheFile& Code) {
  std::erase(MappedCodeBuffers, &Code);
}

bool AbstractCodeCache::IsAddressInMappedCodeBuffer(uintptr_t Address) const {
  return FindMappedCodeBufferBase(Address) != 0;
}

uintptr_t AbstractCodeCache::FindMappedCodeBufferBase(uintptr_t Address) const {
  if (const auto* Entry = FindMappedCodeBufferEntry(MappedCodeBuffers, Address)) {
    return reinterpret_cast<uintptr_t>(Entry->CodeBuffer.data());
  }
  return 0;
}

uintptr_t AbstractCodeCache::FindBlockHeaderInMappedCodeBuffer(uintptr_t Address) const {
  if (const auto* Entry = FindMappedCodeBufferEntry(MappedCodeBuffers, Address)) {
    return Entry->FindBlockStart(Address);
  }
  return 0;
}

fextl::string CodeMap::GetBaseFilename(const ExecutableFileInfo& MainExecutable, bool AddNombSuffix) {
  auto FileId = MainExecutable.FileId;

  std::string_view base_filename = FHU::Filesystem::GetFilename(std::string_view {MainExecutable.Filename});
  if (FileId != 0xffff'ffff'ffff'ffff) {
    return fextl::fmt::format("{}-{:016x}{}", base_filename, MainExecutable.FileId, AddNombSuffix ? "-nomb" : "");
  }

  return "";
}

fextl::map<CodeMapFileId, CodeMap::ParsedContents> CodeMap::ParseCodeMap(std::ifstream& File) {
  fextl::map<CodeMapFileId, CodeMap::ParsedContents> Ret;
  while (true) {
    Entry Entry;
    File.read(reinterpret_cast<char*>(&Entry), sizeof(Entry));
    if (!File) {
      break;
    }

    if (Entry.FileId == LoadExternalLibrary.FileId && Entry.BlockOffset == LoadExternalLibrary.BlockOffset) {
      ExternalLibraryInfo Info;
      File.read(reinterpret_cast<char*>(&Info), sizeof(Info));

      fextl::string Filename;
      std::getline(File, Filename, '\0');

      // Align to 4-byte boundary
      char Null[4];
      File.read(Null, AlignUp(Filename.size() + 1, 4) - Filename.size() - 1);
      if (!File) {
        break;
      }
      Ret[Info.ExternalFileId].Filename = std::move(Filename);
    } else if ((Entry.FileId == SetExecutableFileId::Marker32.FileId && Entry.BlockOffset == SetExecutableFileId::Marker32.BlockOffset) ||
               (Entry.FileId == SetExecutableFileId::Marker64.FileId && Entry.BlockOffset == SetExecutableFileId::Marker64.BlockOffset)) {
      CodeMapFileId ExecutableFileId;
      File.read(reinterpret_cast<char*>(&ExecutableFileId), sizeof(ExecutableFileId));
      if (!File) {
        break;
      }
      Ret[ExecutableFileId].ExecutableBitness =
        (Entry.FileId == SetExecutableFileId::Marker32.FileId && Entry.BlockOffset == SetExecutableFileId::Marker32.BlockOffset) ? 32 : 64;
    } else {
      if (!Ret.contains(Entry.FileId)) {
        if (Entry.FileId == 0xffff'ffff'ffff'ffff) {
          ERROR_AND_DIE_FMT("Malformed code map");
        } else {
          LogMan::Msg::EFmt("Code map referenced unknown file id {:016x}", Entry.FileId);
        }
      } else {
        Ret[Entry.FileId].Blocks.insert(Entry.BlockOffset);
      }
    }

    if (!File) {
      break;
    }
  }
  return Ret;
}

CodeMapWriter::CodeMapWriter(CodeMapOpener& Opener, bool OpenEagerly)
  : Buffer(4096)
  , FileOpener(Opener) {
  if (OpenEagerly) {
    CodeMapFD = FileOpener.OpenCodeMapFile();
  }
}

CodeMapWriter::~CodeMapWriter() {
  if (CodeMapFD.value_or(-1) != -1) {
    Flush(BufferOffset);
    Utils::OwnFDs::Release(*CodeMapFD);
    close(*CodeMapFD);
  }
}

bool CodeMapWriter::IsWriteEnabled(const ExecutableFileSectionInfo& Section) {
  if (CodeMapFD == -1) {
    return false;
  }

  // PV libraries can't yet be read by FEXServer, so skip dumping them
  if (Section.FileInfo.Filename.starts_with("/run/pressure-vessel")) {
    return false;
  }

  if (CodeMapFD) {
    return true;
  }

  // Acquire mutex and re-check CodeMapFD to avoid race conditions
  auto lk = std::unique_lock {Mutex};
  if (!CodeMapFD) {
    CodeMapFD = FileOpener.OpenCodeMapFile();
  }

  return CodeMapFD != -1;
}

void CodeMapWriter::Flush(size_t Offset) {
  // Acquire exclusive lock and flush circular buffer
  std::unique_lock Lock {Mutex};
  Flush(Offset, Lock);
}

void CodeMapWriter::Flush(size_t Offset, std::unique_lock<std::shared_mutex>&) {
  write(*CodeMapFD, Buffer.data(), Offset);
  BufferOffset = 0;
}

void CodeMapWriter::AppendBlock(const FEXCore::ExecutableFileSectionInfo& SectionInfo, uint64_t BlockEntry) {
  if (!IsWriteEnabled(SectionInfo)) {
    return;
  }

  BlockEntry -= SectionInfo.FileStartVA;
  if (BlockEntry > std::numeric_limits<uint32_t>::max()) {
    ERROR_AND_DIE_FMT("Cannot write code map");
  }

  // Register new library if not already known
  bool NewLibraryLoad = false;
  {
    // Check prior registration with shared lock
    std::shared_lock Lock {Mutex};
    NewLibraryLoad = !KnownFileIds.contains(SectionInfo.FileInfo.FileId);
  }
  if (NewLibraryLoad) {
    // Register to map with exclusive lock
    std::unique_lock Lock {Mutex};
    NewLibraryLoad &= KnownFileIds.insert(SectionInfo.FileInfo.FileId).second;
  }
  if (NewLibraryLoad) {
    // Add entry to code map
    AppendLibraryLoad(SectionInfo.FileInfo);
  }

  // Register the actual code block
  CodeMap::Entry DataEntry {SectionInfo.FileInfo.FileId, static_cast<uint32_t>(BlockEntry)};
  AppendData(std::as_bytes(std::span {&DataEntry, 1}));
}

void CodeMapWriter::AppendLibraryLoad(const FEXCore::ExecutableFileInfo& FileInfo) {
  // See CodeMap::ExternalLibraryInfo
  auto ExternalFileId = FileInfo.FileId;
  auto TotalSize = AlignUp(sizeof(CodeMap::LoadExternalLibrary) + sizeof(ExternalFileId) + FileInfo.Filename.size() + 1, 4);
  const auto Data = reinterpret_cast<char*>(alloca(TotalSize));
  auto WritePtr = std::copy_n(reinterpret_cast<const char*>(&CodeMap::LoadExternalLibrary), sizeof(CodeMap::LoadExternalLibrary), Data);
  WritePtr = std::copy_n(reinterpret_cast<const char*>(&ExternalFileId), sizeof(ExternalFileId), WritePtr);
  WritePtr = std::copy(FileInfo.Filename.begin(), FileInfo.Filename.end(), WritePtr);
  std::fill(WritePtr, Data + TotalSize, 0);
  AppendData(std::as_bytes(std::span {Data, TotalSize}));
}

void CodeMapWriter::AppendSetMainExecutable(const FEXCore::ExecutableFileInfo& FileInfo, bool Is64Bit) {
  CodeMap::SetExecutableFileId Data {Is64Bit ? CodeMap::SetExecutableFileId::Marker64 : CodeMap::SetExecutableFileId::Marker32, FileInfo.FileId};
  AppendData(std::span {reinterpret_cast<const std::byte*>(&Data), sizeof(Data)});
}

void CodeMapWriter::AppendData(std::span<const std::byte> Data) {
  std::shared_lock Lock {Mutex};
  auto Offset = BufferOffset.fetch_add(Data.size_bytes());
  if (Offset + Data.size_bytes() > Buffer.size()) {
    // Acquire exclusive lock and flush the buffer.
    // Under heavy pressure, multiple threads may observe an exhausted buffer simultaneously.
    // The thread with the last in-bounds Offset is responsible for flushing the buffer.
    Lock.unlock();
    bool IsResponsibleForFlush = false;
    {
      std::unique_lock ExclusiveLock {Mutex};
      IsResponsibleForFlush = (Offset <= Buffer.size());
      if (IsResponsibleForFlush) {
        Flush(Offset, ExclusiveLock);
      }
    }
    if (!IsResponsibleForFlush) {
      // Wait for the buffer to be flushed on the responsible thread
      Utils::SpinWaitLock::WaitPred<std::less_equal<>, size_t>(reinterpret_cast<size_t*>(&BufferOffset), Buffer.size());
    }
    AppendData(Data);
    return;
  }

  memcpy(&Buffer.at(Offset), Data.data(), Data.size_bytes());
}

} // namespace FEXCore

namespace FEXCore::Context {

CodeCache::CodeCache(ContextImpl& CTX_)
  : CTX(CTX_) {}
CodeCache::~CodeCache() = default;

struct CodeCacheHeader {
  std::array<char, 4> Magic = ExpectedMagic;
  // Version history:
  // 1: Initial version
  // 2: Padding code buffer data to enable direct mapping
  // 3: Store sorted block start offsets for JITCodeHeader recovery without InlineJITBlockHeader
  // 4: Reserve ARM64EC fast-leaf trampoline island at start of CodeBuffer
  // 5: Add the stack size to JITCodeTail
  // 6: Add the offset to the carry bits to JITCodeTail
  // 7: Raise the divide error of DIV and IDIV
  // 8: Add the offset to the pending state bits to JITCodeTail
  // 9: A failed check of guest code calls the dispatcher with its own address in the link register
  // 10: Add the offset to the bits for the x87 rounding mode to JITCodeTail
  // 11: Add the pinned vector ranges to JITCodeTail
  // 12: Add 1-slot monomorphic indirect-branch PIC with adjacent inline L1 fallback
  static constexpr uint32_t CurrentFormatVersion = 12;
  uint32_t FormatVersion = CurrentFormatVersion;
  uint8_t FEXVersion[20] = {};
  uint32_t NumBlocks;
  uint32_t NumCodePages;
  uint32_t CodeBufferSize;
  uint32_t NumRelocations;
  uint32_t NumBlockStarts;
  uint64_t SerializedBaseAddress;
  // TODO: Consider including information from LookupCache.BlockLinks

  static constexpr std::array<char, 4> ExpectedMagic = {'F', 'X', 'C', 'C'};
};

template<typename T>
concept OrderedContainer = requires { typename T::key_compare; };

static void FlushWriteBuffer(int fd, fextl::vector<uint64_t>& Buf) {
  if (Buf.empty()) {
    return;
  }
  const auto* Ptr = reinterpret_cast<const uint8_t*>(Buf.data());
  size_t Remaining = Buf.size() * sizeof(uint64_t);
  while (Remaining > 0) {
    const ssize_t Written = ::write(fd, Ptr, Remaining);
    if (Written <= 0) {
#ifndef _WIN32
      if (Written < 0 && errno == EINTR) {
        continue;
      }
#endif
      break;
    }
    Ptr += Written;
    Remaining -= static_cast<size_t>(Written);
  }
  Buf.clear();
}

bool CodeCache::SaveData(Core::InternalThreadState& Thread, int fd, const ExecutableFileSectionInfo& SourceBinary, uint64_t SerializedBaseAddress) {
  auto CodeBuffer = CTX.GetLatest();
  auto& LookupCache = *Thread.LookupCache->Shared;
  auto Relocations = Thread.CPUBackend->TakeRelocations(SourceBinary.FileStartVA);
  fextl::vector<uint32_t> BlockStartOffsets;
  CodeBuffer->CollectBlockStartOffsets(BlockStartOffsets);

  // Write file header
  CodeCacheHeader header {};
  static_assert(GIT_HASH.size() == sizeof(header.FEXVersion));
  std::ranges::copy(GIT_HASH, header.FEXVersion);
  header.NumBlocks = LookupCache.BlockList.size();
  header.NumCodePages = LookupCache.CodePages.size();
  header.CodeBufferSize = FEXCore::AlignUp(CodeBuffer->AllocatedSpaceUsed(), Utils::FEX_PAGE_SIZE);
  header.NumRelocations = Relocations.size();
  header.NumBlockStarts = BlockStartOffsets.size();
  header.SerializedBaseAddress = SerializedBaseAddress;
  ::write(fd, &header, sizeof(header));

  constexpr size_t WriteBatchWords = 8192; // 64 KiB
  fextl::vector<uint64_t> WriteBuf;
  WriteBuf.reserve(WriteBatchWords);

  // Dump guest<->host block mappings
  {
    // Cache contents must be deterministic, so copy the unordered block list and then sort by key
    static_assert(!OrderedContainer<decltype(LookupCache.BlockList)>, "Already deterministic; drop temporary container");
    fextl::vector<std::pair<uint64_t, const GuestToHostMap::BlockEntry*>> BlockList;
    BlockList.reserve(LookupCache.BlockList.size());
    for (auto& [Guest, BlockEntry] : LookupCache.BlockList) {
      static_assert(sizeof(Guest) == 8, "Breaking change in code cache data layout");
      BlockList.emplace_back(Guest, &BlockEntry);
    }
    std::ranges::sort(BlockList);

    const auto BufferBase = reinterpret_cast<uintptr_t>(CodeBuffer->GetBufferBase());
    for (auto [Guest, Host] : BlockList) {
      static_assert(sizeof(Host->HostCode) == 8, "Breaking change in code cache data layout");
      const auto Pages = Host->CodePages();
      static_assert(sizeof(Pages[0]) == 8, "Breaking change in code cache data layout");

      const size_t EntryWords = 3 + Pages.size();
      if (!WriteBuf.empty() && WriteBuf.size() + EntryWords > WriteBatchWords) {
        FlushWriteBuffer(fd, WriteBuf);
      }

      WriteBuf.push_back(Guest - SourceBinary.FileStartVA);
      WriteBuf.push_back(Host->HostCode - BufferBase);
      WriteBuf.push_back(Pages.size());
      LOGMAN_THROW_A_FMT(std::ranges::is_sorted(Pages), "Code pages aren't sorted");
      for (auto CodePage : Pages) {
        WriteBuf.push_back(CodePage - SourceBinary.FileStartVA);
      }
    }
    FlushWriteBuffer(fd, WriteBuf);
  }

  // Dump relocations
  static_assert(sizeof(Relocations[0]) == 48, "Breaking change in code cache data layout");
  ::write(fd, Relocations.data(), Relocations.size() * sizeof(Relocations[0]));

  // Dump sorted block start offsets for JITCodeHeader recovery
  if (!BlockStartOffsets.empty()) {
    ::write(fd, BlockStartOffsets.data(), BlockStartOffsets.size() * sizeof(BlockStartOffsets[0]));
  }

  // Pad to next page in file so that the CodeBuffer can be mmap'ed into process on load
  {
    auto AlignedSize = AlignUp(lseek(fd, 0, SEEK_CUR), Utils::FEX_PAGE_SIZE);
    ::ftruncate(fd, AlignedSize);
    lseek(fd, AlignedSize, SEEK_SET);
  }

  // Dump the host code (relocated for position-independent serialization)
  std::span CodeBufferData(reinterpret_cast<std::byte*>(CodeBuffer->GetBufferBase()),
                           reinterpret_cast<std::byte*>(CodeBuffer->GetBufferBase()) + CodeBuffer->AllocatedSpaceUsed());
  if (!ApplyCodeRelocations(SerializedBaseAddress, CodeBufferData, Relocations, true)) {
    LOGMAN_THROW_A_FMT(false, "Failed to apply code relocations");
    return false;
  }
  ::write(fd, CodeBufferData.data(), CodeBufferData.size());
  // Pad to next page in file for mmap
  {
    auto PaddedSize = AlignUp(lseek(fd, 0, SEEK_CUR), Utils::FEX_PAGE_SIZE);
    ::ftruncate(fd, PaddedSize);
    lseek(fd, PaddedSize, SEEK_SET);
  }

  // Dump code pages
  static_assert(OrderedContainer<decltype(LookupCache.CodePages)>, "Non-deterministic data source");
  for (const auto& [PageIndex, Entrypoints] : LookupCache.CodePages) {
    const size_t EntryWords = 2 + Entrypoints.size();
    if (!WriteBuf.empty() && WriteBuf.size() + EntryWords > WriteBatchWords) {
      FlushWriteBuffer(fd, WriteBuf);
    }

    WriteBuf.push_back((PageIndex << 12) - SourceBinary.FileStartVA);
    WriteBuf.push_back(Entrypoints.size());
    for (uint64_t Entrypoint : Entrypoints) {
      WriteBuf.push_back(Entrypoint - SourceBinary.FileStartVA);
    }
  }
  FlushWriteBuffer(fd, WriteBuf);

  return true;
}

void CodeCache::Validate(const ExecutableFileSectionInfo& Section, fextl::set<uint64_t> GuestBlocks, const fextl::set<uint64_t>& HostBlocks,
                         const MappedCodeCacheFile& Code) {
  LOGMAN_THROW_A_FMT(!HostBlocks.empty(), "Tried to validate without any host blocks");
  // Skip any cached data before the first host block
  const uint64_t FirstBlockHeaderOffset = *HostBlocks.begin() - sizeof(CPU::CPUBackend::JITCodeHeader);
  std::span<std::byte> CachedCode = Code.CodeBuffer.subspan(FirstBlockHeaderOffset);

  if (!ValidationCTX) {
    ValidationCTX.reset(static_cast<ContextImpl*>(FEXCore::Context::Context::CreateNewContext(CTX.HostFeatures).release()));
    ValidationCTX->SetSignalDelegator(CTX.SignalDelegation);
    ValidationCTX->SetSyscallHandler(CTX.SyscallHandler);
    ValidationCTX->SetThunkHandler(CTX.ThunkHandler);
    if (!ValidationCTX->InitCore()) {
      ERROR_AND_DIE_FMT("Failed to create cache load validation context");
    }
    // InitCore told the SignalDelegator, which both contexts share, to use the dispatcher of the new one. The guest runs in ours.
    CTX.SignalDelegation->SetConfig(CTX.Dispatcher->MakeSignalDelegatorConfig());

    ValidationThread.reset(ValidationCTX->CreateThread(nullptr));

    auto Frame = ValidationThread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &ValidationGDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &ValidationGDT[0];
    Frame->State.cs_idx = 0;
    Frame->State.cs_cached = 0;

    if (ValidationCTX->Config.Is64BitMode()) {
      ValidationGDT[0].L = 1; // L = Long Mode = 64-bit
      ValidationGDT[0].D = 0; // D = Default Operand Size = Reserved
    } else {
      ValidationGDT[0].L = 0; // L = Long Mode = 32-bit
      ValidationGDT[0].D = 1; // D = Default Operand Size = 32-bit
    }
  }

  auto NewCodeBuffer = ValidationCTX->GetLatest();
  const size_t ReservedHeader = NewCodeBuffer->ReservedHeaderSize();
  while (CachedCode.size_bytes() + ReservedHeader > NewCodeBuffer->UsableSize()) {
    const size_t PreviousSize = NewCodeBuffer->UsableSize();
    ValidationCTX->ClearCodeCache(ValidationThread.get());
    NewCodeBuffer = ValidationCTX->GetLatest();
    if (NewCodeBuffer->UsableSize() <= PreviousSize) {
      ERROR_AND_DIE_FMT("Cache validation failed: a code buffer of {} MiB is too small, and it can't get larger",
                        NewCodeBuffer->UsableSize() / 1024 / 1024);
    }
    LogMan::Msg::IFmt("Increased cache validation code buffer size to {} MiB", NewCodeBuffer->UsableSize() / 1024 / 1024);
  }

  std::span<std::byte> CodeBufferRangeRef =
    std::as_writable_bytes(std::span {NewCodeBuffer->GetBufferBase() + ReservedHeader, NewCodeBuffer->GetBufferBase() + NewCodeBuffer->UsableSize()})
      .subspan(0, CachedCode.size_bytes());

  // Has to come before each GenerateIR and CompileCode. The pages of the cached blocks are protected already.
  const auto SetupDecoder = [this](uint64_t GuestRIP) {
    ValidationThread->FrontendDecoder->SetupDecodeInstructionsAtEntry(ValidationThread.get(), GuestRIP, 0, false /* Protect */,
                                                                      true /* IsFileBacked */);
  };

  while (!GuestBlocks.empty()) {
    const uint64_t GuestRIP = *GuestBlocks.begin();
    SetupDecoder(GuestRIP);
    const auto CompiledBlocks = ValidationCTX->CompileCode(ValidationThread.get(), GuestRIP).CompiledCode;
    if (!CompiledBlocks.EntryPoints.contains(GuestRIP)) {
      ERROR_AND_DIE_FMT("Cache validation failed: the cache has code for guest block {:#x}, but compiling it gives none",
                        GuestRIP - Section.FileStartVA);
    }
    for (auto& Entry : CompiledBlocks.EntryPoints) {
      GuestBlocks.erase(Entry.first);
    }
  }

  // Patch FEX-internal function addresses with values from the main Context to ensure the code blocks are comparable
  auto NewRelocations = ValidationThread->CPUBackend->TakeRelocations(Section.FileStartVA);
  std::erase_if(NewRelocations, [](const CPU::Relocation& Reloc) {
    return Reloc.Header.Type != CPU::RelocationTypes::RELOC_NAMED_SYMBOL_LITERAL && Reloc.Header.Type != CPU::RelocationTypes::RELOC_NAMED_THUNK_MOVE;
  });
  (void)ApplyCodeRelocations(Section.FileStartVA,
                             std::as_writable_bytes(std::span {NewCodeBuffer->GetBufferBase(), NewCodeBuffer->GetBufferBase() + NewCodeBuffer->UsableSize()}),
                             NewRelocations, false);

  const size_t EmittedBlockBytes = NewCodeBuffer->AllocatedSpaceUsed() - ReservedHeader;
  if (EmittedBlockBytes <= CodeBufferRangeRef.size()) {
    // Reference compilation produced fewer bytes than our cache, so validation is going to fail.
    // Make sure we don't output any garbage bytes though.
    CodeBufferRangeRef = CodeBufferRangeRef.subspan(0, EmittedBlockBytes);
  }

  auto [Mismatch, _] = std::mismatch(CodeBufferRangeRef.begin(), CodeBufferRangeRef.end(), CachedCode.begin());
  if (Mismatch != CodeBufferRangeRef.end()) {
    // Align down to instruction size
    auto Idx = AlignDown(std::distance(CodeBufferRangeRef.begin(), Mismatch), 4);

    auto BlockIt = std::prev(HostBlocks.lower_bound(*HostBlocks.begin() + Idx + 1));
    std::optional<uint64_t> GuestBlockAddr;
    std::optional<uint64_t> GuestBlockAddrRef;
    if (BlockIt != HostBlocks.end()) {
      for (int i : {0, 1}) {
        const uintptr_t HeaderAddr =
          (i == 0) ?
            Code.FindBlockStart(reinterpret_cast<uintptr_t>(Code.CodeBuffer.data()) + *BlockIt) :
            NewCodeBuffer->FindBlockStart(reinterpret_cast<uintptr_t>(NewCodeBuffer->GetBufferBase()) + ReservedHeader +
                                          (*BlockIt - FirstBlockHeaderOffset));
        if (HeaderAddr == 0) {
          LogMan::Msg::EFmt("Failed to locate JITCodeHeader for mismatch block {}", i);
          continue;
        }
        auto header = reinterpret_cast<const CPU::CPUBackend::JITCodeHeader*>(HeaderAddr);
        auto tail = reinterpret_cast<const CPU::CPUBackend::JITCodeTail*>(HeaderAddr + header->OffsetToBlockTail);
        (i == 0 ? GuestBlockAddr : GuestBlockAddrRef) = tail->RIP - Section.FileStartVA;
        LogMan::Msg::EFmt("Recorded rip {}: {:#x} (offset {:#x})", i, tail->RIP, tail->RIP - Section.FileStartVA);

        if (i == 1) {
          if (tail->RIP >= Section.BeginVA && tail->RIP < Section.EndVA) {
            SetupDecoder(tail->RIP);
            const auto IRView = ValidationCTX->GenerateIR(ValidationThread.get(), tail->RIP, false, 0).IRView;
            if (IRView) {
              fextl::ostringstream ss;
              FEXCore::IR::Dump(&ss, &*IRView);
              LogMan::Msg::EFmt("IR:\n{}", ss.str());
            }
          } else {
            LogMan::Msg::EFmt("Can't dump IR for out-of-range RIP {:#x}", tail->RIP);
          }
        }
      }
    }

    fextl::string GuestBlockInfo = "UNKNOWN";
    if (GuestBlockAddr) {
      GuestBlockInfo = fextl::fmt::format("{:#x}", GuestBlockAddr.value());
    }
    if (GuestBlockAddr != GuestBlockAddrRef) {
      GuestBlockInfo += " (MISMATCH)";
    }
    ERROR_AND_DIE_FMT("Cache validation failed at offset {:#x}: {:02x} <-> {:02x} (at {} <-> {}, guest block {})", Idx,
                      fmt::join(CachedCode.subspan(Idx, 4), ""), fmt::join(CodeBufferRangeRef.subspan(Idx, 4), ""),
                      fmt::ptr(CachedCode.data()), fmt::ptr(CodeBufferRangeRef.data()), GuestBlockInfo);
  }

  // Reset Context state for next validation
  ValidationThread->LookupCache->ClearCache(ValidationThread->LookupCache->AcquireWriteLock());
  NewCodeBuffer->Reset();

  LogMan::Msg::IFmt("            successfully validated cache");
}

static inline void WriteLiteral64(std::span<std::byte> Code, size_t Offset, uint64_t Value) {
  LOGMAN_THROW_A_FMT(Offset <= Code.size_bytes() && sizeof(Value) <= Code.size_bytes() - Offset, "Invalid relocation offset");
  ::memcpy(Code.data() + Offset, &Value, sizeof(Value));
}

static inline bool
ApplyThunkMoveRelocation(ContextImpl& CTX, const IR::SHA256Sum* Symbol, uint32_t RegisterIndex, CPU::Arm64Emitter& Emitter, bool ForStorage) {
  uint64_t Pointer = ForStorage ? 0 : reinterpret_cast<uint64_t>(CTX.ThunkHandler->LookupThunk(*Symbol));
  if (Pointer == ~0ULL) {
    return false;
  }
  // TODO: Pointers are required to fit within 48-bit VA space.
  // But forcing 6-byte broke relocations.
  Emitter.LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Register(RegisterIndex), Pointer, CPU::Arm64Emitter::PadType::DOPAD);
  return true;
}

static inline void
ApplyRIPMoveRelocation(ContextImpl& CTX, uint64_t GuestRIP, uint8_t RegisterIndex, uint64_t GuestEntry, CPU::Arm64Emitter& Emitter) {
  uint64_t Pointer = GuestRIP + GuestEntry;
  // TODO: Pointers are required to fit within 48-bit VA space.
  // But forcing 6-byte broke relocations.
  Emitter.LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Register(RegisterIndex), Pointer, CPU::Arm64Emitter::PadType::DOPAD);
}

static inline int64_t ReadLiveGuestData(uint64_t SiteAddress, uint8_t ValueSize) {
  uint64_t Raw = 0;
  memcpy(&Raw, reinterpret_cast<const void*>(SiteAddress), ValueSize);
  // manual sign-extension from guest live bytes
  if (ValueSize == 1) {
    return (int8_t)Raw;
  } else if (ValueSize == 2) {
    return (int16_t)Raw;
  } else if (ValueSize == 4) {
    return (int32_t)Raw;
  } else {
    return (int64_t)Raw;
  }
}

static inline void ApplyPatchableDataRelocation(uint64_t SiteAddress, uint8_t ValueSize, uint8_t RegisterIndex, CPU::Arm64Emitter& Emitter) {
  const uint64_t Value = static_cast<uint64_t>(ReadLiveGuestData(SiteAddress, ValueSize));
  const uint8_t MaxInsns = CPU::Arm64Emitter::GetPatchableMoveInsns(CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE, ValueSize);
  Emitter.LoadPatchableConstant(ARMEmitter::Register(RegisterIndex), Value, MaxInsns);
}

static inline bool ApplyPatchableRIPMoveRelocation(uint64_t SiteAddress, uint8_t ValueSize, uint8_t RegisterIndex, CPU::Arm64Emitter& Emitter) {
  const uint64_t Target = SiteAddress + ValueSize + ReadLiveGuestData(SiteAddress, ValueSize);
  const uint8_t MaxInsns = CPU::Arm64Emitter::GetPatchableMoveInsns(CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE, ValueSize);
  if (!CPU::Arm64Emitter::CanLoadPatchableConstant(Target, MaxInsns)) {
    return false;
  }
  Emitter.LoadPatchableConstant(ARMEmitter::Register(RegisterIndex), Target, MaxInsns);
  return true;
}

static inline void ApplyPatchableCRCMoveRelocation(uint64_t SiteAddress, uint8_t ValueSize, uint8_t RegisterIndex, CPU::Arm64Emitter& Emitter) {
  const uint64_t Target = FEXCore::Utils::crc32(reinterpret_cast<const uint8_t*>(SiteAddress), ValueSize);
  const uint8_t MaxInsns = CPU::Arm64Emitter::GetPatchableMoveInsns(CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_CRC_MOVE, ValueSize);
  Emitter.LoadPatchableConstant(ARMEmitter::Register(RegisterIndex), Target, MaxInsns);
}

bool CodeCache::ApplyPackedCodeRelocations(uint64_t GuestEntry, std::span<std::byte> Code,
                                           std::span<const DiskCache::BlobSmallRelocation> SmallRelocs,
                                           std::span<const DiskCache::BlobThunkRelocation> ThunkRelocs) {
  if (SmallRelocs.empty() && ThunkRelocs.empty()) {
    return true;
  }

  // Construct Arm64Emitter lazily: literal-only blocks (the common DiskCache case) only need direct 64-bit writes.
  std::optional<CPU::Arm64Emitter> Emitter;
  auto GetEmitter = [&](size_t Offset) -> CPU::Arm64Emitter& {
    if (!Emitter) {
      Emitter.emplace(&CTX, Code.data(), Code.size_bytes());
    }
    Emitter->SetCursorOffset(Offset);
    return *Emitter;
  };

  uint64_t CachedExitLinkerAddr = 0;
  bool HasExitLinkerAddr = false;

  for (const auto& Reloc : SmallRelocs) {
    LOGMAN_THROW_A_FMT(Reloc.Offset < Code.size_bytes(), "Invalid relocation offset");
    switch ((CPU::RelocationTypes)Reloc.Type) {
    case FEXCore::CPU::RelocationTypes::RELOC_NAMED_SYMBOL_LITERAL: {
      const auto Symbol = static_cast<CPU::RelocNamedSymbolLiteral::NamedSymbol>(Reloc.Named.Symbol);
      uint64_t Pointer;
      if (Symbol == CPU::RelocNamedSymbolLiteral::NamedSymbol::SYMBOL_LITERAL_EXITFUNCTION_LINKER) [[likely]] {
        if (!HasExitLinkerAddr) {
          CachedExitLinkerAddr = GetNamedSymbolLiteral(CTX, Symbol);
          HasExitLinkerAddr = true;
        }
        Pointer = CachedExitLinkerAddr;
      } else {
        Pointer = GetNamedSymbolLiteral(CTX, Symbol);
      }
      WriteLiteral64(Code, Reloc.Offset, Pointer);
      break;
    }
    case FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL: {
      WriteLiteral64(Code, Reloc.Offset, GuestEntry + Reloc.RIPLiteral.GuestRIP);
      break;
    }
    case FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_MOVE: {
      ApplyRIPMoveRelocation(CTX, Reloc.RIPMove.GuestRIP, Reloc.RIPMove.RegisterIndex, GuestEntry, GetEmitter(Reloc.Offset));
      break;
    }
    case FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE: {
      ApplyPatchableDataRelocation(GuestEntry + Reloc.PatchableData.SiteOffset, Reloc.PatchableData.ValueSize,
                                   Reloc.PatchableData.RegisterIndex, GetEmitter(Reloc.Offset));
      break;
    }
    case FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_LITERAL: {
      const uint64_t SiteAddress = GuestEntry + Reloc.PatchableData.SiteOffset;
      WriteLiteral64(Code, Reloc.Offset,
                     SiteAddress + Reloc.PatchableData.ValueSize + ReadLiveGuestData(SiteAddress, Reloc.PatchableData.ValueSize));
      break;
    }
    case FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE: {
      if (!ApplyPatchableRIPMoveRelocation(GuestEntry + Reloc.PatchableData.SiteOffset, Reloc.PatchableData.ValueSize,
                                           Reloc.PatchableData.RegisterIndex, GetEmitter(Reloc.Offset))) {
        return false;
      }
      break;
    }
    case FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_CRC_MOVE: {
      ApplyPatchableCRCMoveRelocation(GuestEntry + Reloc.PatchableData.SiteOffset, Reloc.PatchableData.ValueSize,
                                      Reloc.PatchableData.RegisterIndex, GetEmitter(Reloc.Offset));
      break;
    }
    default: ERROR_AND_DIE_FMT("Unknown packed relocation type {}", ToUnderlying((CPU::RelocationTypes)Reloc.Type));
    }
  }
  for (const auto& Reloc : ThunkRelocs) {
    LOGMAN_THROW_A_FMT(Reloc.Offset < Code.size_bytes(), "Invalid relocation offset");
    if (!ApplyThunkMoveRelocation(CTX, (const IR::SHA256Sum*)Reloc.SymbolHash, Reloc.RegisterIndex, GetEmitter(Reloc.Offset), false)) {
      return false;
    }
  }
  return true;
}

bool CodeCache::ApplyCodeRelocations(uint64_t GuestEntry, std::span<std::byte> Code,
                                     std::span<const FEXCore::CPU::Relocation> EntryRelocations, bool ForStorage, size_t CodeBaseOffset) {
  if (EntryRelocations.empty()) {
    return true;
  }

  std::optional<CPU::Arm64Emitter> Emitter;
  auto GetEmitter = [&](size_t Offset) -> CPU::Arm64Emitter& {
    if (!Emitter) {
      Emitter.emplace(&CTX, Code.data(), Code.size_bytes());
    }
    Emitter->SetCursorOffset(Offset);
    return *Emitter;
  };

  uint64_t CachedExitLinkerAddr = 0;
  bool HasExitLinkerAddr = false;

  for (size_t j = 0; j < EntryRelocations.size(); ++j) {
    const FEXCore::CPU::Relocation& Reloc = EntryRelocations[j];
    const size_t WriteSize = GetCodeRelocationWriteSize(Reloc.Header.Type);
    if (WriteSize == 0) {
      ERROR_AND_DIE_FMT("Unknown relocation type {}", ToUnderlying(Reloc.Header.Type));
    }
    if (Reloc.Header.Offset < CodeBaseOffset) {
      LogMan::Msg::EFmt("Relocation offset {:#x} precedes code range base {:#x}", Reloc.Header.Offset, CodeBaseOffset);
      return false;
    }
    const uint64_t RelativeOffset = Reloc.Header.Offset - CodeBaseOffset;
    if (RelativeOffset > Code.size_bytes() || WriteSize > Code.size_bytes() - RelativeOffset) {
      LogMan::Msg::EFmt("Relocation offset {:#x} (+{}) out of bounds for code range size {:#x} (base {:#x})", Reloc.Header.Offset, WriteSize,
                        Code.size_bytes(), CodeBaseOffset);
      return false;
    }

    switch (Reloc.Header.Type) {
    case FEXCore::CPU::RelocationTypes::RELOC_NAMED_SYMBOL_LITERAL: {
      uint64_t Pointer = 0;
      if (!ForStorage) {
        const auto Symbol = Reloc.NamedSymbolLiteral.Symbol;
        if (Symbol == CPU::RelocNamedSymbolLiteral::NamedSymbol::SYMBOL_LITERAL_EXITFUNCTION_LINKER) [[likely]] {
          if (!HasExitLinkerAddr) {
            CachedExitLinkerAddr = GetNamedSymbolLiteral(CTX, Symbol);
            HasExitLinkerAddr = true;
          }
          Pointer = CachedExitLinkerAddr;
        } else {
          Pointer = GetNamedSymbolLiteral(CTX, Symbol);
        }
      }
      WriteLiteral64(Code, RelativeOffset, Pointer);
      break;
    }
    case FEXCore::CPU::RelocationTypes::RELOC_NAMED_THUNK_MOVE: {
      if (!ApplyThunkMoveRelocation(CTX, &Reloc.NamedThunkMove.Symbol, Reloc.NamedThunkMove.RegisterIndex, GetEmitter(RelativeOffset), ForStorage)) {
        return false;
      }
      break;
    }
    case FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL: {
      WriteLiteral64(Code, RelativeOffset, GuestEntry + Reloc.GuestRIP.GuestRIP);
      break;
    }
    case FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_MOVE: {
      ApplyRIPMoveRelocation(CTX, Reloc.GuestRIP.GuestRIP, Reloc.GuestRIP.RegisterIndex, GuestEntry, GetEmitter(RelativeOffset));
      break;
    }

    default: ERROR_AND_DIE_FMT("Unknown relocation type {}", ToUnderlying(Reloc.Header.Type));
    }
  }

  return true;
}

fextl::unique_ptr<MappedCodeCacheFile>
CodeCache::LoadCache(std::span<std::byte> CacheFile, const ExecutableFileInfo& FileInfo, uint64_t FileStartVA) {
  if (!EnableCodeCaching) {
    return nullptr;
  }

  FEXCORE_PROFILE_SCOPED("LoadCache");

  if (CacheFile.size() < sizeof(CodeCacheHeader)) {
    LogMan::Msg::EFmt("Truncated code cache header ({} bytes)", CacheFile.size());
    return nullptr;
  }

  // Read file header
  CodeCacheHeader header {};
  ::memcpy(&header, CacheFile.data(), sizeof(header));

  if (!std::ranges::equal(header.Magic, header.ExpectedMagic)) {
    LogMan::Msg::EFmt("Invalid cache file header");
    return nullptr;
  }

  if (header.FormatVersion != CodeCacheHeader::CurrentFormatVersion) {
    LogMan::Msg::IFmt("Cache format version {} does not match expected {}; skipping", header.FormatVersion, CodeCacheHeader::CurrentFormatVersion);
    return nullptr;
  }

  if (!std::ranges::equal(header.FEXVersion, GIT_HASH)) {
    LogMan::Msg::IFmt("Cache generated from old FEX version {:02x}, current is {:02x}; skipping", fmt::join(header.FEXVersion, ""),
                      fmt::join(GIT_HASH, ""));
    return nullptr;
  }

  if (header.NumBlocks == 0) {
    // Valid caches are never empty
    LogMan::Msg::IFmt("Code cache empty, aborting");
    return nullptr;
  }

  if (header.CodeBufferSize == 0 || (header.CodeBufferSize % Utils::FEX_PAGE_SIZE) != 0) {
    LogMan::Msg::EFmt("Invalid CodeBufferSize {:#x} in code cache", header.CodeBufferSize);
    return nullptr;
  }

  const auto* const FileEnd = CacheFile.data() + CacheFile.size();

  // Skip over BlockEntry data since it won't be used until EnableLoadedSection
  // TODO: Store direct offset to relocations in the header
  auto* BlockListStart = CacheFile.data() + sizeof(header);
  auto* Cursor = BlockListStart;
  for (uint32_t i = 0; i < header.NumBlocks; ++i) {
    const size_t Remaining = static_cast<size_t>(FileEnd - Cursor);
    if (Remaining < 3 * sizeof(uint64_t)) {
      LogMan::Msg::EFmt("Truncated BlockList entry {} in code cache", i);
      return nullptr;
    }
    uint64_t HostCode {};
    ::memcpy(&HostCode, Cursor + sizeof(uint64_t), sizeof(HostCode));
    if (HostCode >= header.CodeBufferSize) {
      LogMan::Msg::EFmt("Out-of-range HostCode {:#x} (CodeBufferSize {:#x}) in code cache", HostCode, header.CodeBufferSize);
      return nullptr;
    }
    uint64_t NumGuestCodePages {};
    ::memcpy(&NumGuestCodePages, Cursor + 2 * sizeof(uint64_t), sizeof(NumGuestCodePages));
    Cursor += 3 * sizeof(uint64_t);

    const size_t RemainingPagesBytes = static_cast<size_t>(FileEnd - Cursor);
    if (NumGuestCodePages > RemainingPagesBytes / sizeof(uint64_t)) {
      LogMan::Msg::EFmt("Truncated BlockList guest code pages in code cache");
      return nullptr;
    }
    Cursor += static_cast<size_t>(NumGuestCodePages) * sizeof(uint64_t);
  }

  const size_t RemainingAfterBlocks = static_cast<size_t>(FileEnd - Cursor);
  if (header.NumRelocations > RemainingAfterBlocks / sizeof(FEXCore::CPU::Relocation)) {
    LogMan::Msg::EFmt("Truncated relocation table ({} entries) in code cache", header.NumRelocations);
    return nullptr;
  }
  const size_t RelocBaseOffset = static_cast<size_t>(Cursor - CacheFile.data());
  const size_t RelocationsBytes = static_cast<size_t>(header.NumRelocations) * sizeof(FEXCore::CPU::Relocation);
  if (RelocBaseOffset > std::numeric_limits<uint32_t>::max() ||
      RelocationsBytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - RelocBaseOffset) {
    LogMan::Msg::EFmt("Relocation table offset exceeds 32-bit PageRelocationRange representation");
    return nullptr;
  }

  const size_t NumPages = header.CodeBufferSize / Utils::FEX_PAGE_SIZE;
  fextl::vector<MappedCodeCacheFile::PageRelocationRange> PageRelocationRanges(NumPages, {0, 0});
  auto Relocations = std::span {reinterpret_cast<const FEXCore::CPU::Relocation*>(Cursor), header.NumRelocations};
  uint64_t PrevRelocOffset = 0;
  size_t CurPage = std::numeric_limits<size_t>::max();
  size_t CurPageStart = 0;
  for (size_t i = 0; i < Relocations.size(); ++i) {
    const auto& Reloc = Relocations[i];
    const size_t WriteSize = GetCodeRelocationWriteSize(Reloc.Header.Type);
    if (WriteSize == 0) {
      LogMan::Msg::EFmt("Unknown relocation type {} in code cache", ToUnderlying(Reloc.Header.Type));
      return nullptr;
    }
    if (i > 0 && Reloc.Header.Offset < PrevRelocOffset) {
      LogMan::Msg::EFmt("Unsorted relocation offsets in code cache ({:#x} < {:#x})", Reloc.Header.Offset, PrevRelocOffset);
      return nullptr;
    }
    if (Reloc.Header.Offset > header.CodeBufferSize || WriteSize > header.CodeBufferSize - Reloc.Header.Offset) {
      LogMan::Msg::EFmt("Out-of-bounds relocation offset {:#x} (+{}) for CodeBufferSize {:#x}", Reloc.Header.Offset, WriteSize,
                        header.CodeBufferSize);
      return nullptr;
    }
    PrevRelocOffset = Reloc.Header.Offset;

    const size_t Page = Reloc.Header.Offset / Utils::FEX_PAGE_SIZE;
    if (Page != CurPage) {
      if (CurPage != std::numeric_limits<size_t>::max()) {
        PageRelocationRanges[CurPage] = {
          static_cast<uint32_t>(RelocBaseOffset + CurPageStart * sizeof(CPU::Relocation)),
          static_cast<uint32_t>(i - CurPageStart),
        };
      }
      CurPage = Page;
      CurPageStart = i;
    }
  }
  if (CurPage != std::numeric_limits<size_t>::max()) {
    PageRelocationRanges[CurPage] = {
      static_cast<uint32_t>(RelocBaseOffset + CurPageStart * sizeof(CPU::Relocation)),
      static_cast<uint32_t>(Relocations.size() - CurPageStart),
    };
  }
  Cursor += RelocationsBytes;

  const size_t RemainingBytes = static_cast<size_t>(FileEnd - Cursor);
  if ((header.NumBlocks != 0 && header.NumBlockStarts == 0) || header.NumBlockStarts > RemainingBytes / sizeof(uint32_t)) {
    LogMan::Msg::EFmt("Invalid BlockStartOffsets metadata in code cache");
    return nullptr;
  }
  const size_t BlockStartsBytes = static_cast<size_t>(header.NumBlockStarts) * sizeof(uint32_t);

  fextl::vector<uint32_t> BlockStartOffsets(header.NumBlockStarts);
  if (header.NumBlockStarts != 0) {
    ::memcpy(BlockStartOffsets.data(), Cursor, BlockStartsBytes);
    Cursor += BlockStartsBytes;
    uint32_t Prev = 0;
    for (size_t i = 0; i < BlockStartOffsets.size(); ++i) {
      const uint32_t Off = BlockStartOffsets[i];
      if ((Off & 15u) != 0 || Off >= header.CodeBufferSize || (i > 0 && Off < Prev)) {
        LogMan::Msg::EFmt("Corrupt BlockStartOffsets entry {} in code cache", Off);
        return nullptr;
      }
      Prev = Off;
    }
  }

  // Pad file offset to next FEX page to locate the code buffer data (independent of buffer base alignment).
  const size_t PreCodeOffset = static_cast<size_t>(Cursor - CacheFile.data());
  if (PreCodeOffset > std::numeric_limits<size_t>::max() - (Utils::FEX_PAGE_SIZE - 1)) {
    LogMan::Msg::EFmt("Code buffer offset overflow in code cache");
    return nullptr;
  }
  const size_t CodeOffset = AlignUp(PreCodeOffset, Utils::FEX_PAGE_SIZE);
  if (CodeOffset > CacheFile.size() || header.CodeBufferSize > CacheFile.size() - CodeOffset) {
    LogMan::Msg::EFmt("Truncated code buffer in code cache (offset {:#x}, size {:#x}, file {:#x})", CodeOffset, header.CodeBufferSize,
                      CacheFile.size());
    return nullptr;
  }
  Cursor = CacheFile.data() + CodeOffset;
  auto CodeDataInFile = std::span {Cursor, header.CodeBufferSize};

  // Validate trailing guest code page table bounds before publishing the cache.
  {
    auto* CodePagesCursor = CodeDataInFile.data() + CodeDataInFile.size_bytes();
    for (uint32_t i = 0; i < header.NumCodePages; ++i) {
      const size_t RemainingTail = static_cast<size_t>(FileEnd - CodePagesCursor);
      if (RemainingTail < 2 * sizeof(uint64_t)) {
        LogMan::Msg::EFmt("Truncated guest code page header {} in code cache", i);
        return nullptr;
      }
      uint64_t NumEntrypoints {};
      ::memcpy(&NumEntrypoints, CodePagesCursor + sizeof(uint64_t), sizeof(NumEntrypoints));
      CodePagesCursor += 2 * sizeof(uint64_t);
      const size_t RemainingEntries = static_cast<size_t>(FileEnd - CodePagesCursor);
      if (NumEntrypoints > RemainingEntries / sizeof(uint64_t)) {
        LogMan::Msg::EFmt("Truncated guest code page entrypoints {} in code cache", i);
        return nullptr;
      }
      CodePagesCursor += static_cast<size_t>(NumEntrypoints) * sizeof(uint64_t);
    }
  }

#ifndef _WIN32
  // Allocate target memory for post-relocation code. This is PROT_NONE until
  // the first execution, so that contents can be lazily populated in a
  // frontend-provided segfault handler. Round the reservation to host page
  // granularity so FinalizeCodePages can safely mremap tail host pages on
  // 16 KiB / 64 KiB kernels.
  const size_t HostPageSize = GetEffectiveCodeCacheHostPageSize();
  const size_t ReservedSize = AlignUp(static_cast<size_t>(header.CodeBufferSize), HostPageSize);
  void* CodeBufferAllocation = Allocator::mmap(nullptr, ReservedSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (CodeBufferAllocation == MAP_FAILED) {
    LogMan::Msg::EFmt("Failed to reserve target memory for code cache");
    return nullptr;
  }
  auto CodeBuffer = std::span {static_cast<std::byte*>(CodeBufferAllocation), header.CodeBufferSize};
#elif defined(_M_ARM64EC)
  // TODO: Implement lazy mapping on Windows
  // NOTE: The executed code must have MEM_EXTENDED_PARAMETER_EC_CODE set, so we can't operate on the mapped cache file directly
  constexpr size_t PMDSize16K = 32ULL * 1024 * 1024;
  constexpr size_t PMDSize4K = 2ULL * 1024 * 1024;
  const size_t Align =
    header.CodeBufferSize >= PMDSize16K ? PMDSize16K : (header.CodeBufferSize >= PMDSize4K ? PMDSize4K : Utils::FEX_PAGE_SIZE);
  void* CodeBufferAllocation = Allocator::VirtualAllocAligned(header.CodeBufferSize, Align, true);
  if (!CodeBufferAllocation) {
    LogMan::Msg::EFmt("Failed to allocate code cache memory");
    return nullptr;
  }
  Allocator::VirtualTHPControl(CodeBufferAllocation, header.CodeBufferSize, Allocator::THPControl::Enable);
  auto CodeBuffer = std::span {reinterpret_cast<std::byte*>(CodeBufferAllocation), header.CodeBufferSize};
#else // WoW64
  // TODO: Implement lazy mapping on Windows
  auto CodeBuffer = CodeDataInFile;
#endif

  auto Storage = FEXCore::Allocator::aligned_alloc(alignof(MappedCodeCacheFile), sizeof(MappedCodeCacheFile));
  return fextl::unique_ptr<MappedCodeCacheFile>(
    new (Storage) MappedCodeCacheFile {this, CacheFile, CodeDataInFile, CodeBuffer, BlockListStart, header.NumBlocks, header.NumCodePages,
                                       std::move(PageRelocationRanges), fextl::vector<bool>(NumPages), std::move(BlockStartOffsets), FileStartVA});
}

bool CodeCache::EnableLoadedSection(Core::InternalThreadState* Thread, MappedCodeCacheFile& Code, const ExecutableFileSectionInfo& BinarySection) {
  if (!EnableCodeCaching) {
    return true;
  }

  FEXCORE_PROFILE_SCOPED("EnableLoadedSection");

  // Read and filter block list from cache file into a flat page buffer (avoids per-block heap allocations).
  // TODO: Store section-ized BlockLists in cache file
  struct LoadedBlock {
    uint64_t Guest;
    uint64_t HostCode;
    size_t PagesOffset;
    size_t NumPages;
  };
  fextl::vector<LoadedBlock> BlockList;
  fextl::vector<uint64_t> FlatCodePages;
  BlockList.reserve(Code.NumBlocks);
  FlatCodePages.reserve(Code.NumBlocks);
  {
    const uint64_t FileStartVA = BinarySection.FileStartVA;
    const uint64_t MinGuest = BinarySection.BeginVA - FileStartVA;
    const uint64_t MaxGuestExclusive = BinarySection.EndVA - FileStartVA;
    auto* Cursor = Code.BlockListInFile;
    uint64_t PrevGuest = 0;
    for (uint32_t i = 0; i < Code.NumBlocks; ++i) {
      uint64_t Guest {};
      uint64_t HostCode {};
      uint64_t NumGuestPages {};
      ::memcpy(&Guest, Cursor, sizeof(Guest));
      Cursor += sizeof(Guest);
      ::memcpy(&HostCode, Cursor, sizeof(HostCode));
      Cursor += sizeof(HostCode);
      ::memcpy(&NumGuestPages, Cursor, sizeof(NumGuestPages));
      Cursor += sizeof(NumGuestPages);

      LOGMAN_THROW_A_FMT(i == 0 || PrevGuest <= Guest, "Expected sorted block list");
      PrevGuest = Guest;

      const size_t PagesBytes = static_cast<size_t>(NumGuestPages) * sizeof(uint64_t);
      if (Guest >= MinGuest && Guest < MaxGuestExclusive) {
        const size_t PagesOffset = FlatCodePages.size();
        for (size_t p = 0; p < NumGuestPages; ++p) {
          uint64_t Page {};
          ::memcpy(&Page, Cursor + p * sizeof(uint64_t), sizeof(Page));
          FlatCodePages.push_back(Page + FileStartVA);
        }
        BlockList.push_back({Guest, HostCode, PagesOffset, static_cast<size_t>(NumGuestPages)});
      }
#if !defined(ASSERTIONS_ENABLED) || !ASSERTIONS_ENABLED
      else if (Guest >= MaxGuestExclusive) {
        break;
      }
#endif
      Cursor += PagesBytes;
    }

    if (BlockList.empty()) {
      LogMan::Msg::IFmt("No blocks cached in this range, aborting");
      return true;
    }
  }

  LogMan::Msg::IFmt("Cache load: {:5} blocks; base={:#14x}; off={:#9x}-{:#09x}; {:016x} {}", BlockList.size(), BinarySection.FileStartVA,
                    BinarySection.BeginVA - BinarySection.FileStartVA, BinarySection.EndVA - BinarySection.FileStartVA,
                    BinarySection.FileInfo.FileId, BinarySection.FileInfo.Filename);

  if (EnableLazyCodeCaching) {
    LogMan::Msg::IFmt("            lazy mapping: base={:#14x} -> host={}; cache_source={}", BinarySection.FileStartVA,
                      fmt::ptr(Code.CodeBuffer.data()), fmt::ptr(Code.MappedFile.data()));
  }
  // Register blocks to LookupCache.
  // The host addresses will point into the protected code buffer, so that FEX
  // can lazily apply relocations on first execution of each page.
  auto CodeBuffer = CTX.GetLatest();
  {
    FEXCORE_PROFILE_SCOPED("Decode");
    auto& LookupCache = *CodeBuffer->LookupCache;
    auto WriteLock = LookupCache.AcquireWriteLock();

    for (const auto& Block : BlockList) {
      LOGMAN_THROW_A_FMT(Block.HostCode < Code.CodeBuffer.size_bytes(), "Host offset {:#x} out of range ({:#x})", Block.HostCode,
                         Code.CodeBuffer.size_bytes());
      auto HostCode = &Code.CodeBuffer[Block.HostCode];
      const std::span<const uint64_t> BlockPages {FlatCodePages.data() + Block.PagesOffset, Block.NumPages};
      LookupCache.AddBlockMapping(Block.Guest + BinarySection.FileStartVA, BlockPages, HostCode, WriteLock);
    }

    // Guest code pages
    auto* Cursor = Code.CodeBufferInFile.data() + Code.CodeBufferInFile.size_bytes();
    fextl::vector<uint64_t> Entrypoints;
    for (uint32_t i = 0; i < Code.NumCodePages; ++i) {
      uint64_t CodePage;
      memcpy(&CodePage, Cursor, sizeof(CodePage));
      CodePage += BinarySection.FileStartVA;
      Cursor += sizeof(CodePage);

      uint64_t NumEntrypoints;
      memcpy(&NumEntrypoints, Cursor, sizeof(NumEntrypoints));
      Cursor += sizeof(NumEntrypoints);

      Entrypoints.clear();
      Entrypoints.reserve(NumEntrypoints);
      for (uint64_t e = 0; e < NumEntrypoints; ++e) {
        uint64_t Entrypoint {};
        memcpy(&Entrypoint, Cursor + e * sizeof(uint64_t), sizeof(Entrypoint));
        Entrypoints.push_back(Entrypoint + BinarySection.FileStartVA);
      }
      Cursor += static_cast<size_t>(NumEntrypoints) * sizeof(uint64_t);

      if (LookupCache.AddBlockExecutableRange(Entrypoints, CodePage, FEXCore::Utils::FEX_PAGE_SIZE, WriteLock)) {
        CTX.SyscallHandler->MarkGuestExecutableRange(Thread, CodePage, FEXCore::Utils::FEX_PAGE_SIZE);
      }
    }
  }

#ifndef _WIN32
  if (!EnableLazyCodeCaching || EnableCodeCacheValidation) {
#else
  // TODO: Implement lazy mapping on Windows
  if (true) {
#endif
    auto Range = SelectCodeRangeToFinalize(Code, 0, Code.CodeBuffer.size_bytes() / Utils::FEX_PAGE_SIZE);
    FinalizeCodePages(Code, Range);
  }

  if (EnableCodeCacheValidation) {
    fextl::set<uint64_t> GuestBlocks, HostBlocks;
    for (const auto& Block : BlockList) {
      GuestBlocks.insert(Block.Guest + BinarySection.FileStartVA);
      HostBlocks.insert(Block.HostCode);
    }

    Validate(BinarySection, std::move(GuestBlocks), HostBlocks, Code);
  }

  return true;
}

} // namespace FEXCore::Context

namespace FEXCore {

static std::span<CPU::Relocation> SpanPageRelocations(const MappedCodeCacheFile& Code, size_t PageIndex) {
  auto [Offset, Count] = Code.PageRelocationRanges.at(PageIndex);
  return std::span {reinterpret_cast<FEXCore::CPU::Relocation*>(Code.MappedFile.data() + Offset), Count};
}

std::span<std::byte> AbstractCodeCache::SelectCodeRangeToFinalize(MappedCodeCacheFile& Code, size_t StartPage, size_t EndPage,
                                                                  size_t HostPageSize) {
  LOGMAN_THROW_A_FMT(StartPage < EndPage, "Invalid page range [{}, {})", StartPage, EndPage);
  LOGMAN_THROW_A_FMT(EndPage <= Code.NumPages(), "End page {} out of range ({})", EndPage, Code.NumPages());

  const size_t EffectiveHostPageSize = GetEffectiveCodeCacheHostPageSize(HostPageSize);
  const size_t PagesPerHostPage = std::max<size_t>(1, EffectiveHostPageSize / Utils::FEX_PAGE_SIZE);

  auto AlignToHostPages = [&]() {
    StartPage = AlignDown(StartPage, PagesPerHostPage);
    EndPage = std::min(Code.NumPages(), AlignUp(EndPage, PagesPerHostPage));
  };
  AlignToHostPages();

  // Include any pages that have relocations or block link records crossing
  // into the current page range, re-aligning to host-page boundaries so
  // FinalizeCodePages always operates on host-page-aligned windows that form
  // disjoint equivalence classes across concurrent faults.
  while (true) {
    const size_t PrevStart = StartPage;
    const size_t PrevEnd = EndPage;

    if (EndPage < Code.NumPages()) {
      auto PageRelocs = SpanPageRelocations(Code, EndPage - 1);
      if (!PageRelocs.empty()) {
        auto It = std::prev(PageRelocs.end());
        size_t RelocEnd = It->Header.Offset + 16 /* Upper bound for relocation size */;
        if (RelocEnd > EndPage * Utils::FEX_PAGE_SIZE) {
          ++EndPage;
          AlignToHostPages();
          continue;
        }
      }

      // Check for trailing block link
      {
        auto PageRelocs = SpanPageRelocations(Code, EndPage);
        if (!PageRelocs.empty() && PageRelocs.begin()->Header.Offset < EndPage * Utils::FEX_PAGE_SIZE + 0x18) {
          ++EndPage;
          AlignToHostPages();
          continue;
        }
      }
    }

    if (StartPage != 0) {
      auto PageRelocs = SpanPageRelocations(Code, StartPage - 1);
      if (!PageRelocs.empty()) {
        auto It = std::prev(PageRelocs.end());
        size_t RelocEnd = It->Header.Offset + 16 /* Upper bound for relocation size */;
        if (RelocEnd > StartPage * Utils::FEX_PAGE_SIZE) {
          --StartPage;
          AlignToHostPages();
          continue;
        }
      }

      // Check for trailing block link
      {
        auto PageRelocs = SpanPageRelocations(Code, StartPage);
        if (!PageRelocs.empty() && PageRelocs.begin()->Header.Offset < StartPage * Utils::FEX_PAGE_SIZE + 0x18) {
          --StartPage;
          AlignToHostPages();
          continue;
        }
      }
    }

    if (StartPage == PrevStart && EndPage == PrevEnd) {
      break;
    }
  }

  // Check if another thread already finalized this equivalence class.
  if (std::find(Code.LoadedPages.begin() + StartPage, Code.LoadedPages.begin() + EndPage, false) == Code.LoadedPages.begin() + EndPage) {
    return {};
  }

  return Code.CodeBuffer.subspan(StartPage * Utils::FEX_PAGE_SIZE, (EndPage - StartPage) * Utils::FEX_PAGE_SIZE);
}
} // namespace FEXCore

namespace FEXCore::Context {

void CodeCache::FinalizeCodePages(MappedCodeCacheFile& Code, std::span<std::byte> CodeRange) {
  const size_t StartOffset = CodeRange.data() - Code.CodeBuffer.data();
  const auto StartPage = StartOffset / Utils::FEX_PAGE_SIZE;
  const auto EndPage = StartPage + CodeRange.size_bytes() / Utils::FEX_PAGE_SIZE;
  const size_t Size = CodeRange.size_bytes();

  // None of the selected pages should be loaded at all; otherwise, SelectCodeRangeToFinalize returned inconsistent ranges
  LOGMAN_THROW_A_FMT(std::find(Code.LoadedPages.begin() + StartPage, Code.LoadedPages.begin() + EndPage, true) == Code.LoadedPages.begin() + EndPage,
                     "Inconsistent page load state");

  FEXCORE_PROFILE_SCOPED("FinalizeCodePages");

#ifndef _WIN32
  // Atomicity is critical when making the finalized code data visible.
  // We ensure this by remapping a temporary buffer onto the PROT_NONE
  // placeholder page in CodeBuffer. Some constraints to keep in mind are:
  // 1. Pages can't be write-only (readability is implicitly added), so
  //    we can't change CodeBuffer from PROT_NONE to PROT_WRITE even for just
  //    a short duration
  // 2. Naive mremap from CodeBufferInFile to CodeBuffer would leave a gap in
  //    the former, which would make cleanup overly complicated
  //
  // Due to (1), we can't apply relocations in place (CodeBufferInFile); at
  // least a secondary buffer is needed for execution (CodeBuffer).
  // Due to (2), a third buffer is temporarily allocated here and freed on
  // completion. The final code data is computed here and then the memory
  // is remapped onto CodeBuffer.
  const size_t HostPageSize = GetEffectiveCodeCacheHostPageSize();
  const size_t MapSize = AlignUp(Size, HostPageSize);
  LOGMAN_THROW_A_FMT((StartOffset % HostPageSize) == 0, "CodeRange start offset {:#x} is not aligned to host page size {:#x}", StartOffset,
                     HostPageSize);

  auto* Staging = reinterpret_cast<std::byte*>(Allocator::VirtualAlloc(nullptr, MapSize, true));
  if (!Staging) {
    ERROR_AND_DIE_FMT("Failed to allocate {} bytes of staging memory for code-cache finalization", MapSize);
  }

  // Copy code from the cache file to the staging buffer
  memcpy(Staging, Code.CodeBufferInFile.data() + StartOffset, Size);

  // Apply relocations using StartOffset as the CodeBuffer base offset so
  // absolute relocation offsets map to [0, Size) within Staging.
  auto StagingSpan = std::span {Staging, Size};
  for (size_t i = StartPage; i < EndPage; ++i) {
    auto PageRelocations = SpanPageRelocations(Code, i);
    if (!PageRelocations.empty() && !ApplyCodeRelocations(Code.GuestBase, StagingSpan, PageRelocations, false, StartOffset)) {
      Allocator::VirtualFree(Staging, MapSize);
      ERROR_AND_DIE_FMT("Failed to apply code-cache relocations for page {}", i);
    }
    Code.LoadedPages[i] = true;
  }

  // Atomically make the finalized code data visible by remapping the staging
  // buffer onto the requested CodeBuffer window. MREMAP_DONTUNMAP is used to
  // leave the old VA range reserved so that we can cleanly deallocate it
  // through Allocator.
  void* RemapResult = ::mremap(Staging, MapSize, MapSize, MREMAP_FIXED | MREMAP_MAYMOVE | MREMAP_DONTUNMAP, CodeRange.data());
  if (RemapResult == MAP_FAILED) {
    Allocator::VirtualFree(Staging, MapSize);
    ERROR_AND_DIE_FMT("{}: mremap failed: {}", __FUNCTION__, errno);
  }
  Allocator::VirtualFree(Staging, MapSize);

  // Release resident file pages fully contained within this finalized range,
  // aligned inward to host page boundaries so adjacent metadata is untouched.
  // This isn't VirtualDontNeed, because these pages must keep what is in the file, and they can just stay if the guest has locked them.
  const uintptr_t FileRangeStart = reinterpret_cast<uintptr_t>(Code.CodeBufferInFile.data() + StartOffset);
  const uintptr_t DontNeedStart = AlignUp(FileRangeStart, HostPageSize);
  const uintptr_t DontNeedEnd = AlignDown(FileRangeStart + Size, HostPageSize);
  if (DontNeedEnd > DontNeedStart) {
    ::madvise(reinterpret_cast<void*>(DontNeedStart), DontNeedEnd - DontNeedStart, MADV_DONTNEED);
  }
#else
  // TODO: Implement lazy mapping on Windows
#ifdef _M_ARM64EC
  memcpy(Code.CodeBuffer.data() + StartOffset, Code.CodeBufferInFile.data() + StartOffset, Size);
#endif
  for (size_t i = StartPage; i < EndPage; ++i) {
    auto PageRelocations = SpanPageRelocations(Code, i);
    if (!PageRelocations.empty() && !ApplyCodeRelocations(Code.GuestBase, Code.CodeBuffer, PageRelocations, false, 0)) {
      ERROR_AND_DIE_FMT("Failed to apply code-cache relocations for page {}", i);
    }
    Code.LoadedPages[i] = true;
  }
#endif

  ARMEmitter::Emitter::ClearICache(CodeRange.data(), Size);
}

} // namespace FEXCore::Context
