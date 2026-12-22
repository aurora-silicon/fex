// SPDX-License-Identifier: MIT
#pragma once
#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <elf.h>
#include <fcntl.h>
#include <limits>
#include <optional>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ELFContainer.h"

/*
  Simpler elf parser, checks for the elf MAGIC COOKIE
  and loads the phdrs
  Also keeps an fd open
*/

struct ELFParser {
  Elf64_Ehdr ehdr;
  fextl::vector<Elf64_Phdr> phdrs;
  std::optional<fextl::vector<Elf64_Shdr>> shdrs;
  ::ELFLoader::ELFContainer::ELFType type {::ELFLoader::ELFContainer::TYPE_NONE};

  fextl::string InterpreterElf;
  int fd {-1};

  static constexpr size_t NormalizeHostPageSize(long RawPageSize) {
    if (RawPageSize <= 0) {
      return FEXCore::Utils::FEX_PAGE_SIZE;
    }
    const size_t PageSize = static_cast<size_t>(RawPageSize);
    if (PageSize < FEXCore::Utils::FEX_PAGE_SIZE || (PageSize & (PageSize - 1)) != 0) {
      return FEXCore::Utils::FEX_PAGE_SIZE;
    }
    return PageSize;
  }

  static size_t DetectHostPageSize() {
    static const size_t HostPageSize = NormalizeHostPageSize(::sysconf(_SC_PAGESIZE));
    return HostPageSize;
  }

  static bool PreadExact(int FD, void* Buf, size_t Len, uint64_t Offset) {
    if (FD < 0 || Offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) ||
        Len > static_cast<size_t>(std::numeric_limits<ssize_t>::max())) {
      return false;
    }
    auto* Out = static_cast<uint8_t*>(Buf);
    size_t Done = 0;
    while (Done < Len) {
      const uint64_t CurOffset = Offset + Done;
      if (CurOffset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
        return false;
      }
      const ssize_t Read = ::pread(FD, Out + Done, Len - Done, static_cast<off_t>(CurOffset));
      if (Read < 0) {
        if (errno == EINTR) {
          continue;
        }
        return false;
      }
      if (Read == 0) {
        return false;
      }
      Done += static_cast<size_t>(Read);
    }
    return true;
  }

  static bool ComputeMappedSectionLayout(uint64_t Offset, size_t Size, uint64_t FileSize, size_t HostPageSize,
                                         uint64_t& PageAlignedBase, uint64_t& OffsetInPage, size_t& TotalSize) {
    const size_t PageSize = NormalizeHostPageSize(static_cast<long>(HostPageSize));
    if (Size == 0 || Offset > FileSize || Size > FileSize - Offset) {
      return false;
    }
    const uint64_t Base = FEXCore::AlignDown(Offset, PageSize);
    if (Base > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
      return false;
    }
    const uint64_t InPage = Offset - Base;
    uint64_t Total = 0;
    if (__builtin_add_overflow(InPage, static_cast<uint64_t>(Size), &Total) || Total > std::numeric_limits<size_t>::max()) {
      return false;
    }
    PageAlignedBase = Base;
    OffsetInPage = InPage;
    TotalSize = static_cast<size_t>(Total);
    return true;
  }

  bool ReadElf(int NewFD) {
    Closefd();
    static_assert(EI_CLASS == 4);

    fd = NewFD;
    type = ::ELFLoader::ELFContainer::TYPE_NONE;
    phdrs.clear();
    shdrs.reset();
    InterpreterElf.clear();

    if (fd == -1) {
      // Likely just doesn't exist
      return false;
    }

    // Get file size
    off_t Size = lseek(fd, 0, SEEK_END);

    if (Size < static_cast<off_t>(sizeof(uint8_t) * 5)) {
      // Likely invalid can't fit header
      return false;
    }
    const uint64_t FileSize = static_cast<uint64_t>(Size);

    // Reset to beginning
    if (lseek(fd, 0, SEEK_SET) == -1) {
      return false;
    }

    uint8_t header[5] {};
    if (!PreadExact(fd, header, sizeof(header), 0)) {
      LogMan::Msg::EFmt("Failed to read elf header from '{}'", fd);
      return false;
    }

    if (header[0] != ELFMAG0 || header[1] != ELFMAG1 || header[2] != ELFMAG2 || header[3] != ELFMAG3) {
      LogMan::Msg::EFmt("Elf header from '{}' doesn't match ELF MAGIC", fd);
      return false;
    }

    type = ::ELFLoader::ELFContainer::TYPE_OTHER_ELF;

    if (header[EI_CLASS] == ELFCLASS32) {
      Elf32_Ehdr hdr32 {};
      if (!PreadExact(fd, &hdr32, sizeof(hdr32), 0)) {
        LogMan::Msg::EFmt("Failed to read Ehdr32 from '{}'", fd);
        return false;
      }

      // do the sizes match up as expected?

      // check elf header
      if (hdr32.e_ehsize != sizeof(hdr32)) {
        LogMan::Msg::EFmt("Invalid e_ehsize32 from '{}'", fd);
        return false;
      }

      // check program header
      if (hdr32.e_phentsize != sizeof(Elf32_Phdr)) {
        LogMan::Msg::EFmt("Invalid e_phentsize32 from '{}'", fd);
        return false;
      }

      // Convert to 64 bit header
      for (int i = 0; i < EI_NIDENT; i++) {
        ehdr.e_ident[i] = hdr32.e_ident[i];
      }

#define COPY(name) ehdr.name = hdr32.name
      COPY(e_type);
      COPY(e_machine);
      COPY(e_version);
      COPY(e_entry);
      COPY(e_phoff);
      COPY(e_shoff);
      COPY(e_flags);
      COPY(e_ehsize);
      COPY(e_phentsize);
      COPY(e_phnum);
      COPY(e_shentsize);
      COPY(e_shnum);
      COPY(e_shstrndx);
#undef COPY

      if (ehdr.e_machine != EM_386) {
        LogMan::Msg::EFmt("Invalid e_machine from '{}'", fd);
        return false;
      }

      type = ::ELFLoader::ELFContainer::TYPE_X86_32;
    } else if (header[EI_CLASS] == ELFCLASS64) {
      if (!PreadExact(fd, &ehdr, sizeof(ehdr), 0)) {
        LogMan::Msg::EFmt("Failed to read Ehdr64 from '{}'", fd);
        return false;
      }

      // do the sizes match up as expected?

      // check elf header
      if (ehdr.e_ehsize != sizeof(ehdr)) {
        LogMan::Msg::EFmt("Invalid e_ehsize64 from '{}'", fd);
        return false;
      }

      // check program header
      if (ehdr.e_phentsize != sizeof(Elf64_Phdr)) {
        LogMan::Msg::EFmt("Invalid e_phentsize64 from '{}'", fd);
        return false;
      }

      if (ehdr.e_machine != EM_X86_64) {
        LogMan::Msg::EFmt("Invalid e_machine64 from '{}'", fd);
        return false;
      }

      type = ::ELFLoader::ELFContainer::TYPE_X86_64;
    } else {
      // Unexpected elf type
      LogMan::Msg::EFmt("Unexpected elf type from '{}'", fd);
      return false;
    }

    // sanity check program header count
    if (ehdr.e_phnum < 1 || ehdr.e_phnum > 65536 / ehdr.e_phentsize) {
      LogMan::Msg::EFmt("Too many program headers '{}'", fd);
      return false;
    }

    // sanity check program header offset size.
    const uint64_t PhdrBytes = static_cast<uint64_t>(ehdr.e_phentsize) * ehdr.e_phnum;
    if (ehdr.e_phoff > FileSize || PhdrBytes > (FileSize - ehdr.e_phoff)) {
      LogMan::Msg::EFmt("Program headers exceeds size of program");
      return false;
    }

    if (type == ::ELFLoader::ELFContainer::TYPE_X86_32) {
      fextl::vector<Elf32_Phdr> phdrs32(ehdr.e_phnum);

      if (!PreadExact(fd, phdrs32.data(), sizeof(Elf32_Phdr) * ehdr.e_phnum, ehdr.e_phoff)) {
        LogMan::Msg::EFmt("Failed to read phdr32 from '{}'", fd);
        return false;
      }

      // Convert to 64 bit program headers
      phdrs.resize(ehdr.e_phnum);

      for (int i = 0; i < ehdr.e_phnum; i++) {
#define COPY(name) phdrs[i].name = phdrs32[i].name

        COPY(p_type);
        COPY(p_offset);
        COPY(p_vaddr);
        COPY(p_paddr);
        COPY(p_filesz);
        COPY(p_memsz);
        COPY(p_flags);
        COPY(p_align);

#undef COPY
      }
    } else {
      phdrs.resize(ehdr.e_phnum);

      if (!PreadExact(fd, phdrs.data(), sizeof(Elf64_Phdr) * ehdr.e_phnum, ehdr.e_phoff)) {
        LogMan::Msg::EFmt("Failed to read phdr64 from '{}'", fd);
        return false;
      }
    }

    constexpr uint64_t MaxInterpSize = 65536;
    for (const auto& phdr : phdrs) {
      if (phdr.p_type == PT_INTERP) {
        if (phdr.p_filesz == 0 || phdr.p_filesz > MaxInterpSize || phdr.p_offset > FileSize ||
            phdr.p_filesz > (FileSize - phdr.p_offset)) {
          LogMan::Msg::EFmt("Invalid PT_INTERP bounds from '{}'", fd);
          return false;
        }
        InterpreterElf.resize(static_cast<size_t>(phdr.p_filesz));

        if (!PreadExact(fd, InterpreterElf.data(), InterpreterElf.size(), phdr.p_offset)) {
          InterpreterElf.clear();
          LogMan::Msg::EFmt("Failed to read interpreter from '{}'", fd);
          return false;
        }
      }
    }

    return true;
  }

  ptrdiff_t FileToVA(off_t FileOffset) const {
    if (FileOffset < 0) {
      return {};
    }
    const uint64_t Off = static_cast<uint64_t>(FileOffset);
    for (const auto& phdr : phdrs) {
      if (Off >= phdr.p_offset && (Off - phdr.p_offset) < phdr.p_filesz) {
        const uint64_t SectionFileOffset = Off - phdr.p_offset;

        if (SectionFileOffset < phdr.p_memsz) {
          return static_cast<ptrdiff_t>(SectionFileOffset + phdr.p_vaddr);
        }
      }
    }

    return {};
  }

  off_t VAToFile(ptrdiff_t VAOffset) const {
    if (VAOffset < 0) {
      return {};
    }
    const uint64_t VA = static_cast<uint64_t>(VAOffset);
    for (const auto& phdr : phdrs) {
      if (VA >= phdr.p_vaddr && (VA - phdr.p_vaddr) < phdr.p_memsz) {
        const uint64_t SectionVAOffset = VA - phdr.p_vaddr;

        if (SectionVAOffset < phdr.p_filesz) {
          return static_cast<off_t>(SectionVAOffset + phdr.p_offset);
        }
      }
    }

    return {};
  }

  bool ReadElf(const fextl::string& file) {
    int NewFD = ::open(file.c_str(), O_RDONLY);

    return ReadElf(NewFD);
  }

  /**
   * Checks if DT_TEXTREL/DF_TEXTREL exist in the PT_DYNAMIC segment.
   *
   * These indicate that the ELF has relocations that cover to read-only code
   * pages. The dynamic loader will temporarily map these pages as writeable
   * to apply the relocations.
   */
  bool HasCodeRelocations() const {
    if (fd == -1) {
      return false;
    }

    auto phdr_it = std::ranges::find_if(phdrs, [](auto& phdr) { return phdr.p_type == PT_DYNAMIC; });
    if (phdr_it == phdrs.end()) {
      return false;
    }

    if (type == ::ELFLoader::ELFContainer::TYPE_X86_32) {
      return HasCodeRelocations<Elf32_Dyn>(*phdr_it);
    } else {
      return HasCodeRelocations<Elf64_Dyn>(*phdr_it);
    }
  }

  template<typename Elf_Dyn>
  bool HasCodeRelocations(const Elf64_Phdr& phdr) const {
    constexpr size_t MaxDynamicEntries = 16384;
    struct stat St {};
    if (fstat(fd, &St) != 0 || St.st_size <= 0) {
      return false;
    }
    const uint64_t FileSize = static_cast<uint64_t>(St.st_size);
    if (phdr.p_filesz < sizeof(Elf_Dyn) || phdr.p_offset > FileSize) {
      return false;
    }

    const uint64_t AvailBytes = std::min<uint64_t>(phdr.p_filesz, FileSize - phdr.p_offset);
    const size_t EntryCount = std::min<size_t>(static_cast<size_t>(AvailBytes / sizeof(Elf_Dyn)), MaxDynamicEntries);
    if (EntryCount == 0) {
      return false;
    }

    const size_t ReadBytes = EntryCount * sizeof(Elf_Dyn);
    fextl::vector<Elf_Dyn> Entries(EntryCount);
    if (!PreadExact(fd, Entries.data(), ReadBytes, phdr.p_offset)) {
      return false;
    }

    for (auto& Entry : Entries) {
      if (Entry.d_tag == DT_NULL) {
        break;
      }
      if (Entry.d_tag == DT_TEXTREL) {
        return true;
      }
      if (Entry.d_tag == DT_FLAGS && (Entry.d_un.d_val & DF_TEXTREL)) {
        return true;
      }
    }

    return false;
  }

  /**
   * Iterates direct DT_NEEDED library names from the ELF's PT_DYNAMIC segment.
   * Stops early when Callback returns true. Rejects malformed offsets,
   * arithmetic overflows, and unterminated names, and caps dynamic-table and
   * string scans so hostile inputs cannot trigger unbounded work.
   *
   * Note: Only direct DT_NEEDED entries of the main executable are inspected;
   * transitive dependencies and dlopen()-loaded libraries are not resolved.
   */
  template<typename CallbackT>
  bool ForEachNeededLibrary(CallbackT&& Callback) const {
    constexpr size_t MaxLibNameLen = 256;
    if (fd == -1) {
      return false;
    }

    auto phdr_it = std::ranges::find_if(phdrs, [](const auto& phdr) { return phdr.p_type == PT_DYNAMIC; });
    if (phdr_it == phdrs.end()) {
      return false;
    }

    struct stat St {};
    if (fstat(fd, &St) != 0 || St.st_size <= 0) {
      return false;
    }
    const uint64_t FileSize = static_cast<uint64_t>(St.st_size);

    std::optional<DynamicNeededTable> Table;
    if (type == ::ELFLoader::ELFContainer::TYPE_X86_32) {
      Table = ReadDynamicNeededTable<Elf32_Dyn>(*phdr_it, FileSize);
    } else if (type == ::ELFLoader::ELFContainer::TYPE_X86_64) {
      Table = ReadDynamicNeededTable<Elf64_Dyn>(*phdr_it, FileSize);
    }
    if (!Table) {
      return false;
    }

    const auto StrTabFileOff = ResolveVARangeToFileOffset(Table->StrTabVA, Table->StrTabSize, FileSize);
    if (!StrTabFileOff) {
      return false;
    }

    fextl::string StrTab(static_cast<size_t>(Table->StrTabSize), '\0');
    if (pread(fd, StrTab.data(), StrTab.size(), static_cast<off_t>(*StrTabFileOff)) != static_cast<ssize_t>(StrTab.size())) {
      return false;
    }

    for (uint64_t Offset : Table->NeededOffsets) {
      if (Offset >= StrTab.size()) {
        continue;
      }
      const size_t Start = static_cast<size_t>(Offset);
      const size_t ScanLen = std::min<size_t>(MaxLibNameLen + 1, StrTab.size() - Start);
      const void* Nul = std::memchr(StrTab.data() + Start, '\0', ScanLen);
      if (!Nul) {
        continue;
      }
      const size_t NameLen = static_cast<const char*>(Nul) - (StrTab.data() + Start);
      if (NameLen != 0 && Callback(std::string_view {StrTab.data() + Start, NameLen})) {
        return true;
      }
    }

    return false;
  }

  struct MappedSection {
    const void* base {};
    const void* ptr {};
    size_t size {};
    size_t section_size {};
  };

  MappedSection MapSection(int fd, uint64_t offset, size_t Size, size_t HostPageSize = 0) {
    struct stat St {};
    if (fd < 0 || fstat(fd, &St) != 0 || St.st_size <= 0) {
      return {};
    }
    const size_t EffectivePageSize = HostPageSize ? HostPageSize : DetectHostPageSize();
    uint64_t PageAlignedBase = 0;
    uint64_t OffsetInPage = 0;
    size_t TotalSize = 0;
    if (!ComputeMappedSectionLayout(offset, Size, static_cast<uint64_t>(St.st_size), EffectivePageSize, PageAlignedBase, OffsetInPage, TotalSize)) {
      return {};
    }

    auto ptr = ::mmap(nullptr, TotalSize, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(PageAlignedBase));
    if (ptr == MAP_FAILED) {
      return {};
    }

    return MappedSection {
      .base = ptr,
      .ptr = reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(ptr) + OffsetInPage),
      .size = TotalSize,
      .section_size = Size,
    };
  }

  void FreeSection(MappedSection& section) {
    if (section.base != nullptr && section.size != 0) {
      ::munmap(const_cast<void*>(section.base), section.size);
    }
    section = {};
  }

  // Returns an ELF file's build-id if it exists.
  // Not all ELF files have a build id so it needs to be optional.
  fextl::vector<uint8_t> GetBuildID() {
    if (fd == -1 || !EnsureSectionHeadersLoaded()) {
      return {};
    }

    if (ehdr.e_shstrndx == SHN_UNDEF || ehdr.e_shstrndx >= shdrs->size()) {
      return {};
    }

    const Elf64_Shdr* StrHeader = &(*shdrs)[ehdr.e_shstrndx];
    auto SHStringSection = MapSection(fd, StrHeader->sh_offset, StrHeader->sh_size);
    if (SHStringSection.base == nullptr) {
      return {};
    }

    auto find_name = [&SHStringSection](uint32_t offset) -> std::string_view {
      if (offset >= SHStringSection.section_size) {
        return {};
      }
      const char* Start = reinterpret_cast<const char*>(SHStringSection.ptr) + offset;
      const size_t MaxLen = SHStringSection.section_size - offset;
      const void* Nul = std::memchr(Start, '\0', MaxLen);
      if (!Nul) {
        return {};
      }
      return std::string_view {Start, static_cast<size_t>(static_cast<const char*>(Nul) - Start)};
    };

    fextl::vector<uint8_t> BuildID {};

    for (const auto& shdr : *shdrs) {
      if (shdr.sh_type != SHT_NOTE || shdr.sh_size == 0) {
        continue;
      }

      auto SectionName = find_name(shdr.sh_name);
      if (SectionName != ".note.gnu.build-id") {
        continue;
      }

      auto BuildIDSection = MapSection(fd, shdr.sh_offset, shdr.sh_size);
      if (BuildIDSection.base == nullptr) {
        // Couldn't map
        break;
      }

      struct ELFNoteHeader {
        uint32_t NameSize;
        uint32_t DescSize;
        uint32_t Type;
      };
      static_assert(sizeof(ELFNoteHeader) == 12);

      const auto* Bytes = reinterpret_cast<const uint8_t*>(BuildIDSection.ptr);
      const size_t SectionSize = BuildIDSection.section_size;
      size_t Pos = 0;
      while (SectionSize - Pos >= sizeof(ELFNoteHeader)) {
        ELFNoteHeader Note {};
        std::memcpy(&Note, Bytes + Pos, sizeof(Note));

        const uint64_t NameAligned = (static_cast<uint64_t>(Note.NameSize) + 3ULL) & ~3ULL;
        const uint64_t DescAligned = (static_cast<uint64_t>(Note.DescSize) + 3ULL) & ~3ULL;
        const size_t RemainingAfterHeader = SectionSize - Pos - sizeof(ELFNoteHeader);
        if (Note.NameSize > RemainingAfterHeader || NameAligned > RemainingAfterHeader ||
            Note.DescSize > RemainingAfterHeader - NameAligned) {
          break;
        }

        const uint8_t* NamePtr = Bytes + Pos + sizeof(ELFNoteHeader);
        const uint8_t* DescPtr = NamePtr + NameAligned;
        if (Note.Type == NT_GNU_BUILD_ID && Note.NameSize == 4 && Note.DescSize > 0 && std::memcmp(NamePtr, "GNU\0", 4) == 0) {
          BuildID.insert(BuildID.end(), DescPtr, DescPtr + Note.DescSize);
          break;
        }

        const uint64_t Step = sizeof(ELFNoteHeader) + NameAligned + DescAligned;
        if (Step > SectionSize - Pos) {
          break;
        }
        Pos += static_cast<size_t>(Step);
      }

      FreeSection(BuildIDSection);

      if (!BuildID.empty()) {
        // Found the build-id.
        break;
      }
    }

    FreeSection(SHStringSection);
    return BuildID;
  }

  /**
   * Parses relocation sections (SHT_REL/SHT_RELA) and returns a map of
   * offsets to relocations that FEX's JIT must know about.
   */
  fextl::robin_map<uint32_t, FEXCore::GuestRelocationType> PopulateRelocations() {
    if (fd == -1 || !EnsureSectionHeadersLoaded()) {
      return {};
    }

    struct stat St {};
    if (fstat(fd, &St) != 0 || St.st_size <= 0) {
      return {};
    }
    const uint64_t FileSize = static_cast<uint64_t>(St.st_size);

    fextl::robin_map<uint32_t, FEXCore::GuestRelocationType> Relocations;
    bool Is32Bit = (type == ::ELFLoader::ELFContainer::TYPE_X86_32);

    for (const auto& shdr : *shdrs) {
      if (shdr.sh_entsize == 0 || shdr.sh_offset > FileSize || shdr.sh_size > (FileSize - shdr.sh_offset)) {
        continue;
      }

      if (!Is32Bit) {
        if (shdr.sh_type == SHT_REL) {
          LOGMAN_THROW_A_FMT(false, "Unexpected relocation section type");
        } else if (shdr.sh_type == SHT_RELA) {
          if (shdr.sh_entsize != sizeof(Elf64_Rela)) {
            continue;
          }
          const size_t EntryCount = static_cast<size_t>(shdr.sh_size / sizeof(Elf64_Rela));
          const size_t ReadBytes = EntryCount * sizeof(Elf64_Rela);
          fextl::vector<Elf64_Rela> Entries(EntryCount);
          if (ReadBytes != 0 && !PreadExact(fd, Entries.data(), ReadBytes, shdr.sh_offset)) {
            continue;
          }
          for (auto& Entry : Entries) {
            auto RelocType = ClassifyRelocation64(ELF64_R_TYPE(Entry.r_info));
            if (RelocType) {
              Relocations.emplace(static_cast<uint32_t>(Entry.r_offset), *RelocType);
            }
          }
        }
      } else {
        if (shdr.sh_type == SHT_REL) {
          if (shdr.sh_entsize != sizeof(Elf32_Rel)) {
            continue;
          }
          const size_t EntryCount = static_cast<size_t>(shdr.sh_size / sizeof(Elf32_Rel));
          const size_t ReadBytes = EntryCount * sizeof(Elf32_Rel);
          fextl::vector<Elf32_Rel> Entries(EntryCount);
          if (ReadBytes != 0 && !PreadExact(fd, Entries.data(), ReadBytes, shdr.sh_offset)) {
            continue;
          }
          for (auto& Entry : Entries) {
            auto RelocType = ClassifyRelocation32(ELF32_R_TYPE(Entry.r_info));
            if (RelocType) {
              Relocations.emplace(static_cast<uint32_t>(Entry.r_offset), *RelocType);
            }
          }
        } else if (shdr.sh_type == SHT_RELA) {
          if (shdr.sh_entsize != sizeof(Elf32_Rela)) {
            continue;
          }
          const size_t EntryCount = static_cast<size_t>(shdr.sh_size / sizeof(Elf32_Rela));
          const size_t ReadBytes = EntryCount * sizeof(Elf32_Rela);
          fextl::vector<Elf32_Rela> Entries(EntryCount);
          if (ReadBytes != 0 && !PreadExact(fd, Entries.data(), ReadBytes, shdr.sh_offset)) {
            continue;
          }
          for (auto& Entry : Entries) {
            auto RelocType = ClassifyRelocation32(ELF32_R_TYPE(Entry.r_info));
            if (RelocType) {
              Relocations.emplace(static_cast<uint32_t>(Entry.r_offset), *RelocType);
            }
          }
        }
      }
    }

    return Relocations;
  }

  /**
   * Returns underlying 32-bit relocation entries.
   * SHT_REL entries are implicitly converted to Elf32_Rela.
   */
  fextl::vector<Elf32_Rela> ReadRawRelocations32() {
    if (fd == -1 || type != ::ELFLoader::ELFContainer::TYPE_X86_32 || !EnsureSectionHeadersLoaded()) {
      return {};
    }

    struct stat St {};
    if (fstat(fd, &St) != 0 || St.st_size <= 0) {
      return {};
    }
    const uint64_t FileSize = static_cast<uint64_t>(St.st_size);

    // Load dynamic symbol table (find SHT_DYNSYM section)
    fextl::vector<Elf32_Sym> DynSyms;
    auto DynsymHeader = std::ranges::find_if(*shdrs, [](auto& shdr) { return shdr.sh_type == SHT_DYNSYM; });
    if (DynsymHeader != shdrs->end() && DynsymHeader->sh_offset <= FileSize &&
        DynsymHeader->sh_size <= (FileSize - DynsymHeader->sh_offset)) {
      const size_t SymCount = static_cast<size_t>(DynsymHeader->sh_size / sizeof(Elf32_Sym));
      const size_t ReadBytes = SymCount * sizeof(Elf32_Sym);
      DynSyms.resize(SymCount);
      if (ReadBytes != 0 && !PreadExact(fd, DynSyms.data(), ReadBytes, DynsymHeader->sh_offset)) {
        DynSyms.clear();
      }
    }

    fextl::vector<Elf32_Rela> Result;
    for (const auto& shdr : *shdrs) {
      if (shdr.sh_entsize == 0 || shdr.sh_offset > FileSize || shdr.sh_size > (FileSize - shdr.sh_offset)) {
        continue;
      }

      if (shdr.sh_type == SHT_REL) {
        if (shdr.sh_entsize != sizeof(Elf32_Rel)) {
          continue;
        }
        const size_t EntryCount = static_cast<size_t>(shdr.sh_size / sizeof(Elf32_Rel));
        const size_t ReadBytes = EntryCount * sizeof(Elf32_Rel);
        fextl::vector<Elf32_Rel> Entries(EntryCount);
        if (ReadBytes != 0 && !PreadExact(fd, Entries.data(), ReadBytes, shdr.sh_offset)) {
          continue;
        }
        for (auto& Entry : Entries) {
          auto Sym = ELF32_R_SYM(Entry.r_info);
          int32_t Addend = (Sym < DynSyms.size()) ? static_cast<int32_t>(DynSyms[Sym].st_value) : 0;
          Result.push_back(Elf32_Rela {Entry.r_offset, Entry.r_info, Addend});
        }
      } else if (shdr.sh_type == SHT_RELA) {
        if (shdr.sh_entsize != sizeof(Elf32_Rela)) {
          continue;
        }
        const size_t EntryCount = static_cast<size_t>(shdr.sh_size / sizeof(Elf32_Rela));
        const size_t ReadBytes = EntryCount * sizeof(Elf32_Rela);
        fextl::vector<Elf32_Rela> Entries(EntryCount);
        if (ReadBytes != 0 && !PreadExact(fd, Entries.data(), ReadBytes, shdr.sh_offset)) {
          continue;
        }
        Result.insert(Result.end(), Entries.begin(), Entries.end());
      }
    }

    return Result;
  }

  void Closefd() {
    if (fd != -1) {
      close(fd);
      fd = -1;
    }
  }

  ~ELFParser() {
    Closefd();
  }

private:
  struct DynamicNeededTable {
    uint64_t StrTabVA {};
    uint64_t StrTabSize {};
    fextl::vector<uint64_t> NeededOffsets {};
  };

  template<typename Elf_Dyn>
  std::optional<DynamicNeededTable> ReadDynamicNeededTable(const Elf64_Phdr& phdr, uint64_t FileSize) const {
    constexpr size_t MaxDynamicEntries = 16384;
    constexpr size_t MaxNeededEntries = 4096;
    constexpr uint64_t MaxStrTabBytes = 16ULL * 1024 * 1024;

    if (phdr.p_filesz < sizeof(Elf_Dyn) || phdr.p_offset > FileSize || phdr.p_offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
      return std::nullopt;
    }

    const uint64_t AvailDynBytes = std::min<uint64_t>(phdr.p_filesz, FileSize - phdr.p_offset);
    const size_t EntryCount = std::min<size_t>(static_cast<size_t>(AvailDynBytes / sizeof(Elf_Dyn)), MaxDynamicEntries);
    if (EntryCount == 0) {
      return std::nullopt;
    }

    const size_t ReadBytes = EntryCount * sizeof(Elf_Dyn);
    fextl::vector<Elf_Dyn> Entries(EntryCount);
    if (pread(fd, Entries.data(), ReadBytes, static_cast<off_t>(phdr.p_offset)) != static_cast<ssize_t>(ReadBytes)) {
      return std::nullopt;
    }

    DynamicNeededTable Table {};
    bool HasStrTab = false;
    bool HasStrSz = false;
    for (const auto& Entry : Entries) {
      if (Entry.d_tag == DT_NULL) {
        break;
      }
      if (Entry.d_tag == DT_STRTAB) {
        Table.StrTabVA = static_cast<uint64_t>(Entry.d_un.d_ptr);
        HasStrTab = true;
      } else if (Entry.d_tag == DT_STRSZ) {
        Table.StrTabSize = static_cast<uint64_t>(Entry.d_un.d_val);
        HasStrSz = true;
      } else if (Entry.d_tag == DT_NEEDED && Table.NeededOffsets.size() < MaxNeededEntries) {
        Table.NeededOffsets.push_back(static_cast<uint64_t>(Entry.d_un.d_val));
      }
    }

    if (!HasStrTab || !HasStrSz || Table.StrTabSize == 0 || Table.StrTabSize > MaxStrTabBytes || Table.NeededOffsets.empty()) {
      return std::nullopt;
    }
    return Table;
  }

  std::optional<uint64_t> ResolveVARangeToFileOffset(uint64_t VA, uint64_t Size, uint64_t FileSize) const {
    for (const auto& LoadPhdr : phdrs) {
      if (LoadPhdr.p_type != PT_LOAD || LoadPhdr.p_filesz == 0) {
        continue;
      }
      if (VA >= LoadPhdr.p_vaddr && (VA - LoadPhdr.p_vaddr) < LoadPhdr.p_filesz) {
        const uint64_t Delta = VA - LoadPhdr.p_vaddr;
        uint64_t FileOff = 0;
        if (Size <= LoadPhdr.p_filesz - Delta && !__builtin_add_overflow(LoadPhdr.p_offset, Delta, &FileOff) && FileOff <= FileSize &&
            Size <= FileSize - FileOff && FileOff <= static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
          return FileOff;
        }
      }
    }
    return std::nullopt;
  }

  /// Returns true if loading section headers succeeded
  bool EnsureSectionHeadersLoaded() {
    if (shdrs.has_value()) {
      return !shdrs->empty();
    }

    if (fd == -1 || ehdr.e_shoff == 0 || ehdr.e_shnum == 0) {
      shdrs.emplace();
      return false;
    }

    struct stat St {};
    if (fstat(fd, &St) != 0 || St.st_size <= 0) {
      shdrs.emplace();
      return false;
    }
    const uint64_t FileSize = static_cast<uint64_t>(St.st_size);
    const size_t ExpectedShdrSize = (type == ::ELFLoader::ELFContainer::TYPE_X86_64) ? sizeof(Elf64_Shdr) : sizeof(Elf32_Shdr);
    if (ehdr.e_shentsize != ExpectedShdrSize) {
      shdrs.emplace();
      return false;
    }

    const uint64_t TotalBytes = static_cast<uint64_t>(ehdr.e_shnum) * ExpectedShdrSize;
    if (ehdr.e_shoff > FileSize || TotalBytes > (FileSize - ehdr.e_shoff)) {
      shdrs.emplace();
      return false;
    }

    if (type == ::ELFLoader::ELFContainer::TYPE_X86_64) {
      shdrs.emplace(ehdr.e_shnum);
      if (!PreadExact(fd, shdrs->data(), static_cast<size_t>(TotalBytes), ehdr.e_shoff)) {
        shdrs->clear();
        return false;
      }
    } else {
      fextl::vector<Elf32_Shdr> shdrs32(ehdr.e_shnum);
      if (!PreadExact(fd, shdrs32.data(), static_cast<size_t>(TotalBytes), ehdr.e_shoff)) {
        shdrs.emplace();
        return false;
      }

      shdrs.emplace(ehdr.e_shnum);
      for (int i = 0; i < ehdr.e_shnum; i++) {
#define COPY(name) (*shdrs)[i].name = shdrs32[i].name
        COPY(sh_name);
        COPY(sh_type);
        COPY(sh_flags);
        COPY(sh_addr);
        COPY(sh_offset);
        COPY(sh_size);
        COPY(sh_link);
        COPY(sh_info);
        COPY(sh_addralign);
        COPY(sh_entsize);
#undef COPY
      }
    }

    return !shdrs->empty();
  }

  static std::optional<FEXCore::GuestRelocationType> ClassifyRelocation32(uint32_t Type) {
    if (Type == R_386_RELATIVE || Type == R_386_32) {
      return FEXCore::GuestRelocationType::Rel32;
    } else if (Type == R_386_PC32) {
      // Currently not handled
      return FEXCore::GuestRelocationType::Skip;
    } else if (Type == R_386_TLS_TPOFF) {
      // Currently not handled
      return FEXCore::GuestRelocationType::Skip;
    }
    return std::nullopt;
  }

  static std::optional<FEXCore::GuestRelocationType> ClassifyRelocation64(uint32_t Type) {
    if (Type == R_X86_64_RELATIVE || Type == R_X86_64_64) {
      return FEXCore::GuestRelocationType::Rel64;
    } else if (Type == R_X86_64_32) {
      return FEXCore::GuestRelocationType::Rel32;
    }
    return std::nullopt;
  }
};
