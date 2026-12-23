// SPDX-License-Identifier: MIT
#include "VDSO_Image.h"

#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <elf.h>
#include <initializer_list>
#include <utility>

namespace FEX::VDSO {
namespace {
  struct ELF64 {
    using Ehdr = Elf64_Ehdr;
    using Phdr = Elf64_Phdr;
    using Shdr = Elf64_Shdr;
    using Sym = Elf64_Sym;
    using Dyn = Elf64_Dyn;
    using Addr = Elf64_Addr;
    constexpr static bool Is64Bit = true;
    constexpr static std::string_view SOName = "linux-vdso.so.1";
  };

  struct ELF32 {
    using Ehdr = Elf32_Ehdr;
    using Phdr = Elf32_Phdr;
    using Shdr = Elf32_Shdr;
    using Sym = Elf32_Sym;
    using Dyn = Elf32_Dyn;
    using Addr = Elf32_Addr;
    constexpr static bool Is64Bit = false;
    constexpr static std::string_view SOName = "linux-gate.so.1";
  };

  uint32_t SysVHash(std::string_view Name) {
    uint32_t Hash {};
    for (const uint8_t Char : Name) {
      Hash = (Hash << 4) + Char;
      Hash ^= (Hash >> 24) & 0xf0;
      Hash &= 0x0fff'ffff;
    }
    return Hash;
  }

  uint32_t GNUHash(std::string_view Name) {
    uint32_t Hash {5381};
    for (const uint8_t Char : Name) {
      Hash = Hash * 33 + Char;
    }
    return Hash;
  }

  class ByteBuffer final {
  public:
    uint32_t Size() const {
      return Data.size();
    }

    // Returns the offset of what comes next.
    uint32_t Align(uint32_t Alignment, uint8_t Fill = 0) {
      Data.resize(FEXCore::AlignUp(Data.size(), Alignment), Fill);
      return Size();
    }

    uint32_t Append(const void* Bytes, size_t Count) {
      const uint32_t Offset = Size();
      Data.resize(Offset + Count);
      memcpy(Data.data() + Offset, Bytes, Count);
      return Offset;
    }

    uint32_t Append(std::initializer_list<uint8_t> Bytes) {
      return Append(Bytes.begin(), Bytes.size());
    }

    template<typename T>
    uint32_t AppendValue(const T& Value) {
      return Append(&Value, sizeof(Value));
    }

    // With the zero at its end.
    uint32_t AppendString(std::string_view String) {
      const uint32_t Offset = Append(String.data(), String.size());
      Append({0});
      return Offset;
    }

    template<typename T>
    void Set(uint32_t Offset, const T& Value) {
      memcpy(Data.data() + Offset, &Value, sizeof(Value));
    }

    fextl::vector<uint8_t> Data;
  };

  template<typename ELF>
  class ImageBuilder final {
  public:
    VDSOImage Build(std::span<const ThunkedFunction> Functions) {
      // This runs at the start of each process, so don't make it grow step by step.
      Image.Data.reserve(FEXCore::Utils::FEX_PAGE_SIZE);
      Image.Data.resize(sizeof(typename ELF::Ehdr) + NumProgramHeaders * sizeof(typename ELF::Phdr));

      VDSOImage Result {};
      EmitText(Functions, &Result);
      EmitSymbols();
      EmitUnwindInfo();
      EmitDynamic();
      EmitHeaders();
      Result.Data = std::move(Image.Data);
      return Result;
    }

  private:
    using Word = typename ELF::Addr;

    enum : uint16_t {
      VERSION_BASE = 1,
      VERSION_LINUX_2_6 = 2,
      VERSION_LINUX_2_5 = 3,
    };
    constexpr static uint32_t NumVersions = ELF::Is64Bit ? 2 : 3;
    constexpr static uint32_t NumProgramHeaders = 3;

    struct Symbol {
      std::string_view Name;
      uint32_t Offset;
      uint32_t Size;
      uint8_t Bind;
      uint16_t Version;
    };

    // Where the return address of a function is. In between, the stack is FrameSize bytes lower.
    struct UnwindEntry {
      uint32_t Offset;
      uint32_t Size;
      uint32_t FrameSize {};
      uint32_t FrameBegin {};
      uint32_t FrameEnd {};
    };

    ByteBuffer Image;
    fextl::vector<Symbol> Symbols;
    fextl::vector<UnwindEntry> UnwindEntries;
    fextl::vector<typename ELF::Shdr> Sections {typename ELF::Shdr {}};
    ByteBuffer SectionNames {.Data = {0}};
    uint32_t Entry {};

    // Sections that others refer to.
    uint32_t DynSymIndex {};
    uint32_t DynStrIndex {};

    uint32_t AddSection(std::string_view Name, uint32_t Type, uint32_t Flags, uint32_t Offset, uint32_t EntrySize = 0, uint32_t Link = 0,
                        uint32_t Info = 0, uint32_t Alignment = sizeof(Word)) {
      typename ELF::Shdr Header {};
      Header.sh_name = SectionNames.AppendString(Name);
      Header.sh_type = Type;
      Header.sh_flags = Flags;
      Header.sh_addr = (Flags & SHF_ALLOC) ? Offset : 0;
      Header.sh_offset = Offset;
      Header.sh_size = Image.Size() - Offset;
      Header.sh_link = Link;
      Header.sh_info = Info;
      Header.sh_addralign = Alignment;
      Header.sh_entsize = EntrySize;
      Sections.push_back(Header);
      return Sections.size() - 1;
    }

    const typename ELF::Shdr& FindSection(uint32_t Type) const {
      const auto It = std::find_if(Sections.begin(), Sections.end(), [Type](const auto& Section) { return Section.sh_type == Type; });
      LOGMAN_THROW_A_FMT(It != Sections.end(), "vDSO without section type {:x}", Type);
      return *It;
    }

    uint32_t BeginFunction() {
      // At least one byte between two functions, see EmitSignalReturn. INT3, as nothing runs it.
      Image.Append({0xcc});
      return Image.Align(16, 0xcc);
    }

    void AddFunction(std::string_view Name, uint32_t Offset, uint16_t Version = VERSION_LINUX_2_6) {
      Symbols.push_back({Name, Offset, Image.Size() - Offset, STB_GLOBAL, Version});
    }

    void AddVDSOFunction(std::string_view Name, uint32_t Offset) {
      AddFunction(Name, Offset);
      if constexpr (ELF::Is64Bit) {
        // Here the kernel also has the names of the C library, as weak symbols.
        Name.remove_prefix(std::string_view {"__vdso_"}.size());
        Symbols.push_back({Name, Offset, Image.Size() - Offset, STB_WEAK, VERSION_LINUX_2_6});
      }
    }

    void EmitText(std::span<const ThunkedFunction> Functions, VDSOImage* Result) {
      const uint32_t Text = Image.Align(16);

      for (const auto& Function : Functions) {
        EmitThunkedFunction(Function);
      }
      EmitGetCPU();

      if constexpr (!ELF::Is64Bit) {
        // AT_SYSINFO points here. It can't use SYSENTER, as that has to come back to an address that the kernel knows.
        Entry = BeginFunction();
        Image.Append({0xcd, 0x80}); // int 0x80
        Image.Append({0xc3});       // ret
        AddFunction("__kernel_vsyscall", Entry, VERSION_LINUX_2_5);
        UnwindEntries.push_back({Entry, Image.Size() - Entry});

        EmitSignalReturn(Result);
      }

      Result->CallbackRet = BeginFunction();
      Image.Append({0x0f, 0x3e}); // CALLBACKRET, an instruction of FEX

      AddSection(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, Text, 0, 0, 0, 16);
    }

    void EmitThunkedFunction(const ThunkedFunction& Function) {
      // FEX runs the host's function, then it returns from this one.
      const uint32_t Thunk = BeginFunction();
      Image.Append({0x0f, 0x3f});
      Image.AppendValue(Function.Thunk);
      UnwindEntries.push_back({Thunk, Image.Size() - Thunk});

      const uint32_t Offset = BeginFunction();
      const auto CallThunk = [this, Thunk] {
        Image.Append({0xe8});
        Image.AppendValue<int32_t>(Thunk - (Image.Size() + 4));
      };

      if constexpr (ELF::Is64Bit) {
        LOGMAN_THROW_A_FMT(Function.NumArgs <= 5, "Too many arguments");
        constexpr std::array<std::array<uint8_t, 4>, 5> StoreArg {{
          {0x48, 0x89, 0x7c, 0x24}, // mov [rsp + disp8], rdi
          {0x48, 0x89, 0x74, 0x24}, // mov [rsp + disp8], rsi
          {0x48, 0x89, 0x54, 0x24}, // mov [rsp + disp8], rdx
          {0x48, 0x89, 0x4c, 0x24}, // mov [rsp + disp8], rcx
          {0x4c, 0x89, 0x44, 0x24}, // mov [rsp + disp8], r8
        }};

        // The return address is on the stack too, and together they keep it aligned to 16 bytes.
        const uint8_t ResultOffset = Function.NumArgs * 8;
        const uint8_t FrameSize = FEXCore::AlignUp(ResultOffset + 16, 16) - 8;

        Image.Append({0x48, 0x83, 0xec, FrameSize}); // sub rsp, FrameSize
        const uint32_t FrameBegin = Image.Size();
        for (uint32_t i = 0; i < Function.NumArgs; ++i) {
          Image.AppendValue(StoreArg[i]);
          Image.Append({static_cast<uint8_t>(i * 8)});
        }
        Image.Append({0x48, 0x89, 0xe7}); // mov rdi, rsp
        CallThunk();
        const uint8_t Code[] = {
          0x48, 0x8b, 0x44, 0x24,      ResultOffset, // mov rax, [rsp + ResultOffset]
          0x48, 0x83, 0xc4, FrameSize,               // add rsp, FrameSize
        };
        Image.Append(Code, sizeof(Code));
        const uint32_t FrameEnd = Image.Size();
        Image.Append({0xc3}); // ret
        UnwindEntries.push_back({Offset, Image.Size() - Offset, FrameSize, FrameBegin, FrameEnd});
      } else {
        // The arguments are on the stack already, and a function may change its own arguments.
        Image.Append({0x8d, 0x4c, 0x24, 0x04}); // lea ecx, [esp + 4]
        CallThunk();
        const uint8_t Code[] = {
          0x8b, 0x44, 0x24, 0x04, // mov eax, [esp + 4]
          0xc3,                   // ret
        };
        Image.Append(Code, sizeof(Code));
        UnwindEntries.push_back({Offset, Image.Size() - Offset});
      }

      AddVDSOFunction(Function.Name, Offset);
    }

    // int getcpu(unsigned* cpu, unsigned* node, void* unused)
    // The JIT knows both numbers, so this doesn't need the host's function.
    void EmitGetCPU() {
      const uint32_t Offset = BeginFunction();
      if constexpr (ELF::Is64Bit) {
        const uint8_t Code[] = {
          0xf3, 0x0f, 0xc7, 0xf8,             // rdpid rax
          0x48, 0x85, 0xff,                   // test rdi, rdi
          0x74, 0x0a,                         // je 1f
          0x89, 0xc1,                         // mov ecx, eax
          0x81, 0xe1, 0xff, 0x0f, 0x00, 0x00, // and ecx, 0xfff
          0x89, 0x0f,                         // mov [rdi], ecx
          0x48, 0x85, 0xf6,                   // 1: test rsi, rsi
          0x74, 0x05,                         // je 2f
          0xc1, 0xe8, 0x0c,                   // shr eax, 12
          0x89, 0x06,                         // mov [rsi], eax
          0x31, 0xc0,                         // 2: xor eax, eax
          0xc3,                               // ret
        };
        Image.Append(Code, sizeof(Code));
      } else {
        const uint8_t Code[] = {
          0xf3, 0x0f, 0xc7, 0xf8,             // rdpid eax
          0x8b, 0x54, 0x24, 0x04,             // mov edx, [esp + 4]
          0x85, 0xd2,                         // test edx, edx
          0x74, 0x0a,                         // je 1f
          0x89, 0xc1,                         // mov ecx, eax
          0x81, 0xe1, 0xff, 0x0f, 0x00, 0x00, // and ecx, 0xfff
          0x89, 0x0a,                         // mov [edx], ecx
          0x8b, 0x54, 0x24, 0x08,             // 1: mov edx, [esp + 8]
          0x85, 0xd2,                         // test edx, edx
          0x74, 0x05,                         // je 2f
          0xc1, 0xe8, 0x0c,                   // shr eax, 12
          0x89, 0x02,                         // mov [edx], eax
          0x31, 0xc0,                         // 2: xor eax, eax
          0xc3,                               // ret
        };
        Image.Append(Code, sizeof(Code));
      }
      UnwindEntries.push_back({Offset, Image.Size() - Offset});
      AddVDSOFunction("__vdso_getcpu", Offset);
    }

    // Unwinders and debuggers know these by their bytes, so they have to be the same as in the kernel. They have no unwind information, as
    // that would have to describe a signal frame. An unwinder looks for the function one byte in front of a return address, so there must
    // be a byte between them and the function before.
    void EmitSignalReturn(VDSOImage* Result) {
      Result->SigReturn = BeginFunction();
      const uint8_t SigReturnCode[] = {
        0x58,                         // pop eax
        0xb8, 0x77, 0x00, 0x00, 0x00, // mov eax, 0x77
        0xcd, 0x80,                   // int 0x80
        0x90,                         // nop
      };
      Image.Append(SigReturnCode, sizeof(SigReturnCode));
      AddFunction("__kernel_sigreturn", Result->SigReturn, VERSION_LINUX_2_5);

      Result->RTSigReturn = BeginFunction();
      const uint8_t RTSigReturnCode[] = {
        0xb8, 0xad, 0x00, 0x00, 0x00, // mov eax, 0xad
        0xcd, 0x80,                   // int 0x80
      };
      Image.Append(RTSigReturnCode, sizeof(RTSigReturnCode));
      AddFunction("__kernel_rt_sigreturn", Result->RTSigReturn, VERSION_LINUX_2_5);
    }

    void EmitSymbols() {
      // The first symbol is always an empty one.
      const uint32_t NumSymbols = Symbols.size() + 1;
      const uint32_t TextIndex = Sections.size() - 1;
      const uint32_t FirstSection = Sections.size();
      DynSymIndex = FirstSection + 2;
      DynStrIndex = FirstSection + 3;

      // Two hash tables, as some C libraries and Go know only one of them. A single chain is enough for this few symbols.
      uint32_t Offset = Image.Align(sizeof(Word));
      Image.AppendValue(std::array<uint32_t, 3> {1, NumSymbols, 1});
      for (uint32_t i = 0; i < NumSymbols; ++i) {
        Image.AppendValue<uint32_t>(i == 0 || i == NumSymbols - 1 ? 0 : i + 1);
      }
      AddSection(".hash", SHT_HASH, SHF_ALLOC, Offset, sizeof(uint32_t), DynSymIndex);

      Offset = Image.Align(sizeof(Word));
      // Buckets, first symbol in the table, size of the bloom filter, shift of the bloom filter
      Image.AppendValue(std::array<uint32_t, 4> {1, 1, 1, 0});
      // A filter that lets everything through
      Image.AppendValue<Word>(~Word {});
      Image.AppendValue<uint32_t>(1);
      for (const auto& Item : Symbols) {
        // The lowest bit marks the end of the chain.
        Image.AppendValue<uint32_t>((GNUHash(Item.Name) & ~1U) | (&Item == &Symbols.back() ? 1 : 0));
      }
      AddSection(".gnu.hash", SHT_GNU_HASH, SHF_ALLOC, Offset, 0, DynSymIndex);

      ByteBuffer Strings {.Data = {0}};
      Offset = Image.Align(sizeof(Word));
      Image.AppendValue(typename ELF::Sym {});
      for (const auto& Item : Symbols) {
        typename ELF::Sym Sym {};
        Sym.st_name = Strings.AppendString(Item.Name);
        Sym.st_info = ELF64_ST_INFO(Item.Bind, STT_FUNC);
        Sym.st_other = STV_DEFAULT;
        Sym.st_shndx = TextIndex;
        Sym.st_value = Item.Offset;
        Sym.st_size = Item.Size;
        Image.AppendValue(Sym);
      }
      AddSection(".dynsym", SHT_DYNSYM, SHF_ALLOC, Offset, sizeof(typename ELF::Sym), DynStrIndex, 1);

      constexpr std::array<std::string_view, 3> VersionNames {ELF::SOName, "LINUX_2.6", "LINUX_2.5"};
      std::array<uint32_t, NumVersions> VersionStrings;
      for (uint32_t i = 0; i < NumVersions; ++i) {
        VersionStrings[i] = Strings.AppendString(VersionNames[i]);
      }
      SONameString = VersionStrings[0];

      Offset = Image.Append(Strings.Data.data(), Strings.Data.size());
      AddSection(".dynstr", SHT_STRTAB, SHF_ALLOC, Offset, 0, 0, 0, 1);

      Offset = Image.Align(sizeof(uint16_t));
      Image.AppendValue<uint16_t>(VER_NDX_LOCAL);
      for (const auto& Item : Symbols) {
        Image.AppendValue(Item.Version);
      }
      AddSection(".gnu.version", SHT_GNU_versym, SHF_ALLOC, Offset, sizeof(uint16_t), DynSymIndex, 0, sizeof(uint16_t));

      // These two have the same format in 32 and 64 bit.
      static_assert(sizeof(Elf32_Verdef) == sizeof(Elf64_Verdef) && sizeof(Elf32_Verdaux) == sizeof(Elf64_Verdaux));
      Offset = Image.Align(sizeof(Word));
      for (uint32_t i = 0; i < NumVersions; ++i) {
        Elf64_Verdef Version {};
        Version.vd_version = VER_DEF_CURRENT;
        Version.vd_flags = i == 0 ? VER_FLG_BASE : 0;
        Version.vd_ndx = VERSION_BASE + i;
        Version.vd_cnt = 1;
        Version.vd_hash = SysVHash(VersionNames[i]);
        Version.vd_aux = sizeof(Elf64_Verdef);
        Version.vd_next = i == NumVersions - 1 ? 0 : sizeof(Elf64_Verdef) + sizeof(Elf64_Verdaux);
        Image.AppendValue(Version);

        Elf64_Verdaux Name {};
        Name.vda_name = VersionStrings[i];
        Image.AppendValue(Name);
      }
      AddSection(".gnu.version_d", SHT_GNU_verdef, SHF_ALLOC, Offset, 0, DynStrIndex, NumVersions);
    }

    void EmitUnwindInfo() {
      constexpr uint8_t PCRelative = 0x1b;   // DW_EH_PE_pcrel | DW_EH_PE_sdata4
      constexpr uint8_t Unsigned32 = 0x03;   // DW_EH_PE_udata4
      constexpr uint8_t DataRelative = 0x3b; // DW_EH_PE_datarel | DW_EH_PE_sdata4
      constexpr uint8_t DW_CFA_advance_loc = 0x40;
      constexpr uint8_t DW_CFA_offset = 0x80;
      constexpr uint8_t DW_CFA_def_cfa = 0x0c;
      constexpr uint8_t DW_CFA_def_cfa_offset = 0x0e;
      constexpr uint8_t WordSize = sizeof(Word);
      constexpr uint8_t StackPointer = ELF::Is64Bit ? 7 : 4;
      constexpr uint8_t ReturnAddress = ELF::Is64Bit ? 16 : 8;

      // A sorted table for the binary search: UnwindEntries has the order of the functions.
      const uint32_t Header = Image.Align(4);
      Image.Append({1, PCRelative, Unsigned32, DataRelative});
      const uint32_t FramePointer = Image.AppendValue<int32_t>(0);
      Image.AppendValue<uint32_t>(UnwindEntries.size());
      const uint32_t Table = Image.Size();
      Image.Data.resize(Table + UnwindEntries.size() * 2 * sizeof(int32_t));
      AddSection(".eh_frame_hdr", SHT_PROGBITS, SHF_ALLOC, Header, 0, 0, 0, 4);
      UnwindHeader = Header;

      const auto BeginEntry = [this] {
        return Image.AppendValue<uint32_t>(0);
      };
      const auto EndEntry = [this](uint32_t Offset) {
        // Zero is also the code for "no operation".
        Image.Align(sizeof(Word));
        Image.Set<uint32_t>(Offset, Image.Size() - (Offset + sizeof(uint32_t)));
      };

      const uint32_t CIE = Image.Align(sizeof(Word));
      Image.Set<int32_t>(FramePointer, CIE - FramePointer);
      BeginEntry();
      Image.AppendValue<uint32_t>(0);
      // Version, "the additional data has the format of addresses"
      Image.Append({1, 'z', 'R', 0});
      // Alignment of code and of data, register of the return address
      Image.Append({1, static_cast<uint8_t>(-WordSize & 0x7f), ReturnAddress});
      // Size of the additional data and that format
      Image.Append({1, PCRelative});
      // At the start of a function, the caller's stack is one word up and the return address is right below it.
      Image.Append({DW_CFA_def_cfa, StackPointer, WordSize, static_cast<uint8_t>(DW_CFA_offset | ReturnAddress), 1});
      EndEntry(CIE);

      for (size_t i = 0; i < UnwindEntries.size(); ++i) {
        const auto& Function = UnwindEntries[i];
        const uint32_t FDE = BeginEntry();
        Image.AppendValue<uint32_t>(Image.Size() - CIE);
        Image.AppendValue<int32_t>(Function.Offset - Image.Size());
        Image.AppendValue<uint32_t>(Function.Size);
        Image.Append({0});
        if (Function.FrameSize) {
          LOGMAN_THROW_A_FMT(Function.FrameSize + WordSize < 0x80 && Function.FrameEnd - Function.FrameBegin < 0x40, "Doesn't fit");
          const uint8_t Frame[] = {
            static_cast<uint8_t>(DW_CFA_advance_loc | (Function.FrameBegin - Function.Offset)),
            DW_CFA_def_cfa_offset,
            static_cast<uint8_t>(Function.FrameSize + WordSize),
            static_cast<uint8_t>(DW_CFA_advance_loc | (Function.FrameEnd - Function.FrameBegin)),
            DW_CFA_def_cfa_offset,
            WordSize,
          };
          Image.Append(Frame, sizeof(Frame));
        }
        EndEntry(FDE);

        Image.Set<int32_t>(Table + i * 2 * sizeof(int32_t), Function.Offset - Header);
        Image.Set<int32_t>(Table + (i * 2 + 1) * sizeof(int32_t), FDE - Header);
      }
      Image.AppendValue<uint32_t>(0);
      AddSection(".eh_frame", SHT_PROGBITS, SHF_ALLOC, CIE);
    }

    void EmitDynamic() {
      const uint32_t Offset = Image.Align(sizeof(Word));
      const auto Append = [this](int64_t Tag, uint64_t Value) {
        typename ELF::Dyn Item {};
        Item.d_tag = Tag;
        Item.d_un.d_val = Value;
        Image.AppendValue(Item);
      };
      Append(DT_SONAME, SONameString);
      Append(DT_HASH, FindSection(SHT_HASH).sh_addr);
      Append(DT_GNU_HASH, FindSection(SHT_GNU_HASH).sh_addr);
      Append(DT_STRTAB, FindSection(SHT_STRTAB).sh_addr);
      Append(DT_SYMTAB, FindSection(SHT_DYNSYM).sh_addr);
      Append(DT_STRSZ, FindSection(SHT_STRTAB).sh_size);
      Append(DT_SYMENT, sizeof(typename ELF::Sym));
      Append(DT_VERDEF, FindSection(SHT_GNU_verdef).sh_addr);
      Append(DT_VERDEFNUM, NumVersions);
      Append(DT_VERSYM, FindSection(SHT_GNU_versym).sh_addr);
      Append(DT_NULL, 0);
      AddSection(".dynamic", SHT_DYNAMIC, SHF_ALLOC, Offset, sizeof(typename ELF::Dyn), DynStrIndex);
    }

    void EmitHeaders() {
      const uint32_t NamesOffset = Image.Size();
      const uint32_t NamesIndex = AddSection(".shstrtab", SHT_STRTAB, 0, NamesOffset, 0, 0, 0, 1);
      Image.Append(SectionNames.Data.data(), SectionNames.Size());
      Sections[NamesIndex].sh_size = SectionNames.Size();

      typename ELF::Ehdr Header {};
      memcpy(Header.e_ident, ELFMAG, SELFMAG);
      Header.e_ident[EI_CLASS] = ELF::Is64Bit ? ELFCLASS64 : ELFCLASS32;
      Header.e_ident[EI_DATA] = ELFDATA2LSB;
      Header.e_ident[EI_VERSION] = EV_CURRENT;
      Header.e_type = ET_DYN;
      Header.e_machine = ELF::Is64Bit ? EM_X86_64 : EM_386;
      Header.e_version = EV_CURRENT;
      Header.e_entry = Entry;
      Header.e_phoff = sizeof(Header);
      Header.e_shoff = Image.Align(sizeof(Word));
      Header.e_ehsize = sizeof(Header);
      Header.e_phentsize = sizeof(typename ELF::Phdr);
      Header.e_phnum = NumProgramHeaders;
      Header.e_shentsize = sizeof(typename ELF::Shdr);
      Header.e_shnum = Sections.size();
      Header.e_shstrndx = NamesIndex;
      Image.Set(0, Header);
      Image.Append(Sections.data(), Sections.size() * sizeof(typename ELF::Shdr));

      const auto SetProgramHeader = [this, &Header](uint32_t Index, uint32_t Type, uint32_t Flags, uint32_t Offset, uint32_t Size, uint32_t Align) {
        typename ELF::Phdr Program {};
        Program.p_type = Type;
        Program.p_flags = Flags;
        Program.p_offset = Offset;
        Program.p_vaddr = Offset;
        Program.p_paddr = Offset;
        Program.p_filesz = Size;
        Program.p_memsz = Size;
        Program.p_align = Align;
        Image.Set(Header.e_phoff + Index * sizeof(Program), Program);
      };
      const auto& Dynamic = FindSection(SHT_DYNAMIC);
      // All of it, so that debuggers can read the section headers from memory.
      SetProgramHeader(0, PT_LOAD, PF_R | PF_X, 0, Image.Size(), FEXCore::Utils::FEX_PAGE_SIZE);
      SetProgramHeader(1, PT_DYNAMIC, PF_R, Dynamic.sh_offset, Dynamic.sh_size, sizeof(Word));
      SetProgramHeader(2, PT_GNU_EH_FRAME, PF_R, UnwindHeader, 3 * sizeof(uint32_t) + UnwindEntries.size() * 2 * sizeof(int32_t), 4);
    }

    uint32_t SONameString {};
    uint32_t UnwindHeader {};
  };
} // namespace

VDSOImage BuildVDSOImage(bool Is64Bit, std::span<const ThunkedFunction> Functions) {
  return Is64Bit ? ImageBuilder<ELF64> {}.Build(Functions) : ImageBuilder<ELF32> {}.Build(Functions);
}
} // namespace FEX::VDSO
