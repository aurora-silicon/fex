// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "../../../Source/Tools/CommonTools/Linux/Utils/ELFParser.h"

#include <cstdint>
#include <cstring>
#include <elf.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {
int MakeMemFD(const std::vector<uint8_t>& Data) {
  int FD = ::memfd_create("fex_elfparser_test", MFD_CLOEXEC);
  REQUIRE(FD >= 0);
  if (!Data.empty()) {
    REQUIRE(::pwrite(FD, Data.data(), Data.size(), 0) == static_cast<ssize_t>(Data.size()));
  }
  return FD;
}

template<typename T>
void WriteAt(std::vector<uint8_t>& Buf, size_t Offset, const T& Val) {
  if (Offset + sizeof(T) > Buf.size()) {
    Buf.resize(Offset + sizeof(T), 0);
  }
  std::memcpy(Buf.data() + Offset, &Val, sizeof(T));
}

void WriteBytesAt(std::vector<uint8_t>& Buf, size_t Offset, const void* Data, size_t Len) {
  if (Offset + Len > Buf.size()) {
    Buf.resize(Offset + Len, 0);
  }
  std::memcpy(Buf.data() + Offset, Data, Len);
}

// Build a minimal valid ELF64 image with optional custom shdrs, shstrtab, note bytes, and phdrs.
std::vector<uint8_t> BuildELF64WithNote(const std::vector<uint8_t>& NoteBytes, uint16_t CustomShstrndx = 1,
                                        bool NullTerminateShstrtab = true, size_t NoteFileOffset = 0x3000) {
  std::vector<uint8_t> Img(NoteFileOffset + std::max<size_t>(NoteBytes.size(), 64) + 0x200, 0);

  const size_t PhdrOff = sizeof(Elf64_Ehdr);
  Elf64_Phdr LoadPhdr {};
  LoadPhdr.p_type = PT_LOAD;
  LoadPhdr.p_offset = 0;
  LoadPhdr.p_vaddr = 0x400000;
  LoadPhdr.p_filesz = Img.size();
  LoadPhdr.p_memsz = Img.size();
  LoadPhdr.p_flags = PF_R | PF_X;
  LoadPhdr.p_align = 0x1000;

  const char ShstrtabRaw[] = "\0.shstrtab\0.note.gnu.build-id\0";
  const size_t ShstrtabLen = NullTerminateShstrtab ? sizeof(ShstrtabRaw) : (sizeof(ShstrtabRaw) - 2);
  const size_t ShstrtabOff = 0x200;
  WriteBytesAt(Img, ShstrtabOff, ShstrtabRaw, ShstrtabLen);

  if (!NoteBytes.empty()) {
    WriteBytesAt(Img, NoteFileOffset, NoteBytes.data(), NoteBytes.size());
  }

  const size_t ShdrOff = NoteFileOffset + std::max<size_t>(NoteBytes.size(), 64);
  Elf64_Shdr Shdrs[3] {};
  // [0]: SHT_NULL
  // [1]: .shstrtab
  Shdrs[1].sh_name = 1;
  Shdrs[1].sh_type = SHT_STRTAB;
  Shdrs[1].sh_offset = ShstrtabOff;
  Shdrs[1].sh_size = ShstrtabLen;
  // [2]: .note.gnu.build-id
  Shdrs[2].sh_name = 11;
  Shdrs[2].sh_type = SHT_NOTE;
  Shdrs[2].sh_offset = NoteFileOffset;
  Shdrs[2].sh_size = NoteBytes.size();

  WriteBytesAt(Img, ShdrOff, Shdrs, sizeof(Shdrs));

  Elf64_Ehdr Ehdr {};
  Ehdr.e_ident[EI_MAG0] = ELFMAG0;
  Ehdr.e_ident[EI_MAG1] = ELFMAG1;
  Ehdr.e_ident[EI_MAG2] = ELFMAG2;
  Ehdr.e_ident[EI_MAG3] = ELFMAG3;
  Ehdr.e_ident[EI_CLASS] = ELFCLASS64;
  Ehdr.e_ident[EI_DATA] = ELFDATA2LSB;
  Ehdr.e_ident[EI_VERSION] = EV_CURRENT;
  Ehdr.e_type = ET_DYN;
  Ehdr.e_machine = EM_X86_64;
  Ehdr.e_version = EV_CURRENT;
  Ehdr.e_phoff = PhdrOff;
  Ehdr.e_shoff = ShdrOff;
  Ehdr.e_ehsize = sizeof(Elf64_Ehdr);
  Ehdr.e_phentsize = sizeof(Elf64_Phdr);
  Ehdr.e_phnum = 1;
  Ehdr.e_shentsize = sizeof(Elf64_Shdr);
  Ehdr.e_shnum = 3;
  Ehdr.e_shstrndx = CustomShstrndx;

  WriteAt(Img, 0, Ehdr);
  WriteAt(Img, PhdrOff, LoadPhdr);
  return Img;
}
} // namespace

TEST_CASE("ELFParser: MapSection aligns to host page size (16 KiB / 64 KiB) and rejects EOF OOB") {
  uint64_t Base = 0;
  uint64_t InPage = 0;
  size_t Total = 0;

  // On a 16 KiB host, section offset 0x3000 is NOT 16 KiB aligned; mmap offset must align down to 0x0.
  REQUIRE(ELFParser::ComputeMappedSectionLayout(0x3000, 36, 0x8000, 16384, Base, InPage, Total));
  CHECK(Base == 0x0);
  CHECK(InPage == 0x3000);
  CHECK(Total == 0x3000 + 36);

  // Offset 0x5234 on 16 KiB host aligns to 0x4000 with in-page offset 0x1234.
  REQUIRE(ELFParser::ComputeMappedSectionLayout(0x5234, 64, 0x8000, 16384, Base, InPage, Total));
  CHECK(Base == 0x4000);
  CHECK(InPage == 0x1234);
  CHECK(Total == 0x1234 + 64);

  // Offset 0x13000 on 64 KiB host aligns to 0x10000 with in-page offset 0x3000.
  REQUIRE(ELFParser::ComputeMappedSectionLayout(0x13000, 128, 0x20000, 65536, Base, InPage, Total));
  CHECK(Base == 0x10000);
  CHECK(InPage == 0x3000);
  CHECK(Total == 0x3000 + 128);

  // Past-EOF and zero-size mappings must be rejected so callers cannot SIGBUS.
  CHECK_FALSE(ELFParser::ComputeMappedSectionLayout(0x7FF0, 32, 0x8000, 16384, Base, InPage, Total));
  CHECK_FALSE(ELFParser::ComputeMappedSectionLayout(0x9000, 16, 0x8000, 16384, Base, InPage, Total));
  CHECK_FALSE(ELFParser::ComputeMappedSectionLayout(0x1000, 0, 0x8000, 16384, Base, InPage, Total));
}

TEST_CASE("ELFParser: GetBuildID handles padded notes, multi-note sections, and rejects malformed/OOB inputs") {
  // Exact-size Build-ID note (20-byte SHA-1).
  const uint8_t ExpectedID[20] = {
    0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xa9,
    0xba, 0xcb, 0xdc, 0xed, 0xfe, 0x0f, 0x1a, 0x2b, 0x3c, 0x4d,
  };
  std::vector<uint8_t> ExactNote;
  const uint32_t Header[3] = {4, 20, NT_GNU_BUILD_ID};
  WriteBytesAt(ExactNote, 0, Header, sizeof(Header));
  WriteBytesAt(ExactNote, 12, "GNU\0", 4);
  WriteBytesAt(ExactNote, 16, ExpectedID, sizeof(ExpectedID));

  {
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(MakeMemFD(BuildELF64WithNote(ExactNote))));
    auto ID = Parser.GetBuildID();
    REQUIRE(ID.size() == sizeof(ExpectedID));
    CHECK(std::memcmp(ID.data(), ExpectedID, sizeof(ExpectedID)) == 0);
  }

  // Padded / multi-note section (sh_size > 12 + NameAligned + DescSize): previously rejected by inverted `<=`.
  {
    std::vector<uint8_t> PaddedNote = ExactNote;
    PaddedNote.resize(64, 0);
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(MakeMemFD(BuildELF64WithNote(PaddedNote))));
    auto ID = Parser.GetBuildID();
    REQUIRE(ID.size() == sizeof(ExpectedID));
    CHECK(std::memcmp(ID.data(), ExpectedID, sizeof(ExpectedID)) == 0);
  }

  // Preceding non-build-id note followed by NT_GNU_BUILD_ID in same section.
  {
    std::vector<uint8_t> MultiNote;
    const uint32_t OtherHdr[3] = {4, 4, 1}; // NT_GNU_ABI_TAG
    WriteBytesAt(MultiNote, 0, OtherHdr, sizeof(OtherHdr));
    WriteBytesAt(MultiNote, 12, "GNU\0", 4);
    const uint32_t DummyDesc = 0x12345678;
    WriteBytesAt(MultiNote, 16, &DummyDesc, 4);
    WriteBytesAt(MultiNote, 20, ExactNote.data(), ExactNote.size());

    ELFParser Parser;
    REQUIRE(Parser.ReadElf(MakeMemFD(BuildELF64WithNote(MultiNote))));
    auto ID = Parser.GetBuildID();
    REQUIRE(ID.size() == sizeof(ExpectedID));
    CHECK(std::memcmp(ID.data(), ExpectedID, sizeof(ExpectedID)) == 0);
  }

  // Truncated note claiming huge DescSize (0x10000000): previously caused multi-MB OOB read / SIGSEGV!
  {
    std::vector<uint8_t> TruncNote;
    const uint32_t BadHdr[3] = {4, 0x10000000U, NT_GNU_BUILD_ID};
    WriteBytesAt(TruncNote, 0, BadHdr, sizeof(BadHdr));
    WriteBytesAt(TruncNote, 12, "GNU\0", 4);
    TruncNote.resize(20, 0xAA);

    ELFParser Parser;
    REQUIRE(Parser.ReadElf(MakeMemFD(BuildELF64WithNote(TruncNote))));
    CHECK(Parser.GetBuildID().empty());
  }

  // Tiny (< 12 byte) note section must not read OOB.
  {
    std::vector<uint8_t> TinyNote {0x04, 0x00, 0x00, 0x00};
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(MakeMemFD(BuildELF64WithNote(TinyNote))));
    CHECK(Parser.GetBuildID().empty());
  }

  // Out-of-bounds e_shstrndx (previously threw std::out_of_range and aborted).
  {
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(MakeMemFD(BuildELF64WithNote(ExactNote, /*CustomShstrndx=*/999))));
    CHECK(Parser.GetBuildID().empty());
  }

  // Unterminated .shstrtab must not read past section bounds.
  {
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(MakeMemFD(BuildELF64WithNote(ExactNote, 1, /*NullTerminateShstrtab=*/false))));
    CHECK(Parser.GetBuildID().empty());
  }
}

TEST_CASE("ELFParser: HasCodeRelocations, PopulateRelocations, ReadRawRelocations32, and ReadElf reject overflows/short reads") {
  // Truncated 10-byte file with ELF64 magic must fail ReadElf cleanly.
  {
    std::vector<uint8_t> Tiny = {ELFMAG0, ELFMAG1, ELFMAG2, ELFMAG3, ELFCLASS64, 1, 1, 0, 0, 0};
    ELFParser Parser;
    CHECK_FALSE(Parser.ReadElf(MakeMemFD(Tiny)));
  }

  // Crafted PT_INTERP with huge p_filesz must fail ReadElf cleanly without OOM.
  {
    std::vector<uint8_t> Img(0x200, 0);
    Elf64_Ehdr Ehdr {};
    Ehdr.e_ident[EI_MAG0] = ELFMAG0;
    Ehdr.e_ident[EI_MAG1] = ELFMAG1;
    Ehdr.e_ident[EI_MAG2] = ELFMAG2;
    Ehdr.e_ident[EI_MAG3] = ELFMAG3;
    Ehdr.e_ident[EI_CLASS] = ELFCLASS64;
    Ehdr.e_type = ET_DYN;
    Ehdr.e_machine = EM_X86_64;
    Ehdr.e_phoff = sizeof(Elf64_Ehdr);
    Ehdr.e_ehsize = sizeof(Elf64_Ehdr);
    Ehdr.e_phentsize = sizeof(Elf64_Phdr);
    Ehdr.e_phnum = 1;

    Elf64_Phdr Interp {};
    Interp.p_type = PT_INTERP;
    Interp.p_offset = 0x100;
    Interp.p_filesz = 0x80000000ULL;
    WriteAt(Img, 0, Ehdr);
    WriteAt(Img, sizeof(Elf64_Ehdr), Interp);

    ELFParser Parser;
    CHECK_FALSE(Parser.ReadElf(MakeMemFD(Img)));
  }

  // Unaligned PT_DYNAMIC p_filesz (not a multiple of sizeof(Elf64_Dyn)) must not overflow Entries buffer.
  // Also test SHT_RELA with mismatched sh_entsize (64 > sizeof(Elf64_Rela)=24) which previously overflowed heap vector.
  {
    std::vector<uint8_t> Img(0x1000, 0);
    const size_t DynOff = 0x200;
    Elf64_Dyn Dyns[2] {};
    Dyns[0].d_tag = DT_TEXTREL;
    Dyns[0].d_un.d_val = 0;
    Dyns[1].d_tag = DT_NULL;
    Dyns[1].d_un.d_val = 0;
    WriteBytesAt(Img, DynOff, Dyns, sizeof(Dyns));

    // Valid RELA section + malformed RELA section with sh_entsize = 64.
    const size_t ValidRelaOff = 0x300;
    Elf64_Rela Rela {};
    Rela.r_offset = 0x1234;
    Rela.r_info = ELF64_R_INFO(0, R_X86_64_RELATIVE);
    WriteAt(Img, ValidRelaOff, Rela);

    const size_t BadRelaOff = 0x400;
    const size_t ShdrOff = 0x800;
    Elf64_Shdr Shdrs[3] {};
    Shdrs[1].sh_type = SHT_RELA;
    Shdrs[1].sh_offset = ValidRelaOff;
    Shdrs[1].sh_size = sizeof(Elf64_Rela);
    Shdrs[1].sh_entsize = sizeof(Elf64_Rela);

    Shdrs[2].sh_type = SHT_RELA;
    Shdrs[2].sh_offset = BadRelaOff;
    Shdrs[2].sh_size = 640;
    Shdrs[2].sh_entsize = 64; // > sizeof(Elf64_Rela): must be skipped, not heap-overflow!
    WriteBytesAt(Img, ShdrOff, Shdrs, sizeof(Shdrs));

    Elf64_Phdr DynPhdr {};
    DynPhdr.p_type = PT_DYNAMIC;
    DynPhdr.p_offset = DynOff;
    DynPhdr.p_filesz = sizeof(Dyns) + 7; // intentionally unaligned by 7 bytes!

    Elf64_Ehdr Ehdr {};
    Ehdr.e_ident[EI_MAG0] = ELFMAG0;
    Ehdr.e_ident[EI_MAG1] = ELFMAG1;
    Ehdr.e_ident[EI_MAG2] = ELFMAG2;
    Ehdr.e_ident[EI_MAG3] = ELFMAG3;
    Ehdr.e_ident[EI_CLASS] = ELFCLASS64;
    Ehdr.e_type = ET_DYN;
    Ehdr.e_machine = EM_X86_64;
    Ehdr.e_phoff = sizeof(Elf64_Ehdr);
    Ehdr.e_shoff = ShdrOff;
    Ehdr.e_ehsize = sizeof(Elf64_Ehdr);
    Ehdr.e_phentsize = sizeof(Elf64_Phdr);
    Ehdr.e_phnum = 1;
    Ehdr.e_shentsize = sizeof(Elf64_Shdr);
    Ehdr.e_shnum = 3;

    WriteAt(Img, 0, Ehdr);
    WriteAt(Img, sizeof(Elf64_Ehdr), DynPhdr);

    ELFParser Parser;
    REQUIRE(Parser.ReadElf(MakeMemFD(Img)));
    CHECK(Parser.HasCodeRelocations());

    auto Relocs = Parser.PopulateRelocations();
    REQUIRE(Relocs.size() == 1);
    CHECK(Relocs.at(0x1234) == FEXCore::GuestRelocationType::Rel64);
  }

  // 32-bit ReadRawRelocations32 with unaligned SHT_DYNSYM and mismatched SHT_REL sh_entsize.
  {
    std::vector<uint8_t> Img(0x1000, 0);
    const size_t DynsymOff = 0x200;
    Elf32_Sym Syms[2] {};
    Syms[1].st_value = 0x5678;
    WriteBytesAt(Img, DynsymOff, Syms, sizeof(Syms));

    const size_t RelOff = 0x300;
    Elf32_Rel Rel {};
    Rel.r_offset = 0x2000;
    Rel.r_info = ELF32_R_INFO(1, R_386_32);
    WriteAt(Img, RelOff, Rel);

    const size_t ShdrOff = 0x800;
    Elf32_Shdr Shdrs[4] {};
    Shdrs[1].sh_type = SHT_DYNSYM;
    Shdrs[1].sh_offset = DynsymOff;
    Shdrs[1].sh_size = sizeof(Syms) + 5; // unaligned by 5 bytes!
    Shdrs[1].sh_entsize = sizeof(Elf32_Sym);

    Shdrs[2].sh_type = SHT_REL;
    Shdrs[2].sh_offset = RelOff;
    Shdrs[2].sh_size = sizeof(Elf32_Rel);
    Shdrs[2].sh_entsize = sizeof(Elf32_Rel);

    Shdrs[3].sh_type = SHT_REL;
    Shdrs[3].sh_offset = 0x400;
    Shdrs[3].sh_size = 320;
    Shdrs[3].sh_entsize = 32; // > sizeof(Elf32_Rel): must be skipped, not heap-overflow!
    WriteBytesAt(Img, ShdrOff, Shdrs, sizeof(Shdrs));

    Elf32_Phdr LoadPhdr {};
    LoadPhdr.p_type = PT_LOAD;
    LoadPhdr.p_offset = 0;
    LoadPhdr.p_vaddr = 0x10000;
    LoadPhdr.p_filesz = 0x1000;
    LoadPhdr.p_memsz = 0x1000;

    Elf32_Ehdr Ehdr {};
    Ehdr.e_ident[EI_MAG0] = ELFMAG0;
    Ehdr.e_ident[EI_MAG1] = ELFMAG1;
    Ehdr.e_ident[EI_MAG2] = ELFMAG2;
    Ehdr.e_ident[EI_MAG3] = ELFMAG3;
    Ehdr.e_ident[EI_CLASS] = ELFCLASS32;
    Ehdr.e_type = ET_DYN;
    Ehdr.e_machine = EM_386;
    Ehdr.e_phoff = sizeof(Elf32_Ehdr);
    Ehdr.e_shoff = ShdrOff;
    Ehdr.e_ehsize = sizeof(Elf32_Ehdr);
    Ehdr.e_phentsize = sizeof(Elf32_Phdr);
    Ehdr.e_phnum = 1;
    Ehdr.e_shentsize = sizeof(Elf32_Shdr);
    Ehdr.e_shnum = 4;

    WriteAt(Img, 0, Ehdr);
    WriteAt(Img, sizeof(Elf32_Ehdr), LoadPhdr);

    ELFParser Parser;
    REQUIRE(Parser.ReadElf(MakeMemFD(Img)));
    auto Raw = Parser.ReadRawRelocations32();
    REQUIRE(Raw.size() == 1);
    CHECK(Raw[0].r_offset == 0x2000);
    CHECK(Raw[0].r_addend == 0x5678);

    // Negative offsets must return 0 safely.
    CHECK(Parser.FileToVA(-1) == 0);
    CHECK(Parser.VAToFile(-1) == 0);
    CHECK(Parser.FileToVA(0x100) == 0x10100);
    CHECK(Parser.VAToFile(0x10100) == 0x100);
  }
}
