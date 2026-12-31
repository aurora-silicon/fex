// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/ELFLoaderHelpers.h>
#include <FEXCore/Utils/FileLoading.h>

#include <array>
#include <cstdint>
#include <elf.h>
#include <limits>
#include <string>

using namespace FEXCore::Utils::ELFLoader;

TEST_CASE("ELFLoader - ParseProcSelfStatMemFields handles spaces and parentheses in comm") {
  // Synthetic /proc/self/stat line with spaces and nested parentheses in field 2 (comm),
  // which previously broke sscanf("%*d %*s ...").
  const std::string StatWithSpacesAndParens =
    "12345 (My App (64-bit) v2) R 1 12345 12345 0 -1 4194304 "
    "10 0 0 0 1 2 0 0 20 0 1 0 100 1048576 256 18446744073709551615 "
    "4194304 4259840 140737488347136 0 0 0 0 0 0 0 0 0 17 0 0 0 0 0 0 "
    "6291456 6300000 6324224 140737488349000 140737488349050 140737488349060 140737488350000 0\n";

  ProcStatMemFields Fields {};
  REQUIRE(ParseProcSelfStatMemFields(StatWithSpacesAndParens.c_str(), Fields));
  REQUIRE(Fields.start_code == 4194304);
  REQUIRE(Fields.end_code == 4259840);
  REQUIRE(Fields.start_stack == 140737488347136);
  REQUIRE(Fields.start_data == 6291456);
  REQUIRE(Fields.end_data == 6300000);
  REQUIRE(Fields.start_brk == 6324224);
  REQUIRE(Fields.arg_start == 140737488349000);
  REQUIRE(Fields.arg_end == 140737488349050);
  REQUIRE(Fields.env_start == 140737488349060);
  REQUIRE(Fields.env_end == 140737488350000);

  // Also verify live /proc/self/stat parses cleanly on this host.
  char LiveStat[2048];
  const ssize_t BytesRead = FEXCore::FileLoading::LoadFileToBuffer("/proc/self/stat", LiveStat);
  REQUIRE(BytesRead > 0);
  REQUIRE(static_cast<size_t>(BytesRead) < sizeof(LiveStat));
  LiveStat[BytesRead] = 0;
  ProcStatMemFields LiveFields {};
  REQUIRE(ParseProcSelfStatMemFields(LiveStat, LiveFields));
  REQUIRE(LiveFields.start_code > 0);
  REQUIRE(LiveFields.end_code >= LiveFields.start_code);

  // Reject malformed/truncated stat buffers.
  REQUIRE_FALSE(ParseProcSelfStatMemFields("", Fields));
  REQUIRE_FALSE(ParseProcSelfStatMemFields("12345 (no_close_paren R 1 2 3", Fields));
  REQUIRE_FALSE(ParseProcSelfStatMemFields("12345 (short) R 1 2 3", Fields));
}

TEST_CASE("ELFLoader - CalculateDynElfSpan rejects overflow, empty PT_LOAD, and p_filesz > p_memsz") {
  // No PT_LOAD segments.
  const std::array<Elf64_Phdr, 1> NoLoad {
    Elf64_Phdr {.p_type = PT_NOTE, .p_vaddr = 0, .p_filesz = 32, .p_memsz = 32},
  };
  REQUIRE_FALSE(CalculateDynElfSpan(NoLoad, 4096).has_value());

  // p_vaddr + p_memsz overflow.
  const std::array<Elf64_Phdr, 1> OverflowEnd {
    Elf64_Phdr {.p_type = PT_LOAD, .p_vaddr = std::numeric_limits<uint64_t>::max() - 0x100, .p_filesz = 0, .p_memsz = 0x200},
  };
  REQUIRE_FALSE(CalculateDynElfSpan(OverflowEnd, 4096).has_value());

  // p_filesz > p_memsz.
  const std::array<Elf64_Phdr, 1> BadFileSz {
    Elf64_Phdr {.p_type = PT_LOAD, .p_vaddr = 0x1000, .p_filesz = 0x2000, .p_memsz = 0x1000},
  };
  REQUIRE_FALSE(CalculateDynElfSpan(BadFileSz, 4096).has_value());

  // AlignUp overflow near UINT64_MAX.
  const std::array<Elf64_Phdr, 1> AlignWrap {
    Elf64_Phdr {.p_type = PT_LOAD, .p_vaddr = 0, .p_filesz = 0, .p_memsz = std::numeric_limits<uint64_t>::max()},
  };
  REQUIRE_FALSE(CalculateDynElfSpan(AlignWrap, 16384).has_value());

  // Valid 16 KiB-aligned ET_DYN image.
  const std::array<Elf64_Phdr, 2> Valid {
    Elf64_Phdr {.p_type = PT_LOAD, .p_vaddr = 0x0, .p_filesz = 0x3000, .p_memsz = 0x3000},
    Elf64_Phdr {.p_type = PT_LOAD, .p_vaddr = 0x10000, .p_filesz = 0x100, .p_memsz = 0x5000},
  };
  const auto Span16K = CalculateDynElfSpan(Valid, 16384);
  REQUIRE(Span16K.has_value());
  REQUIRE(*Span16K == 0x18000);
}

TEST_CASE("ELFLoader - PlanSegmentFileMap and PlanSegmentBss handle pure-BSS and underflow safely") {
  // Pure-BSS PT_LOAD (p_filesz == 0) with unaligned p_vaddr and p_offset == 0 previously
  // underflowed (p_offset - PageOffset) and attempted a bogus file mmap.
  const Elf64_Phdr PureBss {
    .p_type = PT_LOAD,
    .p_flags = PF_R | PF_W,
    .p_offset = 0,
    .p_vaddr = 0x10200,
    .p_filesz = 0,
    .p_memsz = 0x2800,
  };
  const auto FilePlan = PlanSegmentFileMap(0x400000, PureBss, 4096);
  REQUIRE(FilePlan.has_value());
  REQUIRE_FALSE(FilePlan->HasFileData);

  const auto BssPlan = PlanSegmentBss(0x400000, PureBss, 4096);
  REQUIRE(BssPlan.has_value());
  REQUIRE(BssPlan->HasBss);
  REQUIRE_FALSE(BssPlan->ClearTail);
  REQUIRE(BssPlan->AnonAddr == 0x410000);
  REQUIRE(BssPlan->AnonSize == 0x3000);

  // Non-zero p_filesz with p_offset < PageOffset must be rejected instead of underflowing off.
  const Elf64_Phdr OffsetUnderflow {
    .p_type = PT_LOAD,
    .p_offset = 0x100,
    .p_vaddr = 0x10800,
    .p_filesz = 0x200,
    .p_memsz = 0x200,
  };
  REQUIRE_FALSE(PlanSegmentFileMap(0x400000, OffsetUnderflow, 4096).has_value());

  // Normal file-backed segment with partial BSS tail + additional anonymous page on 16 KiB host.
  const Elf64_Phdr NormalBss {
    .p_type = PT_LOAD,
    .p_flags = PF_R | PF_W,
    .p_offset = 0x4000,
    .p_vaddr = 0x24000,
    .p_filesz = 0x1200,
    .p_memsz = 0x6000,
  };
  const auto NormalFilePlan = PlanSegmentFileMap(0x100000, NormalBss, 16384);
  REQUIRE(NormalFilePlan.has_value());
  REQUIRE(NormalFilePlan->HasFileData);
  REQUIRE(NormalFilePlan->Addr == 0x124000);
  REQUIRE(NormalFilePlan->Size == 0x4000);
  REQUIRE(NormalFilePlan->Offset == 0x4000);

  const auto NormalBssPlan = PlanSegmentBss(0x100000, NormalBss, 16384);
  REQUIRE(NormalBssPlan.has_value());
  REQUIRE(NormalBssPlan->HasBss);
  REQUIRE(NormalBssPlan->ClearTail);
  REQUIRE(NormalBssPlan->ClearAddr == 0x125200);
  REQUIRE(NormalBssPlan->ClearSize == 0x2E00);
  REQUIRE(NormalBssPlan->AnonAddr == 0x128000);
  REQUIRE(NormalBssPlan->AnonSize == 0x4000);
}

TEST_CASE("ELFLoader - CalculateDynElfBias puts the first segment at the start of the reservation") {
  // The layout of a Go PIE
  const std::array<Elf64_Phdr, 3> Headers {
    Elf64_Phdr {.p_type = PT_PHDR, .p_offset = 0x40, .p_vaddr = 0x400040, .p_filesz = 0x268, .p_memsz = 0x268},
    Elf64_Phdr {.p_type = PT_LOAD, .p_offset = 0, .p_vaddr = 0x400000, .p_filesz = 0x7dfd0, .p_memsz = 0x7dfd0},
    Elf64_Phdr {.p_type = PT_LOAD, .p_offset = 0x7e000, .p_vaddr = 0x47e000, .p_filesz = 0x7520, .p_memsz = 0x3cd08},
  };
  REQUIRE(CalculateDynElfSpan(Headers, 4096) == 0xbb000);

  // The second reservation is below the first address of the file, so the bias wraps.
  for (const uintptr_t Reservation : {uintptr_t {0x555555554000}, uintptr_t {0x10000}}) {
    CAPTURE(Reservation);
    const uintptr_t Bias = CalculateDynElfBias(Reservation, Headers, 4096);

    const auto First = PlanSegmentFileMap(Bias, Headers[1], 4096);
    REQUIRE(First.has_value());
    CHECK(First->Addr == Reservation);
    CHECK(First->Size == 0x7e000);

    const auto Last = PlanSegmentFileMap(Bias, Headers[2], 4096);
    REQUIRE(Last.has_value());
    CHECK(Last->Addr == Reservation + 0x7e000);
    CHECK(Last->Size == 0x8000);

    const auto LastBss = PlanSegmentBss(Bias, Headers[2], 4096);
    REQUIRE(LastBss.has_value());
    CHECK(LastBss->ClearAddr == Reservation + 0x85520);
    CHECK(LastBss->AnonAddr == Reservation + 0x86000);
    CHECK(LastBss->AnonAddr + LastBss->AnonSize == Reservation + 0xbb000);

    CHECK(ComputeElfFileBase(Bias, 0x40, Headers) == Reservation);
  }

  // A file that starts at 0 has the reservation as its bias.
  const std::array<Elf64_Phdr, 1> AtZero {Elf64_Phdr {.p_type = PT_LOAD, .p_vaddr = 0x200, .p_filesz = 0x100, .p_memsz = 0x100}};
  CHECK(CalculateDynElfBias(0x555555554000, AtZero, 4096) == 0x555555554000);

  // Without a PT_LOAD header there is no first segment to subtract.
  CHECK(CalculateDynElfBias(0x555555554000, {}, 4096) == 0x555555554000);
  CHECK(CalculateDynElfBias(0x555555554000, std::span {Headers}.first(1), 4096) == 0x555555554000);

  // A segment that would go over the end of the address space is still rejected.
  const Elf64_Phdr Wraps {.p_type = PT_LOAD, .p_vaddr = 0x1000, .p_filesz = 0x2000, .p_memsz = 0x3000};
  CHECK_FALSE(PlanSegmentFileMap(static_cast<uintptr_t>(-0x2000), Wraps, 4096).has_value());
  CHECK_FALSE(PlanSegmentBss(static_cast<uintptr_t>(-0x2000), Wraps, 4096).has_value());
}

TEST_CASE("ELFLoader - ComputeElfFileBase handles non-PT_LOAD first header and empty phdrs") {
  // Empty phdrs must return nullopt rather than crashing on phdrs.front().
  REQUIRE_FALSE(ComputeElfFileBase(0x555500000000ULL, 64, {}).has_value());

  // Non-PT_LOAD first phdr with p_vaddr == 0 and p_offset != 0 previously underflowed MainElfBase.
  const std::array<Elf64_Phdr, 2> NoteFirst {
    Elf64_Phdr {.p_type = PT_NOTE, .p_offset = 0x300, .p_vaddr = 0x0, .p_filesz = 0x40, .p_memsz = 0x40},
    Elf64_Phdr {.p_type = PT_LOAD, .p_offset = 0x0, .p_vaddr = 0x400000, .p_filesz = 0x2000, .p_memsz = 0x2000},
  };
  const auto Base = ComputeElfFileBase(0, 0x40, NoteFirst);
  REQUIRE(Base.has_value());
  REQUIRE(*Base == 0x400000);
}

TEST_CASE("ELFLoader - CheckedAddU64 and MaxSymlinkDepth") {
  uint64_t Acc = std::numeric_limits<uint64_t>::max() - 10;
  REQUIRE(CheckedAddU64(Acc, 10));
  REQUIRE(Acc == std::numeric_limits<uint64_t>::max());
  REQUIRE_FALSE(CheckedAddU64(Acc, 1));
  REQUIRE(MaxSymlinkDepth == 40);
}
