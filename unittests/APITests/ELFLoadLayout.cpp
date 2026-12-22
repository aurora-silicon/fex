// SPDX-License-Identifier: MIT
#include "ELFLoadLayout.h"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <limits>

using FEX::Loader::ELFLoadLayout;

TEST_CASE("ELFLoadLayout - map the file prefix and split BSS on host boundaries") {
  for (const size_t Page : {4096U, 16384U, 65536U}) {
    CAPTURE(Page);
    const uint64_t Prefix = Page - 256;
    const std::array Headers {
      Elf64_Phdr {.p_type = PT_LOAD, .p_filesz = 512, .p_memsz = 512, .p_align = 65536},
      Elf64_Phdr {.p_type = PT_NOTE},
      Elf64_Phdr {
        .p_type = PT_LOAD, .p_offset = Page + Prefix, .p_vaddr = 3 * Page + Prefix, .p_filesz = 1024, .p_memsz = Page + 1024, .p_align = 65536},
    };
    const auto Layout = ELFLoadLayout::ForImage(Headers, Page);
    const auto& Data = Headers.back();
    REQUIRE(Layout.PageSize == Page);
    CHECK(Layout.Start(Data.p_vaddr) == 3 * Page);
    CHECK(Data.p_offset - Layout.Offset(Data.p_vaddr) == Page);
    CHECK(Layout.End(Layout.Offset(Data.p_vaddr) + Data.p_filesz) == 2 * Page);
    CHECK(Layout.End(Data.p_vaddr + Data.p_filesz) == 5 * Page);
    CHECK(Layout.End(Data.p_vaddr + Data.p_memsz) == 6 * Page);
    CHECK(Layout.End(6 * Page) == 6 * Page);
  }
}

TEST_CASE("ELFLoadLayout - do not combine segments that need subpage mappings") {
  std::array Headers {
    Elf64_Phdr {.p_type = PT_LOAD, .p_filesz = 4096, .p_memsz = 4096, .p_align = 65536},
    Elf64_Phdr {.p_type = PT_LOAD, .p_offset = 4096, .p_vaddr = 4096, .p_filesz = 1024, .p_memsz = 1024, .p_align = 65536},
  };
  CHECK(ELFLoadLayout::ForImage(Headers, 16384).PageSize == 4096);
  Headers.back().p_vaddr = 16384;
  CHECK(ELFLoadLayout::ForImage(Headers, 16384).PageSize == 4096);
  Headers.back().p_offset = 16384;
  CHECK(ELFLoadLayout::ForImage(Headers, 16384).PageSize == 16384);
  Headers.front().p_memsz = 16385;
  CHECK(ELFLoadLayout::ForImage(Headers, 16384).PageSize == 4096);
}

TEST_CASE("ELFLoadLayout - reject invalid host geometry and wrapped ends") {
  std::array Headers {Elf64_Phdr {.p_type = PT_LOAD, .p_filesz = 1, .p_memsz = 1, .p_align = 65536}};
  for (const size_t Page : {0U, 2048U, 12288U}) {
    CHECK(ELFLoadLayout::ForImage(Headers, Page).PageSize == 4096);
  }
  Headers.front().p_memsz = std::numeric_limits<uint64_t>::max();
  CHECK(ELFLoadLayout::ForImage(Headers, 16384).PageSize == 4096);
  Headers.front().p_vaddr = 16384;
  CHECK(ELFLoadLayout::ForImage(Headers, 16384).PageSize == 4096);
}

TEST_CASE("ELFLoadLayout - require an explicitly compatible static image and complete RELRO") {
  std::array Headers {
    Elf64_Phdr {.p_type = PT_LOAD, .p_filesz = 16384, .p_memsz = 16384, .p_align = 16384},
    Elf64_Phdr {.p_type = PT_GNU_RELRO, .p_vaddr = 4096, .p_memsz = 12288},
  };
  CHECK(ELFLoadLayout::ForImage(Headers, 16384).PageSize == 16384);
  Headers.back().p_memsz = 8192;
  CHECK(ELFLoadLayout::ForImage(Headers, 16384).PageSize == 4096);
  Headers.back().p_type = PT_INTERP;
  CHECK(ELFLoadLayout::ForImage(Headers, 16384).PageSize == 4096);
  Headers.back().p_type = PT_NOTE;
  Headers.front().p_align = 4096;
  CHECK(ELFLoadLayout::ForImage(Headers, 16384).PageSize == 4096);
  CHECK(ELFLoadLayout::ForImage({}, 16384).PageSize == 4096);
}
