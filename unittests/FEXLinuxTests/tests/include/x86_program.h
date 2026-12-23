#pragma once

#include <cstdint>
#include <elf.h>
#include <span>
#include <string>

// An x86-64 program without a library. It starts at the beginning of Code.
inline std::string MakeX86Program(std::span<const uint8_t> Code) {
  constexpr uint64_t Address = 0x400000;
  const uint64_t Size = sizeof(Elf64_Ehdr) + sizeof(Elf64_Phdr) + Code.size();
  const Elf64_Ehdr Header {
    .e_ident = {ELFMAG0, ELFMAG1, ELFMAG2, ELFMAG3, ELFCLASS64, ELFDATA2LSB, EV_CURRENT},
    .e_type = ET_EXEC,
    .e_machine = EM_X86_64,
    .e_version = EV_CURRENT,
    .e_entry = Address + sizeof(Elf64_Ehdr) + sizeof(Elf64_Phdr),
    .e_phoff = sizeof(Elf64_Ehdr),
    .e_ehsize = sizeof(Elf64_Ehdr),
    .e_phentsize = sizeof(Elf64_Phdr),
    .e_phnum = 1,
  };
  const Elf64_Phdr Segment {
    .p_type = PT_LOAD,
    .p_flags = PF_R | PF_X,
    .p_vaddr = Address,
    .p_filesz = Size,
    .p_memsz = Size,
    .p_align = 0x10000,
  };

  std::string File;
  File.append(reinterpret_cast<const char*>(&Header), sizeof(Header));
  File.append(reinterpret_cast<const char*>(&Segment), sizeof(Segment));
  File.append(reinterpret_cast<const char*>(Code.data()), Code.size());
  return File;
}
