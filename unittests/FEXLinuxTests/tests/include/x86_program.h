#pragma once

#include <cstdint>
#include <elf.h>
#include <span>
#include <string>

// An x86-64 program without a library. It starts at the beginning of Code.
// With the type ET_DYN it is a PIE. If it names an interpreter, that one is started instead.
inline std::string
MakeX86Program(std::span<const uint8_t> Code, uint16_t Type = ET_EXEC, uint64_t Address = 0x400000, const std::string& Interpreter = {}) {
  const uint16_t Segments = Interpreter.empty() ? 1 : 2;
  const uint64_t Start = sizeof(Elf64_Ehdr) + Segments * sizeof(Elf64_Phdr);
  const uint64_t InterpreterSize = Interpreter.empty() ? 0 : Interpreter.size() + 1;
  const uint64_t Size = Start + Code.size() + InterpreterSize;
  const Elf64_Ehdr Header {
    .e_ident = {ELFMAG0, ELFMAG1, ELFMAG2, ELFMAG3, ELFCLASS64, ELFDATA2LSB, EV_CURRENT},
    .e_type = Type,
    .e_machine = EM_X86_64,
    .e_version = EV_CURRENT,
    .e_entry = Address + Start,
    .e_phoff = sizeof(Elf64_Ehdr),
    .e_ehsize = sizeof(Elf64_Ehdr),
    .e_phentsize = sizeof(Elf64_Phdr),
    .e_phnum = Segments,
  };
  const Elf64_Phdr InterpreterSegment {
    .p_type = PT_INTERP,
    .p_flags = PF_R,
    .p_offset = Start + Code.size(),
    .p_vaddr = Address + Start + Code.size(),
    .p_filesz = InterpreterSize,
    .p_memsz = InterpreterSize,
    .p_align = 1,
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
  if (!Interpreter.empty()) {
    File.append(reinterpret_cast<const char*>(&InterpreterSegment), sizeof(InterpreterSegment));
  }
  File.append(reinterpret_cast<const char*>(&Segment), sizeof(Segment));
  File.append(reinterpret_cast<const char*>(Code.data()), Code.size());
  File.append(Interpreter.c_str(), InterpreterSize);
  return File;
}
