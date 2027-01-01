#pragma once

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <elf.h>
#include <fcntl.h>
#include <functional>
#include <string>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

// The exit codes of the program itself and of its interpreter, which Linux starts instead if there is one
constexpr int ProgramRan = 41;
constexpr int InterpreterRan = 42;

// The code of the programs and interpreters that the test makes. It is only copied to files, and never runs in the test itself. These
// instructions have the same encoding in 64-bit and in 32-bit code, so the test has both in each of its builds.
extern "C" const char Program64[], Interpreter64[], End64[];
extern "C" const char Program32[], Interpreter32[], End32[];
__asm__(R"(
.pushsection .rodata
Program64:
  mov edi, 41 # ProgramRan
  mov eax, 231 # exit_group
  syscall
Interpreter64:
  mov edi, 42 # InterpreterRan
  mov eax, 231 # exit_group
  syscall
End64:

Program32:
  mov ebx, 41 # ProgramRan
  mov eax, 252 # exit_group
  int 0x80
Interpreter32:
  mov ebx, 42 # InterpreterRan
  mov eax, 252 # exit_group
  int 0x80
End32:
.popsection
)");

struct ELF64 {
  using Ehdr = Elf64_Ehdr;
  using Phdr = Elf64_Phdr;
  static constexpr uint8_t Class = ELFCLASS64;
  static constexpr uint16_t Machine = EM_X86_64;
  static std::string Exit(int Code) {
    return Code == ProgramRan ? std::string(Program64, Interpreter64) : std::string(Interpreter64, End64);
  }
};

struct ELF32 {
  using Ehdr = Elf32_Ehdr;
  using Phdr = Elf32_Phdr;
  static constexpr uint8_t Class = ELFCLASS32;
  static constexpr uint16_t Machine = EM_386;
  static std::string Exit(int Code) {
    return Code == ProgramRan ? std::string(Program32, Interpreter32) : std::string(Interpreter32, End32);
  }
};

template<typename ELF>
struct Image {
  typename ELF::Ehdr Header {};
  typename ELF::Phdr Segments[2] {};
  std::string Data;

  // Interp is all of PT_INTERP, with its NUL. Without it, there is no PT_INTERP.
  explicit Image(int ExitCode, const std::string& Interp = {}) {
    constexpr size_t Start = sizeof(Header) + sizeof(Segments);
    const std::string Code = ELF::Exit(ExitCode);
    Data = Code + Interp;

    Header.e_ident[EI_MAG0] = ELFMAG0;
    Header.e_ident[EI_MAG1] = ELFMAG1;
    Header.e_ident[EI_MAG2] = ELFMAG2;
    Header.e_ident[EI_MAG3] = ELFMAG3;
    Header.e_ident[EI_CLASS] = ELF::Class;
    Header.e_ident[EI_DATA] = ELFDATA2LSB;
    Header.e_ident[EI_VERSION] = EV_CURRENT;
    Header.e_type = ET_DYN;
    Header.e_machine = ELF::Machine;
    Header.e_version = EV_CURRENT;
    Header.e_entry = Start;
    Header.e_phoff = sizeof(Header);
    Header.e_ehsize = sizeof(Header);
    Header.e_phentsize = sizeof(Segments[0]);
    Header.e_phnum = Interp.empty() ? 1 : 2;

    Segments[0].p_type = PT_LOAD;
    Segments[0].p_flags = PF_R | PF_X;
    Segments[0].p_filesz = Segments[0].p_memsz = Start + Data.size();
    Segments[0].p_align = 0x10000;
    Segments[1].p_type = PT_INTERP;
    Segments[1].p_flags = PF_R;
    Segments[1].p_offset = Segments[1].p_vaddr = Start + Code.size();
    Segments[1].p_filesz = Segments[1].p_memsz = Interp.size();
    Segments[1].p_align = 1;
  }

  std::string File() const {
    std::string Result(reinterpret_cast<const char*>(&Header), sizeof(Header));
    Result.append(reinterpret_cast<const char*>(Segments), sizeof(Segments));
    return Result + Data;
  }
};

struct TemporaryFile {
  explicit TemporaryFile(const std::string& Data, mode_t Mode = 0755) {
    const int fd = mkostemp(Path, O_CLOEXEC);
    REQUIRE(fd != -1);
    REQUIRE(write(fd, Data.data(), Data.size()) == static_cast<ssize_t>(Data.size()));
    REQUIRE(fchmod(fd, Mode) == 0);
    close(fd);
  }
  TemporaryFile(const TemporaryFile&) = delete;
  ~TemporaryFile() {
    unlink(Path);
  }
  char Path[40] = "/tmp/execve_interpreter.XXXXXX";
};

// Returns the exit code of the program, or 1000 + errno if execve failed and the caller went on.
inline int InChild(const std::function<void()>& Exec) {
  int Pipe[2];
  REQUIRE(pipe2(Pipe, O_CLOEXEC) == 0);
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    Exec();
    const int Error = errno;
    _exit(write(Pipe[1], &Error, sizeof(Error)) == sizeof(Error) ? 0 : 1);
  }
  close(Pipe[1]);
  int Error {};
  const bool Failed = read(Pipe[0], &Error, sizeof(Error)) == sizeof(Error);
  close(Pipe[0]);
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  REQUIRE(WIFEXITED(Status));
  return Failed ? 1000 + Error : WEXITSTATUS(Status);
}

// All ways to start a program: by path, by descriptor, and as the interpreter of a script. They have the same result.
inline void CheckRun(const std::string& Data, int Expected) {
  const TemporaryFile Program {Data};
  const TemporaryFile Script {std::string("#!") + Program.Path + "\n"};
  char Name[] = "argv0";
  char* const Arguments[] = {Name, nullptr};

  CHECK(InChild([&] { execve(Program.Path, Arguments, environ); }) == Expected);
  CHECK(InChild([&] { execve(Script.Path, Arguments, environ); }) == Expected);

  for (const int CloseOnExec : {0, O_CLOEXEC}) {
    CAPTURE(CloseOnExec);
    const int fd = open(Program.Path, O_RDONLY | CloseOnExec);
    REQUIRE(fd != -1);
    REQUIRE(lseek(fd, 3, SEEK_SET) == 3);
    CHECK(InChild([&] { syscall(SYS_execveat, fd, "", Arguments, environ, AT_EMPTY_PATH); }) == Expected);
    if (Expected >= 1000) {
      // The descriptor is still the caller's.
      CHECK(lseek(fd, 0, SEEK_CUR) == 3);
    }
    close(fd);
  }
}

inline std::string WithNul(const std::string& Path) {
  return Path + '\0';
}
