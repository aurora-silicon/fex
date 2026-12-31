#include <catch2/catch_test_macros.hpp>
#include "x86_program.h"

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <elf.h>
#include <fcntl.h>
#include <filesystem>
#include <span>
#include <string>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <vector>

// The first segment of a PIE can have any address, and Go links its PIEs to 0x400000. The loader has to subtract it. If not, the
// program is outside of the memory that was reserved for it, and the heap goes over it.

// A PIE without libraries, which is also used as the interpreter of a program. Its first address has to be 0x400000 there. It exits with:
//   1: AT_PHDR doesn't lead to its program headers
//   2: AT_ENTRY isn't its first instruction
//   3: started as an interpreter, and AT_BASE isn't its load address minus 0x400000
//   4: brk doesn't give a page
//   42: everything is right, and the page can be written to
// It is only copied to the files that the test makes, so it has to run at any address and can't use anything outside of it.
extern "C" const uint8_t PieProgram[];
extern "C" const uint8_t PieProgramEnd[];
__asm__(R"(
.pushsection .rodata
PieProgram:
  # r12 = the first instruction, rbx = the start of the file in memory
  lea rbx, [rip + PieProgram]
  mov r12, rbx
  and rbx, -4096

  # The stack has argc, argv, 0, envp, 0 and then the auxiliary vector. rsi = envp
  mov rcx, [rsp]
  lea rsi, [rsp + rcx * 8 + 16]
.Lpie_skip_envp:
  lodsq
  test rax, rax
  jnz .Lpie_skip_envp

  # r8 = AT_PHDR, r9 = AT_ENTRY, r10 = AT_BASE
  xor r10d, r10d
  mov edi, 1
.Lpie_next_auxv:
  lodsq
  mov rdx, rax
  lodsq
  cmp edx, 3 # AT_PHDR
  cmove r8, rax
  cmp edx, 9 # AT_ENTRY
  cmove r9, rax
  cmp edx, 7 # AT_BASE
  cmove r10, rax
  test edx, edx # AT_NULL
  jnz .Lpie_next_auxv

  # Without AT_BASE this is the program itself. edi has the exit code in case the next check fails.
  test r10, r10
  jnz .Lpie_interpreter
  lea rax, [rbx + 64] # The program headers follow the ELF header
  cmp rax, r8
  jne .Lpie_exit
  inc edi
  cmp r12, r9
  jne .Lpie_exit
  jmp .Lpie_heap

.Lpie_interpreter:
  mov edi, 3
  add r10, 0x400000
  cmp r10, rbx
  jne .Lpie_exit

.Lpie_heap:
  # r12 = brk(0), rax = brk(r12 + 4096) - r12
  xor edi, edi
  mov eax, 12 # brk
  syscall
  mov r12, rax
  lea rdi, [rax + 4096]
  mov eax, 12 # brk
  syscall
  sub rax, r12
  mov edi, 4
  cmp rax, 4096
  jne .Lpie_exit
  mov [r12], eax
  mov edi, 42

.Lpie_exit:
  mov eax, 231 # exit_group
  syscall
PieProgramEnd:
.popsection
)");

struct TemporaryDirectory {
  std::string Path = (std::filesystem::temp_directory_path() / "fex_pie.XXXXXX").string();

  TemporaryDirectory() {
    REQUIRE(mkdtemp(Path.data()) != nullptr);
  }
  ~TemporaryDirectory() {
    std::error_code Error;
    std::filesystem::remove_all(Path, Error);
  }
};

static std::string ReadLink(const char* Path) {
  char Data[PATH_MAX];
  const ssize_t Size = readlink(Path, Data, sizeof(Data));
  REQUIRE(Size > 0);
  return std::string(Data, Size);
}

static void MakeFile(const std::string& Path, const std::string& Data) {
  const int FD = open(Path.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0755);
  REQUIRE(FD != -1);
  REQUIRE(write(FD, Data.data(), Data.size()) == static_cast<ssize_t>(Data.size()));
  REQUIRE(close(FD) == 0);
}

// Returns the exit code, or the signal as a negative number.
static int Run(std::string Program) {
  // FEX answers for `/proc/self/exe`, but not for other names of the same link. Those lead to FEX itself.
  std::string Interpreter = ReadLink("/proc/self/./exe");
  std::vector<char*> Argv {Program.data(), nullptr};
  if (Interpreter != ReadLink("/proc/self/exe")) {
    Argv.insert(Argv.begin(), Interpreter.data());
  }
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    execv(Argv[0], Argv.data());
    _exit(255);
  }
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  return WIFEXITED(Status) ? WEXITSTATUS(Status) : -WTERMSIG(Status);
}

TEST_CASE("PIEs that don't start at address 0") {
  const std::span Code {PieProgram, PieProgramEnd};
  const TemporaryDirectory Directory;
  const std::string& Dir = Directory.Path;

  // The last one is further away than the image and its heap are long.
  for (const uint64_t Address : {0x0, 0x10000, 0x400000, 0x10000000}) {
    CAPTURE(Address);
    const std::string Program = Dir + "/program" + std::to_string(Address);
    MakeFile(Program, MakeX86Program(Code, ET_DYN, Address));
    CHECK(Run(Program) == 42);
  }

  const std::string Interpreter = Dir + "/interpreter";
  MakeFile(Interpreter, MakeX86Program(Code, ET_DYN, 0x400000));
  for (const uint64_t Address : {0x0, 0x400000}) {
    CAPTURE(Address);
    const std::string Program = Dir + "/interpreted" + std::to_string(Address);
    MakeFile(Program, MakeX86Program(Code, ET_DYN, Address, Interpreter));
    CHECK(Run(Program) == 42);
  }
}
