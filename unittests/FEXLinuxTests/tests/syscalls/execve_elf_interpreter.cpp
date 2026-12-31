// Linux checks a program and its ELF interpreter (PT_INTERP) before execve replaces the process, so the caller gets an error and goes on.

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
#include <type_traits>
#include <unistd.h>
#include <vector>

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

// Changes the current directory, until the end of the scope.
struct CurrentDirectory {
  explicit CurrentDirectory(const char* Path) {
    REQUIRE(getcwd(Old, sizeof(Old)) != nullptr);
    REQUIRE(chdir(Path) == 0);
  }
  CurrentDirectory(const CurrentDirectory&) = delete;
  ~CurrentDirectory() {
    CHECK(chdir(Old) == 0);
  }
  char Old[PATH_MAX];
};

// Returns the exit code of the program, or 1000 + errno if execve failed and the caller went on.
static int InChild(const std::function<void()>& Exec) {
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
static void CheckRun(const std::string& Data, int Expected) {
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

static std::string WithNul(const std::string& Path) {
  return Path + '\0';
}

TEMPLATE_TEST_CASE("execve - programs that start", "", ELF64, ELF32) {
  const TemporaryFile Interpreter {Image<TestType>(InterpreterRan).File()};
  const std::string Path = Interpreter.Path;

  SECTION("without an interpreter") {
    CheckRun(Image<TestType>(ProgramRan).File(), ProgramRan);
  }
  SECTION("with an interpreter") {
    CheckRun(Image<TestType>(ProgramRan, WithNul(Path)).File(), InterpreterRan);
  }
  SECTION("with the longest path") {
    CheckRun(Image<TestType>(ProgramRan, WithNul(std::string(PATH_MAX - 1 - Path.size(), '/') + Path)).File(), InterpreterRan);
  }
  SECTION("with something after the path") {
    CheckRun(Image<TestType>(ProgramRan, WithNul(WithNul(Path) + "text")).File(), InterpreterRan);
  }
  SECTION("with a relative path") {
    const CurrentDirectory Root {"/"};
    CheckRun(Image<TestType>(ProgramRan, WithNul(Path.substr(1))).File(), InterpreterRan);
  }
}

TEMPLATE_TEST_CASE("execve - bad interpreter", "", ELF64, ELF32) {
  using Other = std::conditional_t<std::is_same_v<TestType, ELF64>, ELF32, ELF64>;
  const auto Check = [](const std::string& Path, int Error) {
    CheckRun(Image<TestType>(ProgramRan, WithNul(Path)).File(), 1000 + Error);
  };
  const auto CheckFile = [&](const std::string& Data, int Error, mode_t Mode = 0755) {
    const TemporaryFile Interpreter {Data, Mode};
    Check(Interpreter.Path, Error);
  };
  Image<TestType> Interpreter {InterpreterRan};

  SECTION("missing") {
    Check("/tmp/missing/ld.so", ENOENT);
  }
  SECTION("below a file") {
    const TemporaryFile File {"text"};
    Check(std::string(File.Path) + "/ld.so", ENOTDIR);
  }
  SECTION("not a file") {
    Check("/tmp", EACCES);
  }
  SECTION("not executable") {
    CheckFile(Interpreter.File(), EACCES, 0644);
  }
  SECTION("text") {
    CheckFile(std::string(1000, 'x'), ELIBBAD);
  }
  SECTION("shorter than a header") {
    CheckFile("text", EIO);
  }
  SECTION("for the other bitness") {
    CheckFile(Image<Other>(InterpreterRan).File(), ELIBBAD);
  }
  SECTION("for another processor") {
    Interpreter.Header.e_machine = EM_S390;
    CheckFile(Interpreter.File(), ELIBBAD);
  }
  SECTION("without program headers") {
    Interpreter.Header.e_phnum = 0;
    CheckFile(Interpreter.File(), ELIBBAD);
  }
}

// Here FEX is stricter than Linux, which finds the wrong type too late for an error. There, the new process gets a SIGSEGV.
TEMPLATE_TEST_CASE("execve - type of the interpreter", "", ELF64, ELF32) {
  Image<TestType> Interpreter {InterpreterRan};

  for (const int Type : {ET_NONE, ET_REL, ET_CORE}) {
    CAPTURE(Type);
    Interpreter.Header.e_type = Type;
    const TemporaryFile File {Interpreter.File()};
    CheckRun(Image<TestType>(ProgramRan, WithNul(File.Path)).File(), 1000 + ELIBBAD);
  }
}

TEMPLATE_TEST_CASE("execve - bad program", "", ELF64, ELF32) {
  const TemporaryFile Interpreter {Image<TestType>(InterpreterRan).File()};
  const std::string Path = Interpreter.Path;
  Image<TestType> Program {ProgramRan};

  SECTION("type") {
    for (const int Type : {ET_NONE, ET_REL, ET_CORE}) {
      CAPTURE(Type);
      Program.Header.e_type = Type;
      CheckRun(Program.File(), 1000 + ENOEXEC);
    }
  }
  SECTION("no program headers") {
    Program.Header.e_phnum = 0;
    CheckRun(Program.File(), 1000 + ENOEXEC);
  }
  SECTION("size of a program header") {
    Program.Header.e_phentsize += 8;
    CheckRun(Program.File(), 1000 + ENOEXEC);
  }
  SECTION("program headers after the end of the file") {
    Program.Header.e_phoff = 0x10000;
    CheckRun(Program.File(), 1000 + ENOEXEC);
  }
  SECTION("empty name of the interpreter") {
    CheckRun(Image<TestType>(ProgramRan, WithNul("")).File(), 1000 + ENOEXEC);
  }
  SECTION("name without a NUL") {
    CheckRun(Image<TestType>(ProgramRan, Path).File(), 1000 + ENOEXEC);
  }
  SECTION("name that is too long") {
    CheckRun(Image<TestType>(ProgramRan, WithNul(std::string(PATH_MAX - Path.size(), '/') + Path)).File(), 1000 + ENOEXEC);
  }
  SECTION("name after the end of the file") {
    Image<TestType> Cut {ProgramRan, WithNul(Path)};
    Cut.Segments[1].p_offset = 0x10000;
    CheckRun(Cut.File(), 1000 + EIO);
  }
}
