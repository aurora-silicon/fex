// Linux checks a program and its ELF interpreter (PT_INTERP) before execve replaces the process, so the caller gets an error and goes on.

#include "execve_elf_interpreter.h"

#include <type_traits>

struct TemporaryDirectory {
  TemporaryDirectory() {
    REQUIRE(mkdtemp(Path) != nullptr);
  }
  TemporaryDirectory(const TemporaryDirectory&) = delete;
  ~TemporaryDirectory() {
    rmdir(Path);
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
    const TemporaryDirectory Dir;
    Check(std::string(Dir.Path) + "/missing/ld.so", ENOENT);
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
