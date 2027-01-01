// FEX checks the type of an ELF interpreter before execve replaces the process, returning ELIBBAD instead of killing the new process with
// SIGSEGV as Linux does.

#include "execve_elf_interpreter.h"

TEMPLATE_TEST_CASE("execve - type of the interpreter", "", ELF64, ELF32) {
  Image<TestType> Interpreter {InterpreterRan};

  for (const int Type : {ET_NONE, ET_REL, ET_CORE}) {
    CAPTURE(Type);
    Interpreter.Header.e_type = Type;
    const TemporaryFile File {Interpreter.File()};
    CheckRun(Image<TestType>(ProgramRan, WithNul(File.Path)).File(), 1000 + ELIBBAD);
  }
}
