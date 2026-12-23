// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstring>

namespace FEX::PageSizeExec {
/**
 * @brief Builds the environment for running this program again, with the program the kernel opened for binfmt_misc.
 *
 * The kernel's AT_EXECFD does not survive another exec, so the fd goes through FEX_EXECVEFD, as when FEX runs an x86
 * program itself. The entries replace any the caller set. Without a program fd the environment is copied unchanged.
 *
 * Allocates nothing and needs no initialized libc: this runs before every constructor.
 *
 * @param Envp The environment to copy.
 * @param ProgramFD The value of AT_EXECFD, or 0.
 * @param ProgramPath The path the kernel names the program by, argv[1] from binfmt_misc.
 * @param FDEntry Storage for the FEX_EXECVEFD entry, enough for any fd.
 * @param Out Has room for the entries of Envp, two more and the terminating nullptr.
 */
inline void BuildEnvironment(char* const* Envp, unsigned long ProgramFD, const char* ProgramPath, char (&FDEntry)[40], char** Out) {
  static char PathBacked[] = "FEX_EXECVEFD_PATH=1";

  for (; *Envp; ++Envp) {
    if (ProgramFD && (strncmp(*Envp, "FEX_EXECVEFD=", 13) == 0 || strncmp(*Envp, "FEX_EXECVEFD_PATH=", 18) == 0)) {
      continue;
    }
    *Out++ = *Envp;
  }

  if (ProgramFD) {
    size_t Digits = 1;
    for (unsigned long Rest = ProgramFD; Rest >= 10; Rest /= 10) {
      ++Digits;
    }
    char* const Number = static_cast<char*>(mempcpy(FDEntry, "FEX_EXECVEFD=", 13));
    Number[Digits] = '\0';
    for (unsigned long Rest = ProgramFD; Digits; Rest /= 10) {
      Number[--Digits] = static_cast<char>('0' + Rest % 10);
    }
    *Out++ = FDEntry;
    // The kernel names a program that has no path, such as a memfd, /dev/fd/<FD>.
    if (ProgramPath && strncmp(ProgramPath, "/dev/fd/", 8) != 0) {
      *Out++ = PathBacked;
    }
  }
  *Out = nullptr;
}
} // namespace FEX::PageSizeExec
