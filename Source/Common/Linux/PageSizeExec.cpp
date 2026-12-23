// SPDX-License-Identifier: MIT
/*
$info$
tags: Common|PageSizeExec
desc: Runs FEX again with 4 KiB pages when the kernel started it with larger ones
$end_info$
*/

#include "Common/Linux/PageSizeExec.h"

#include <cerrno>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>

namespace FEX::PageSizeExec {
namespace {
  // Aurora kernels pick the page size of a process when it execs. The default is inherited by children.
  // Kernels without this fail the prctls, and FEX then starts as it always did.
  constexpr int PR_AURORA_SET_EXEC_PAGE_SIZE = 0x41555001;
  constexpr int PR_AURORA_SET_DEFAULT_PAGE_SIZE = 0x41555003;
  constexpr int PR_AURORA_GET_DEFAULT_PAGE_SIZE = 0x41555004;
  constexpr unsigned long GUEST_PAGE_SIZE = 4096;
  constexpr char SelfExe[] = "/proc/self/exe";

  // The kernel names a process after the file it execs, "exe" for the one below. Give it back the name it had: the x86
  // program's from binfmt_misc, FEX's own otherwise.
  void RestoreName(int argc, char** argv, char** envp) {
    char Name[16] {};
    if (prctl(PR_GET_NAME, Name, 0, 0, 0) != 0 || strcmp(Name, "exe") != 0) {
      return;
    }
    bool FromBinfmt = false;
    for (; *envp; ++envp) {
      FromBinfmt |= strncmp(*envp, "FEX_EXECVEFD=", 13) == 0;
    }
    const int Index = FromBinfmt ? 1 : 0;
    const char* Path = argc > Index ? argv[Index] : nullptr;
    if (!Path) {
      return;
    }
    const char* Slash = strrchr(Path, '/');
    prctl(PR_SET_NAME, Slash ? Slash + 1 : Path, 0, 0, 0);
  }

  /**
   * x86 programs need 4 KiB pages, and FEX's allocators refuse larger ones before main runs. Whoever starts an x86
   * program through binfmt_misc has the system's page size, so FEX has to ask for 4 KiB pages itself, and exec once to
   * get them.
   */
  void ExecWithGuestPageSize(int argc, char** argv, char** envp) {
    if (getauxval(AT_PAGESZ) == GUEST_PAGE_SIZE) {
      RestoreName(argc, argv, envp);
      return;
    }

    // Another exec would drop the credentials FEX was started with.
    if (getauxval(AT_SECURE)) {
      return;
    }

    // If 4 KiB pages are the default already, this process was given larger ones on purpose. Asking again could loop.
    const int Previous = prctl(PR_AURORA_GET_DEFAULT_PAGE_SIZE, 0UL, 0UL, 0UL, 0UL);
    if (Previous < 0 || Previous == GUEST_PAGE_SIZE) {
      return;
    }

    size_t Count {};
    while (envp[Count]) {
      ++Count;
    }
    const size_t Size = (Count + 3) * sizeof(char*);
    void* Environment = mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (Environment == MAP_FAILED) {
      return;
    }

    char FDEntry[40];
    BuildEnvironment(envp, getauxval(AT_EXECFD), argc > 1 ? argv[1] : nullptr, FDEntry, static_cast<char**>(Environment));

    if (prctl(PR_AURORA_SET_DEFAULT_PAGE_SIZE, GUEST_PAGE_SIZE, 0UL, 0UL, 0UL) == 0) {
      if (prctl(PR_AURORA_SET_EXEC_PAGE_SIZE, GUEST_PAGE_SIZE, 0UL, 0UL, 0UL) == 0) {
        execve(SelfExe, argv, static_cast<char**>(Environment));
      }
      // No /proc, for example. Leave the process as it was.
      prctl(PR_AURORA_SET_EXEC_PAGE_SIZE, 0UL, 0UL, 0UL, 0UL);
      prctl(PR_AURORA_SET_DEFAULT_PAGE_SIZE, static_cast<unsigned long>(Previous), 0UL, 0UL, 0UL);
    }
    munmap(Environment, Size);
    errno = 0;
  }

  // Before every constructor, those of shared libraries included: some of them allocate.
  __attribute__((section(".preinit_array"), used, retain)) void (*const Preinit)(int, char**, char**) = ExecWithGuestPageSize;
} // namespace
} // namespace FEX::PageSizeExec
