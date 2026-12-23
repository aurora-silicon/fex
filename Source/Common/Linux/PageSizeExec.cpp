// SPDX-License-Identifier: MIT
/*
$info$
tags: Common|PageSizeExec
desc: Runs FEX again when the kernel started it with larger pages than 4 KiB, or a 32-bit program without a limit for the stack
$end_info$
*/

#include "Common/Linux/PageSizeExec.h"

#include <cerrno>
#include <elf.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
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

  // The limit for the stack during an exec, in place of none. It tells the next start of FEX to remove the limit again. Shells set
  // multiples of 1 KiB, so nobody else should have this one. The kernel allows a quarter of the limit for arguments, but at most 6 MiB, so
  // they have as much room as without a limit.
  constexpr rlim_t EXEC_STACK_LIMIT = 32 * 1024 * 1024 + 1;

  // Returns whether the limit is in place. A sandbox or an emulator can refuse this, or ignore it without an error.
  bool SetStackLimit(rlim_t Limit) {
    struct rlimit Stack {
      .rlim_cur = Limit,
      .rlim_max = RLIM_INFINITY,
    };
    return setrlimit(RLIMIT_STACK, &Stack) == 0 && getrlimit(RLIMIT_STACK, &Stack) == 0 && Stack.rlim_cur == Limit;
  }

  // False only for programs that are surely 64-bit. Without an fd, only main can find the program, as it may be in the RootFS.
  bool CanBe32Bit(char** envp) {
    unsigned long FD = getauxval(AT_EXECFD);
    for (; !FD && *envp; ++envp) {
      if (strncmp(*envp, "FEX_EXECVEFD=", 13) == 0) {
        for (const char* Digit = *envp + 13; *Digit >= '0' && *Digit <= '9'; ++Digit) {
          FD = FD * 10 + (*Digit - '0');
        }
      }
    }
    unsigned char Ident[EI_NIDENT];
    return !FD || pread(static_cast<int>(FD), Ident, EI_NIDENT, 0) != EI_NIDENT || memcmp(Ident, ELFMAG, SELFMAG) != 0 ||
           Ident[EI_CLASS] != ELFCLASS64;
  }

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
   *
   * Without a limit for the stack, the kernel looks for free addresses from the bottom up, starting at a quarter of the
   * address space. A 32-bit program would get no memory then: FEX reserves everything above 4 GiB, so that the kernel
   * has to use what is below. The kernel decides this in exec as well, so FEX does one with a limit for such programs.
   */
  void ExecAgainIfNeeded(int argc, char** argv, char** envp) {
    struct rlimit Stack {};
    if (getrlimit(RLIMIT_STACK, &Stack) != 0) {
      Stack = {};
    }
    const bool HadExecLimit = Stack.rlim_cur == EXEC_STACK_LIMIT && Stack.rlim_max == RLIM_INFINITY;
    if (HadExecLimit) {
      SetStackLimit(RLIM_INFINITY);
    }
    const bool WrongLayout = Stack.rlim_cur == RLIM_INFINITY && CanBe32Bit(envp);

    bool WrongPageSize = false;
    int DefaultPageSize = GUEST_PAGE_SIZE;
    if (getauxval(AT_PAGESZ) != GUEST_PAGE_SIZE) {
      DefaultPageSize = prctl(PR_AURORA_GET_DEFAULT_PAGE_SIZE, 0UL, 0UL, 0UL, 0UL);
      if (DefaultPageSize == GUEST_PAGE_SIZE) {
        // This process was given larger pages on purpose. Asking for the default again could loop.
        return;
      }
      WrongPageSize = DefaultPageSize >= 0;
    }

    if (!WrongPageSize && !WrongLayout) {
      RestoreName(argc, argv, envp);
      return;
    }

    // Another exec would drop the credentials FEX was started with.
    if (getauxval(AT_SECURE)) {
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

    bool CanExec = !WrongPageSize || (prctl(PR_AURORA_SET_DEFAULT_PAGE_SIZE, GUEST_PAGE_SIZE, 0UL, 0UL, 0UL) == 0 &&
                                      prctl(PR_AURORA_SET_EXEC_PAGE_SIZE, GUEST_PAGE_SIZE, 0UL, 0UL, 0UL) == 0);
    if (CanExec && (WrongLayout || HadExecLimit) && !SetStackLimit(EXEC_STACK_LIMIT)) {
      // The next start would see no limit again. Only for the layout, it would then start again as well, and so on forever.
      CanExec = WrongPageSize;
    }
    if (CanExec) {
      execve(SelfExe, argv, static_cast<char**>(Environment));
    }

    // No /proc, for example. Leave the process as it was.
    if (WrongLayout || HadExecLimit) {
      SetStackLimit(RLIM_INFINITY);
    }
    if (WrongPageSize) {
      prctl(PR_AURORA_SET_EXEC_PAGE_SIZE, 0UL, 0UL, 0UL, 0UL);
      prctl(PR_AURORA_SET_DEFAULT_PAGE_SIZE, static_cast<unsigned long>(DefaultPageSize), 0UL, 0UL, 0UL);
    }
    munmap(Environment, Size);
    errno = 0;
  }

  // Before every constructor, those of shared libraries included: some of them allocate.
  __attribute__((section(".preinit_array"), used, retain)) void (*const Preinit)(int, char**, char**) = ExecAgainIfNeeded;
} // namespace
} // namespace FEX::PageSizeExec
