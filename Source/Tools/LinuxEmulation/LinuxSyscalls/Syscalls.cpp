// SPDX-License-Identifier: MIT
/*
$info$
category: LinuxSyscalls ~ Linux syscall emulation, marshaling and passthrough
tags: LinuxSyscalls|common
desc: Glue logic, brk allocations
$end_info$
*/

#include "CodeLoader.h"

#include "Linux/Utils/ELFContainer.h"
#include "Linux/Utils/ELFParser.h"
#include "Linux/Utils/XkbCompat.h"

#include "LinuxSyscalls/LinuxAllocator.h"
#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/Utils/Threads.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/x32/Types.h"
#include "LinuxSyscalls/x64/Types.h"
#include "Thunks.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/FaultSafeGuestRead.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/FileLoading.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/list.h>
#include <FEXCore/fextl/sstream.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>
#include <FEXHeaderUtils/Filesystem.h>
#include <FEXHeaderUtils/Shebang.h>
#include <FEXHeaderUtils/Syscalls.h>

#include <algorithm>
#include <charconv>
#include <functional>
#include <linux/audit.h>
#include <linux/seccomp.h>
#include <memory>
#include <regex>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string.h>
#include <signal.h>
#include <system_error>
#include <syscall.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/utsname.h>
#include <thread>
#include <unistd.h>

namespace FEX::HLE {
class SignalDelegator;
SyscallHandler* _SyscallHandler {};

template<bool IncrementOffset, typename T>
uint64_t GetDentsEmulation(int fd, T* dirp, uint32_t count) {
  uint64_t Result = syscall(SYSCALL_DEF(getdents64), static_cast<uint64_t>(fd), dirp, static_cast<uint64_t>(count));

  // Now copy back in to the array we were given
  if (Result != -1) {
    constexpr size_t InputNameOffset = offsetof(FEX::HLE::x64::linux_dirent_64, d_name);
    const auto ValidRecord = [Result](const FEX::HLE::x64::linux_dirent_64* Record, uint64_t Offset) {
      return Result - Offset > InputNameOffset && Record->d_reclen > InputNameOffset && Record->d_reclen <= Result - Offset;
    };

    // If the outgoing d_ino is smaller than the incoming d_ino from the kernel
    // Then we need to check for overflow before writing any of the data back
    if constexpr (sizeof(decltype(FEX::HLE::x64::linux_dirent_64::d_ino)) > sizeof(decltype(T::d_ino))) {
      uint64_t TmpOffset = 0;
      while (TmpOffset < Result) {
        FEX::HLE::x64::linux_dirent_64* Tmp = (FEX::HLE::x64::linux_dirent_64*)(reinterpret_cast<uint64_t>(dirp) + TmpOffset);
        if (!ValidRecord(Tmp, TmpOffset)) {
          return -EIO;
        }
        decltype(T::d_ino) Result_d_ino = Tmp->d_ino;

        if (Result_d_ino != Tmp->d_ino) {
          // The resulting d_ino truncated, return error
          return -EOVERFLOW;
        }
        TmpOffset += Tmp->d_reclen;
      }
    }

    uint64_t Offset = 0;
    uint64_t TmpOffset = 0;
    size_t OffsetIndex = 1;
    // Legacy records have the same size or are smaller than their getdents64
    // counterparts, so conversion can compact the buffer in place.
    while (TmpOffset < Result) {
      T* Outgoing = (T*)(reinterpret_cast<uint64_t>(dirp) + Offset);
      FEX::HLE::x64::linux_dirent_64* Tmp = (FEX::HLE::x64::linux_dirent_64*)(reinterpret_cast<uint64_t>(dirp) + TmpOffset);

      if (!ValidRecord(Tmp, TmpOffset)) {
        return -EIO;
      }

      // Save the input fields before writing an overlapping output header or name.
      const auto InputRecLen = Tmp->d_reclen;
      const auto InputIno = Tmp->d_ino;
      const auto InputOff = Tmp->d_off;
      const auto InputType = Tmp->d_type;
      const size_t NameCapacity = InputRecLen - InputNameOffset;
      const size_t NameSize = strnlen(Tmp->d_name, NameCapacity);
      if (NameSize == NameCapacity) {
        return -EIO;
      }
      const size_t NameLength = NameSize + 1;
      const size_t NewRecLen = FEXCore::AlignUp(offsetof(T, d_name) + NameLength + 1, sizeof(decltype(T::d_ino)));
      Outgoing->d_ino = InputIno;

      // 32-bit getdents can't safely handle d_off
      // A safe way of emulating this is to just use an incrementing offset from 1
      Outgoing->d_off = IncrementOffset ? OffsetIndex : InputOff;
      Outgoing->d_reclen = NewRecLen;

      // Copies null character as well
      memmove(Outgoing->d_name, Tmp->d_name, NameLength);

      // Copy the hidden d_type flag
      Outgoing->d_name[NewRecLen - offsetof(T, d_name) - 1] = InputType;

      TmpOffset += InputRecLen;

      if (FEX::HLE::_SyscallHandler->FM.IsProtectedFile(fd, Outgoing->d_name)) {
        continue;
      }

      Offset += NewRecLen;

      ++OffsetIndex;
    }
    Result = Offset;
  }
  SYSCALL_ERRNO();
}

template uint64_t GetDentsEmulation<false>(int, FEX::HLE::x64::linux_dirent*, uint32_t);

template uint64_t GetDentsEmulation<true>(int, FEX::HLE::x32::linux_dirent_32*, uint32_t);

static fextl::string GetShebangInterpFile(const FHU::FileHeader& Header) {
  const auto Script = FHU::ParseShebang(Header);
  if (!Script) {
    return {};
  }

  fextl::string Interpreter(Script->Interpreter);
  // An absolute interpreter is looked up in the rootfs first, then on the host, as the loader does
  // (FEXInterpreter's InterpreterHandler) and as guest path lookups do. A relative one is used as is.
  if (Interpreter[0] == '/') {
    auto RootFSInterpreter = FEX::HLE::_SyscallHandler->FM.GetEmulatedPath(Interpreter.c_str(), true);
    if (!RootFSInterpreter.empty() && FHU::Filesystem::Exists(RootFSInterpreter)) {
      return RootFSInterpreter;
    }
  }

  return Interpreter;
}

static fextl::string GetShebangInterpFD(int FD) {
  // We don't know the state of the FD coming in since this might be a guest tracked FD.
  // Need to be extra careful here not to adjust file offsets and status flags.
  //
  // Can't use dup since that makes the FD have the same file description backing both FDs.

  FHU::FileHeader Header {};
  if (pread(FD, Header.data(), Header.size(), 0) <= 0) {
    return {};
  }

  return GetShebangInterpFile(Header);
}

static fextl::string GetShebangInterpFilename(const fextl::string& Filename) {
  // Open the Filename to determine if it is a shebang file.
  int FD = open(Filename.c_str(), O_RDONLY | O_CLOEXEC);
  if (FD == -1) {
    return {};
  }

  auto Interp = GetShebangInterpFD(FD);
  close(FD);
  return Interp;
}

// Checks what the kernel does before it looks at the format of a program. If FEX starts itself, the kernel doesn't see the guest's file.
// Returns zero or an error.
static uint64_t CheckExecutable(int FD, const char* Path, int Flags) {
  struct stat Info {};
  if (fstatat(FD, Path, &Info, Flags) == -1) {
    return -errno;
  }
  // faccessat2 ignores the mode on a FUSE file system without default_permissions, like the image of a RootFS.
  constexpr mode_t AnyExecute = S_IXUSR | S_IXGRP | S_IXOTH;
  if (!S_ISREG(Info.st_mode) || (Info.st_mode & AnyExecute) == 0) {
    return -EACCES;
  }
  return ::syscall(SYSCALL_DEF(faccessat2), FD, Path, X_OK, AT_EACCESS | Flags) == -1 ? -errno : 0;
}

// Checks the interpreter of a script. If that is a script too, goes on with its interpreter, and leaves the program that runs in the end
// in Interpreter. Returns zero or an error.
static uint64_t FollowInterpreters(fextl::string* Interpreter) {
  for (int Scripts = 1;; ++Scripts) {
    if (const uint64_t Error = CheckExecutable(AT_FDCWD, Interpreter->c_str(), 0)) {
      return Error;
    }
    // The kernel opens the interpreter of a script before it counts the script.
    if (Scripts > FHU::MaxScripts) {
      return -ELOOP;
    }
    auto Next = GetShebangInterpFilename(*Interpreter);
    if (Next.empty()) {
      return 0;
    }
    *Interpreter = std::move(Next);
  }
}

#ifndef AT_EXECVE_CHECK
#define AT_EXECVE_CHECK 0x10000
#endif

uint64_t ExecveHandler(FEXCore::Core::CpuStateFrame* Frame, const char* pathname, char* const* argv, char* const* envp, ExecveAtArgs Args) {
  auto SyscallHandler = FEX::HLE::_SyscallHandler;

  fextl::string Filename {};

  // AT_EMPTY_PATH is only used if the pathname is empty.
  const bool IsFDExec = (Args.flags & AT_EMPTY_PATH) && strlen(pathname) == 0;
  // A relative path starts at the directory of the descriptor.
  const bool IsRelativeToFD = !IsFDExec && Args.dirfd != AT_FDCWD && pathname[0] != '/' && pathname[0] != 0;
  fextl::string FDExecEnv;
  fextl::string FDSeccompEnv;

  if (!IsFDExec) {
    // For absolute paths, check the rootfs first (if available)
    if (pathname[0] == '/') {
      auto Path = SyscallHandler->FM.GetEmulatedPath(pathname, true);
      if (!Path.empty() && FHU::Filesystem::Exists(Path)) {
        Filename = std::move(Path);
      } else {
        Filename = pathname;
      }
    } else if (IsRelativeToFD) {
      // Only the name that the kernel gives to the program, or to the interpreter of a script. It can be longer than PATH_MAX, and /dev/fd
      // may be missing, so the file is opened through the descriptor.
      Filename = fextl::fmt::format("/dev/fd/{}/{}", Args.dirfd, pathname);
    } else {
      Filename = pathname;
    }

    int pid = getpid();

    char PidSelfPath[50];
    snprintf(PidSelfPath, 50, "/proc/%i/exe", pid);

    if (strcmp(pathname, "/proc/self/exe") == 0 || strcmp(pathname, "/proc/thread-self/exe") == 0 || strcmp(pathname, PidSelfPath) == 0) {
      // If the application is trying to execve `/proc/self/exe` or its variants,
      // then we need to redirect this path to the true application path.
      // This is because this path is a symlink to the executing application, which is always `FEX`.
      // ex: JRE and shapez.io do this self-execution.
      Filename = SyscallHandler->Filename();

      // The program may only exist inside the RootFS.
      auto Path = SyscallHandler->FM.GetEmulatedPath(Filename.c_str(), true);
      if (!Path.empty() && FHU::Filesystem::Exists(Path)) {
        Filename = std::move(Path);
      }
    }
  }

  if (Args.flags & AT_EXECVE_CHECK) {
    // The kernel only checks whether the file may be executed. The format doesn't matter and nothing runs.
    const char* Path = IsRelativeToFD ? pathname : Filename.c_str();
    const uint64_t Result = ::syscall(SYS_execveat, Args.dirfd, Path, argv, envp, Args.flags);
    SYSCALL_ERRNO();
  }

  // Read only once, as another thread can close the descriptor. AT_FDCWD has no flags.
  const bool UsesFD = IsFDExec || IsRelativeToFD;
  const int FDFlags = UsesFD && Args.dirfd != AT_FDCWD ? fcntl(Args.dirfd, F_GETFD) : 0;
  if (FDFlags == -1) {
    return -EBADF;
  }
  const bool IsCloseOnExecFD = FDFlags & FD_CLOEXEC;

  if (const uint64_t Error = IsFDExec       ? CheckExecutable(Args.dirfd, "", AT_EMPTY_PATH) :
                             IsRelativeToFD ? CheckExecutable(Args.dirfd, pathname, 0) :
                                              CheckExecutable(AT_FDCWD, Filename.c_str(), 0)) {
    return Error;
  }

  // A file relative to a descriptor is opened once, for all that follows.
  struct OpenedFile {
    ~OpenedFile() {
      if (FD != -1) {
        close(FD);
      }
    }
    const int FD;
  };
  const OpenedFile RelativeFile {IsRelativeToFD ? openat(Args.dirfd, pathname, O_RDONLY | O_CLOEXEC) : -1};
  if (IsRelativeToFD && RelativeFile.FD == -1) {
    return -errno;
  }
  // The program or script if UsesFD is set. Otherwise Filename is its path.
  const int FileFD = IsFDExec ? Args.dirfd : RelativeFile.FD;

  fextl::string ShebangInterpreter = UsesFD ? GetShebangInterpFD(FileFD) : GetShebangInterpFilename(Filename);
  const bool IsShebang = !ShebangInterpreter.empty();

  // Of the program that runs in the end
  ELFLoader::ELFContainer::ELFType Type;
  if (IsShebang) {
    // The interpreter opens a script from a descriptor, or relative to one, through that descriptor, so it has to stay open.
    if (IsCloseOnExecFD) {
      return -ENOENT;
    }
    if (const uint64_t Error = FollowInterpreters(&ShebangInterpreter)) {
      return Error;
    }
    Type = ELFLoader::ELFContainer::GetELFType(ShebangInterpreter);
  } else {
    Type = UsesFD ? ELFLoader::ELFContainer::GetELFType(FileFD) : ELFLoader::ELFContainer::GetELFType(Filename);
  }

  if (Type == ELFLoader::ELFContainer::ELFType::TYPE_NONE) {
    // If our interpeter doesn't support this file format AND ELF format is NONE then ENOEXEC
    // binfmt_misc could end up handling this case but we can't know that without parsing binfmt_misc ourselves
    // Return -ENOEXEC until proven otherwise
    return -ENOEXEC;
  }

  // We are trying to execute an ELF of a different architecture, or a script for one (e.g. /usr/bin/python from the host FS).
  // We can't know if we can support this without architecture specific checks and binfmt_misc parsing
  // Just execve it and let the kernel handle the process, without FEX. The kernel doesn't look for the interpreter of a script in the
  // RootFS.
  const bool RunsWithoutFEX = Type == ELFLoader::ELFContainer::ELFType::TYPE_OTHER_ELF;

  fextl::vector<const char*> EnvpArgs {};
  char* const* EnvpPtr = envp;
  int ProgramFD {-1};

  auto SeccompFD = SyscallHandler->SeccompEmulator.SerializeFilters(Frame);
  const auto HasSeccomp = SeccompFD.has_value() && *SeccompFD != -1;

  auto CloseSeccompFD = [&HasSeccomp, &SeccompFD]() {
    if (HasSeccomp) {
      close(*SeccompFD);
    }
  };

  const bool IsX86ELF =
    !IsShebang && (Type == ELFLoader::ELFContainer::ELFType::TYPE_X86_32 || Type == ELFLoader::ELFContainer::ELFType::TYPE_X86_64);

  // If the FEX interpreter is installed then just execve the ELF file. This will stay inside of our emulated environment, since binfmt_misc
  // will capture it. It can't run a program from a close-on-exec FD.
  const bool IsBinfmtCompatible = IsX86ELF && SyscallHandler->IsInterpreterInstalled() && !IsCloseOnExecFD;
  // Otherwise start FEX and give it the program as an FD, through the environment.
  const bool NeedsProgramFD = IsX86ELF && !IsBinfmtCompatible;

  // Need to copy over envp variables if we are appending data.
  const bool NeedsFEXEnv = NeedsProgramFD || HasSeccomp;
  const bool ShouldStripXkbShim = SyscallHandler->HasInjectedXkbShim() && envp != nullptr;
  const bool NeedsEnvpCopy = NeedsFEXEnv || ShouldStripXkbShim;

  fextl::list<fextl::string> SanitizedEnvStrings;
  if (NeedsEnvpCopy) {
    if (envp) {
      if (ShouldStripXkbShim) {
        if (!FEX::XkbCompat::SanitizeGuestExecveEnvp(envp, FEX::XkbCompat::DefaultMaxPreloadValueBytes(), EnvpArgs, SanitizedEnvStrings,
                                                     FEXCore::FaultSafeGuestRead::ReadGuestByte)) {
          CloseSeccompFD();
          return -EFAULT;
        }
      } else {
        auto OldEnvp = envp;
        while (*OldEnvp) {
          ///< Copy the pointers to our own vector of environment variables.
          EnvpArgs.emplace_back(*OldEnvp);
          ++OldEnvp;
        }
      }
    }

    if (NeedsProgramFD) {
      if (!IsFDExec) {
        // Without a visible binfmt interpreter, the next FEX process resolves guest paths through RootFS.
        // Keep the already resolved host ELF open so a binary outside that RootFS can still be executed.
        // FEX_EXECVEFD_PATH distinguishes this path-backed FD from an anonymous memfd exec.
        EnvpArgs.emplace_back("FEX_EXECVEFD_PATH=1");
      }
      // FEX closes the FD that it gets, but the program keeps the guest's one, unless that is close-on-exec. The copy never is.
      ProgramFD = UsesFD ? dup(FileFD) : open(Filename.c_str(), O_RDONLY);
      if (ProgramFD == -1) {
        const int Error = errno;
        CloseSeccompFD();
        return -Error;
      }

      // Create the environment variable to pass the FD to our FEX.
      // Needs to stick around until execveat completes.
      FDExecEnv = fextl::fmt::format("FEX_EXECVEFD={}", ProgramFD);

      // Insert the FD for FEX to track.
      EnvpArgs.emplace_back(FDExecEnv.data());
    }

    if (HasSeccomp) {
      // Create the environment variable to pass the FD to our FEX.
      // Needs to stick around until execveat completes.
      FDSeccompEnv = fextl::fmt::format("FEX_SECCOMPFD={}", *SeccompFD);

      // Insert the FD for FEX to track.
      EnvpArgs.emplace_back(FDSeccompEnv.data());
    }

    // Emplace nullptr at the end to stop
    EnvpArgs.emplace_back(nullptr);

    ///< Set the EnvpPtr to our copy.
    EnvpPtr = const_cast<char* const*>(EnvpArgs.data());
  }

  // Has to be written before the program is replaced. The errors above leave it open, as this process goes on then.
  Frame->Thread->CTX->FlushAndCloseCodeMap();

  if (!IsFDExec && !IsBinfmtCompatible) {
    // With a merged RootFS, the entire real filesystem is visible through the rootfs
    // prefix. If we are executing a non-emulated binary, we should do so through the host
    // path.

    auto Path = SyscallHandler->FM.GetHostPath(Filename, true);
    if (!Path.empty() && FHU::Filesystem::Exists(Path)) {
      Filename = std::move(Path);
    }
  }

  if (IsBinfmtCompatible || RunsWithoutFEX) {
    const char* Path = IsRelativeToFD ? pathname : Filename.c_str();
    const uint64_t Result = ::syscall(SYS_execveat, Args.dirfd, Path, argv, EnvpPtr, Args.flags);
    CloseSeccompFD();
    SYSCALL_ERRNO();
  }

  // The loader passes this filename to the interpreter of a script as-is.
  if (IsShebang) {
    if (IsFDExec) {
      // Like the kernel, give the interpreter a path to the script.
      Filename = fextl::fmt::format("/dev/fd/{}", Args.dirfd);
    } else if (auto Path = SyscallHandler->FM.GetHostPath(Filename, false); !Path.empty()) {
      // The interpreter accesses the script using RootFS redirection, so the prefix has to go.
      // Note that unlike above, it is stripped unconditionally (AliasedOnly=false),
      // and the script path need not exist in the host.
      Filename = std::move(Path);
    }
  }

  // Start FEX ourselves: FEX <program or script> <arguments>
  fextl::vector<const char*> ExecveArgs = SyscallHandler->GetCodeLoader()->GetExecveArguments();

  ExecveArgs.emplace_back(Filename.c_str());

  // Linux gives a program an empty argv[0] if there is none.
  const char* const NoArguments[] = {"", nullptr};
  const char* const* Arg = argv && *argv ? argv : NoArguments;
  // An FD-backed load uses the binfmt preserve-argv0 layout, so argv[0] has to stay. A script gets its path instead.
  if (!NeedsProgramFD) {
    ++Arg;
  }
  for (; *Arg; ++Arg) {
    ExecveArgs.emplace_back(*Arg);
  }

  // Emplace nullptr at the end to stop
  ExecveArgs.emplace_back(nullptr);

  const uint64_t Result = ::syscall(SYS_execveat, AT_FDCWD, "/proc/self/exe", const_cast<char* const*>(ExecveArgs.data()), EnvpPtr, Args.flags);
  CloseSeccompFD();
  if (NeedsProgramFD) {
    close(ProgramFD);
  }

  SYSCALL_ERRNO();
}

uint64_t SyscallHandler::HandleBRK(FEXCore::Core::CpuStateFrame* Frame, void* Addr) {
  // Defer signals before taking MMapMutex: GuestMunmap/GuestMmap below nest deferred signal sections,
  // and without an outer defer guard any async signal deferred there would fire while MMapMutex is held.
  auto lk = FEXCore::GuardSignalDeferringSectionWithFallback(MMapMutex, Frame->Thread);

  uint64_t Result;

  if (Addr == nullptr) { // Just wants to get the location of the program break atm
    Result = DataSpace + DataSpaceSize;
  } else {
    // Allocating out data space
    uint64_t NewEnd = reinterpret_cast<uint64_t>(Addr);
    if (NewEnd < DataSpace) {
      // Not allowed to move brk end below original start
      // Set the size to zero
      DataSpaceSize = 0;

      // Munmap the whole space.
      [[maybe_unused]] auto ok = GuestMunmap(Frame->Thread, reinterpret_cast<void*>(DataSpace), DataSpaceMappedSize);
      LOGMAN_THROW_A_FMT(ok != -1, "Munmap failed");
      DataSpaceMappedSize = 0;
    } else {
      uint64_t NewSize = NewEnd - DataSpace;
      uint64_t NewSizeAligned = FEXCore::AlignUp(NewSize, FEXCore::Utils::FEX_PAGE_SIZE);

      if (NewSizeAligned < DataSpaceMappedSize) {
        // If we are shrinking the brk then munmap the ranges
        // That way we gain the memory back and also give the application zero pages if it allocates again
        // DataspaceMaxSize is always page aligned

        uint64_t RemainingSize = DataSpaceMappedSize - NewSizeAligned;
        // We have pages we can unmap
        auto ok = GuestMunmap(Frame->Thread, reinterpret_cast<void*>(DataSpace + NewSizeAligned), RemainingSize);
        LOGMAN_THROW_A_FMT(ok != -1, "Munmap failed");

        DataSpaceMappedSize = NewSizeAligned;
      } else if (NewSize > DataSpaceMappedSize) {
        uint64_t AllocateNewSize = FEXCore::AlignUp(NewSize, FEXCore::Utils::FEX_PAGE_SIZE) - DataSpaceMappedSize;
        if (!Is64BitMode() && (DataSpace + DataSpaceMappedSize + AllocateNewSize > 0x1'0000'0000ULL)) {
          // If we are 32bit and we tried going about the 32bit limit then out of memory
          return DataSpace + DataSpaceSize;
        }

        uint64_t NewBRK {};
        NewBRK = (uint64_t)GuestMmap(Frame->Thread, (void*)(DataSpace + DataSpaceMappedSize), AllocateNewSize, PROT_READ | PROT_WRITE,
                                     MAP_FIXED_NOREPLACE | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

        if (FEX::HLE::HasSyscallError(NewBRK)) {
          // If we couldn't allocate a new region then out of memory
          return DataSpace + DataSpaceSize;
        } else {
          // Increase our BRK size
          DataSpaceMappedSize += AllocateNewSize;
        }
      }

      DataSpaceSize = NewSize;
    }
    Result = DataSpace + DataSpaceSize;
  }
  return Result;
}

void SyscallHandler::DefaultProgramBreak(uint64_t Base, uint64_t Size) {
  DataSpace = Base;

  // The frontend passes this a full 8MB of SBRK space that is mapped PROT_READ | PROT_WRITE.
  // This ensures there is some free space in front of brk, but isn't required to be reserved.
  // Unmap it now to ensure other allocations can be put in the intersecting range.
  [[maybe_unused]] auto ok = GuestMunmap(nullptr, reinterpret_cast<void*>(DataSpace), Size);
  LOGMAN_THROW_A_FMT(ok != -1, "Munmap failed");
  DataSpaceMappedSize = 0;
}

static uint64_t GetMainStackSize(uint64_t MaxSize) {
  // Programs got this much before FEX looked at the limit, so lower limits don't count.
  constexpr uint64_t MinSize = 8 * 1024 * 1024;

  struct rlimit Limit {};
  if (::getrlimit(RLIMIT_STACK, &Limit) != 0) {
    return std::min(MinSize, MaxSize);
  }
  const uint64_t Size = FEXCore::AlignDown(Limit.rlim_cur, FEXCore::Allocator::GetHostPageSize());
  return std::min(std::max(Size, MinSize), MaxSize);
}

void SyscallHandler::SetMainStack(FEXCore::Core::InternalThreadState* Thread, uint64_t GrowthLimit, uint64_t Begin, uint64_t End) {
  auto lk = FEXCore::GuardSignalDeferringSectionWithFallback(VMATracking.Mutex, Thread);
  const auto Reservation = VMATracking.VMAs.find(GrowthLimit);
  LOGMAN_THROW_A_FMT(Reservation != VMATracking.VMAs.end(), "The range for the stack isn't tracked");
  Reservation->second.Flags.StackReservation = true;

  MainStackGrowthLimit = GrowthLimit;
  MainStackBegin = Begin;
  MainStackEnd = End;
}

void SyscallHandler::GrowMainStack(FEXCore::Core::InternalThreadState* Thread) {
  if (MainStackEnd <= MainStackGrowthLimit) {
    return;
  }

  uint64_t Begin {};
  uint64_t Size {};

  {
    // GuestMmap, GuestMunmap, GuestMremap and GuestMprotect hold this lock over the call to the kernel and the tracking of it. So no other
    // thread can map something between the check and the mprotect. brk takes MMapMutex before this lock, so don't take MMapMutex here.
    auto lk = FEXCore::GuardSignalDeferringSectionWithFallback(VMATracking.Mutex, Thread);
    // Read the limit under the lock too. Then the last thread that gets here sees the last change of it.
    Begin = MainStackEnd - GetMainStackSize(MainStackEnd - MainStackGrowthLimit);
    if (Begin >= MainStackBegin) {
      return;
    }

    // Only what is left of the reservation can be used. The guest can have mapped something else there, or changed its protection.
    const auto Free = VMATracking.FindVMAEntry(MainStackBegin - 1);
    if (Free == VMATracking.VMAs.end() || !Free->second.Flags.StackReservation) {
      return;
    }
    Begin = std::max(Begin, Free->first);
    Size = MainStackBegin - Begin;

    // The guest can have made its stack executable, or put a guard page or another mapping at the end of it.
    const auto Stack = VMATracking.FindVMAEntry(MainStackBegin);
    if (Stack == VMATracking.VMAs.end() || !Stack->second.Prot.Writable || !Stack->second.Flags.GrowsDown || Stack->second.Resource ||
        Stack->second.Flags.Shared) {
      return;
    }
    const int Prot = PROT_READ | PROT_WRITE | (Stack->second.Prot.Executable ? PROT_EXEC : 0);
    if (::mprotect(reinterpret_cast<void*>(Begin), Size, HostProtection(Prot)) != 0) {
      return;
    }
    TrackMprotect(Thread, reinterpret_cast<void*>(Begin), Size, Prot);
    MainStackBegin = Begin;
  }

  InvalidateCodeRangeIfNecessary(Thread, Begin, Size, false);
}

uint64_t SyscallHandler::FindMainStackMappingBegin(uint64_t Address) const {
  if (Address < MainStackBegin || Address >= MainStackEnd) {
    return Address;
  }

  const auto Stack = VMATracking.FindVMAEntry(Address);
  if (Stack == VMATracking.VMAs.end() || Stack->second.Resource || !Stack->second.Flags.GrowsDown) {
    return Address;
  }

  // The guest can have mapped something else inside the stack's range. That and everything below it isn't part of this mapping.
  uint64_t Begin = Stack->first;
  while (Begin > MainStackBegin) {
    const auto Lower = VMATracking.FindVMAEntry(Begin - 1);
    if (Lower == VMATracking.VMAs.end() || Lower->second.Resource || !Lower->second.Flags.GrowsDown ||
        Lower->second.Flags.Shared != Stack->second.Flags.Shared || Lower->second.Prot.All != Stack->second.Prot.All) {
      break;
    }
    Begin = Lower->first;
  }
  return std::max(Begin, MainStackBegin);
}

SyscallHandler::SyscallHandler(FEXCore::Context::Context* _CTX, FEX::HLE::SignalDelegator* _SignalDelegation, FEX::HLE::ThunkHandler* ThunkHandler)
  : TM {_CTX, _SignalDelegation}
  , SeccompEmulator {this, _SignalDelegation}
  , FM {_CTX}
  , CTX {_CTX}
  , SignalDelegation {_SignalDelegation}
  , ThunkHandler {ThunkHandler} {
  FEX::HLE::_SyscallHandler = this;
  HostKernelVersion = LinuxVersion::CalculateHostKernelVersion();
  GuestKernelVersion = CalculateGuestKernelVersion();
  Alloc32Handler = FEX::HLE::Create32BitAllocator();

  if (SMCChecks == FEXCore::Config::CONFIG_SMC_MTRACK) {
    InlineSMCIntervals.Reserve(INLINE_SMC_INITIAL_INTERVAL_CAPACITY);
    TrappedPages.Reserve(INLINE_SMC_INITIAL_INTERVAL_CAPACITY);
    PagesWithCode.Reserve(INLINE_SMC_INITIAL_INTERVAL_CAPACITY);
  }

  SignalDelegation->RegisterHostSignalHandler(SIGSEGV, HandleSegfault, true);

  ExtendedMetaData = FEX::VolatileMetadata::ParseExtendedVolatileMetadata(FEXCore::Config::Get_EXTENDEDVOLATILEMETADATA()());
}

SyscallHandler::~SyscallHandler() {
  FEXCore::Allocator::munmap(reinterpret_cast<void*>(DataSpace), DataSpaceMappedSize);
}

uint32_t SyscallHandler::CalculateGuestKernelVersion() {
  // We currently only emulate a kernel between the ranges of Kernel 5.15.0 and 6.11.0
  return std::max(LinuxVersion::KernelVersion(5, 15), std::min(LinuxVersion::KernelVersion(6, 11), GetHostKernelVersion()));
}

#ifndef PR_SYS_DISPATCH_EXCLUSIVE_ON
#define PR_SYS_DISPATCH_EXCLUSIVE_ON 1
#endif
#ifndef SYSCALL_DISPATCH_FILTER_ALLOW
#define SYSCALL_DISPATCH_FILTER_ALLOW 0
#endif
#ifndef SYSCALL_DISPATCH_FILTER_BLOCK
#define SYSCALL_DISPATCH_FILTER_BLOCK 1
#endif
#ifndef SYS_USER_DISPATCH
#define SYS_USER_DISPATCH 2
#endif

template<bool Is64Bit>
bool SyscallHandler::HandleSyscallImpl(FEXCore::Core::CpuStateFrame* Frame, uint64_t JITPC) {
  auto SetResult = [](FEXCore::Core::CpuStateFrame* Frame, uint64_t Result) {
    const auto Mask = Is64Bit ? ~0ULL : ~0U;
    auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);

    // Signals now wait until RIP and the registers fit together, see LastSyscall.
    Frame->InSyscallInfo |= FEXCore::Core::CpuStateFrame::SYSCALL_LAST_STEP;
    std::atomic_signal_fence(std::memory_order_seq_cst);

    Thread->Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = Result & Mask;
  };

  auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
  if (Thread->SyscallUserDispatch.Mode != 0) [[unlikely]] {
    const auto& SUD = Thread->SyscallUserDispatch;
    const uint64_t NextRIP = Thread->Thread->CurrentFrame->State.rip + 2;
    const bool InRange = (NextRIP - SUD.Offset) < SUD.Length;
    const bool ShouldCheckSelector = (SUD.Mode == PR_SYS_DISPATCH_EXCLUSIVE_ON) ? !InRange : InRange;

    if (ShouldCheckSelector) {
      bool ShouldTrap = true;
      if (SUD.Selector != nullptr) {
        uint8_t SelectorVal = 0;
        Thread->SyscallUserDispatch.ReadingSelector = true;
        const size_t CopyRes = FaultSafeUserMemAccess::CopyFromUser(&SelectorVal, SUD.Selector, sizeof(SelectorVal));
        Thread->SyscallUserDispatch.ReadingSelector = false;
        if (CopyRes == EFAULT) {
          Thread->Thread->CurrentFrame->State.rip = NextRIP;
          SignalDelegation->ForceExitSignal(SIGSEGV);
          return true;
        }
        if (SelectorVal == SYSCALL_DISPATCH_FILTER_ALLOW) {
          ShouldTrap = false;
        } else if (SelectorVal != SYSCALL_DISPATCH_FILTER_BLOCK) {
          Thread->Thread->CurrentFrame->State.rip = NextRIP;
          SignalDelegation->ForceExitSignal(SIGSYS);
          return true;
        }
      }

      if (ShouldTrap) {
        Thread->Thread->CurrentFrame->State.rip = NextRIP;

        siginfo_t Info {};
        Info.si_signo = SIGSYS;
        Info.si_errno = 0;
        Info.si_code = SYS_USER_DISPATCH;
        Info.si_call_addr = reinterpret_cast<void*>(NextRIP);
        Info.si_syscall = static_cast<int>(GetArg(Is64Bit, Frame, 0));
        Info.si_arch = Is64Bit ? AUDIT_ARCH_X86_64 : AUDIT_ARCH_I386;

        Thread->SyscallUserDispatch.TrapSignal = SIGSYS;
        SignalDelegation->QueueSignal(::getpid(), ::gettid(), SIGSYS, &Info, true);
        Thread->SyscallUserDispatch.TrapSignal = 0;
        return true;
      }
    }
  }

  if (SeccompEmulator.HasFilter(Frame)) {
    FEX::HLE::SyscallArguments Args {
      .Argument =
        {
          GetArg(Is64Bit, Frame, 0),
          GetArg(Is64Bit, Frame, 1),
          GetArg(Is64Bit, Frame, 2),
          GetArg(Is64Bit, Frame, 3),
          GetArg(Is64Bit, Frame, 4),
          GetArg(Is64Bit, Frame, 5),
          GetArg(Is64Bit, Frame, 6),
        },
    };
    const auto SeccompResult = SeccompEmulator.ExecuteFilter(Frame, JITPC, &Args);

    if (SeccompResult.Trapped) {
      return true;
    }

    if (SeccompResult.EarlyReturn) {
      SetResult(Frame, SeccompResult.Result);
      return false;
    }
  }

  const auto SyscallNum = GetArg(Is64Bit, Frame, 0);
  if (SyscallNum >= Definitions.size()) {
    SetResult(Frame, -ENOSYS);
    return false;
  }

  if (TrappedPagesEnd.load(std::memory_order_relaxed) != 0) [[unlikely]] {
    MakeSyscallOutputsWritable(Frame);
  }

  auto& Def = Definitions[SyscallNum];
  uint64_t Result {};
  switch (Def.NumArgs) {
  case 0: Result = std::invoke(Def.Ptr0, Frame); break;
  case 1: Result = std::invoke(Def.Ptr1, Frame, GetArg(Is64Bit, Frame, 1)); break;
  case 2: Result = std::invoke(Def.Ptr2, Frame, GetArg(Is64Bit, Frame, 1), GetArg(Is64Bit, Frame, 2)); break;
  case 3: Result = std::invoke(Def.Ptr3, Frame, GetArg(Is64Bit, Frame, 1), GetArg(Is64Bit, Frame, 2), GetArg(Is64Bit, Frame, 3)); break;
  case 4:
    Result =
      std::invoke(Def.Ptr4, Frame, GetArg(Is64Bit, Frame, 1), GetArg(Is64Bit, Frame, 2), GetArg(Is64Bit, Frame, 3), GetArg(Is64Bit, Frame, 4));
    break;
  case 5:
    Result = std::invoke(Def.Ptr5, Frame, GetArg(Is64Bit, Frame, 1), GetArg(Is64Bit, Frame, 2), GetArg(Is64Bit, Frame, 3),
                         GetArg(Is64Bit, Frame, 4), GetArg(Is64Bit, Frame, 5));
    break;
  case 6:
    Result = std::invoke(Def.Ptr6, Frame, GetArg(Is64Bit, Frame, 1), GetArg(Is64Bit, Frame, 2), GetArg(Is64Bit, Frame, 3),
                         GetArg(Is64Bit, Frame, 4), GetArg(Is64Bit, Frame, 5), GetArg(Is64Bit, Frame, 6));
    break;
  // for missing syscalls
  case 255: Result = std::invoke(Def.Ptr1, Frame, GetArg(Is64Bit, Frame, 0)); break;
  default:
    LOGMAN_MSG_A_FMT("Unhandled syscall: {}", GetArg(Is64Bit, Frame, 0));
    Result = -ENOSYS;
    break;
  }
#ifdef DEBUG_STRACE
  Strace(Frame, Result);
#endif
  SetResult(Frame, Result);
  return false;
}

void SyscallHandler::HandleSyscall(FEXCore::Core::CpuStateFrame* Frame) {
  // Grab the return address which will be inside the JIT.
  const uint64_t JITPC = reinterpret_cast<uint64_t>(__builtin_extract_return_addr(__builtin_return_address(0)));
  const auto Is64Bit = Is64BitMode();

  // TODO: At some point these will be runtime selectable based on `syscall` versus `int 0x80` entrypoint.
  const bool Trapped = Is64Bit ? HandleSyscallImpl<true>(Frame, JITPC) : HandleSyscallImpl<false>(Frame, JITPC);

  if (!Trapped) {
    // Skip past the `syscall` or `int 0x80` instruction. Both of which are 2-bytes.
    auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
    Thread->Thread->CurrentFrame->State.rip += 2;
  }
}

#ifdef DEBUG_STRACE
void SyscallHandler::Strace(FEXCore::Core::CpuStateFrame* Frame, uint64_t Ret) {
  const auto Is64Bit = Is64BitMode();
  auto& Def = Definitions[GetArg(Is64Bit, Frame, 0)];
  switch (Def.NumArgs) {
  case 0: LogMan::Msg::DFmt(Def.StraceFmt.c_str(), Ret); break;
  case 1: LogMan::Msg::DFmt(Def.StraceFmt.c_str(), GetArg(Is64Bit, Frame, 1), Ret); break;
  case 2: LogMan::Msg::DFmt(Def.StraceFmt.c_str(), GetArg(Is64Bit, Frame, 1), GetArg(Is64Bit, Frame, 2), Ret); break;
  case 3:
    LogMan::Msg::DFmt(Def.StraceFmt.c_str(), GetArg(Is64Bit, Frame, 1), GetArg(Is64Bit, Frame, 2), GetArg(Is64Bit, Frame, 3), Ret);
    break;
  case 4:
    LogMan::Msg::DFmt(Def.StraceFmt.c_str(), GetArg(Is64Bit, Frame, 1), GetArg(Is64Bit, Frame, 2), GetArg(Is64Bit, Frame, 3),
                      GetArg(Is64Bit, Frame, 4), Ret);
    break;
  case 5:
    LogMan::Msg::DFmt(Def.StraceFmt.c_str(), GetArg(Is64Bit, Frame, 1), GetArg(Is64Bit, Frame, 2), GetArg(Is64Bit, Frame, 3),
                      GetArg(Is64Bit, Frame, 4), GetArg(Is64Bit, Frame, 5), Ret);
    break;
  case 6:
    LogMan::Msg::DFmt(Def.StraceFmt.c_str(), GetArg(Is64Bit, Frame, 1), GetArg(Is64Bit, Frame, 2), GetArg(Is64Bit, Frame, 3),
                      GetArg(Is64Bit, Frame, 4), GetArg(Is64Bit, Frame, 5), GetArg(Is64Bit, Frame, 6), Ret);
    break;
  default: break;
  }
}
#endif

uint64_t UnimplementedSyscall(FEXCore::Core::CpuStateFrame* Frame, uint64_t SyscallNumber) {
  ERROR_AND_DIE_FMT("Unhandled system call: {}", SyscallNumber);
  return -ENOSYS;
}

uint64_t UnimplementedSyscallSafe(FEXCore::Core::CpuStateFrame* Frame, uint64_t SyscallNumber) {
  return -ENOSYS;
}

void SyscallHandler::LockBeforeFork(FEXCore::Core::InternalThreadState* Thread) {
  CTX->PauseBeforeFork();
  FEX::LinuxEmulation::Threads::PauseBeforeFork();
  // brk holds this while it takes the locks below, so it comes before them here too.
  MMapMutex.lock();
  // Its holder waits for no other lock.
  SignalDelegation->GuestDelegatorMutex.lock();
  while (true) {
    TM.LockBeforeFork();
    Thread->CTX->LockBeforeFork(Thread);
    if (std::try_lock(CodeCachePatchingMutex, VMATracking.Mutex, InlineSMCMutex, ThunkHandler->ThunksMutex) == -1) {
      if (FM.TryLockBeforeFork()) {
        if (SeccompEmulator.TryLockBeforeFork()) {
          if (FEX::LinuxEmulation::Threads::TryLockBeforeFork()) {
            break;
          }
          SeccompEmulator.UnlockAfterFork(false);
        }
        FM.UnlockAfterFork(false);
      }
      ThunkHandler->ThunksMutex.unlock();
      InlineSMCMutex.unlock();
      VMATracking.Mutex.unlock();
      CodeCachePatchingMutex.unlock();
    }

    // Lock failed: Another thread has temporarily acquired these mutexes.
    // Release them to a void a deadlock and retry later
    CTX->UnlockAfterFork(Thread, false);
    TM.UnlockAfterFork(Thread, false);
    std::this_thread::sleep_for(std::chrono::milliseconds {10});
  };
}

void SyscallHandler::UnlockAfterFork(FEXCore::Core::InternalThreadState* LiveThread, bool Child) {
  // Release SeccompEmulator before TM.UnlockAfterFork() so child cleanup can safely call FreeSeccompFilters().
  SeccompEmulator.UnlockAfterFork(Child);
  FM.UnlockAfterFork(Child);
  if (Child) {
    ThunkHandler->ThunksMutex.StealAndDropActiveLocks();
    InlineSMCMutex.StealAndDropActiveLocks();
    // The threads that were invalidating these are gone.
    ReadOnlyInvalidations.clear();
    VMATracking.Mutex.StealAndDropActiveLocks();
    CodeCachePatchingMutex.StealAndDropActiveLocks();
    SignalDelegation->GuestDelegatorMutex.StealAndDropActiveLocks();
    MMapMutex.StealAndDropActiveLocks();
  } else {
    ThunkHandler->ThunksMutex.unlock();
    InlineSMCMutex.unlock();
    VMATracking.Mutex.unlock();
    CodeCachePatchingMutex.unlock();
    SignalDelegation->GuestDelegatorMutex.unlock();
    MMapMutex.unlock();
  }

  CTX->UnlockAfterFork(LiveThread, Child);

  // Clear all the other threads that are being tracked
  TM.UnlockAfterFork(LiveThread, Child);

  // After the child has freed the stacks of the other threads
  FEX::LinuxEmulation::Threads::UnlockAfterFork(Child);
  FEX::LinuxEmulation::Threads::ResumeAfterFork(Child);
  CTX->ResumeAfterFork(Child);
}

void SyscallHandler::RegisterTLSState(FEX::HLE::ThreadStateObject* Thread) {
  SignalDelegation->RegisterTLSState(Thread);
  ThunkHandler->RegisterTLSState(Thread);
}

void SyscallHandler::UninstallTLSState(FEX::HLE::ThreadStateObject* Thread) {
  SignalDelegation->UninstallTLSState(Thread);
}

static bool isHEX(char c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

fextl::unique_ptr<FEXCore::HLE::SourcecodeMap> SyscallHandler::GenerateMap(std::string_view GuestBinaryFile, std::string_view GuestBinaryFileId) {
  ELFParser GuestELF;

  if (!GuestELF.ReadElf(fextl::string(GuestBinaryFile))) {
    LogMan::Msg::DFmt("GenerateMap: '{}' is not an elf file?", GuestBinaryFile);
    return {};
  }

  struct stat GuestBinaryFileStat;

  if (stat(GuestBinaryFile.data(), &GuestBinaryFileStat)) {
    LogMan::Msg::DFmt("GenerateMap: failed to stat '{}'", GuestBinaryFile);
    return {};
  }

  const auto FexSrcPath = fextl::fmt::format("{}/fexsrc", FEXCore::Config::GetDataDirectory());

  if (!FHU::Filesystem::CreateDirectories(FexSrcPath)) {
    LogMan::Msg::DFmt("GenerateMap: failed to create_directories '{}'", FexSrcPath);
    return {};
  }

  auto GuestSourceFile = fextl::fmt::format("{}/{}.src", FexSrcPath, GuestBinaryFileId);

  struct stat GuestSourceFileStat;

  if (stat(GuestSourceFile.data(), &GuestSourceFileStat) != 0 || GuestBinaryFileStat.st_mtime > GuestSourceFileStat.st_mtime) {
    LogMan::Msg::DFmt("GenerateMap: Generating source for '{}'", GuestBinaryFile);
    auto command = fextl::fmt::format("x86_64-linux-gnu-objdump -SC \'{}\' > '{}'", GuestBinaryFile, GuestSourceFile);
    if (system(command.c_str()) != 0) {
      LogMan::Msg::DFmt("GenerateMap: '{}' failed", command);
      return {};
    }
  }

  const auto GuestIndexFile = fextl::fmt::format("{}/{}.idx", FexSrcPath, GuestBinaryFileId);
  struct stat GuestIndexFileStat;

  bool GenerateIndex = stat(GuestIndexFile.data(), &GuestIndexFileStat) != 0 || GuestSourceFileStat.st_mtime > GuestIndexFileStat.st_mtime;

  constexpr char SrcHeaderString[] = "fexsrcindex0";
  if (!GenerateIndex) {
    // Index file de-serialization
    LogMan::Msg::DFmt("GenerateMap: Reading index '{}'", GuestIndexFile);

    int FD = ::open(GuestIndexFile.c_str(), O_RDONLY | O_CLOEXEC);

    if (FD == -1) {
      LogMan::Msg::DFmt("GenerateMap: Failed to open '{}'", GuestIndexFile);
      goto DoGenerate;
    }

    //"fexsrcindex0"
    char filemagic[12];
    ::read(FD, filemagic, sizeof(filemagic));
    if (memcmp(filemagic, SrcHeaderString, sizeof(filemagic)) != 0) {
      LogMan::Msg::DFmt("GenerateMap: '{}' has invalid magic '{}'", GuestIndexFile, filemagic);
      close(FD);
      goto DoGenerate;
    }

    auto rv = fextl::make_unique<FEXCore::HLE::SourcecodeMap>();

    {
      auto len = rv->SourceFile.size();
      ::read(FD, (char*)&len, sizeof(len));
      rv->SourceFile.resize(len);
      ::read(FD, rv->SourceFile.data(), len);
    }

    {
      auto len = rv->SortedLineMappings.size();

      ::read(FD, (char*)&len, sizeof(len));

      rv->SortedLineMappings.resize(len);

      for (auto& Mapping : rv->SortedLineMappings) {
        ::read(FD, (char*)&Mapping.FileGuestBegin, sizeof(Mapping.FileGuestBegin));
        ::read(FD, (char*)&Mapping.FileGuestEnd, sizeof(Mapping.FileGuestEnd));
        ::read(FD, (char*)&Mapping.LineNumber, sizeof(Mapping.LineNumber));
      }
    }

    {
      auto len = rv->SortedSymbolMappings.size();

      ::read(FD, (char*)&len, sizeof(len));

      rv->SortedSymbolMappings.resize(len);

      for (auto& Mapping : rv->SortedSymbolMappings) {
        ::read(FD, (char*)&Mapping.FileGuestBegin, sizeof(Mapping.FileGuestBegin));
        ::read(FD, (char*)&Mapping.FileGuestEnd, sizeof(Mapping.FileGuestEnd));

        {
          auto len = Mapping.Name.size();
          ::read(FD, (char*)&len, sizeof(len));
          Mapping.Name.resize(len);
          ::read(FD, Mapping.Name.data(), len);
        }
      }
    }

    LogMan::Msg::DFmt("GenerateMap: Finished reading index");
    close(FD);
    return rv;
  } else {
// objdump output parsing,  index generation, index file serialization
DoGenerate:
    LogMan::Msg::DFmt("GenerateMap: Generating index for '{}'", GuestSourceFile);

    fextl::string SourceData;
    if (!FEXCore::FileLoading::LoadFile(SourceData, GuestSourceFile)) {
      LogMan::Msg::DFmt("GenerateMap: Failed to open '{}'", GuestSourceFile);
      return {};
    }
    fextl::istringstream Stream(SourceData);

    constexpr int USER_PERMS = S_IRWXU | S_IRWXG | S_IRWXO;
    int IndexStream = ::open(GuestIndexFile.c_str(), O_CREAT | O_WRONLY | O_APPEND | O_CLOEXEC, USER_PERMS);

    if (IndexStream == -1) {
      LogMan::Msg::DFmt("GenerateMap: Failed to open '{}' for writing", GuestIndexFile);
      return {};
    }

    ::write(IndexStream, SrcHeaderString, strlen(SrcHeaderString));

    // objdump parsing
    fextl::string Line;
    int LineNum = 0;

    bool PreviousLineWasEmpty = false;

    uintptr_t LastSymbolOffset {};
    uintptr_t CurrentSymbolOffset {};
    fextl::string LastSymbolName;

    uintptr_t LastOffset {};
    uintptr_t CurrentOffset {};
    int LastOffsetLine;

    auto rv = fextl::make_unique<FEXCore::HLE::SourcecodeMap>();

    rv->SourceFile = std::move(GuestSourceFile);

    auto EndSymbol = [&] {
      if (LastSymbolOffset) {
        rv->SortedSymbolMappings.push_back({LastSymbolOffset, CurrentSymbolOffset, LastSymbolName});

        // LogMan::Msg::DFmt("Ended Symbol {} - {:x}...{:x}", LastSymbolName, LastSymbolOffset, CurrentSymbolOffset);
      }
      LastSymbolOffset = {};
    };

    auto EndLine = [&] {
      if (LastOffset) {
        rv->SortedLineMappings.push_back({LastOffset, CurrentOffset, LastOffsetLine});

        // LogMan::Msg::DFmt("Ended Line {} - {:x}...{:x}", LastOffsetLine, LastOffset, CurrentOffset);
      }
      LastOffset = {};
    };

    while (std::getline(Stream, Line)) {
      LineNum++;

      auto LineIsEmpty = Line.empty();

      if (LineIsEmpty) {
        PreviousLineWasEmpty = true;
      } else {

        // LogMan::Msg::DFmt("Line: '{}'", Line);

        if (isHEX(Line[0])) {
          fextl::string addr;
          int offs = 1;
          for (; offs < Line.size() && !isspace(Line[offs]); offs++)
            ;

          if (offs == Line.size()) {
            continue;
          }
          if (offs != 8 && offs != 16) {
            continue;
          }

          auto VAOffset = std::strtoul(Line.substr(0, offs).c_str(), nullptr, 16);

          auto FileOffset = GuestELF.VAToFile(VAOffset);

          if (FileOffset == 0) {
            LogMan::Msg::EFmt("File Offset {:x} did not map to file?! {}", VAOffset, Line);
          }

          CurrentSymbolOffset = FileOffset;

          if (PreviousLineWasEmpty) {
            EndSymbol();
          }
          LastSymbolOffset = CurrentSymbolOffset;

          for (; offs < Line.size() && Line[offs] != '<'; offs++)
            ;

          if (offs == Line.size()) {
            continue;
          }

          offs++;

          LastSymbolName = Line.substr(offs, Line.size() - 2 - offs);

          // LogMan::Msg::DFmt("Symbol {} @ {:x} -> Line {}", LastSymbolName, LastSymbolOffset, LineNum);
        } else if (isspace(Line[0])) {
          int offs = 1;
          for (; offs < Line.size() && isspace(Line[offs]); offs++)
            ;

          if (offs == Line.size()) {
            continue;
          }

          int start = offs;

          for (; offs < Line.size() && Line[offs] != ':'; offs++)
            ;

          if (offs == Line.size()) {
            continue;
          }

          if (Line[offs + 1] == '\t') {
            auto VAOffsetStr = Line.substr(start, offs - start);
            auto VAOffset = std::strtoul(VAOffsetStr.c_str(), nullptr, 16);
            auto FileOffset = GuestELF.VAToFile(VAOffset);
            if (FileOffset == 0) {
              LogMan::Msg::EFmt("File Offset {:x} did not map to file?! {}", VAOffset, Line);
            } else {
              if (LastOffset > FileOffset) {
                LogMan::Msg::EFmt("File Offset {:x} less than previous {:} ?!  {}", FileOffset, LastOffset, Line);
              }
              CurrentOffset = FileOffset;

              EndLine();

              LastOffset = CurrentOffset;
              LastOffsetLine = LineNum;
            }
          }
        }
        // something else -- keep going
      }
    }

    CurrentOffset = LastOffset + 4;
    CurrentSymbolOffset = CurrentOffset;

    EndSymbol();
    EndLine();

    // Index post processing - entires are sorted for faster lookups

    std::sort(rv->SortedLineMappings.begin(), rv->SortedLineMappings.end(),
              [](const auto& lhs, const auto& rhs) { return lhs.FileGuestEnd <= rhs.FileGuestBegin; });

    std::sort(rv->SortedSymbolMappings.begin(), rv->SortedSymbolMappings.end(),
              [](const auto& lhs, const auto& rhs) { return lhs.FileGuestEnd <= rhs.FileGuestBegin; });

    // Index serialization
    {
      auto len = rv->SourceFile.size();
      ::write(IndexStream, (const char*)&len, sizeof(len));
      ::write(IndexStream, rv->SourceFile.c_str(), len);
    }

    {
      auto len = rv->SortedLineMappings.size();

      ::write(IndexStream, (const char*)&len, sizeof(len));

      for (const auto& Mapping : rv->SortedLineMappings) {
        ::write(IndexStream, (const char*)&Mapping.FileGuestBegin, sizeof(Mapping.FileGuestBegin));
        ::write(IndexStream, (const char*)&Mapping.FileGuestEnd, sizeof(Mapping.FileGuestEnd));
        ::write(IndexStream, (const char*)&Mapping.LineNumber, sizeof(Mapping.LineNumber));
      }
    }

    {
      auto len = rv->SortedSymbolMappings.size();

      ::write(IndexStream, (char*)&len, sizeof(len));

      for (const auto& Mapping : rv->SortedSymbolMappings) {
        ::write(IndexStream, (const char*)&Mapping.FileGuestBegin, sizeof(Mapping.FileGuestBegin));
        ::write(IndexStream, (const char*)&Mapping.FileGuestEnd, sizeof(Mapping.FileGuestEnd));

        {
          auto len = Mapping.Name.size();
          ::write(IndexStream, (const char*)&len, sizeof(len));
          ::write(IndexStream, Mapping.Name.c_str(), len);
        }
      }
    }

    if (IndexStream != -1) {
      close(IndexStream);
    }

    LogMan::Msg::DFmt("GenerateMap: Finished generating index", GuestIndexFile);
    return rv;
  }
}

} // namespace FEX::HLE
