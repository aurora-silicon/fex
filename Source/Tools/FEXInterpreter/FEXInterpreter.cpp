// SPDX-License-Identifier: MIT
/*
$info$
tags: Bin|FEX
desc: Glues the ELF loader, FEXCore and LinuxSyscalls to launch an elf under fex
$end_info$
*/

#include "Common/ArgumentLoader.h"
#include "Common/FEXServerClient.h"
#include "Common/Config.h"
#include "Common/FDUtils.h"
#include "Common/HostFeatures.h"
#include "Common/InheritedFDs.h"
#include "Common/Linux/LinuxVersion.h"
#include "Common/Linux/SBRKAllocations.h"
#include "PortabilityInfo.h"
#include "ELFCodeLoader.h"
#include "VDSO_Emulation.h"
#include "LinuxSyscalls/GdbServer.h"
#include "LinuxSyscalls/LinuxAllocator.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/Utils/Threads.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/SignalDelegator.h"
#include "Linux/Utils/ELFContainer.h"
#include "Thunks.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/DiskCacheFileMapper.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/FileLoading.h>
#include <FEXCore/Utils/InterpreterAOTHelpers.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/Telemetry.h>
#include <FEXCore/Utils/Threads.h>
#include <FEXCore/Utils/PrctlUtils.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/sstream.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>
#include <FEXHeaderUtils/Filesystem.h>
#include <FEXHeaderUtils/StringArgumentParser.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <elf.h>
#include <fcntl.h>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>

#include <sys/sysinfo.h>
#include <signal.h>

namespace FEX::Logging {
static bool SilentLog {};
static int OutputFD {STDERR_FILENO};

// Set an empty style to disable coloring when FEXServer output is e.g. piped to a file
static bool DisableOutputColors {};

void MsgHandler(LogMan::DebugLevels Level, const char* Message) {
  if (SilentLog) {
    return;
  }

  const auto Style = DisableOutputColors ? fmt::text_style {} : LogMan::DebugLevelStyle(Level);
  const auto Output = fextl::fmt::format("{} {}\n", fmt::styled(LogMan::DebugLevelStr(Level), Style), Message);
  if (OutputFD >= 0) {
    const char* Ptr = Output.c_str();
    size_t Remaining = Output.size();
    while (Remaining > 0) {
      const ssize_t Written = write(OutputFD, Ptr, Remaining);
      if (Written > 0) {
        Ptr += static_cast<size_t>(Written);
        Remaining -= static_cast<size_t>(Written);
      } else if (Written == -1 && errno == EINTR) {
        continue;
      } else {
        break;
      }
    }
    if (Level == LogMan::DebugLevels::ASSERT) {
      fsync(OutputFD);
    }
  }
}

void AssertHandler(const char* Message) {
  return MsgHandler(LogMan::ASSERT, Message);
}

namespace FEXServer {
  static int FEXServerFD {-1};

  void MsgHandler(LogMan::DebugLevels Level, const char* Message) {
    FEXServerClient::MsgHandler(FEXServerFD, Level, Message);
  }

  void AssertHandler(const char* Message) {
    FEXServerClient::AssertHandler(FEXServerFD, Message);
  }
} // namespace FEXServer

void Init() {
  FEX_CONFIG_OPT(SilentLog, SILENTLOG);
  FEX_CONFIG_OPT(OutputLog, OUTPUTLOG);
  FEX::Logging::SilentLog = SilentLog();

  if (SilentLog()) {
    LogMan::Throw::UnInstallHandler();
    LogMan::Msg::UnInstallHandler();
  } else {
    const auto& LogFile = OutputLog();
    // If stderr or stdout then we need to dup the FD
    // In some cases some applications will close stderr and stdout
    // then redirect the FD to either a log OR some cases just not use
    // stderr/stdout and the FD will be reused for regular FD ops.
    //
    // We want to maintain the original output location otherwise we
    // can run in to problems of writing to some file
    auto LogFD = OutputFD;
    if (LogFile == "stderr") {
      LogFD = fcntl(STDERR_FILENO, F_DUPFD_CLOEXEC, 0);
    } else if (LogFile == "server") {
      Logging::FEXServer::FEXServerFD = FEXServerClient::RequestLogFD(FEXServerClient::GetServerFD());
      if (FEXServer::FEXServerFD != -1) {
        LogMan::Throw::InstallHandler(Logging::FEXServer::AssertHandler);
        LogMan::Msg::InstallHandler(Logging::FEXServer::MsgHandler);
      }
    } else if (!LogFile.empty()) {
      constexpr int USER_PERMS = S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH;
      LogFD = open(LogFile.c_str(), O_CREAT | O_CLOEXEC | O_WRONLY, USER_PERMS);
    }

    if (LogFD == -1) {
      LogMan::Msg::EFmt("Couldn't open log file. Going Silent.");
      Logging::SilentLog = true;
    } else {
      OutputFD = LogFD;
    }
  }
  DisableOutputColors = !isatty(OutputFD);
}

} // namespace FEX::Logging

namespace FEX::Allocator {

fextl::vector<FEXCore::Allocator::MemoryRegion> InitMemoryRegions(bool Is64Bit) {
  const auto PageSize = sysconf(_SC_PAGESIZE);
  if (Is64Bit) {
    // Destroy the 48th bit if it exists
    return FEXCore::Allocator::Setup48BitAllocatorIfExists(PageSize > 0 ? PageSize : FEXCore::Utils::FEX_PAGE_SIZE);
  }

  // Reserve [0x1_0000_0000, 0x2_0000_0000).
  // Safety net if 32-bit address calculation overflows in to 64-bit range.
  constexpr uint64_t First64BitAddr = 0x1'0000'0000ULL;
  return FEXCore::Allocator::StealMemoryRegion(First64BitAddr, First64BitAddr + First64BitAddr);
}

fextl::unique_ptr<FEX::HLE::MemAllocator> InitAllocator(bool Is64Bit) {
  if (Is64Bit) {
    return {};
  }

  const auto PageSize = sysconf(_SC_PAGESIZE);

  // Setup our userspace allocator
  FEXCore::Allocator::SetupHooks(PageSize > 0 ? PageSize : FEXCore::Utils::FEX_PAGE_SIZE);
  auto Allocator = FEX::HLE::CreatePassthroughAllocator();

#ifdef ENABLE_JEMALLOC_GLIBC
  // Now that the upper 32-bit address space is blocked for future allocations,
  // exhaust all of jemalloc's remaining internal allocations that it reserved before.
  // Only jemalloc allocates through FEX's hooks. glibc's own malloc never returns a 32-bit address, so this loop wouldn't end.
  // TODO: It's unclear how reliably this exhausts those reserves
  // TODO: This will likely consume one arena inside the 32-bit VA space.
  //   - (HdkR): I've noticed jemalloc consuming an 8MB arena commonly.
  FEXCore::Allocator::YesIKnowImNotSupposedToUseTheGlibcAllocator glibc;
  void* data;
  do {
    data = malloc(0x1);
  } while (reinterpret_cast<uintptr_t>(data) >> 32 != 0);
  free(data);
#endif

  return Allocator;
}

void Shutdown(fextl::vector<FEXCore::Allocator::MemoryRegion>&& MemoryRegions) {
  FEXCore::Allocator::ClearHooks();
  FEXCore::Allocator::ReclaimMemoryRegion(MemoryRegions);
}
} // namespace FEX::Allocator

static void* DiskCacheFilemapper(FEXCore::File::File::FileHandleType Handle, uint64_t MapSize) {
  if (MapSize == 0) {
    return nullptr;
  }
  const int mapFD = fcntl(Handle, F_DUPFD_CLOEXEC, 0);
  if (mapFD == -1) {
    return nullptr;
  }
  void* Result = FEXCore::Allocator::mmap(nullptr, MapSize, PROT_READ, MAP_SHARED | MAP_NORESERVE, mapFD, 0);
  close(mapFD);
  if (Result == MAP_FAILED) {
    return nullptr;
  }
  return Result;
}

bool InterpreterHandler(fextl::string* Filename, const fextl::string& RootFS, fextl::vector<fextl::string>* args) {
  int FD {-1};

  // Attempt to open the filename from the rootfs first. This has to be the file that the loader will find.
  // The kernel would follow an absolute link from the host's root instead of the rootfs.
  FD = open(ELFCodeLoader::ResolveRootfsFile(*Filename, RootFS).c_str(), O_RDONLY | O_CLOEXEC);
  if (FD == -1) {
    // Failing that, attempt to open the filename directly.
    FD = open(Filename->c_str(), O_RDONLY | O_CLOEXEC);
    if (FD == -1) {
      return false;
    }
  }

  std::array<char, 257> Header;
  ssize_t ReadSize {};
  do {
    ReadSize = pread(FD, Header.data(), Header.size(), 0);
  } while (ReadSize == -1 && errno == EINTR);
  close(FD);

  // Is the file large enough for shebang (and check ReadSize before building span)
  if (ReadSize <= 2) {
    return false;
  }

  const auto Data = std::span<const char>(Header.data(), static_cast<size_t>(ReadSize));

  // Handle shebang files
  if (const auto InterpreterLine = FEXCore::Utils::InterpreterAOT::ExtractShebangLine(Data)) {
    const auto ShebangArguments = FHU::ParseArgumentsFromString(*InterpreterLine);
    if (ShebangArguments.empty()) {
      return false;
    }

    // Executable argument
    *Filename = ShebangArguments.at(0);

    // Insert all the arguments at the start
    args->insert(args->begin(), ShebangArguments.begin(), ShebangArguments.end());
  }
  return true;
}

/**
 * @brief Path of the loaded program as Linux would report it in `/proc/self/exe`: without links, and from the guest's root.
 *
 * The path that the program was started with can't be resolved a second time, because its links and the program may only exist
 * inside the RootFS. The kernel knows the path of the file that was opened.
 *
 * @param ProgramFD The file descriptor that the program was loaded from
 *
 * @return Nothing if the program can't be found by that path, for example a memfd or a deleted file
 */
std::optional<fextl::string> GetLoadedProgramPath(int ProgramFD, const fextl::string& RootFS) {
  char Path[PATH_MAX];
  const int Length = FEX::get_fdpath(ProgramFD, Path);
  if (Length <= 0 || Length >= PATH_MAX || Path[0] != '/') {
    return std::nullopt;
  }
  fextl::string ProgramPath(Path, Length);

  struct stat Opened {};
  struct stat Named {};
  if (fstat(ProgramFD, &Opened) != 0 || stat(ProgramPath.c_str(), &Named) != 0 || Opened.st_dev != Named.st_dev ||
      Opened.st_ino != Named.st_ino) {
    return std::nullopt;
  }

  if (!RootFS.empty() && realpath(RootFS.c_str(), Path)) {
    ProgramPath.erase(0, FEXCore::Utils::InterpreterAOT::StripRootFSPrefix(ProgramPath, Path));
  }
  return ProgramPath;
}

/**
 * @brief Queries if FEX is installed as a binfmt_misc interpreter
 *
 * @param ExecutedWithFD If FEX was executed using a binfmt_misc FD handle from the kernel
 * @param Portable Portability information about FEX being run in portable mode
 *
 * @return true if the binfmt_misc handlers are installed and being used
 */
bool QueryInterpreterInstalled(bool ExecutedWithFD, const FEX::Config::PortableInformation& Portable) {
  if (Portable.IsPortable) {
    // Don't use binfmt interpreter even if it's installed
    return false;
  }

  // Check if FEX's binfmt_misc handlers are both installed.
  // The explicit check can be omitted if FEX was executed from an FD,
  // since this only happens if the kernel launched FEX through binfmt_misc
  return ExecutedWithFD || (access("/proc/sys/fs/binfmt_misc/FEX-x86", F_OK) == 0 && access("/proc/sys/fs/binfmt_misc/FEX-x86_64", F_OK) == 0);
}

namespace FEX::Kernel {
namespace TSO {
  bool TryEnableHardwareTSO() {
    // Check to see if this is supported.
    auto Result = prctl(PR_GET_MEM_MODEL, 0, 0, 0, 0);
    if (Result == -1) {
      // Unsupported, early exit.
      return false;
    }

    FEX_CONFIG_OPT(TSOEnabled, TSOENABLED);

    if (!TSOEnabled()) {
      // TSO emulation isn't even enabled, early exit.
      return false;
    }

    if (Result == PR_SET_MEM_MODEL_TSO) {
      return true;
    }

    if (Result == PR_SET_MEM_MODEL_DEFAULT) {
      // Try to set the TSO mode if we are currently default.
      // This flag gets inherited on thread creation, so FEX only needs to set it at the start.
      return prctl(PR_SET_MEM_MODEL, PR_SET_MEM_MODEL_TSO, 0, 0, 0) == 0;
    }

    return false;
  }

  void SetupTSOEmulation(FEXCore::Context::Context* CTX) {
    if (!CTX->IsHardwareTSOSupported() && TryEnableHardwareTSO()) {
      CTX->SetHardwareTSOSupport(true);
    }
  }
} // namespace TSO

namespace CompatInput {
  void SetupCompatInput(bool enable) {
    // Check to see if this is supported.
    auto Result = prctl(PR_GET_COMPAT_INPUT, 0, 0, 0, 0);
    if (Result == -1) {
      // Unsupported, early exit.
      return;
    }

    if (enable) {
      prctl(PR_SET_COMPAT_INPUT, PR_SET_COMPAT_INPUT_ENABLE, 0, 0, 0);
    } else {
      prctl(PR_SET_COMPAT_INPUT, PR_SET_COMPAT_INPUT_DISABLE, 0, 0, 0);
    }
  }
} // namespace CompatInput

namespace GCS {
  void CheckForGCS() {
    uint64_t ShadowStackWord {};
    if (prctl(PR_GET_SHADOW_STACK_STATUS, &ShadowStackWord, 0, 0, 0) == -1) {
      return;
    }

    // Kernel supports shadow stack.
    if (ShadowStackWord & PR_SHADOW_STACK_ENABLE) {
      // Welp.
      ERROR_AND_DIE_FMT("Shadow stack is enabled which FEX is incompatible with!");
    }

    // Disable if we've gotten this far, to ensure guest can't try.
    prctl(PR_LOCK_SHADOW_STACK_STATUS, ~0ULL, 0, 0, 0);
  }
} // namespace GCS

namespace UnalignedAtomic {
  void SetupKernelUnalignedAtomics() {
#ifndef PR_ARM64_SET_UNALIGN_ATOMIC
#define PR_ARM64_SET_UNALIGN_ATOMIC 0x46455849
#define PR_ARM64_UNALIGN_ATOMIC_EMULATE (1UL << 0)
#define PR_ARM64_UNALIGN_ATOMIC_BACKPATCH (1UL << 1)
#define PR_ARM64_UNALIGN_ATOMIC_STRICT_SPLIT_LOCKS (1UL << 2)
#endif

    // Interfaces with downstream FEX kernel patches to control unaligned atomic handling
    FEX_CONFIG_OPT(StrictInProcessSplitLocks, STRICTINPROCESSSPLITLOCKS);
    FEX_CONFIG_OPT(KernelUnalignedAtomicBackpatching, KERNELUNALIGNEDATOMICBACKPATCHING);

    uint64_t Flags = (StrictInProcessSplitLocks() ? PR_ARM64_UNALIGN_ATOMIC_STRICT_SPLIT_LOCKS : 0) |
                     (KernelUnalignedAtomicBackpatching() ? PR_ARM64_UNALIGN_ATOMIC_BACKPATCH : 0) | PR_ARM64_UNALIGN_ATOMIC_EMULATE;

    prctl(PR_ARM64_SET_UNALIGN_ATOMIC, Flags, 0, 0, 0);
  }
} // namespace UnalignedAtomic

void Init(bool Is64Bit, FEXCore::Context::Context* CTX) {
  // Setup TSO hardware emulation immediately after initializing the context.
  TSO::SetupTSOEmulation(CTX);
  UnalignedAtomic::SetupKernelUnalignedAtomics();

  if (!Is64Bit) {
    // Tell the kernel we want to use the compat input syscalls even though we're
    // a 64 bit process.
    CompatInput::SetupCompatInput(true);
  } else {
    // Our parent could be an instance running a 32 bit application, so we need
    // to disable compat input if we're running a 64 bit one ourselves.
    CompatInput::SetupCompatInput(false);
  }
}

} // namespace FEX::Kernel

int main(int argc, char** argv, char** const envp) {
  auto SBRKPointer = FEX::SBRKAllocations::DisableSBRKAllocations();
  FEXCore::Allocator::GLIBCScopedFault GLIBFaultScope;

  const bool ExecutedWithFD = getauxval(AT_EXECFD) != 0;
  const auto PortableInfo = FEX::ReadPortabilityInformation();
  const bool InterpreterInstalled = QueryInterpreterInstalled(ExecutedWithFD, PortableInfo);

  // Started with credentials the caller did not have, FEX runs only the program the kernel handed it,
  // never one the caller names through FEX_EXECVEFD, takes no seccomp filters from FEX_SECCOMPFD, and
  // reads only the system's configuration.
  const bool SecureExecution = FEX::Config::IsSecureExecution();
  const auto Inherited = FEX::TakeInheritedFDs(SecureExecution);
  int FEXFD {Inherited.ExecveFD};
  int FEXSeccompFD {Inherited.SeccompFD};
  const bool FEXFDPathBacked = Inherited.ExecveFDPathBacked;

  // Early init trivial handlers.
  LogMan::Throw::InstallHandler(FEX::Logging::AssertHandler);
  LogMan::Msg::InstallHandler(FEX::Logging::MsgHandler);

  if (Inherited.SeccompRefused) {
    LogMan::Msg::EFmt("FEX_SECCOMPFD is not accepted with elevated credentials, not starting");
    return 1;
  }

  auto ArgsLoader = fextl::make_unique<FEX::ArgLoader::ArgLoader>(argc, argv);
  auto Args = ArgsLoader->Get();
  auto ParsedArgs = ArgsLoader->GetParsedArgs();
  auto Program = FEX::Config::GetApplicationNames(Args, ExecutedWithFD, FEXFD);
  if (Program.ProgramPath.empty() && FEXFD == -1) {
    // Early exit if we weren't passed an argument
    return 0;
  }

  FEX::Kernel::GCS::CheckForGCS();

  FEX::Config::LoadConfig(Program.ProgramName, envp, PortableInfo, SecureExecution);

  // Reload the meta layer
  FEXCore::Config::ReloadMetaLayer();
  FEXCore::Config::Set(FEXCore::Config::CONFIG_INTERPRETER_INSTALLED, InterpreterInstalled ? "1" : "0");
#ifdef VIXL_SIMULATOR
  // If running under the vixl simulator, ensure that indirect runtime calls are enabled.
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#endif

  if (FEXSeccompFD != -1) {
    // seccomp inheritance happens unconditionally.
    FEXCore::Config::Set(FEXCore::Config::CONFIG_NEEDSSECCOMP, "1");
  }

  // Early check for process stall
  // Doesn't use CONFIG_ROOTFS and we don't want it to spin up a squashfs instance
  FEX_CONFIG_OPT(StallProcess, STALLPROCESS);
  FEX_CONFIG_OPT(StartupSleep, STARTUPSLEEP);
  FEX_CONFIG_OPT(StartupSleepProcName, STARTUPSLEEPPROCNAME);
  if (StallProcess) {
    while (1) {
      // Stall this process out forever
      ppoll(nullptr, 0, nullptr, nullptr);
    }
  }

  // Ensure FEXServer is setup before config options try to pull CONFIG_ROOTFS.
  // With credentials the caller did not have, FEX runs without one and keeps the system config's RootFS.
  auto SelfPath = FEX::GetSelfPath();
  if (!SecureExecution && !FEXServerClient::SetupClient(SelfPath.value_or(argv[0]))) {
    // Sandboxes (a Flatpak app run through binfmt_misc) can reach neither the host's FEXServer
    // nor its binary: Flatpak's ldconfig step has no network namespace, host paths or even
    // /.flatpak-info. The sandbox's runtime is the rootfs there, so carry on without the server
    // (no rootfs, log forwarding or shared code cache).
    // Only stay quiet when a sandbox is detected, so that a FEXServer failing to start on a normal
    // host remains visible. LogMan has no warning level, so use the error level for that case.
    const bool InSandbox = FHU::Filesystem::Exists("/.flatpak-info") || FHU::Filesystem::Exists("/run/host/container-manager");
    if (InSandbox) {
      LogMan::Msg::IFmt("FEXServerClient: no FEXServer in this sandbox, continuing without it");
    } else {
      LogMan::Msg::EFmt("FEXServerClient: Failure to setup client, continuing without a FEXServer or its rootfs");
    }
  }

  FEX_CONFIG_OPT(LDPath, ROOTFS);
  FEX_CONFIG_OPT(Environment, ENV);
  FEX_CONFIG_OPT(HostEnvironment, HOSTENV);

  FEX::Logging::Init();

  if (StartupSleep() && (StartupSleepProcName().empty() || Program.ProgramName == StartupSleepProcName())) {
    LogMan::Msg::IFmt("[{}][{}] Sleeping for {} seconds", ::getpid(), Program.ProgramName, StartupSleep());
    std::this_thread::sleep_for(std::chrono::seconds(StartupSleep()));
  }

  FEXCore::Telemetry::Initialize();

  if (const size_t StripLen = FEXCore::Utils::InterpreterAOT::StripRootFSPrefix(Program.ProgramPath, LDPath()); StripLen > 0) {
    // From this point on, ProgramPath needs to not have the LDPath prefixed on to it.
    Program.ProgramPath.erase(0, StripLen);
  }

  bool ProgramExists = InterpreterHandler(&Program.ProgramPath, LDPath(), &Args);

  if (!ExecutedWithFD && FEXFD == -1 && !ProgramExists) {
    // Early exit if the program passed in doesn't exist
    // Will prevent a crash later
    fextl::fmt::print(stderr, "{}: command not found\n", Program.ProgramPath);
    return -ENOEXEC;
  }

  uint32_t KernelVersion = FEX::LinuxVersion::CalculateHostKernelVersion();
  if (KernelVersion < FEX::LinuxVersion::KernelVersion(5, 15)) {
    LogMan::Msg::EFmt("FEX requires kernel 5.15 minimum. Expect problems.");
  }

  // Before we go any further, set all of our host environment variables that the config has provided
  for (auto& HostEnv : HostEnvironment.All()) {
    // We are going to keep these alive in memory.
    // No need to split the string with setenv
    putenv(HostEnv.data());
  }

  const auto ContainerPrefix = FEXCore::Config::FindContainerPrefix();
  const FEX::XkbCompat::HostShimLocation HostShim {
    .GlobalDataDir = GLOBAL_DATA_DIRECTORY,
    .ContainerPrefix = ContainerPrefix,
    .ExecutableDir = SelfPath ? std::string_view {*SelfPath} : std::string_view {},
    .IsPortable = PortableInfo.IsPortable,
  };
  ELFCodeLoader Loader {
    Program.ProgramPath, FEXFD, LDPath(), Args, ParsedArgs, envp, &Environment, ELFCodeLoader::InterpreterMode::Load, HostShim};
  FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Loader.Is64BitMode() ? "1" : "0");

  if (!Loader.ELFWasLoaded()) {
    // Loader couldn't load this program for some reason
    fextl::fmt::print(stderr, "Invalid or Unsupported elf file.\n");
#ifdef ARCHITECTURE_arm64
    fextl::fmt::print(stderr, "This is likely due to a misconfigured x86-64 RootFS\n");
    fextl::fmt::print(stderr, "Current RootFS path set to '{}'\n", LDPath());
    if (LDPath().empty() || FHU::Filesystem::Exists(LDPath()) == false) {
      fextl::fmt::print(stderr, "RootFS path doesn't exist. This is required on AArch64 hosts\n");
      fextl::fmt::print(stderr, "Use FEXRootFSFetcher to download a RootFS\n");
    }
#endif
    return -ENOEXEC;
  }

  if (ExecutedWithFD) {
    // Don't need to canonicalize Program.ProgramPath, Config loader will have resolved this already.
    FEXCore::Config::Set(FEXCore::Config::CONFIG_APP_FILENAME, Program.ProgramPath);
    FEXCore::Config::Set(FEXCore::Config::CONFIG_APP_CONFIG_NAME, Program.ProgramName);
  } else if (FEXFD != -1) {
    if (FEXFDPathBacked) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_APP_FILENAME, Program.ProgramPath);
      FEXCore::Config::Set(FEXCore::Config::CONFIG_APP_CONFIG_NAME, Program.ProgramName);
    } else {
      // Anonymous program.
      FEXCore::Config::Set(FEXCore::Config::CONFIG_APP_FILENAME, "<Anonymous>");
      FEXCore::Config::Set(FEXCore::Config::CONFIG_APP_CONFIG_NAME, "<Anonymous>");
    }
  } else {
    {
      char ExistsTempPath[PATH_MAX];
      char* RealPath = realpath(Program.ProgramPath.c_str(), ExistsTempPath);
      if (RealPath) {
        FEXCore::Config::Set(FEXCore::Config::CONFIG_APP_FILENAME, fextl::string(RealPath));
      } else {
        // Can happen when jumping in to pressure-vessel.
        // `/usr/lib/pressure-vessel/from-host/libexec/steam-runtime-tools-0/pv-adverb` can't get resolved.
        FEXCore::Config::Set(FEXCore::Config::CONFIG_APP_FILENAME, Program.ProgramPath);
      }
    }
    FEXCore::Config::Set(FEXCore::Config::CONFIG_APP_CONFIG_NAME, Program.ProgramName);
  }

  if (const auto LoadedPath = GetLoadedProgramPath(Loader.GetMainElfFD(), LDPath())) {
    // Programs find their own files through this path, for example Java its libraries.
    FEXCore::Config::Set(FEXCore::Config::CONFIG_APP_FILENAME, *LoadedPath);
  }

  // Setup Thread handlers, so FEXCore can create threads.
  auto StackTracker = FEX::LinuxEmulation::Threads::SetupThreadHandlers();

  FEXCore::DiskCache::SetFileMapper(DiskCacheFilemapper, [](void* Address, uint64_t Size) {
    // Match the allocator's mmap rounding for a read-only generation's partial last host page.
    const uint64_t UnmapSize = FEXCore::Utils::InterpreterAOT::ComputeDiskCacheUnmapSize(Size, FEXCore::Allocator::GetHostPageSize());
    if (Address != nullptr && UnmapSize != 0) {
      FEXCore::Allocator::munmap(Address, UnmapSize);
    }
  });

  auto MemoryRegions = FEX::Allocator::InitMemoryRegions(Loader.Is64BitMode());
  auto Allocator = FEX::Allocator::InitAllocator(Loader.Is64BitMode());

  FEXCore::Profiler::Init(Program.ProgramName, Program.ProgramPath);

  bool SupportsAVX {};
  bool SupportsSVE256 {};
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  {
    auto HostFeatures = FEX::FetchHostFeatures(Loader.Is64BitMode());
    if (FEX::Kernel::TSO::TryEnableHardwareTSO()) {
      HostFeatures.SupportsHardwareTSO = true;
    }
    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    SupportsAVX = HostFeatures.SupportsAVX();
    SupportsSVE256 = HostFeatures.SupportsSVE256();
  }

  FEX::Kernel::Init(Loader.Is64BitMode(), CTX.get());

  auto SignalDelegation = FEX::HLE::CreateSignalDelegator(CTX.get(), Program.ProgramName, SupportsAVX, SupportsSVE256);
  auto ThunkHandler = FEX::HLE::CreateThunkHandler();

  auto SyscallHandler = Loader.Is64BitMode() ?
                          FEX::HLE::x64::CreateHandler(CTX.get(), SignalDelegation.get(), ThunkHandler.get()) :
                          FEX::HLE::x32::CreateHandler(CTX.get(), SignalDelegation.get(), ThunkHandler.get(), std::move(Allocator));
  SyscallHandler->SetCodeLoader(&Loader);
  if (const auto& XkbShim = Loader.GetInjectedXkbShim()) {
    SyscallHandler->RegisterXkbCompatShim(XkbShim->GuestPath, XkbShim->HostPath);
  }
  CTX->SetSignalDelegator(SignalDelegation.get());
  CTX->SetSyscallHandler(SyscallHandler.get());
  CTX->SetThunkHandler(ThunkHandler.get());

  if (FEXCore::Config::Get_ENABLECODECACHINGWIP()) {
    CTX->SetCodeMapWriter(fextl::make_unique<FEXCore::CodeMapWriter>(*SyscallHandler));
  }

  FEX_CONFIG_OPT(GdbServer, GDBSERVER);
  fextl::unique_ptr<FEX::GdbServer> DebugServer;
  if (GdbServer) {
    DebugServer = fextl::make_unique<FEX::GdbServer>(CTX.get(), SignalDelegation.get(), SyscallHandler.get());
  }

  // Now that we have the syscall handler. Track some FDs that are FEX owned.
  if (FEX::Logging::OutputFD > 2) {
    SyscallHandler->FM.TrackFEXFD(FEX::Logging::OutputFD);
  }
  if (FEXServerClient::GetServerFD() != -1) {
    SyscallHandler->FM.TrackFEXFD(FEXServerClient::GetServerFD());
  }
  if (FEX::Logging::FEXServer::FEXServerFD != -1) {
    SyscallHandler->FM.TrackFEXFD(FEX::Logging::FEXServer::FEXServerFD);
  }

  if (!CTX->InitCore()) {
    return 1;
  }

  // Create a thread without a RIP or stack pointer setup initially.
  auto ParentThread = SyscallHandler->TM.CreateThread();
  SyscallHandler->TM.TrackThread(ParentThread);
  SignalDelegation->RegisterTLSState(ParentThread);
  ThunkHandler->RegisterTLSState(ParentThread);

  SyscallHandler->DeserializeSeccompFD(ParentThread, FEXSeccompFD);

  // Load VDSO in to memory prior to mapping our ELFs.
  auto VDSOMapping = FEX::VDSO::LoadVDSOThunks(ParentThread->Thread, Loader.Is64BitMode(), SyscallHandler.get());

  // Pass in our VDSO thunks
  ThunkHandler->AppendThunkDefinitions(FEX::VDSO::GetVDSOThunkDefinitions(Loader.Is64BitMode()));
  SignalDelegation->SetVDSOSymbols();

  {
    Loader.SetVDSOBase(VDSOMapping.VDSOBase);
    Loader.CalculateHWCaps(CTX.get());

    if (!Loader.MapMemory(SyscallHandler.get(), ParentThread->Thread)) {
      // failed to map
      LogMan::Msg::EFmt("Failed to map {}-bit elf file.", Loader.Is64BitMode() ? 64 : 32);
      return -ENOEXEC;
    }
  }

  auto BRKInfo = Loader.GetBRKInfo();

  SyscallHandler->DefaultProgramBreak(BRKInfo.Base, BRKInfo.Size);

  if (FEXCore::Config::Get_ENABLECODECACHINGWIP()) {
    // Request code cache generation, from the FEXServer if there is one
    if (FEXServerClient::GetServerFD() != -1) {
      FEXServerClient::PopulateCodeCache(FEXServerClient::GetServerFD(), Loader.GetMainElfFD(), FEXCore::Config::Get_MULTIBLOCK());
    }

    if (VDSOMapping) {
      // Finalize code cache for libVDSO-guest.so. This needs to be done explicitly since VDSO doesn't use LoadLib.
      SyscallHandler->TriggerGuestLibWrapperCodeCacheLoad(*ParentThread->Thread, reinterpret_cast<uintptr_t>(VDSOMapping.VDSOBase));
    }
  }

  // Pull RIP and stack pointer from loader and set the thread data to it.
  ParentThread->Thread->CurrentFrame->State.rip = Loader.DefaultRIP();
  ParentThread->Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSP] = Loader.GetStackPointer();

  // Close the loader FDs after everything has been parsed and mapped.
  Loader.CloseFDs();

  CTX->ExecuteThread(ParentThread->Thread);

  DebugServer.reset();
  SyscallHandler->TM.Stop();

  auto ProgramStatus = ParentThread->StatusCode;

  FEX::VDSO::UnloadVDSOMapping(ParentThread->Thread, SyscallHandler.get(), VDSOMapping);

  SignalDelegation->UninstallTLSState(ParentThread);
  SyscallHandler->TM.DestroyThread(ParentThread);

  DebugServer.reset();
  SyscallHandler.reset();
  SignalDelegation.reset();

  FEX::LinuxEmulation::Threads::Shutdown(std::move(StackTracker));

  Loader.FreeSections();

  FEXCore::Config::Shutdown();

  LogMan::Throw::UnInstallHandler();
  LogMan::Msg::UnInstallHandler();

  FEX::Allocator::Shutdown(std::move(MemoryRegions));

  // Allocator is now original system allocator
  FEXCore::Telemetry::Shutdown(Program.ProgramName);
  FEXCore::Profiler::Shutdown();

  FEX::SBRKAllocations::ReenableSBRKAllocations(SBRKPointer);

  return ProgramStatus;
}
