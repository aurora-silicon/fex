// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "LinuxSyscalls/Arm64/SyscallsEnum.h"
#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/x64/SyscallsEnum.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>

#include <catch2/catch_test_macros.hpp>

#include <charconv>
#include <cstdint>
#include <errno.h>
#include <fcntl.h>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/sendfile.h>
#include <unistd.h>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) {}

  void Load() override {}
};

struct ProcMapsTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  fextl::unique_ptr<FEX::HLE::SignalDelegator> SignalDelegation;
  fextl::unique_ptr<FEX::HLE::SyscallHandler> Handler;

  ProcMapsTestEnv() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    SignalDelegation = FEX::HLE::CreateSignalDelegator(CTX.get(), {}, HostFeatures.SupportsAVX(), HostFeatures.SupportsSVE256());
    Handler = FEX::HLE::x64::CreateHandler(CTX.get(), SignalDelegation.get(), nullptr);
  }

  ~ProcMapsTestEnv() {
    Handler.reset();
    SignalDelegation.reset();
    CTX.reset();
    FEXCore::Config::Shutdown();
  }
};

std::string ReadAllViaEmulated(FEX::EmulatedFile::EmulatedFDManager& EmuFD, int FD) {
  std::string Out;
  char Buf[16384];
  for (;;) {
    auto Res = EmuFD.ProcMapsRead(FD, Buf, sizeof(Buf));
    REQUIRE(Res.has_value());
    REQUIRE(*Res >= 0);
    if (*Res == 0) {
      break;
    }
    Out.append(Buf, static_cast<size_t>(*Res));
  }
  return Out;
}

struct MapsScanResult {
  size_t HeaderCount {};
  size_t DetailCount {};
  bool FoundHostAddr {};
  bool FoundNeedle {};
  bool OrphanedDetail {};
};

MapsScanResult ScanMapsOutput(std::string_view Data, bool IsSmaps, uint64_t NeedleAddr) {
  constexpr uint64_t TASK_SIZE_64 = 1ULL << 47;
  MapsScanResult Res {};
  bool SawHeader = false;
  size_t Pos = 0;
  while (Pos < Data.size()) {
    const size_t NL = Data.find('\n', Pos);
    const size_t End = (NL == std::string_view::npos) ? Data.size() : (NL + 1);
    const char* StartPtr = Data.data() + Pos;
    const char* EndPtr = Data.data() + End;

    uint64_t StartAddr = 0;
    auto [P1, EC1] = std::from_chars(StartPtr, EndPtr, StartAddr, 16);
    if (EC1 == std::errc {} && P1 > StartPtr && P1 < EndPtr && *P1 == '-') {
      ++Res.HeaderCount;
      SawHeader = true;
      if (StartAddr >= TASK_SIZE_64) {
        Res.FoundHostAddr = true;
      }
      uint64_t EndAddr = 0;
      auto [P2, EC2] = std::from_chars(P1 + 1, EndPtr, EndAddr, 16);
      if (EC2 == std::errc {} && P2 > P1 + 1 && NeedleAddr != 0 && StartAddr <= NeedleAddr && NeedleAddr < EndAddr) {
        Res.FoundNeedle = true;
      }
    } else if (IsSmaps) {
      if (!SawHeader) {
        Res.OrphanedDetail = true;
      }
      ++Res.DetailCount;
    }
    Pos = End;
  }
  return Res;
}

void* MapLowAnonymous(size_t Length) {
  // Hint below 1 << 47 so the mapping lies inside the 64-bit guest VA ceiling even on a host ARM64 test binary.
  void* Ptr = ::mmap(reinterpret_cast<void*>(0x2000'0000'0000ULL), Length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (Ptr != MAP_FAILED && reinterpret_cast<uint64_t>(Ptr) < (1ULL << 47)) {
    return Ptr;
  }
  if (Ptr != MAP_FAILED) {
    ::munmap(Ptr, Length);
  }
  return MAP_FAILED;
}
} // namespace

TEST_CASE("ProcMaps: refresh on rewind across mmap and munmap for maps and smaps") {
  ProcMapsTestEnv Env;
  auto* X64Handler = static_cast<FEX::HLE::x64::x64SyscallHandler*>(Env.Handler.get());
  auto& FM = Env.Handler->FM;
  auto& EmuFD = FM.GetEmulatedFDManager();

  // Baseline: no /proc/*/maps FD open -> direct passthrough active.
  REQUIRE(!EmuFD.HasActiveProcMaps());
  CHECK(X64Handler->GetX64DirectPassthroughTable()[FEX::HLE::x64::SYSCALL_x64_read] == FEX::HLE::Arm64::SYSCALL_Arm64_read);
  CHECK(X64Handler->GetX64DirectPassthroughTable()[FEX::HLE::x64::SYSCALL_x64_lseek] == FEX::HLE::Arm64::SYSCALL_Arm64_lseek);

  for (const auto& [Path, IsSmaps] : {std::pair {"/proc/self/maps", false}, std::pair {"/proc/self/smaps", true}}) {
    const int FD = static_cast<int>(FM.Open(Path, O_RDONLY | O_CLOEXEC, 0));
    REQUIRE(FD >= 0);
    CHECK(EmuFD.HasActiveProcMaps());
    CHECK(X64Handler->GetX64DirectPassthroughTable()[FEX::HLE::x64::SYSCALL_x64_read] == -1);
    CHECK(X64Handler->GetX64DirectPassthroughTable()[FEX::HLE::x64::SYSCALL_x64_lseek] == -1);

    // SEEK_END must return -EINVAL matching native Linux seq_lseek.
    auto SeekEnd = EmuFD.ProcMapsLseek(FD, 0, SEEK_END);
    REQUIRE(SeekEnd.has_value());
    CHECK(*SeekEnd == -EINVAL);

    // 1. Initial read to EOF.
    const std::string Initial = ReadAllViaEmulated(EmuFD, FD);
    const auto InitialScan = ScanMapsOutput(Initial, IsSmaps, 0);
    CHECK(!InitialScan.FoundHostAddr);
    CHECK(!InitialScan.OrphanedDetail);

    // 2. mmap a new low mapping, rewind to 0, read again -> new mapping MUST appear.
    constexpr size_t MapLen = 0x40000;
    void* Mapped = MapLowAnonymous(MapLen);
    REQUIRE(Mapped != MAP_FAILED);
    const uint64_t MappedAddr = reinterpret_cast<uint64_t>(Mapped);

    auto Rewind1 = EmuFD.ProcMapsLseek(FD, 0, SEEK_SET);
    REQUIRE(Rewind1.has_value());
    CHECK(*Rewind1 == 0);

    const std::string AfterMmap = ReadAllViaEmulated(EmuFD, FD);
    const auto AfterMmapScan = ScanMapsOutput(AfterMmap, IsSmaps, MappedAddr);
    CHECK(!AfterMmapScan.FoundHostAddr);
    CHECK(!AfterMmapScan.OrphanedDetail);
    CHECK(AfterMmapScan.FoundNeedle);
    if (IsSmaps) {
      CHECK(AfterMmapScan.DetailCount > 0);
    }

    // 3. munmap the mapping, rewind to 0, read again -> mapping MUST disappear.
    REQUIRE(::munmap(Mapped, MapLen) == 0);
    auto Rewind2 = EmuFD.ProcMapsLseek(FD, 0, SEEK_SET);
    REQUIRE(Rewind2.has_value());
    CHECK(*Rewind2 == 0);

    const std::string AfterMunmap = ReadAllViaEmulated(EmuFD, FD);
    const auto AfterMunmapScan = ScanMapsOutput(AfterMunmap, IsSmaps, MappedAddr);
    CHECK(!AfterMunmapScan.FoundHostAddr);
    CHECK(!AfterMunmapScan.OrphanedDetail);
    CHECK(!AfterMunmapScan.FoundNeedle);

    REQUIRE(FM.Close(FD) == 0);
    CHECK(!EmuFD.HasActiveProcMaps());
    CHECK(X64Handler->GetX64DirectPassthroughTable()[FEX::HLE::x64::SYSCALL_x64_read] == FEX::HLE::Arm64::SYSCALL_Arm64_read);
    CHECK(X64Handler->GetX64DirectPassthroughTable()[FEX::HLE::x64::SYSCALL_x64_lseek] == FEX::HLE::Arm64::SYSCALL_Arm64_lseek);
  }
}

TEST_CASE("ProcMaps: dup sharing, pread64 cursor preservation, and close_range untracking") {
  ProcMapsTestEnv Env;
  auto* X64Handler = static_cast<FEX::HLE::x64::x64SyscallHandler*>(Env.Handler.get());
  auto& FM = Env.Handler->FM;
  auto& EmuFD = FM.GetEmulatedFDManager();

  const int FD1 = static_cast<int>(FM.Open("/proc/self/maps", O_RDONLY | O_CLOEXEC, 0));
  REQUIRE(FD1 >= 0);

  const int FD2 = ::dup(FD1);
  REQUIRE(FD2 >= 0);
  FM.OnDupFD(FD1, FD2);

  // Create a mapping AFTER open and read via FD1 -> lazy initial refresh sees it.
  constexpr size_t MapLen = 0x30000;
  void* Mapped = MapLowAnonymous(MapLen);
  REQUIRE(Mapped != MAP_FAILED);
  const uint64_t MappedAddr = reinterpret_cast<uint64_t>(Mapped);

  // Partial read on FD1 advances shared offset.
  char Prefix[32] {};
  auto R1 = EmuFD.ProcMapsRead(FD1, Prefix, sizeof(Prefix));
  REQUIRE(R1.has_value());
  REQUIRE(*R1 == static_cast<int64_t>(sizeof(Prefix)));

  // pread64 at offset 0 refreshes while preserving FD1's current offset.
  std::string PreadBuf(65536, '\0');
  auto PR = EmuFD.ProcMapsPread64(FD1, PreadBuf.data(), PreadBuf.size(), 0);
  REQUIRE(PR.has_value());
  REQUIRE(*PR > 0);
  PreadBuf.resize(static_cast<size_t>(*PR));
  CHECK(ScanMapsOutput(PreadBuf, false, MappedAddr).FoundNeedle);

  auto CurPos = EmuFD.ProcMapsLseek(FD1, 0, SEEK_CUR);
  REQUIRE(CurPos.has_value());
  CHECK(*CurPos == static_cast<int64_t>(sizeof(Prefix)));

  // Unmap, close FD1, rewind via FD2 (shared open file description), and verify gone.
  REQUIRE(::munmap(Mapped, MapLen) == 0);
  REQUIRE(FM.Close(FD1) == 0);
  CHECK(EmuFD.HasActiveProcMaps());

  auto RewindFD2 = EmuFD.ProcMapsLseek(FD2, 0, SEEK_SET);
  REQUIRE(RewindFD2.has_value());
  CHECK(*RewindFD2 == 0);

  const std::string AfterClose = ReadAllViaEmulated(EmuFD, FD2);
  CHECK(!ScanMapsOutput(AfterClose, false, MappedAddr).FoundNeedle);

  // close_range with invalid flags fails (-EINVAL) and must NOT evict tracked FD2.
  REQUIRE(FM.CloseRange(static_cast<unsigned int>(FD2), static_cast<unsigned int>(FD2), ~0U) == static_cast<uint64_t>(-1));
  CHECK(errno == EINVAL);
  CHECK(EmuFD.HasActiveProcMaps());
  CHECK(X64Handler->GetX64DirectPassthroughTable()[FEX::HLE::x64::SYSCALL_x64_read] == -1);

  // close_range with valid flags untracks FD2 and restores direct passthrough table.
  REQUIRE(FM.CloseRange(static_cast<unsigned int>(FD2), static_cast<unsigned int>(FD2), 0) == 0);
  CHECK(!EmuFD.HasActiveProcMaps());
  CHECK(X64Handler->GetX64DirectPassthroughTable()[FEX::HLE::x64::SYSCALL_x64_read] == FEX::HLE::Arm64::SYSCALL_Arm64_read);
}

TEST_CASE("ProcMaps: stale FD identity eviction, O_PATH/O_CREAT, dup2 overwrite, and fork lock") {
  ProcMapsTestEnv Env;
  auto* X64Handler = static_cast<FEX::HLE::x64::x64SyscallHandler*>(Env.Handler.get());
  auto& FM = Env.Handler->FM;
  auto& EmuFD = FM.GetEmulatedFDManager();

  // 1. O_PATH must not be replaced by a memfd.
  const int PathFD = static_cast<int>(FM.Open("/proc/self/maps", O_PATH | O_CLOEXEC, 0));
  REQUIRE(PathFD >= 0);
  CHECK(!EmuFD.HasActiveProcMaps());
  REQUIRE(FM.Close(PathFD) == 0);

  // 2. O_RDONLY | O_CREAT on /proc/self/maps must still be emulated and filtered.
  const int CreatFD = static_cast<int>(FM.Open("/proc/self/maps", O_RDONLY | O_CREAT | O_CLOEXEC, 0644));
  REQUIRE(CreatFD >= 0);
  CHECK(EmuFD.HasActiveProcMaps());
  const std::string CreatData = ReadAllViaEmulated(EmuFD, CreatFD);
  CHECK(!ScanMapsOutput(CreatData, false, 0).FoundHostAddr);

  // 3. TryLockBeforeFork / UnlockAfterFork with active FD (and dup'd alias) succeeds cleanly.
  const int DupFD = ::dup(CreatFD);
  REQUIRE(DupFD >= 0);
  FM.OnDupFD(CreatFD, DupFD);
  REQUIRE(FM.TryLockBeforeFork());
  FM.UnlockAfterFork(false);

  // 4. dup2 overwrite with non-maps FD untracks DupFD while CreatFD stays tracked.
  const int NullFD = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
  REQUIRE(NullFD >= 0);
  REQUIRE(::dup2(NullFD, DupFD) == DupFD);
  FM.OnDupFD(NullFD, DupFD);
  ::close(NullFD);
  CHECK(!EmuFD.ProcMapsRead(DupFD, nullptr, 0).has_value());
  CHECK(EmuFD.HasActiveProcMaps());
  ::close(DupFD);
  REQUIRE(FM.Close(CreatFD) == 0);
  CHECK(!EmuFD.HasActiveProcMaps());

  // 5. FD-reuse (st_dev, st_ino) mismatch must evict stale entry without truncating an unrelated writable file.
  const int StaleFD = static_cast<int>(FM.Open("/proc/self/maps", O_RDONLY | O_CLOEXEC, 0));
  REQUIRE(StaleFD >= 0);
  REQUIRE(EmuFD.HasActiveProcMaps());

  const int BackingFD = ::memfd_create("unrelated-writable", MFD_CLOEXEC);
  REQUIRE(BackingFD >= 0);
  constexpr std::string_view Sentinel = "sentinel-file-must-not-be-truncated";
  REQUIRE(::write(BackingFD, Sentinel.data(), Sentinel.size()) == static_cast<ssize_t>(Sentinel.size()));
  REQUIRE(::lseek(BackingFD, 0, SEEK_SET) == 0);

  // Replace StaleFD at the kernel level without notifying FM (simulating FD-reuse race).
  REQUIRE(::dup2(BackingFD, StaleFD) == StaleFD);
  ::close(BackingFD);

  char Tmp[64] {};
  CHECK(!EmuFD.ProcMapsRead(StaleFD, Tmp, sizeof(Tmp)).has_value());
  CHECK(!EmuFD.HasActiveProcMaps());
  CHECK(X64Handler->GetX64DirectPassthroughTable()[FEX::HLE::x64::SYSCALL_x64_read] == FEX::HLE::Arm64::SYSCALL_Arm64_read);

  // Verify the unrelated writable file still has its exact untouched contents.
  const ssize_t ReadLen = ::pread64(StaleFD, Tmp, sizeof(Tmp), 0);
  REQUIRE(ReadLen == static_cast<ssize_t>(Sentinel.size()));
  CHECK(std::string_view(Tmp, static_cast<size_t>(ReadLen)) == Sentinel);
  ::close(StaleFD);
}

TEST_CASE("ProcMaps: filtered text without a read through FEX") {
  ProcMapsTestEnv Env;
  auto& FM = Env.Handler->FM;

  // The rest of this process can be above the guest's address space, and then the filtered text would be empty.
  constexpr size_t MapLen = 0x20000;
  void* Mapped = MapLowAnonymous(MapLen);
  REQUIRE(Mapped != MAP_FAILED);

  for (const auto& [Path, IsSmaps] : {std::pair {"/proc/self/maps", false}, std::pair {"/proc/self/smaps", true}}) {
    const int FD = static_cast<int>(FM.Open(Path, O_RDONLY | O_CLOEXEC, 0));
    REQUIRE(FD >= 0);

    // sendfile goes straight to the host.
    const int Out = ::memfd_create("out", MFD_CLOEXEC);
    REQUIRE(Out >= 0);
    size_t Size = 0;
    ssize_t Sent;
    while ((Sent = ::sendfile(Out, FD, nullptr, 1 << 20)) > 0) {
      Size += static_cast<size_t>(Sent);
    }
    REQUIRE(Sent == 0);
    REQUIRE(Size > 0);
    std::string Copy(Size, '\0');
    REQUIRE(::pread64(Out, Copy.data(), Size, 0) == static_cast<ssize_t>(Size));
    ::close(Out);

    const auto Scan = ScanMapsOutput(Copy, IsSmaps, reinterpret_cast<uint64_t>(Mapped));
    CHECK(Scan.FoundNeedle);
    CHECK(!Scan.FoundHostAddr);
    CHECK(!Scan.OrphanedDetail);
    REQUIRE(FM.Close(FD) == 0);
  }
  REQUIRE(::munmap(Mapped, MapLen) == 0);
}
