// SPDX-License-Identifier: MIT
#include "Linux/Utils/ELFParser.h"
#include "Linux/Utils/XkbCompat.h"

#include <FEXCore/Utils/FaultSafeGuestRead.h>
#include <FEXCore/fextl/list.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <csignal>
#include <cstring>
#include <elf.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {
struct TempDir {
  std::filesystem::path Path;

  TempDir() {
    auto Base = std::filesystem::temp_directory_path() / "fex_xkb_compat_test_XXXXXX";
    std::string Pattern = Base.string();
    char* Created = ::mkdtemp(Pattern.data());
    REQUIRE(Created != nullptr);
    Path = Created;
  }

  ~TempDir() {
    std::error_code EC;
    std::filesystem::remove_all(Path, EC);
  }
};

struct SyntheticElfOpts {
  uint16_t ElfType {ET_DYN};
  uint64_t BaseVA {0x400000};
  uint64_t LoadOffset {0};
  bool IncludeDynamic {true};
  bool CorruptStrTab {false};
  bool UnterminatedStrings {false};
  bool OverflowLoadOffset {false};
  size_t RepeatNeededCount {0};
};

template<typename EhdrT, typename PhdrT, typename DynT>
std::filesystem::path WriteSyntheticDynamicElf(const std::filesystem::path& OutPath, uint8_t ElfClass, uint16_t Machine,
                                               const std::vector<std::string>& NeededLibs, const SyntheticElfOpts& Opts = {}) {
  std::string StrTab(1, '\0');
  std::vector<uint64_t> NeededOffsets;
  for (const auto& Lib : NeededLibs) {
    NeededOffsets.push_back(StrTab.size());
    StrTab.append(Lib);
    if (!Opts.UnterminatedStrings) {
      StrTab.push_back('\0');
    }
  }
  if (Opts.RepeatNeededCount > 0 && !NeededOffsets.empty()) {
    const uint64_t FirstOff = NeededOffsets.front();
    NeededOffsets.assign(Opts.RepeatNeededCount, FirstOff);
  }

  std::vector<DynT> DynEntries;
  const uint32_t PhNum = Opts.IncludeDynamic ? 2 : 1;
  const uint64_t PhOff = sizeof(EhdrT);
  const uint64_t StrTabOff = std::max<uint64_t>(Opts.LoadOffset, PhOff + sizeof(PhdrT) * PhNum);
  const uint64_t DynOff = (StrTabOff + StrTab.size() + 7) & ~uint64_t {7};

  if (Opts.IncludeDynamic) {
    DynT StrTabDyn {};
    StrTabDyn.d_tag = DT_STRTAB;
    StrTabDyn.d_un.d_ptr = Opts.CorruptStrTab ? (Opts.BaseVA + 0x900000) : (Opts.BaseVA + (StrTabOff - Opts.LoadOffset));
    DynEntries.push_back(StrTabDyn);

    DynT StrSzDyn {};
    StrSzDyn.d_tag = DT_STRSZ;
    StrSzDyn.d_un.d_val = Opts.CorruptStrTab ? 0x100000 : StrTab.size();
    DynEntries.push_back(StrSzDyn);

    for (uint64_t Off : NeededOffsets) {
      DynT NeededDyn {};
      NeededDyn.d_tag = DT_NEEDED;
      NeededDyn.d_un.d_val = Off;
      DynEntries.push_back(NeededDyn);
    }

    DynT NullDyn {};
    NullDyn.d_tag = DT_NULL;
    DynEntries.push_back(NullDyn);
  }

  const uint64_t FileSize = Opts.IncludeDynamic ? (DynOff + sizeof(DynT) * DynEntries.size()) : (StrTabOff + StrTab.size());
  std::vector<uint8_t> Buf(FileSize, 0);

  EhdrT Ehdr {};
  Ehdr.e_ident[EI_MAG0] = ELFMAG0;
  Ehdr.e_ident[EI_MAG1] = ELFMAG1;
  Ehdr.e_ident[EI_MAG2] = ELFMAG2;
  Ehdr.e_ident[EI_MAG3] = ELFMAG3;
  Ehdr.e_ident[EI_CLASS] = ElfClass;
  Ehdr.e_ident[EI_DATA] = ELFDATA2LSB;
  Ehdr.e_ident[EI_VERSION] = EV_CURRENT;
  Ehdr.e_type = Opts.ElfType;
  Ehdr.e_machine = Machine;
  Ehdr.e_version = EV_CURRENT;
  Ehdr.e_phoff = PhOff;
  Ehdr.e_ehsize = sizeof(EhdrT);
  Ehdr.e_phentsize = sizeof(PhdrT);
  Ehdr.e_phnum = PhNum;
  std::memcpy(Buf.data(), &Ehdr, sizeof(Ehdr));

  PhdrT LoadPhdr {};
  LoadPhdr.p_type = PT_LOAD;
  LoadPhdr.p_flags = PF_R;
  LoadPhdr.p_offset = Opts.OverflowLoadOffset ? static_cast<decltype(LoadPhdr.p_offset)>(~uint64_t {0} - 8) : Opts.LoadOffset;
  LoadPhdr.p_vaddr = Opts.BaseVA;
  LoadPhdr.p_paddr = Opts.BaseVA;
  LoadPhdr.p_filesz = FileSize - Opts.LoadOffset;
  LoadPhdr.p_memsz = FileSize - Opts.LoadOffset;
  LoadPhdr.p_align = 0x1000;
  std::memcpy(Buf.data() + PhOff, &LoadPhdr, sizeof(LoadPhdr));

  if (Opts.IncludeDynamic) {
    PhdrT DynPhdr {};
    DynPhdr.p_type = PT_DYNAMIC;
    DynPhdr.p_flags = PF_R;
    DynPhdr.p_offset = DynOff;
    DynPhdr.p_vaddr = Opts.BaseVA + (DynOff - Opts.LoadOffset);
    DynPhdr.p_paddr = Opts.BaseVA + (DynOff - Opts.LoadOffset);
    DynPhdr.p_filesz = sizeof(DynT) * DynEntries.size();
    DynPhdr.p_memsz = sizeof(DynT) * DynEntries.size();
    DynPhdr.p_align = 8;
    std::memcpy(Buf.data() + PhOff + sizeof(PhdrT), &DynPhdr, sizeof(DynPhdr));
    std::memcpy(Buf.data() + DynOff, DynEntries.data(), sizeof(DynT) * DynEntries.size());
  }

  std::memcpy(Buf.data() + StrTabOff, StrTab.data(), StrTab.size());

  std::ofstream Out(OutPath, std::ios::binary);
  Out.write(reinterpret_cast<const char*>(Buf.data()), static_cast<std::streamsize>(Buf.size()));
  REQUIRE(Out.good());
  return OutPath;
}

} // namespace

TEST_CASE("ELFParser::ForEachNeededLibrary handles ET_EXEC, PIE, non-zero p_offset, sanitizers, and malformed inputs", "[XkbCompat]") {
  TempDir Dir;

  {
    const auto Path = WriteSyntheticDynamicElf<Elf64_Ehdr, Elf64_Phdr, Elf64_Dyn>(
      Dir.Path / "x64_et_exec.elf", ELFCLASS64, EM_X86_64, {"libc.so.6", "libX11.so.6", "libdl.so.2"}, {.ElfType = ET_EXEC, .BaseVA = 0x400000});
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(fextl::string {Path.string()}));
    CHECK(FEX::XkbCompat::ShouldInjectForElf(Parser));
  }

  {
    const auto Path = WriteSyntheticDynamicElf<Elf32_Ehdr, Elf32_Phdr, Elf32_Dyn>(
      Dir.Path / "x32_zero_pie.elf", ELFCLASS32, EM_386, {"libX11.so.6", "libc.so.6"}, {.ElfType = ET_DYN, .BaseVA = 0});
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(fextl::string {Path.string()}));
    CHECK(FEX::XkbCompat::ShouldInjectForElf(Parser));
  }

  {
    const auto Path = WriteSyntheticDynamicElf<Elf64_Ehdr, Elf64_Phdr, Elf64_Dyn>(Dir.Path / "x64_nonzero_poff.elf", ELFCLASS64, EM_X86_64,
                                                                                  {"libglfw.so.3", "libc.so.6"},
                                                                                  {.ElfType = ET_DYN, .BaseVA = 0x1000, .LoadOffset = 0x400});
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(fextl::string {Path.string()}));
    CHECK(FEX::XkbCompat::ShouldInjectForElf(Parser));
  }

  {
    const auto Path = WriteSyntheticDynamicElf<Elf64_Ehdr, Elf64_Phdr, Elf64_Dyn>(Dir.Path / "x64_glfw_false_prefix.elf", ELFCLASS64,
                                                                                  EM_X86_64, {"libglfw.sofoo", "libglfw.so.", "libc.so.6"});
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(fextl::string {Path.string()}));
    CHECK_FALSE(FEX::XkbCompat::ShouldInjectForElf(Parser));
  }

  {
    const auto Path = WriteSyntheticDynamicElf<Elf64_Ehdr, Elf64_Phdr, Elf64_Dyn>(Dir.Path / "x64_asan_x11.elf", ELFCLASS64, EM_X86_64,
                                                                                  {"libasan.so.8", "libX11.so.6", "libc.so.6"});
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(fextl::string {Path.string()}));
    CHECK_FALSE(FEX::XkbCompat::ShouldInjectForElf(Parser));
  }

  {
    const auto Path = WriteSyntheticDynamicElf<Elf64_Ehdr, Elf64_Phdr, Elf64_Dyn>(Dir.Path / "x64_clang_rt_tsan.elf", ELFCLASS64, EM_X86_64,
                                                                                  {"libclang_rt.tsan-x86_64.so", "libX11.so.6"});
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(fextl::string {Path.string()}));
    CHECK_FALSE(FEX::XkbCompat::ShouldInjectForElf(Parser));
  }

  {
    const auto Path = WriteSyntheticDynamicElf<Elf64_Ehdr, Elf64_Phdr, Elf64_Dyn>(Dir.Path / "x64_static.elf", ELFCLASS64, EM_X86_64, {},
                                                                                  {.IncludeDynamic = false});
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(fextl::string {Path.string()}));
    CHECK_FALSE(FEX::XkbCompat::ShouldInjectForElf(Parser));
  }

  {
    const auto Path = WriteSyntheticDynamicElf<Elf64_Ehdr, Elf64_Phdr, Elf64_Dyn>(Dir.Path / "x64_corrupt.elf", ELFCLASS64, EM_X86_64,
                                                                                  {"libX11.so.6"}, {.CorruptStrTab = true});
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(fextl::string {Path.string()}));
    CHECK_FALSE(FEX::XkbCompat::ShouldInjectForElf(Parser));
  }

  {
    const auto Path = WriteSyntheticDynamicElf<Elf64_Ehdr, Elf64_Phdr, Elf64_Dyn>(Dir.Path / "x64_unterminated.elf", ELFCLASS64, EM_X86_64,
                                                                                  {"libX11.so.6"}, {.UnterminatedStrings = true});
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(fextl::string {Path.string()}));
    CHECK_FALSE(FEX::XkbCompat::ShouldInjectForElf(Parser));
  }

  {
    const auto Path = WriteSyntheticDynamicElf<Elf64_Ehdr, Elf64_Phdr, Elf64_Dyn>(Dir.Path / "x64_overflow.elf", ELFCLASS64, EM_X86_64,
                                                                                  {"libX11.so.6"}, {.OverflowLoadOffset = true});
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(fextl::string {Path.string()}));
    CHECK_FALSE(FEX::XkbCompat::ShouldInjectForElf(Parser));
  }

  {
    const auto Path = WriteSyntheticDynamicElf<Elf32_Ehdr, Elf32_Phdr, Elf32_Dyn>(Dir.Path / "x32_repeated_needed.elf", ELFCLASS32, EM_386,
                                                                                  {std::string(512, 'a')}, {.RepeatNeededCount = 20000});
    ELFParser Parser;
    REQUIRE(Parser.ReadElf(fextl::string {Path.string()}));
    size_t Visited = 0;
    Parser.ForEachNeededLibrary([&](std::string_view) {
      ++Visited;
      return false;
    });
    CHECK(Visited == 0);
  }
}

TEST_CASE("XkbCompat session detection matches only Xwayland sessions", "[XkbCompat]") {
  CHECK(FEX::XkbCompat::IsXwaylandSession({"DISPLAY=:0", "WAYLAND_DISPLAY=wayland-1"}));
  CHECK(FEX::XkbCompat::IsXwaylandSession({"DISPLAY=:0", "XDG_SESSION_TYPE=wayland"}));
  CHECK_FALSE(FEX::XkbCompat::IsXwaylandSession({"DISPLAY=:0"}));
  CHECK_FALSE(FEX::XkbCompat::IsXwaylandSession({"DISPLAY=:0", "XDG_SESSION_TYPE=x11"}));
  CHECK_FALSE(FEX::XkbCompat::IsXwaylandSession({"WAYLAND_DISPLAY=wayland-1"}));
  CHECK_FALSE(FEX::XkbCompat::IsXwaylandSession({"DISPLAY=", "WAYLAND_DISPLAY=wayland-1"}));
}

TEST_CASE("XkbCompat preload environment honors glibc last-wins, ordering, sanitizers, tabs, and exact overlay paths", "[XkbCompat]") {
  const std::string_view Shim64 = FEX::XkbCompat::GuestShimPath64;
  const std::string_view Shim32 = FEX::XkbCompat::GuestShimPath32;

  SECTION("Appends LD_PRELOAD when none exists") {
    fextl::vector<fextl::string> Envp {"DISPLAY=:0"};
    CHECK(FEX::XkbCompat::UpdateGuestPreloadEnv(Envp, Shim64));
    REQUIRE(Envp.size() == 2);
    CHECK(Envp[1] == fextl::string {"LD_PRELOAD="} + fextl::string {Shim64});
  }

  SECTION("Appends shim after existing preload so Steam overlay keeps first priority") {
    fextl::vector<fextl::string> Envp {"DISPLAY=:0", "LD_PRELOAD=/steam/gameoverlayrenderer.so"};
    CHECK(FEX::XkbCompat::UpdateGuestPreloadEnv(Envp, Shim64));
    REQUIRE(Envp.size() == 2);
    CHECK(Envp[1] == fextl::string {"LD_PRELOAD=/steam/gameoverlayrenderer.so:"} + fextl::string {Shim64});
  }

  SECTION("Honors glibc last-wins when duplicate LD_PRELOAD entries exist") {
    fextl::vector<fextl::string> Envp {"LD_PRELOAD=/first.so", "LD_PRELOAD=/second.so"};
    CHECK(FEX::XkbCompat::UpdateGuestPreloadEnv(Envp, Shim64));
    REQUIRE(Envp.size() == 1);
    CHECK(Envp[0] == fextl::string {"LD_PRELOAD=/second.so:"} + fextl::string {Shim64});
  }

  SECTION("Honors empty trailing LD_PRELOAD clearing earlier values") {
    fextl::vector<fextl::string> Envp {"LD_PRELOAD=/first.so", "LD_PRELOAD="};
    CHECK(FEX::XkbCompat::UpdateGuestPreloadEnv(Envp, Shim64));
    REQUIRE(Envp.size() == 1);
    CHECK(Envp[0] == fextl::string {"LD_PRELOAD="} + fextl::string {Shim64});
  }

  SECTION("Consolidates InjectLibSegFault and shim into one LD_PRELOAD entry") {
    fextl::vector<fextl::string> Envp {"LD_PRELOAD=/steam/overlay.so"};
    CHECK(FEX::XkbCompat::UpdateGuestPreloadEnv(Envp, Shim64, true));
    REQUIRE(Envp.size() == 1);
    CHECK(Envp[0] == fextl::string {"LD_PRELOAD=/steam/overlay.so:libSegFault.so:"} + fextl::string {Shim64});
  }

  SECTION("Skips shim injection when effective LD_PRELOAD loads a dynamic sanitizer") {
    fextl::vector<fextl::string> Envp {"LD_PRELOAD=/usr/lib/libasan.so.8:/other.so"};
    CHECK_FALSE(FEX::XkbCompat::UpdateGuestPreloadEnv(Envp, Shim64));
    REQUIRE(Envp.size() == 1);
    CHECK(Envp[0] == "LD_PRELOAD=/usr/lib/libasan.so.8:/other.so");
  }

  SECTION("Does not split on tab characters, matching glibc rtld.c") {
    fextl::vector<fextl::string> Envp {"LD_PRELOAD=/path\twith\ttabs.so"};
    CHECK(FEX::XkbCompat::UpdateGuestPreloadEnv(Envp, Shim64));
    REQUIRE(Envp.size() == 1);
    CHECK(Envp[0] == fextl::string {"LD_PRELOAD=/path\twith\ttabs.so:"} + fextl::string {Shim64});
  }

  SECTION("Replaces wrong-bitness shim while keeping user preloads") {
    fextl::vector<fextl::string> Envp {fextl::string {"LD_PRELOAD="} + fextl::string {Shim32} + " /steam/overlay.so"};
    CHECK(FEX::XkbCompat::UpdateGuestPreloadEnv(Envp, Shim64));
    REQUIRE(Envp.size() == 1);
    CHECK(Envp[0] == fextl::string {"LD_PRELOAD=/steam/overlay.so:"} + fextl::string {Shim64});
  }

  SECTION("Never strips unrelated user libraries with similar suffixes") {
    fextl::vector<fextl::string> Envp {"LD_PRELOAD=/home/user/GuestCompat/x86_64/libfex_xkb_compat.so"};
    CHECK_FALSE(FEX::XkbCompat::UpdateGuestPreloadEnv(Envp, {}));
    REQUIRE(Envp.size() == 1);
    CHECK(Envp[0] == "LD_PRELOAD=/home/user/GuestCompat/x86_64/libfex_xkb_compat.so");
  }

  SECTION("Removes LD_PRELOAD when shim is stripped and no user preload remains") {
    fextl::vector<fextl::string> Envp {"DISPLAY=:0", fextl::string {"LD_PRELOAD="} + fextl::string {Shim64}};
    CHECK_FALSE(FEX::XkbCompat::UpdateGuestPreloadEnv(Envp, {}));
    REQUIRE(Envp.size() == 1);
    CHECK(Envp[0] == "DISPLAY=:0");
  }
}

TEST_CASE("XkbCompat::FindHostShimPath resolves portable, global, container-prefix, and build-tree paths", "[XkbCompat]") {
  TempDir Dir;

  SECTION("Portable layout relative to ExecutableDir wins over global dir") {
    const auto BinDir = Dir.Path / "portable/usr/bin";
    const auto Shim64 = Dir.Path / "portable/usr/share/fex-emu/GuestCompat/x86_64/libfex_xkb_compat.so";
    std::filesystem::create_directories(BinDir);
    std::filesystem::create_directories(Shim64.parent_path());
    std::ofstream(Shim64) << "stub64";

    const std::string MissingGlobal = (Dir.Path / "missing-global").string();
    const std::string BinDirStr = BinDir.string();
    const auto Found = FEX::XkbCompat::FindHostShimPath(true, {.GlobalDataDir = MissingGlobal, .ExecutableDir = BinDirStr});
    REQUIRE(Found.has_value());
    CHECK(std::filesystem::equivalent(std::filesystem::path {std::string {*Found}}, Shim64));
  }

  SECTION("ContainerPrefix resolves non-portable global install under /run/host") {
    const auto ContainerRoot = Dir.Path / "run-host";
    const auto Shim32 = ContainerRoot / "opt/fex-test/share/fex-emu/GuestCompat/i386/libfex_xkb_compat.so";
    std::filesystem::create_directories(Shim32.parent_path());
    std::ofstream(Shim32) << "stub32";

    const std::string ContainerRootStr = ContainerRoot.string();
    const auto Found =
      FEX::XkbCompat::FindHostShimPath(false, {.GlobalDataDir = "/opt/fex-test/share/fex-emu/", .ContainerPrefix = ContainerRootStr});
    REQUIRE(Found.has_value());
    CHECK(std::filesystem::equivalent(std::filesystem::path {std::string {*Found}}, Shim32));
  }

  SECTION("Build-tree fallback under ExecutableDir works when installed paths are absent") {
    const auto BuildBin = Dir.Path / "build/Bin";
    const auto Shim64 = BuildBin / "GuestCompat/x86_64/libfex_xkb_compat.so";
    std::filesystem::create_directories(Shim64.parent_path());
    std::ofstream(Shim64) << "build64";

    const std::string MissingGlobal = (Dir.Path / "missing-global").string();
    const std::string BuildBinStr = BuildBin.string();
    const auto Found = FEX::XkbCompat::FindHostShimPath(true, {.GlobalDataDir = MissingGlobal, .ExecutableDir = BuildBinStr});
    REQUIRE(Found.has_value());
    CHECK(std::filesystem::equivalent(std::filesystem::path {std::string {*Found}}, Shim64));
  }

  SECTION("Portable mode does not fall back to system GlobalDataDir when portable shim is missing") {
    const auto GlobalDir = Dir.Path / "global";
    const auto GlobalShim = GlobalDir / "GuestCompat/x86_64/libfex_xkb_compat.so";
    std::filesystem::create_directories(GlobalShim.parent_path());
    std::ofstream(GlobalShim) << "global64";

    const auto PortableBin = Dir.Path / "empty-portable/usr/bin";
    std::filesystem::create_directories(PortableBin);
    const std::string GlobalDirStr = GlobalDir.string();
    const std::string PortableBinStr = PortableBin.string();
    CHECK_FALSE(
      FEX::XkbCompat::FindHostShimPath(true, {.GlobalDataDir = GlobalDirStr, .ExecutableDir = PortableBinStr, .IsPortable = true}).has_value());
    REQUIRE(
      FEX::XkbCompat::FindHostShimPath(true, {.GlobalDataDir = GlobalDirStr, .ExecutableDir = PortableBinStr, .IsPortable = false}).has_value());
  }

  SECTION("Ignores zero-byte files and missing paths") {
    const auto EmptyShim = Dir.Path / "empty/GuestCompat/x86_64/libfex_xkb_compat.so";
    std::filesystem::create_directories(EmptyShim.parent_path());
    std::ofstream Out(EmptyShim);
    Out.close();

    const std::string EmptyDir = (Dir.Path / "empty").string();
    const std::string MissingDir = (Dir.Path / "missing").string();
    CHECK_FALSE(FEX::XkbCompat::FindHostShimPath(true, {.GlobalDataDir = EmptyDir}).has_value());
    CHECK_FALSE(FEX::XkbCompat::FindHostShimPath(true, {.GlobalDataDir = MissingDir}).has_value());
  }
}

TEST_CASE("XkbCompat::PrepareGuestXkbShim enforces secure-exec, enabled, interpreter, and segfault gates", "[XkbCompat]") {
  TempDir Dir;
  const auto ElfPath =
    WriteSyntheticDynamicElf<Elf64_Ehdr, Elf64_Phdr, Elf64_Dyn>(Dir.Path / "x11_app.elf", ELFCLASS64, EM_X86_64, {"libX11.so.6", "libc.so.6"});
  ELFParser Parser;
  REQUIRE(Parser.ReadElf(fextl::string {ElfPath.string()}));

  const auto GlobalDir = Dir.Path / "global";
  const auto Shim64 = GlobalDir / "GuestCompat/x86_64/libfex_xkb_compat.so";
  std::filesystem::create_directories(Shim64.parent_path());
  std::ofstream(Shim64) << "stub64";
  const std::string GlobalDirStr = GlobalDir.string();
  const FEX::XkbCompat::HostShimLocation Host {.GlobalDataDir = GlobalDirStr};

  SECTION("Injects shim and consolidates libSegFault when all gates pass") {
    fextl::vector<fextl::string> Envp {"DISPLAY=:0", "WAYLAND_DISPLAY=wayland-1", "LD_PRELOAD=/steam/overlay.so"};
    const auto Mount = FEX::XkbCompat::PrepareGuestXkbShim(Parser, Envp,
                                                           {
                                                             .Enabled = true,
                                                             .IsSecureExecution = false,
                                                             .Is64Bit = true,
                                                             .HasInterpreter = true,
                                                             .AppendLibSegFault = true,
                                                             .Host = Host,
                                                           });
    REQUIRE(Mount.has_value());
    CHECK(Mount->GuestPath == FEX::XkbCompat::GuestShimPath64);
    CHECK(std::filesystem::equivalent(std::filesystem::path {std::string {Mount->HostPath}}, Shim64));
    CHECK(Envp.back() == fextl::string {"LD_PRELOAD=/steam/overlay.so:libSegFault.so:"} + fextl::string {FEX::XkbCompat::GuestShimPath64});
  }

  SECTION("Skips injection under secure execution, when disabled, or for static ELFs, while stripping stale shims") {
    auto CheckSkipped = [&](FEX::XkbCompat::PrepareOptions Opts) {
      fextl::vector<fextl::string> Envp {"DISPLAY=:0", "WAYLAND_DISPLAY=wayland-1",
                                         fextl::string {"LD_PRELOAD="} + fextl::string {FEX::XkbCompat::GuestShimPath64}};
      CHECK_FALSE(FEX::XkbCompat::PrepareGuestXkbShim(Parser, Envp, Opts).has_value());
      CHECK(Envp.size() == 2);
    };

    CheckSkipped({.Enabled = true, .IsSecureExecution = true, .Is64Bit = true, .HasInterpreter = true, .Host = Host});
    CheckSkipped({.Enabled = false, .IsSecureExecution = false, .Is64Bit = true, .HasInterpreter = true, .Host = Host});
    CheckSkipped({.Enabled = true, .IsSecureExecution = false, .Is64Bit = true, .HasInterpreter = false, .Host = Host});
  }
}

TEST_CASE("ReadGuestPreloadEntry handles normal entries, faults, page boundaries, and length bounds", "[XkbCompat]") {
  fextl::string Value;

  SECTION("Distinguishes LD_PRELOAD from other variables without reading past mismatch") {
    const char* Normal = "LD_PRELOAD=/a.so:/b.so";
    const auto Status = FEX::XkbCompat::ReadGuestPreloadEntry(Normal, 4096, Value, [](const uint8_t* P) -> int32_t { return *P; });
    CHECK(Status == FEX::XkbCompat::GuestEnvReadStatus::PreloadRead);
    CHECK(std::string_view {Value} == "/a.so:/b.so");

    const char* Other = "PATH=/usr/bin";
    size_t Reads = 0;
    const auto OtherStatus = FEX::XkbCompat::ReadGuestPreloadEntry(Other, 4096, Value, [&](const uint8_t* P) -> int32_t {
      ++Reads;
      return *P;
    });
    CHECK(OtherStatus == FEX::XkbCompat::GuestEnvReadStatus::NotPreload);
    CHECK(Reads == 1);
  }

  SECTION("Reports Fault on null or inaccessible bytes and TooLong on oversized values") {
    CHECK(FEX::XkbCompat::ReadGuestPreloadEntry(nullptr, 4096, Value, [](const uint8_t*) -> int32_t { return -1; }) ==
          FEX::XkbCompat::GuestEnvReadStatus::Fault);

    const char* Preload = "LD_PRELOAD=/abc.so";
    size_t FaultAt = 13;
    size_t Seen = 0;
    CHECK(FEX::XkbCompat::ReadGuestPreloadEntry(Preload, 4096, Value, [&](const uint8_t* P) -> int32_t {
            if (Seen++ == FaultAt) {
              return -1;
            }
            return *P;
          }) == FEX::XkbCompat::GuestEnvReadStatus::Fault);

    CHECK(FEX::XkbCompat::ReadGuestPreloadEntry(Preload, 3, Value, [](const uint8_t* P) -> int32_t { return *P; }) ==
          FEX::XkbCompat::GuestEnvReadStatus::TooLong);
  }

#if defined(ARCHITECTURE_arm64) && !defined(_WIN32)
  SECTION("Recovers cleanly across a PROT_NONE page boundary via FaultSafeGuestRead") {
    const size_t PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    void* Mem = ::mmap(nullptr, PageSize * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Mem != MAP_FAILED);
    REQUIRE(::mprotect(static_cast<uint8_t*>(Mem) + PageSize, PageSize, PROT_NONE) == 0);

    struct sigaction OldSegv {};
    struct sigaction Sa {};
    Sa.sa_flags = SA_SIGINFO;
    Sa.sa_sigaction = [](int, siginfo_t*, void* RawCtx) {
      auto* Uctx = static_cast<ucontext_t*>(RawCtx);
      uint64_t PC = Uctx->uc_mcontext.pc;
      uint64_t X0 = Uctx->uc_mcontext.regs[0];
      const uint64_t LR = Uctx->uc_mcontext.regs[30];
      if (FEXCore::FaultSafeGuestRead::TryHandleFault(PC, X0, LR)) {
        Uctx->uc_mcontext.pc = PC;
        Uctx->uc_mcontext.regs[0] = X0;
        return;
      }
      _exit(99);
    };
    REQUIRE(::sigaction(SIGSEGV, &Sa, &OldSegv) == 0);

    const std::string_view Partial = "LD_PRELOAD=ab";
    uint8_t* EdgePtr = static_cast<uint8_t*>(Mem) + PageSize - Partial.size();
    std::memcpy(EdgePtr, Partial.data(), Partial.size());

    const auto EdgeStatus =
      FEX::XkbCompat::ReadGuestPreloadEntry(reinterpret_cast<const char*>(EdgePtr), 4096, Value, FEXCore::FaultSafeGuestRead::ReadGuestByte);
    CHECK(EdgeStatus == FEX::XkbCompat::GuestEnvReadStatus::Fault);

    const auto BadStartStatus = FEX::XkbCompat::ReadGuestPreloadEntry(reinterpret_cast<const char*>(static_cast<uint8_t*>(Mem) + PageSize),
                                                                      4096, Value, FEXCore::FaultSafeGuestRead::ReadGuestByte);
    CHECK(BadStartStatus == FEX::XkbCompat::GuestEnvReadStatus::Fault);

    REQUIRE(::sigaction(SIGSEGV, &OldSegv, nullptr) == 0);
    REQUIRE(::munmap(Mem, PageSize * 2) == 0);
  }
#endif
}

TEST_CASE("SanitizeGuestExecveEnvp preserves glibc last-entry LD_PRELOAD semantics on execve", "[XkbCompat]") {
  const auto ReadHostByte = [](const uint8_t* P) -> int32_t {
    return *P;
  };
  const std::string Shim64 = "LD_PRELOAD=" + std::string {FEX::XkbCompat::GuestShimPath64};
  const std::string UserAndShim = "LD_PRELOAD=/earlier.so:" + std::string {FEX::XkbCompat::GuestShimPath64};

  SECTION("Omits a single shim-only LD_PRELOAD entry") {
    const char* Envp[] = {"FOO=1", Shim64.c_str(), nullptr};
    fextl::vector<const char*> OutArgs;
    fextl::list<fextl::string> Storage;
    REQUIRE(FEX::XkbCompat::SanitizeGuestExecveEnvp(Envp, 4096, OutArgs, Storage, ReadHostByte));
    REQUIRE(OutArgs.size() == 1);
    CHECK(std::string_view {OutArgs[0]} == "FOO=1");
  }

  SECTION("Preserves trailing empty LD_PRELOAD when stripping a final shim-only entry after an earlier LD_PRELOAD") {
    const char* Envp[] = {"LD_PRELOAD=/earlier.so", Shim64.c_str(), nullptr};
    fextl::vector<const char*> OutArgs;
    fextl::list<fextl::string> Storage;
    REQUIRE(FEX::XkbCompat::SanitizeGuestExecveEnvp(Envp, 4096, OutArgs, Storage, ReadHostByte));
    REQUIRE(OutArgs.size() == 2);
    CHECK(std::string_view {OutArgs[0]} == "LD_PRELOAD=/earlier.so");
    CHECK(std::string_view {OutArgs[1]} == "LD_PRELOAD=");
  }

  SECTION("Preserves trailing empty LD_PRELOAD after earlier user+shim or oversized LD_PRELOAD") {
    {
      const char* Envp[] = {UserAndShim.c_str(), Shim64.c_str(), nullptr};
      fextl::vector<const char*> OutArgs;
      fextl::list<fextl::string> Storage;
      REQUIRE(FEX::XkbCompat::SanitizeGuestExecveEnvp(Envp, 4096, OutArgs, Storage, ReadHostByte));
      REQUIRE(OutArgs.size() == 2);
      CHECK(std::string_view {OutArgs[0]} == "LD_PRELOAD=/earlier.so");
      CHECK(std::string_view {OutArgs[1]} == "LD_PRELOAD=");
    }
    {
      const std::string Oversized = "LD_PRELOAD=/" + std::string(160, 'a') + ".so";
      const char* Envp[] = {Oversized.c_str(), Shim64.c_str(), nullptr};
      fextl::vector<const char*> OutArgs;
      fextl::list<fextl::string> Storage;
      REQUIRE(FEX::XkbCompat::SanitizeGuestExecveEnvp(Envp, 128, OutArgs, Storage, ReadHostByte));
      REQUIRE(OutArgs.size() == 2);
      CHECK(std::string_view {OutArgs[0]} == Oversized);
      CHECK(std::string_view {OutArgs[1]} == "LD_PRELOAD=");
    }
  }

  SECTION("Omits leading shim-only entries while preserving later non-shim LD_PRELOAD") {
    const char* Envp[] = {Shim64.c_str(), "LD_PRELOAD=/later.so", nullptr};
    fextl::vector<const char*> OutArgs;
    fextl::list<fextl::string> Storage;
    REQUIRE(FEX::XkbCompat::SanitizeGuestExecveEnvp(Envp, 4096, OutArgs, Storage, ReadHostByte));
    REQUIRE(OutArgs.size() == 1);
    CHECK(std::string_view {OutArgs[0]} == "LD_PRELOAD=/later.so");
  }

  SECTION("Returns false on guest memory fault") {
    const char* Envp[] = {"LD_PRELOAD=/earlier.so", nullptr};
    fextl::vector<const char*> OutArgs;
    fextl::list<fextl::string> Storage;
    CHECK_FALSE(FEX::XkbCompat::SanitizeGuestExecveEnvp(Envp, 4096, OutArgs, Storage, [](const uint8_t*) -> int32_t { return -1; }));
  }
}
