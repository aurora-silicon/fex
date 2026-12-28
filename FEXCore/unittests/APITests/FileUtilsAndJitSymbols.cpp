// SPDX-License-Identifier: MIT
#include "Common/JitSymbols.h"

#include <FEXCore/Utils/FileLoading.h>
#include <FEXCore/Utils/FileUtils.h>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <sched.h>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {
struct ScopedTempDir {
  std::filesystem::path Path;
  explicit ScopedTempDir(const char* Tag) {
    Path = std::filesystem::temp_directory_path() / ("fex-fileutils-" + std::string(Tag) + "-" + std::to_string(getpid()));
    std::error_code EC;
    std::filesystem::remove_all(Path, EC);
    std::filesystem::create_directories(Path);
  }
  ~ScopedTempDir() {
    std::error_code EC;
    std::filesystem::remove_all(Path, EC);
  }
};
} // namespace

TEST_CASE("FileUtils - WalkDirectory and RecursiveRemoveDirectory handle errors and symlinks safely") {
  ScopedTempDir Root("tree");
  const auto SubDir = Root.Path / "sub";
  const auto ExternalDir = Root.Path / "external";
  std::filesystem::create_directories(SubDir / "nested");
  std::filesystem::create_directories(ExternalDir);
  {
    std::ofstream(SubDir / "file.txt") << "hello";
    std::ofstream(SubDir / "nested" / "deep.txt") << "deep";
    std::ofstream(ExternalDir / "keep.txt") << "must-survive";
  }
  std::filesystem::create_directory_symlink(ExternalDir, SubDir / "link_to_external");

  std::vector<std::pair<std::string, bool>> Entries;
  FEXCore::FileUtils::WalkDirectory(
    SubDir.string(),
    [](std::string_view Name, bool IsDir, const void* UserData) {
      auto* Out = const_cast<std::vector<std::pair<std::string, bool>>*>(
        static_cast<const std::vector<std::pair<std::string, bool>>*>(UserData));
      Out->emplace_back(std::string(Name), IsDir);
    },
    &Entries);
  std::sort(Entries.begin(), Entries.end());

  REQUIRE(Entries.size() == 3);
  CHECK(Entries[0] == std::pair<std::string, bool> {"file.txt", false});
  CHECK(Entries[1] == std::pair<std::string, bool> {"link_to_external", false});
  CHECK(Entries[2] == std::pair<std::string, bool> {"nested", true});

  // Walking a regular file (ENOTDIR) or missing directory (ENOENT) must not invoke the callback or crash.
  bool Invoked = false;
  FEXCore::FileUtils::WalkDirectory(
    (SubDir / "file.txt").string(),
    [](std::string_view, bool, const void* UserData) { *const_cast<bool*>(static_cast<const bool*>(UserData)) = true; }, &Invoked);
  CHECK_FALSE(Invoked);

  // RecursiveRemoveDirectory must return false for a non-directory path (ENOTDIR) rather than continuing on fd == -1.
  CHECK_FALSE(FEXCore::FileUtils::RecursiveRemoveDirectory(fextl::string((SubDir / "file.txt").string())));
  CHECK(std::filesystem::exists(SubDir / "file.txt"));

  // Removing SubDir removes the symlink itself without descending into ExternalDir.
  CHECK(FEXCore::FileUtils::RecursiveRemoveDirectory(fextl::string(SubDir.string())));
  CHECK_FALSE(std::filesystem::exists(SubDir));
  CHECK(std::filesystem::exists(ExternalDir / "keep.txt"));

  // Removing a non-existent directory succeeds cleanly.
  CHECK(FEXCore::FileUtils::RecursiveRemoveDirectory(fextl::string(SubDir.string())));
}

TEST_CASE("FileUtils - root is told apart from the user that a folder belongs to") {
  using FEXCore::FileUtils::IsRootInFolderOfUser;
  ScopedTempDir Root("owner");
  const fextl::string Mine {Root.Path.string()};
  const uid_t SelfUid = geteuid();
  if (SelfUid == 0) {
    SKIP("needs a user other than root");
  }
  const auto IDs = "0 " + std::to_string(SelfUid) + " 1";
  CHECK_FALSE(IsRootInFolderOfUser(Mine));
  CHECK_FALSE(IsRootInFolderOfUser("/proc/missing/missing/"));

  // Check whether any existing non-root ancestor of Mine belongs to a different user (e.g. /tmp on a normal host, unlike /build in a Nix
  // sandbox where the top-level temporary directory is owned by the build user).
  bool MineHasOtherOwnerAncestor = false;
  for (fextl::string Path = Mine; !Path.empty();) {
    struct stat Stat {};
    if (stat(Path.c_str(), &Stat) == 0 && Stat.st_uid != SelfUid) {
      MineHasOtherOwnerAncestor = true;
      break;
    }
    const auto Separator = Path.rfind('/');
    Path.resize(Separator == fextl::string::npos ? 0 : Separator);
  }

  // In a user namespace, this user can be root, and the real root is somebody else. /proc always belongs to that one, while /proc/self
  // belongs to this user (uid 0 inside the namespace), giving a uid-0 directory under a foreign-owned ancestor regardless of $TMPDIR.
  std::filesystem::create_directory(Root.Path / "folder");
  enum ChildResult { Good, NoNamespace, WrongForOther, WrongSelfOwner, WrongInOther, WrongForTempDir, WrongForMine };
  const pid_t Child = fork();
  REQUIRE(Child >= 0);
  if (Child == 0) {
    const auto Write = [](const char* File, std::string_view Contents) {
      const int FD = open(File, O_WRONLY | O_CLOEXEC);
      return FD >= 0 && write(FD, Contents.data(), Contents.size()) == static_cast<ssize_t>(Contents.size());
    };
    if (unshare(CLONE_NEWUSER) != 0 || !Write("/proc/self/uid_map", IDs) || geteuid() != 0) {
      _exit(NoNamespace);
    }
    if (!IsRootInFolderOfUser("/proc") || !IsRootInFolderOfUser("/proc/missing/missing/")) {
      _exit(WrongForOther);
    }
    struct stat ProcStat {};
    struct stat SelfStat {};
    if (stat("/proc", &ProcStat) != 0 || ProcStat.st_uid == 0 || stat("/proc/self", &SelfStat) != 0 || SelfStat.st_uid != 0) {
      _exit(WrongSelfOwner);
    }
    if (!IsRootInFolderOfUser("/proc/self") || !IsRootInFolderOfUser("/proc/self/missing/missing/")) {
      _exit(WrongInOther);
    }
    if (MineHasOtherOwnerAncestor) {
      if (!IsRootInFolderOfUser(Mine) || !IsRootInFolderOfUser(Mine + "/missing/missing/")) {
        _exit(WrongForTempDir);
      }
    } else if (IsRootInFolderOfUser(Mine) || IsRootInFolderOfUser(Mine + "/missing/missing/")) {
      _exit(WrongForTempDir);
    }
    if (chroot(Mine.c_str()) != 0) {
      _exit(NoNamespace);
    }
    if (IsRootInFolderOfUser("/folder") || IsRootInFolderOfUser("/folder/missing/missing/")) {
      _exit(WrongForMine);
    }
    _exit(Good);
  }
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  REQUIRE(WIFEXITED(Status));
  if (WEXITSTATUS(Status) == NoNamespace) {
    SKIP("no user namespaces here");
  }
  CHECK(WEXITSTATUS(Status) == Good);
}

TEST_CASE("FileUtils - path info, write times and single removals don't follow links") {
  using namespace FEXCore::FileUtils;
  using PathType = PathInfo::PathType;
  ScopedTempDir Root("info");
  const auto String = [](const std::filesystem::path& Path) {
    return fextl::string(Path.string());
  };
  const auto Folder = Root.Path / "folder";
  const auto File = Folder / "file.txt";
  const auto FileLink = Root.Path / "file_link";
  const auto FolderLink = Root.Path / "folder_link";
  std::filesystem::create_directories(Folder);
  std::ofstream(File) << "hello";
  std::filesystem::create_symlink(File, FileLink);
  std::filesystem::create_directory_symlink(Folder, FolderLink);

  const auto TypeOf = [&](const std::filesystem::path& Path) {
    const auto Info = GetPathInfo(String(Path));
    REQUIRE(Info.has_value());
    return Info->Type;
  };
  CHECK(TypeOf(File) == PathType::Regular);
  CHECK(TypeOf(Folder) == PathType::Directory);
  CHECK(TypeOf(FileLink) == PathType::Other);
  CHECK(TypeOf(FolderLink) == PathType::Other);
  CHECK_FALSE(GetPathInfo(String(Root.Path / "missing")).has_value());
  CHECK(GetPathInfo(String(File))->Size == 5);
  CHECK(GetPathInfo(String(File))->BelongsToUser);
  CHECK(GetPathInfo("/proc/version")->BelongsToUser == (geteuid() == 0));

  const auto Now = std::filesystem::file_time_type::clock::now();
  std::filesystem::last_write_time(File, Now - std::chrono::hours {10});
  auto Age = GetPathInfo(String(File))->SecondsSinceWrite;
  CHECK(Age >= 10 * 3600 - 5);
  CHECK(Age <= 10 * 3600 + 300);
  // Through the link nothing changes
  CHECK(SetWriteTimeToNow(String(FileLink)));
  CHECK(GetPathInfo(String(File))->SecondsSinceWrite >= 10 * 3600 - 5);
  CHECK(SetWriteTimeToNow(String(File)));
  Age = GetPathInfo(String(File))->SecondsSinceWrite;
  CHECK(Age >= -5);
  CHECK(Age <= 300);
  std::filesystem::last_write_time(File, Now + std::chrono::hours {10});
  CHECK(GetPathInfo(String(File))->SecondsSinceWrite < 0);
  CHECK_FALSE(SetWriteTimeToNow(String(Root.Path / "missing")));

  CHECK_FALSE(RemoveEmptyDirectory(String(Folder)));
  CHECK_FALSE(RemoveEmptyDirectory(String(FolderLink)));
  CHECK_FALSE(RemoveFile(String(Folder)));
  CHECK(RemoveFile(String(FileLink)));
  CHECK(std::filesystem::exists(File));
  CHECK(RemoveFile(String(File)));
  CHECK(RemoveEmptyDirectory(String(Folder)));
  CHECK_FALSE(std::filesystem::exists(Folder));
}

TEST_CASE("JITSymbols - oversized entries, exact-fit entries, and time-threshold flushing") {
  const uint32_t FakePID = static_cast<uint32_t>(getpid()) + 500000U;
  const std::string MapPath = "/tmp/perf-" + std::to_string(FakePID) + ".map";
  std::error_code EC;
  std::filesystem::remove(MapPath, EC);

  {
    FEXCore::JITSymbols Syms;
    Syms.InitFile(FakePID);
    auto Buffer = FEXCore::JITSymbols::AllocateBuffer();
    REQUIRE(Buffer != nullptr);

    // 1. Oversized entry (> BUFFER_SIZE) must flush directly without recursing infinitely.
    const std::string OversizedName(FEXCore::JITSymbolBuffer::BUFFER_SIZE + 128, 'A');
    Syms.RegisterNamedRegion(Buffer.get(), reinterpret_cast<const void*>(0x1000), 0x40, OversizedName);

    // 2. Entry whose formatted size equals BUFFER_SIZE exactly must not trigger infinite recursion.
    const std::string Prefix = "0x2000 80 ";
    const size_t ExactNameLen = FEXCore::JITSymbolBuffer::BUFFER_SIZE - Prefix.size() - 1;
    const std::string ExactFitName(ExactNameLen, 'B');
    Syms.RegisterNamedRegion(Buffer.get(), reinterpret_cast<const void*>(0x2000), 0x80, ExactFitName);
    CHECK(Buffer->Offset == 0);

    // 3. Time-based flush: with LastWrite older than MAXIMUM_THRESHOLD, a small entry must flush immediately.
    Buffer->LastWrite = std::chrono::steady_clock::now() - std::chrono::milliseconds(500);
    Syms.RegisterNamedRegion(Buffer.get(), reinterpret_cast<const void*>(0x3000), 0x20, "timed_flush_entry");
    CHECK(Buffer->Offset == 0);

    // 4. Oversized entry with Name + Offset overload when buffer already has pending data.
    Buffer->LastWrite = std::chrono::steady_clock::now();
    Syms.RegisterNamedRegion(Buffer.get(), reinterpret_cast<const void*>(0x4000), 0x10, "buffered_prefix");
    CHECK(Buffer->Offset > 0);
    const std::string OversizedSym(FEXCore::JITSymbolBuffer::BUFFER_SIZE + 64, 'C');
    Syms.Register(Buffer.get(), reinterpret_cast<const void*>(0x5000), 0x30, OversizedSym, 0x10);
    CHECK(Buffer->Offset == 0);
  }

  fextl::string Contents;
  REQUIRE(FEXCore::FileLoading::LoadFile(Contents, fextl::string(MapPath)));
  CHECK(Contents.find(fextl::string(64, 'A')) != fextl::string::npos);
  CHECK(Contents.find(fextl::string(64, 'B')) != fextl::string::npos);
  CHECK(Contents.find("timed_flush_entry") != fextl::string::npos);
  CHECK(Contents.find("buffered_prefix") != fextl::string::npos);
  CHECK(Contents.find(fextl::string(64, 'C')) != fextl::string::npos);

  std::filesystem::remove(MapPath, EC);
}
