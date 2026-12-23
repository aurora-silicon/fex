// SPDX-License-Identifier: MIT
#include "SquashFS.h"

#include "Common/FEXServerClient.h"
#include "Common/FileFormatCheck.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Utils/FEXServerHelpers.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/fextl/string.h>
#include <FEXHeaderUtils/Syscalls.h>

#include <fcntl.h>
#include <filesystem>
#include <poll.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace SquashFS {

constexpr int USER_PERMS = S_IRWXU | S_IRWXG | S_IRWXO;
static int ServerRootFSLockFD {-1};
static int FuseMountPID {};
static fextl::string MountParent {};
static fextl::string MountFolder {};

static void ShutdownImagePID() {
  if (FEXCore::Utils::FEXServer::IsValidDaemonChildPID(FuseMountPID)) {
    FHU::Syscalls::tgkill(FuseMountPID, FuseMountPID, SIGINT);
    FuseMountPID = 0;
  }
}

static bool InitializeSquashFSPipe() {
  auto RootFSLockFile = FEXServerClient::GetServerRootFSLockFile();

  int Ret = open(RootFSLockFile.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_EXCL | O_CLOEXEC, USER_PERMS);
  ServerRootFSLockFD = Ret;
  if (Ret == -1 && errno == EEXIST) {
    // If the fifo exists then it might be a stale connection.
    // Check the lock status to see if another process is still alive.
    ServerRootFSLockFD = open(RootFSLockFile.c_str(), O_RDWR | O_CLOEXEC, USER_PERMS);
    if (ServerRootFSLockFD != -1) {
      // Now that we have opened the file, try to get a write lock.
      struct flock lk {
        .l_type = F_WRLCK,
        .l_whence = SEEK_SET,
        .l_start = 0,
        .l_len = 0,
      };
      Ret = fcntl(ServerRootFSLockFD, F_SETLK, &lk);

      if (Ret != -1) {
        // Write lock was gained, we can now continue onward.
      } else {
        // We couldn't get a write lock, this means that another process already owns a lock on the fifo
        close(ServerRootFSLockFD);
        ServerRootFSLockFD = -1;
        return false;
      }
    } else {
      // File couldn't get opened even though it existed?
      // Must have raced something here.
      return false;
    }
  } else if (Ret == -1) {
    // Unhandled error.
    LogMan::Msg::EFmt("[FEXServer] Unable to create FEXServer RootFS lock file at: {} {} {}", RootFSLockFile, errno, strerror(errno));
    return false;
  } else {
    // FIFO file was created. Try to get a write lock
    struct flock lk {
      .l_type = F_WRLCK,
      .l_whence = SEEK_SET,
      .l_start = 0,
      .l_len = 0,
    };
    Ret = fcntl(ServerRootFSLockFD, F_SETLK, &lk);

    if (Ret == -1) {
      // Couldn't get a write lock, something else must have got it
      close(ServerRootFSLockFD);
      ServerRootFSLockFD = -1;
      return false;
    }
  }

  return true;
}

static bool DowngradeRootFSPipeToReadLock() {
  struct flock lk {
    .l_type = F_RDLCK,
    .l_whence = SEEK_SET,
    .l_start = 0,
    .l_len = 0,
  };
  int Ret = fcntl(ServerRootFSLockFD, F_SETLK, &lk);

  if (Ret == -1) {
    // This shouldn't occur
    LogMan::Msg::EFmt("[FEXServer] Unable to downgrade a rootfs write lock to a read lock {} {}", errno, strerror(errno));
    close(ServerRootFSLockFD);
    ServerRootFSLockFD = -1;
    return false;
  }

  return true;
}

static bool MountRootFSImagePath(const fextl::string& SquashFS, bool EroFS) {
  pid_t ParentTID = ::getpid();
  const bool IsRoot = ::geteuid() == 0;
  MountParent.clear();

  if (IsRoot) {
    MountParent = fmt::format("{}/.FEXMount{}-XXXXXX", FEXServerClient::GetServerMountFolder(), ParentTID);
    if (mkdtemp(MountParent.data()) == nullptr) {
      LogMan::Msg::EFmt("[FEXServer] Couldn't create temporary mount parent: {}", MountParent);
      MountParent.clear();
      return false;
    }

    // mkdtemp creates MountParent with 0700 owned by root. Keeping the parent
    // owner-only preserves access isolation for private images (even under /tmp)
    // when the child mount uses allow_other for dropped-euid RootFSFD lookups.
    MountFolder = MountParent + "/rootfs";
    if (mkdir(MountFolder.c_str(), 0700) != 0) {
      LogMan::Msg::EFmt("[FEXServer] Couldn't create temporary mount name: {}", MountFolder);
      rmdir(MountParent.c_str());
      MountParent.clear();
      return false;
    }
  } else {
    MountFolder = fmt::format("{}/.FEXMount{}-XXXXXX", FEXServerClient::GetServerMountFolder(), ParentTID);
    char* MountFolderStr = MountFolder.data();

    // Make the temporary mount folder
    if (mkdtemp(MountFolderStr) == nullptr) {
      LogMan::Msg::EFmt("[FEXServer] Couldn't create temporary mount name: {}", MountFolder);
      return false;
    }

    // Change the permissions
    if (chmod(MountFolderStr, 0777) != 0) {
      LogMan::Msg::EFmt("[FEXServer] Couldn't change permissions on temporary mount: {}", MountFolder);
      rmdir(MountFolderStr);
      return false;
    }
  }

  // Create local FDs so our internal forks can communicate
  int fds[2] {-1, -1};
  if (pipe2(fds, O_CLOEXEC) != 0) {
    LogMan::Msg::EFmt("[FEXServer] Couldn't create squashfs status pipe: {} {}", errno, strerror(errno));
    rmdir(MountFolder.c_str());
    if (!MountParent.empty()) {
      rmdir(MountParent.c_str());
      MountParent.clear();
    }
    return false;
  }

  const pid_t pid = fork();
  if (pid < 0) {
    LogMan::Msg::EFmt("[FEXServer] Couldn't fork squashfs mount helper: {} {}", errno, strerror(errno));
    close(fds[0]);
    close(fds[1]);
    rmdir(MountFolder.c_str());
    if (!MountParent.empty()) {
      rmdir(MountParent.c_str());
      MountParent.clear();
    }
    return false;
  }

  if (pid == 0) {
    // Child
    close(fds[0]); // Close read side

    // erofsfuse prints its version to stdout, which may be the output of the x86 program that started FEXServer. Its errors go to stderr.
    dup2(open("/dev/null", O_WRONLY | O_CLOEXEC), STDOUT_FILENO);

    const char* argv[6];
    int argc = 0;
    argv[argc++] = EroFS ? "erofsfuse" : "squashfuse";
    if (IsRoot) {
      // FUSE restricts root mounts to uid 0 unless allow_other is set, so a
      // root guest that temporarily drops euid (e.g. via setresuid) gets
      // EACCES on RootFSFD lookups and falls through to host ARM64 libraries.
      // MountParent stays 0700 so unrelated UIDs cannot traverse the mount,
      // while default_permissions enforces POSIX modes inside the image.
      argv[argc++] = "-o";
      argv[argc++] = "allow_other,default_permissions";
    }
    argv[argc++] = SquashFS.c_str();
    argv[argc++] = MountFolder.c_str();
    argv[argc] = nullptr;

    // Try and execute {erofsfuse, squashfuse} to mount our rootfs
    if (execvpe(argv[0], (char* const*)argv, environ) == -1) {
      // Give a hopefully helpful error message for users
      // LogMan has no handler if FEXServer isn't in the foreground, so this goes to stderr.
      fprintf(stderr, "FEXServer: Couldn't run %s, which is needed to mount the RootFS image: %s\n", argv[0], strerror(errno));

      // Let the parent know that we couldn't execute for some reason
      uint64_t error {1};
      [[maybe_unused]] ssize_t Ignored = write(fds[1], &error, sizeof(error));

      // End the child without running parent atexit handlers or flushing parent stdio
      _exit(1);
    }
  } else {
    FuseMountPID = pid;
    close(fds[1]); // Close write side in parent to avoid FD leak
    // Parent
    // Wait for the child to exit
    // This will happen with execvpe of squashmount or exit on failure
    while (waitpid(pid, nullptr, 0) == -1 && errno == EINTR)
      ;

    // The mount is served by a process that the child has left in the background. Another process can get the child's PID from now on.
    FuseMountPID = 0;

    // Check the child pipe for messages
    pollfd PollFD;
    PollFD.fd = fds[0];
    PollFD.events = POLLIN;

    int Result {};
    do {
      Result = poll(&PollFD, 1, 0);
    } while (Result == -1 && errno == EINTR);

    if (Result == 1 && (PollFD.revents & POLLIN)) {
      // Child couldn't execvpe for whatever reason
      // Remove the mount path and leave Just in case it was created
      rmdir(MountFolder.c_str());
      if (!MountParent.empty()) {
        rmdir(MountParent.c_str());
        MountParent.clear();
      }

      // Close the pipe now
      close(fds[0]);

      LogMan::Msg::EFmt("[FEXServer] Couldn't mount squashfs\n");
      return false;
    }

    // Close the pipe now
    close(fds[0]);
  }

  // Write to the lock file where we are mounted
  write(ServerRootFSLockFD, MountFolder.c_str(), MountFolder.size());
  fdatasync(ServerRootFSLockFD);

  return true;
}

void UnmountRootFS() {
  FEX_CONFIG_OPT(LDPath, ROOTFS);
  if (!FEX::FormatCheck::IsSquashFS(LDPath()) && !FEX::FormatCheck::IsEroFS(LDPath())) {
    return;
  }

  SquashFS::ShutdownImagePID();

  // Handle final mount removal
  // fusermount for unmounting the mountpoint, then the {erfsfuse, squashfuse} will exit automatically
  const pid_t pid = fork();

  if (pid == 0) {
    const char* argv[5];
    argv[0] = "fusermount3";
    argv[1] = "-u";
    argv[2] = "-q";
    argv[3] = MountFolder.c_str();
    argv[4] = nullptr;

    if (execvp(argv[0], (char* const*)argv) == -1) {
      // Try again with `fusermount`
      argv[0] = "fusermount";
      if (execvp(argv[0], (char* const*)argv) == -1) {
        fprintf(stderr, "fusermount{3,} failed to execute. You may have an mount living at '%s' to clean up now\n", MountFolder.c_str());
        fprintf(stderr, "Try `%s %s %s %s`\n", argv[0], argv[1], argv[2], argv[3]);
        _exit(1);
      }
    }
  } else {
    if (FEXCore::Utils::FEXServer::IsValidDaemonChildPID(pid)) {
      // Wait for fusermount to leave
      while (waitpid(pid, nullptr, 0) == -1 && errno == EINTR)
        ;
    } else {
      LogMan::Msg::EFmt("[FEXServer] Couldn't fork fusermount helper: {} {}", errno, strerror(errno));
    }

    // Remove the mount path
    rmdir(MountFolder.c_str());
    if (!MountParent.empty()) {
      rmdir(MountParent.c_str());
      MountParent.clear();
    }

    // Remove the rootfs lock file
    auto RootFSLockFile = FEXServerClient::GetServerRootFSLockFile();
    unlink(RootFSLockFile.c_str());
  }
}

bool InitializeSquashFS() {
  FEX_CONFIG_OPT(LDPath, ROOTFS);

  MountFolder = LDPath();

  bool IsSquashFS {false};
  bool IsEroFS {false};

  // Check if the image is an EroFS
  IsEroFS = FEX::FormatCheck::IsEroFS(MountFolder);

  if (!IsEroFS) {
    // Check if the image is an SquashFS
    IsSquashFS = FEX::FormatCheck::IsSquashFS(MountFolder);
  }

  if (!IsSquashFS && !IsEroFS) {
    // If this isn't a rootfs image then we have nothing to do here
    return true;
  }

  if (!InitializeSquashFSPipe()) {
    LogMan::Msg::EFmt("[FEXServer] Couldn't initialize SquashFSPipe");
    return false;
  }

  // Setup rootfs here
  if (!MountRootFSImagePath(LDPath(), IsEroFS)) {
    LogMan::Msg::EFmt("[FEXServer] Couldn't mount squashfs path");
    return false;
  }

  if (!DowngradeRootFSPipeToReadLock()) {
    LogMan::Msg::EFmt("[FEXServer] Couldn't downgrade read lock");
    return false;
  }

  return true;
}

const fextl::string& GetMountFolder() {
  return MountFolder;
}
} // namespace SquashFS
