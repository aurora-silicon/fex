// SPDX-License-Identifier: MIT
#include "PortabilityInfo.h"
#include "Common/FEXServerClient.h"
#include <FEXCore/Utils/FDWaitHelpers.h>
#include <FEXCore/fextl/fmt.h>

#include <cstdio>
#include <sys/socket.h>
#include <errno.h>
#include <unistd.h>
#include <poll.h>

void MsgHandler(LogMan::DebugLevels Level, const char* Message) {
  const auto Style = fmt::text_style {};
  const auto Output = fextl::fmt::format("{} {}\n", fmt::styled(LogMan::DebugLevelStr(Level), Style), Message);
  write(STDERR_FILENO, Output.c_str(), Output.size());
  fsync(STDERR_FILENO);
}

void AssertHandler(const char* Message) {
  return MsgHandler(LogMan::ASSERT, Message);
}

void SignalPVToContinue(int* original_stdout) {
  // Tell pressure-vessel that the startup was a success.
  const auto ReadyMsg = "READY=1\n";
  write(*original_stdout, ReadyMsg, strlen(ReadyMsg));

  // pressure-vessel is waiting for EOF on STDOUT from this process to ensure it can run FEX processes.
  close(*original_stdout);
  *original_stdout = -1;
}

struct PipesType {
  int read_pipe {-1};
  int write_pipe {-1};
};

PipesType get_pipe() {
  int fds[2] {-1, -1};
  if (::pipe(fds) != 0) {
    return {};
  }
  return PipesType {.read_pipe = fds[0], .write_pipe = fds[1]};
}

int main(int argc, const char** argv, char** const envp) {
  LogMan::Throw::InstallHandler(AssertHandler);
  LogMan::Msg::InstallHandler(MsgHandler);

  const auto PortableInfo = FEX::ReadPortabilityInformation();
  FEX::Config::LoadConfig({}, envp, PortableInfo);

  // Reload the meta layer
  FEXCore::Config::ReloadMetaLayer();

  // Move the ready-indicator pipe from stdout to some other fd,
  // and mark it so the FEXServer won't inherit it. Otherwise the FEXServer
  // will hold it open, preventing pressure-vessel from detecting that
  // we are ready.
  int original_stdout = fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, /* minimum fd = */ 3);
  if (original_stdout < 0) {
    perror("F_DUPFD_CLOEXEC");
    return 126;
  }
  // Replace stdout with a copy of our original stderr.
  if (dup2(STDERR_FILENO, STDOUT_FILENO) != STDOUT_FILENO) {
    perror("dup2");
    return 126;
  }

  auto pipes = get_pipe();
  if (pipes.read_pipe < 0 || pipes.write_pipe < 0) {
    perror("pipe");
    return 126;
  }

  // Set the write side to close on exec.
  fcntl(pipes.write_pipe, F_SETFD, FD_CLOEXEC);

  // Give the read end of the pipe to FEXServer.
  auto ServerFD = FEXServerClient::StartServer(PortableInfo.InterpreterPath, pipes.read_pipe);

  if (ServerFD == -1) {
    perror("Couldn't start FEXServer");
    return 126;
  }

  // FEXServer is now running. Tell PV to continue.
  SignalPVToContinue(&original_stdout);

  // Don't need the read pipe anymore.
  close(pipes.read_pipe);
  pipes.read_pipe = -1;

  // Do a blocking read, discarding any written data and wait for EOF.
  FEXCore::Utils::WaitForFDEnd(STDIN_FILENO);

  // Terminate the write pipe to say we're shutting down.
  close(pipes.write_pipe);
  pipes.write_pipe = -1;

  // FEXServer counts this connection as a client and only exits once every
  // client has gone. Stop sending first, so it can drop us and shut down,
  // then wait for it to close the connection.
  shutdown(ServerFD, SHUT_WR);

  // Wait for the server to clean-up.
  FEXCore::Utils::WaitForFDEnd(ServerFD);
  close(ServerFD);
  ServerFD = -1;

  // Unlink the FEXServer socket files so they don't become stale.
  FEXServerClient::UnlinkServerSocketPath();
  return 0;
}
