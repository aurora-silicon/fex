// SPDX-License-Identifier: MIT
#include "Logger.h"

#include <Common/Async.h>
#include <Common/FEXServerClient.h>
#include <FEXCore/Utils/FEXServerHelpers.h>

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <vector>

namespace Logging {
void ClientMsgHandler(int FD, FEXServerClient::Logging::PacketMsg* const Msg, const char* MsgStr);
}

namespace Logger {
static int LogClientQueuePipe[2] {-1, -1};
static std::thread LogThread;

static void HandleLogData(int Socket) {
  std::vector<uint8_t> Data(FEXCore::Utils::FEXServer::InitialLogReadBufferBytes);
  size_t CurrentRead {};
  while (true) {
    const ssize_t Read = read(Socket, &Data.at(CurrentRead), Data.size() - CurrentRead);
    if (Read > 0) {
      CurrentRead += static_cast<size_t>(Read);
      if (CurrentRead == Data.size()) {
        const size_t NextSize = FEXCore::Utils::FEXServer::NextLogReadBufferSize(Data.size());
        if (NextSize == 0) {
          break;
        }
        Data.resize(NextSize);
      } else {
        // No more to read
        break;
      }
    } else if (Read == 0) {
      // Socket closed
      return;
    } else {
      if (errno == EINTR) {
        continue;
      }
      if (errno == EWOULDBLOCK || errno == EAGAIN) {
        // no error
      } else {
        perror("read");
      }
      break;
    }
  }

  size_t CurrentOffset {};
  while (CurrentOffset + sizeof(FEXServerClient::Logging::PacketHeader) <= CurrentRead) {
    FEXServerClient::Logging::PacketHeader* Header = reinterpret_cast<FEXServerClient::Logging::PacketHeader*>(&Data[CurrentOffset]);
    if (Header->PacketType == FEXServerClient::Logging::PacketTypes::TYPE_MSG) {
      if (CurrentRead - CurrentOffset < sizeof(FEXServerClient::Logging::PacketMsg)) {
        break;
      }
      FEXServerClient::Logging::PacketMsg* Msg = reinterpret_cast<FEXServerClient::Logging::PacketMsg*>(&Data[CurrentOffset]);
      const size_t PayloadAvail = CurrentRead - CurrentOffset - sizeof(FEXServerClient::Logging::PacketMsg);
      if (Msg->MessageLength > PayloadAvail) {
        break;
      }
      const char* MsgText = reinterpret_cast<const char*>(&Data[CurrentOffset + sizeof(FEXServerClient::Logging::PacketMsg)]);
      const size_t BoundedLen = strnlen(MsgText, Msg->MessageLength);
      std::string SafeMsg(MsgText, BoundedLen);
      Logging::ClientMsgHandler(Socket, Msg, SafeMsg.c_str());

      CurrentOffset += sizeof(FEXServerClient::Logging::PacketMsg) + Msg->MessageLength;
    } else {
      CurrentOffset = CurrentRead;
    }
  }
}

static void LogThreadFunc() {
  fasio::poll_reactor Reactor;

  auto Pipe = fasio::posix_descriptor {Reactor, LogClientQueuePipe[0]};
  fextl::vector<fasio::posix_descriptor> Clients;

  // Wait for AppendLogFD to send file descriptors over LogClientQueuePipe.
  // When data becomes ready, we read the FD and register it to the reactor.
  Pipe.async_wait([&](fasio::error ec) {
    if (ec != fasio::error::success) {
      return fasio::post_callback::stop_reactor;
    }

    int ReceivedFD {-1};
    ssize_t BytesRead = read(Pipe.FD, &ReceivedFD, sizeof(ReceivedFD));
    if (BytesRead != static_cast<ssize_t>(sizeof(ReceivedFD)) || ReceivedFD < 0) {
      return fasio::post_callback::repeat;
    }

    // Register client and set up read callback
    Clients.emplace_back(Reactor, ReceivedFD);
    Clients.back().async_wait([&Clients, ReceivedFD](fasio::error ec) {
      if (ec != fasio::error::success) {
        if (auto It = std::find_if(Clients.begin(), Clients.end(), [=](auto& desc) { return desc.FD == ReceivedFD; }); It != Clients.end()) {
          std::iter_swap(It, std::prev(Clients.end()));
          Clients.pop_back();
        }
        return fasio::post_callback::drop;
      }

      HandleLogData(ReceivedFD);
      return fasio::post_callback::repeat;
    });

    return fasio::post_callback::repeat;
  });

  Reactor.run();
}

void StartLogThread() {
  if (pipe2(LogClientQueuePipe, O_CLOEXEC) != 0) {
    LogClientQueuePipe[0] = -1;
    LogClientQueuePipe[1] = -1;
    return;
  }

  LogThread = std::thread(LogThreadFunc);
}

void AppendLogFD(int FD) {
  if (LogClientQueuePipe[1] != -1) {
    write(LogClientQueuePipe[1], &FD, sizeof(FD));
  }
}

bool LogThreadRunning() {
  return LogThread.joinable();
}

void Shutdown() {
  if (LogClientQueuePipe[1] != -1) {
    close(LogClientQueuePipe[1]);
    LogClientQueuePipe[1] = -1;
  }

  if (LogThread.joinable()) {
    LogThread.join();
  }
  LogClientQueuePipe[0] = -1;
}
} // namespace Logger
