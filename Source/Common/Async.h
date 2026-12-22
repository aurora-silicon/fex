// SPDX-License-Identifier: MIT
/**
 * Helper framework to enable asynchronous IO operations on file descriptor objects (networking, files).
 *
 * Strongly inspired by Boost.Asio.
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <fcntl.h>
#include <optional>
#include <poll.h>
#include <span>
#include <utility>
#include <vector>
#include <unistd.h>

#include <FEXCore/fextl/functional.h>
#include <FEXCore/fextl/map.h>
#include <FEXCore/fextl/vector.h>
#include <FEXCore/Utils/LogManager.h>

namespace fasio {

enum class error {
  success,
  timeout,      // User-specified timeout expired
  eof,          // Permanently reached end of data stream (e.g. because socket connection was closed by peer)
  invalid,      // Invalid input parameters
  generic_errno // Read errno for details
};

/**
 * This selects which action to trigger when returning from a reactor callback.
 * The default (drop) will drop the callback so that the caller can register
 * a new one.
 */
enum class post_callback {
  drop,         // Drop the callback
  repeat,       // Continue using the same callback
  stop_reactor, // Triggers exit from run()
};

/**
 * Core event loop for asynchronous code. Corresponds to asio::io_context,
 * specialized for multiplexing file descriptors via ppoll().
 *
 * A reactor tracks a set of file descriptors and calls user-provided callbacks
 * when they become ready. For example, the callback for a network socket will
 * be called when data is ready to be reveived on the socket.
 *
 */
struct poll_reactor {
private:
  std::vector<pollfd> PollFDs;
  std::optional<int> CurrentFD; // FD that is currently being processed
  bool Dispatching = false;
  bool CurrentFDCanceled = false;

  bool is_stopped = false;
  int AsyncStopReadFD = -1;
  std::atomic<int> AsyncStopWriteFD {-1};
  static_assert(std::atomic<int>::is_always_lock_free, "AsyncStopWriteFD must be lock-free for async-signal-safe stop_async()");

  // Maps FD to callback
  fextl::map<int, fextl::move_only_function<post_callback(error)>> callbacks;

  struct Event {
    pollfd FD;
    bool Erase = false;
    bool Insert = false;
  };
  std::vector<Event> QueuedEvents;

public:
  ~poll_reactor() {
    if (AsyncStopReadFD != -1) {
      ::close(AsyncStopReadFD);
      AsyncStopReadFD = -1;
    }
    const int WriteFD = AsyncStopWriteFD.exchange(-1, std::memory_order_acq_rel);
    if (WriteFD != -1) {
      ::close(WriteFD);
    }
  }

  // Adds an internal FD to wake up and exit the reactor when stop_async() is called from any thread or signal handler.
  bool enable_async_stop() {
    if (AsyncStopReadFD != -1) {
      return true;
    }
    int PipeFDs[2] = {-1, -1};
    if (::pipe2(PipeFDs, O_CLOEXEC) != 0) {
      return false;
    }
    AsyncStopReadFD = PipeFDs[0];
    PollFDs.push_back(pollfd {.fd = AsyncStopReadFD, .events = POLLHUP, .revents = 0});
    callbacks[AsyncStopReadFD] = [](error) {
      return post_callback::stop_reactor;
    };
    AsyncStopWriteFD.store(PipeFDs[1], std::memory_order_release);
    return true;
  }

  // Async-signal-safe, lock-free, and idempotent: safe to call repeatedly, concurrently, or before enable_async_stop().
  void stop_async() {
    const int WriteFD = AsyncStopWriteFD.exchange(-1, std::memory_order_acq_rel);
    if (WriteFD != -1) {
      // Wake up run() thread by closing this pipe endpoint
      ::close(WriteFD);
    }
  }

  void cleanup() {
    callbacks.clear();
  }

  [[nodiscard]]
  bool stopped() const {
    return is_stopped;
  }

  error run_one(std::optional<std::chrono::nanoseconds> Timeout = std::nullopt) {
    // Process events queued before entering wait loop
    update_fd_list();

    const bool HasTimeout = Timeout.has_value();
    const auto ClampedTimeout = HasTimeout ? std::max(*Timeout, std::chrono::nanoseconds {0}) : std::chrono::nanoseconds {0};
    const auto Deadline = HasTimeout ? (std::chrono::steady_clock::now() + ClampedTimeout) : std::chrono::steady_clock::time_point {};

    // ppoll may return EINTR, so recompute remaining monotonic timeout instead of resetting it.
    while (true) {
      timespec ts {};
      if (HasTimeout) {
        const auto Remaining = Deadline - std::chrono::steady_clock::now();
        if (Remaining <= std::chrono::nanoseconds {0}) {
          ts = timespec {0, 0};
        } else {
          ts = to_timespec(std::chrono::duration_cast<std::chrono::nanoseconds>(Remaining));
        }
      }

      int Result = ::ppoll(PollFDs.data(), PollFDs.size(), HasTimeout ? &ts : nullptr, nullptr);

      if (Result < 0) {
        if (errno == EINTR) {
          if (HasTimeout && std::chrono::steady_clock::now() >= Deadline) {
            return error::timeout;
          }
          continue;
        }
        return error::generic_errno;
      } else if (Result == 0) {
        return error::timeout;
      } else {
        // Walk the FDs and see if we got any results
        Dispatching = true;
        for (auto& ActiveFD : PollFDs) {
          if (ActiveFD.revents == 0) {
            continue;
          }
          if (Result-- == 0) {
            break;
          }

          if (ActiveFD.revents & POLLIN) {
            // NOTE: For sockets, this is triggered on close, too. Pipes only report POLLHUP, however.
            CurrentFD = ActiveFD.fd;
            CurrentFDCanceled = false;

            auto It = callbacks.find(ActiveFD.fd);
            if (It == callbacks.end() || !It->second) {
              ERROR_AND_DIE_FMT("Data available for reading on FD {} but no read callback registered", ActiveFD.fd);
            }
            auto Callback = std::move(It->second);
            callbacks.erase(It);
            auto Ret = Callback(error::success);
            if (CurrentFDCanceled) {
              ActiveFD.revents = 0;
            } else if (Ret == post_callback::repeat) {
              if (!callbacks.contains(ActiveFD.fd)) {
                callbacks[ActiveFD.fd] = std::move(Callback);
              }
            } else if (Ret == post_callback::drop) {
              // If no new callback was registered, drop the FD from the list and skip any remaining events
              if (!callbacks.contains(ActiveFD.fd)) {
                QueuedEvents.push_back(Event {.FD = {.fd = ActiveFD.fd}, .Erase = true});
                ActiveFD.revents = 0;
              }
            } else if (Ret == post_callback::stop_reactor) {
              is_stopped = true;
            }
            CurrentFD.reset();
          }
          if (ActiveFD.revents & (POLLHUP | POLLERR | POLLNVAL | POLLRDHUP)) {
            CurrentFD = ActiveFD.fd;
            CurrentFDCanceled = false;
            auto It = callbacks.find(ActiveFD.fd);
            if (It != callbacks.end()) {
              auto Callback = std::move(It->second);
              callbacks.erase(It);
              if (Callback) {
                is_stopped |= (Callback(error::eof) == post_callback::stop_reactor);
              }
            }
            // Error or hangup, erase the socket from our list unless a new handler was bound for this FD.
            if (!callbacks.contains(ActiveFD.fd)) {
              QueuedEvents.push_back(Event {.FD = {.fd = ActiveFD.fd}, .Erase = true});
            }
            CurrentFD.reset();
          }

          ActiveFD.revents = 0;
        }
        Dispatching = false;

        if (is_stopped) {
          cleanup();
          return error::success;
        }

        update_fd_list();
        return error::success;
      }
    }
  }

  error run(std::optional<std::chrono::nanoseconds> Timeout = std::nullopt) {
    while (true) {
      auto Result = run_one(Timeout);
      if (Result != error::success || is_stopped) {
        cleanup();
        return Result;
      }
    }
  }

  void bind_handler(pollfd FD, fextl::move_only_function<post_callback(error)> Callback) {
    [[maybe_unused]] auto Previous = std::exchange(callbacks[FD.fd], std::move(Callback));
    assert(!Previous && "May not queue multiple async operations");

    if (CurrentFD == FD.fd) {
      CurrentFDCanceled = false;
    }

    // Drop any pending queued events for this FD (e.g. a deferred erase from cancel() earlier
    // in the same dispatch cycle) so update_fd_list() does not erase the newly bound handler.
    bool HadQueuedErase = false;
    std::erase_if(QueuedEvents, [&](const Event& E) {
      if (E.FD.fd == FD.fd) {
        HadQueuedErase |= E.Erase;
        return true;
      }
      return false;
    });

    // Update events if the FD is already tracked (or refresh the slot in-place if it was
    // pending erase in this dispatch cycle); otherwise queue insertion.
    if (auto It = std::find_if(PollFDs.begin(), PollFDs.end(), [&](auto& Prev) { return FD.fd == Prev.fd; }); It != PollFDs.end()) {
      if (HadQueuedErase) {
        *It = FD;
      } else {
        It->events = FD.events;
      }
    } else if (CurrentFD != FD.fd) {
      QueuedEvents.push_back(Event {.FD = FD, .Insert = true});
    }
  }

  // Unregisters an FD and its callback from the reactor before closing the FD.
  // Safe to call both from inside a reactor callback and on the reactor thread between runs.
  void cancel(int FD) {
    if (FD < 0) {
      return;
    }

    callbacks.erase(FD);
    if (CurrentFD == FD) {
      CurrentFDCanceled = true;
    }

    std::erase_if(QueuedEvents, [FD](const Event& E) { return E.FD.fd == FD; });

    if (auto It = std::find_if(PollFDs.begin(), PollFDs.end(), [FD](const pollfd& P) { return P.fd == FD; }); It != PollFDs.end()) {
      if (Dispatching) {
        // Cannot mutate PollFDs while run_one() is iterating it; suppress any remaining
        // revents in the current ppoll() batch and defer removal to update_fd_list().
        It->revents = 0;
        QueuedEvents.push_back(Event {.FD = {.fd = FD}, .Erase = true});
      } else {
        std::iter_swap(It, std::prev(PollFDs.end()));
        PollFDs.pop_back();
      }
    }
  }

private:
  timespec to_timespec(std::chrono::nanoseconds Duration) {
    timespec Timespec {};
    auto Seconds = std::chrono::duration_cast<std::chrono::seconds>(Duration);
    Timespec.tv_sec = Seconds.count();
    Timespec.tv_nsec = std::chrono::duration_cast<std::chrono::nanoseconds>(Duration - Seconds).count();
    return Timespec;
  }

  void update_fd_list() {
    for (auto& Event : QueuedEvents) {
      if (Event.Erase) {
        if (auto It = std::find_if(PollFDs.begin(), PollFDs.end(), [&](auto& FD) { return FD.fd == Event.FD.fd; }); It != PollFDs.end()) {
          std::iter_swap(It, std::prev(PollFDs.end()));
          PollFDs.pop_back();
        }
        callbacks.erase(Event.FD.fd);
      }

      if (Event.Insert) {
        if (auto It = std::find_if(PollFDs.begin(), PollFDs.end(), [&](auto& FD) { return FD.fd == Event.FD.fd; }); It != PollFDs.end()) {
          *It = Event.FD;
        } else {
          PollFDs.push_back(Event.FD);
        }
      }
    }
    QueuedEvents.clear();
  }
};

/**
 * Corresponds to asio::mutable_buffer.
 */
struct mutable_buffer {
  std::span<std::byte> Data;
  mutable_buffer* Next = nullptr;

  // Optional FD to send/receive via ancillary buffer.
  // This may only be used with non-empty data, and there may only be up to one FD per buffer chain
  std::optional<int*> FD;

  size_t size() const {
    size_t Ret = 0;
    const mutable_buffer* Current = this;
    do {
      Ret += Current->Data.size_bytes();
      Current = Current->Next;
    } while (Current);

    if (Ret == 0) {
      assert(!FD);
    }
    return Ret;
  }

  int consume_fd() {
    assert(FD);
    return **std::exchange(FD, std::nullopt);
  }

  mutable_buffer& operator+=(size_t NumBytes) {
    mutable_buffer* Current = this;
    while (Current->Next && NumBytes >= Current->Data.size_bytes()) {
      NumBytes -= Current->Data.size_bytes();
      Current = Current->Next;
      assert(Current->FD == std::nullopt);
    }
    auto SavedFD = std::exchange(this->FD, std::nullopt);
    *this = *Current;
    Data = Data.subspan(std::min(Data.size_bytes(), NumBytes));
    this->FD = SavedFD;
    return *this;
  }

  size_t count_chunks() const {
    size_t Ret = 1;
    const mutable_buffer* Current = this;
    while (Current->Next) {
      Current = Current->Next;
      ++Ret;
    }
    return Ret;
  }
};

inline mutable_buffer Chained(std::span<mutable_buffer> Buffers) {
  for (size_t i = 0; i + 1 < Buffers.size(); ++i) {
    Buffers[i].Next = &Buffers[i + 1];
  }
  return Buffers[0];
}

/**
 * Corresponds to asio::dynamic_vector_buffer.
 */
struct dynamic_vector_buffer {
  fextl::vector<std::byte>& Data;

  // Maximum number of bytes to grow to
  size_t max_size = Data.capacity();
};

/**
 * Asynchronously reads data from the given stream until MatchPredicate reports a match. The read
 * is queued to the stream's reactor and will progress whenever data is available.
 *
 * MatchPredicate must have the signature pair<Iter, bool>(Iter, Iter):
 * - The input iterators provide the range of new data bytes
 * - The returned boolean indicates if a match was found
 * - The returned iterator is the match location or the location at which to continue testing after the next read
 *
 * The read data will be appended to Buffers. Data past the match returned from the last read data will also be included.
 *
 * Corresponds to asio::async_read_until.
 */
template<typename AsyncReadStream, typename MatchPredicate, typename OnComplete>
requires std::is_invocable_r_v<void, OnComplete, error, size_t>
void async_read_until(AsyncReadStream& Stream, dynamic_vector_buffer Buffers, MatchPredicate Predicate, OnComplete UserCallback) {
  struct Callback {
    size_t BeginPos;
    size_t EndPos;
    AsyncReadStream& Stream;
    dynamic_vector_buffer Buffers;
    MatchPredicate Predicate;
    OnComplete UserCallback;

    void operator()(error Err, size_t BytesRead, std::optional<int> FD) {
      if (Err != error::success) {
        UserCallback(Err, 0);
        return;
      }

      // Start with the predicate check to avoid fetching data unnecessarily
      EndPos += BytesRead;
      if (EndPos != BeginPos) {
        auto Begin = Buffers.Data.begin() + BeginPos;
        auto End = Buffers.Data.begin() + EndPos;
        auto [It, Found] = Predicate(Begin, End);
        BeginPos = It - Buffers.Data.begin();
        if (Found) {
          Buffers.Data.resize(EndPos); // Shrink down to size of data actually received
          UserCallback(error::success, BeginPos);
          return;
        }
      }

      if (EndPos >= Buffers.max_size) {
        UserCallback(error::invalid, 0);
        return;
      }

      // Fill the remaining capacity (or at least 512 bytes), clamped to max_size.
      const size_t RemainingMax = Buffers.max_size - EndPos;
      const size_t RemainingCap = Buffers.Data.capacity() > EndPos ? (Buffers.Data.capacity() - EndPos) : 0;
      const size_t BytesToRead = std::min(RemainingMax, std::max<size_t>(RemainingCap, 512));

      Buffers.Data.resize(EndPos + BytesToRead);

      // Queue data read into the newly reserved tail rather than overwriting [0, EndPos).
      // On completion, Reader will check if enough data was received and will queue more reads if needed.
      Stream.async_read_some(mutable_buffer {std::span {Buffers.Data}.subspan(EndPos, BytesToRead)}, *this);
    }
  };

  // Check existing data for a predicate match, then initiate async reading if necessary
  Callback {0, Buffers.Data.size(), Stream, Buffers, std::move(Predicate), std::move(UserCallback)}(error::success, 0, std::nullopt);
}

using read_callback = fextl::move_only_function<void(error, size_t, std::optional<int>)>;

/**
 * Synchronously reads fixed-length data from the given Stream.
 *
 * The length is inferred from the size of the output buffer(s).
 *
 * Corresponds to asio::read.
 */
template<typename AsyncReadStream>
std::size_t read(AsyncReadStream& Stream, mutable_buffer Buffers, error& ec) {
  size_t TotalBytesRead = 0;
  while (Buffers.size() != 0 || Buffers.FD) {
    auto BytesRead = Stream.read_some(Buffers, ec);
    TotalBytesRead += BytesRead;
    if (ec != error::success) {
      return TotalBytesRead;
    }
    if (Buffers.FD) {
      if (**Buffers.FD == -1) {
        ec = error::invalid;
        return TotalBytesRead;
      }
      (void)Buffers.consume_fd();
    }
    Buffers += BytesRead;
  }
  ec = error::success;
  return TotalBytesRead;
}

/**
 * Synchronously writes fixed-length data to the given Stream.
 *
 * The length is inferred from the size of the input buffer(s).
 *
 * Corresponds to asio::write.
 */
template<typename AsyncReadStream>
std::size_t write(AsyncReadStream& Stream, mutable_buffer Buffers, error& ec) {
  size_t TotalBytesWritten = 0;
  while (Buffers.size() != 0 || Buffers.FD) {
    auto BytesWritten = Stream.write_some(Buffers, ec);
    TotalBytesWritten += BytesWritten;
    if (ec != error::success) {
      return TotalBytesWritten;
    }
    if (Buffers.FD) {
      (void)Buffers.consume_fd();
    }
    Buffers += BytesWritten;
  }
  ec = error::success;
  return TotalBytesWritten;
}

/**
 * Owning RAII wrapper around a file descriptor.
 *
 * Corresponds to asio::posix::descriptor.
 */
struct posix_descriptor {
  poll_reactor* Reactor = nullptr;
  int FD = -1;

  posix_descriptor(poll_reactor& Reactor, int FD)
    : Reactor(&Reactor)
    , FD(FD) {}

  posix_descriptor(posix_descriptor&& Other)
    : Reactor(Other.Reactor)
    , FD(std::exchange(Other.FD, -1)) {}

  posix_descriptor& operator=(posix_descriptor&& Other) {
    if (&Other == this) {
      return *this;
    }
    if (FD != -1) {
      ::close(FD);
    }
    Reactor = Other.Reactor;
    FD = std::exchange(Other.FD, -1);
    return *this;
  }

  ~posix_descriptor() {
    if (FD != -1) {
      ::close(FD);
    }
  }

  /**
   * Wait until there is data available to read on this object, then execute the given callback
   */
  template<typename Fn>
  requires std::is_invocable_r_v<post_callback, Fn, error>
  void async_wait(Fn Callback) {
    Reactor->bind_handler(
      pollfd {
        .fd = FD,
        .events = POLLIN,
        .revents = 0,
      },
      std::move(Callback));
  }
};

} // namespace fasio
