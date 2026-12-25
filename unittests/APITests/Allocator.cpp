#include <catch2/catch_all.hpp>
#include <FEXCore/Utils/Allocator.h>

#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace {

using FEXCore::Allocator::MemoryRegion;

struct Fixture {
  Fixture() {
    fd = mkstemp(filename);
    if (fd == -1) {
      std::abort();
    }
  }

  ~Fixture() {
    close(fd);
    remove(filename);
  }

  fextl::vector<FEXCore::Allocator::MemoryRegion> CollectMemoryGaps(std::string_view Input, uintptr_t Begin, uintptr_t End) {
    // Reload input, or just create all possible inputs as file and then select the fd instead
    lseek(fd, 0, SEEK_SET);
    write(fd, Input.data(), Input.size());
    lseek(fd, 0, SEEK_SET);
    return FEXCore::Allocator::CollectMemoryGaps(Begin, End, fd);
  }

  char filename[64] = P_tmpdir "/alloctestXXXXXX";
  int fd;
};

MemoryRegion FromTo(uintptr_t Start, uintptr_t End) {
  return MemoryRegion {reinterpret_cast<void*>(Start), End - Start};
}

} // anonymous namespace

namespace FEXCore::Allocator {
bool operator==(const MemoryRegion& a, const MemoryRegion& b) {
  return a.Ptr == b.Ptr && a.Size == b.Size;
}

inline std::ostream& operator<<(std::ostream& os, MemoryRegion region) {
  os << std::hex << region.Ptr << "-" << reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(region.Ptr) + region.Size);
  return os;
}

inline std::ostream& operator<<(std::ostream& os, fextl::vector<MemoryRegion> regions) {
  os << "{";
  bool first = true;
  for (auto& region : regions) {
    if (!first) {
      os << ", ";
    }
    first = false;
    os << region;
  }
  os << "}";
  return os;
}
} // namespace FEXCore::Allocator

TEST_CASE_METHOD(Fixture, "Trivial") {
  // Single entry covering exactly 2 pages of memory
  const char SingletonMappings[] = "000000100000-000000102000 r--p 00000000 00:00 0                          placeholder\n";

  auto Begin = GENERATE(0, 0xff000, 0x100000, 0x101000, 0x102000);
  auto End = GENERATE(0xff000, 0x100000, 0x101000, 0x102000, 0x103000);
  if (Begin >= End) {
    return;
  }

  auto Mappings = CollectMemoryGaps(SingletonMappings, Begin, End);
  INFO("CollectMemoryGaps 0x" << std::hex << Begin << "-0x" << End);

  if (Begin < 0x100000 && End == 0x103000) {
    CHECK_THAT(Mappings, Catch::Matchers::Equals(fextl::vector<MemoryRegion> {FromTo(Begin, 0x100000), FromTo(0x102000, 0x103000)}));
  } else if (Begin < 0x100000 && End < 0x100000) {
    CHECK_THAT(Mappings, Catch::Matchers::Equals(fextl::vector<MemoryRegion> {FromTo(Begin, End)}));
  } else if (Begin < 0x100000 && End <= 0x102000) {
    CHECK_THAT(Mappings, Catch::Matchers::Equals(fextl::vector<MemoryRegion> {FromTo(Begin, 0x100000)}));
  } else if (End != 0x103000) {
    CHECK_THAT(Mappings, Catch::Matchers::Equals(fextl::vector<MemoryRegion> {}));
  } else {
    // Begin >= 0x100000 and End == 0x103000
    CHECK_THAT(Mappings, Catch::Matchers::Equals(fextl::vector<MemoryRegion> {FromTo(0x102000, End)}));
  }
}

TEST_CASE_METHOD(Fixture, "RealWorld") {
  const char RealWorldMappings[] = "aaaaaaaa0000-aaaaaadba000 r--p 00000000 00:00 0                          placeholder\n"
                                   "aaaaaadc9000-aaaaab77a000 r-xp 00000000 00:00 0                          placeholder\n"
                                   "aaaaab789000-aaaaab7b7000 r--p 00000000 00:00 0                          placeholder\n"
                                   "aaaaab7c6000-aaaaab894000 rw-p 00000000 00:00 0                          placeholder\n"
                                   "aaaaab894000-aaaaabcc9000 rw-p 00000000 00:00 0                          placeholder\n"
                                   "aaaaabcc9000-aaaaabcca000 ---p 00000000 00:00 0                          placeholder\n"
                                   "fffff6a00000-fffff7a00000 rw-p 00000000 00:00 0\n"
                                   "fffff7af0000-fffff7c78000 r-xp 00000000 00:00 0                          placeholder\n"
                                   "fffff7c78000-fffff7c87000 ---p 00000000 00:00 0                          placeholder\n"
                                   "fffff7c87000-fffff7c8b000 r--p 00000000 00:00 0                          placeholder\n"
                                   "fffff7c8b000-fffff7c8d000 rw-p 00000000 00:00 0                          placeholder\n"
                                   "fffff7c8d000-fffff7c99000 rw-p 00000000 00:00 0\n"
                                   "fffff7ca0000-fffff7cb4000 r-xp 00000000 00:00 0                          placeholder\n"
                                   "fffff7cb4000-fffff7cc3000 ---p 00000000 00:00 0                          placeholder\n"
                                   "fffff7cc3000-fffff7cc4000 r--p 00000000 00:00 0                          placeholder\n"
                                   "fffff7cc4000-fffff7cc5000 rw-p 00000000 00:00 0                          placeholder\n"
                                   "fffff7cd0000-fffff7d56000 r-xp 00000000 00:00 0                          placeholder\n"
                                   "fffff7d56000-fffff7d65000 ---p 00000000 00:00 0                          placeholder\n"
                                   "fffff7d65000-fffff7d66000 r--p 00000000 00:00 0                          placeholder\n"
                                   "fffff7d66000-fffff7d67000 rw-p 00000000 00:00 0                          placeholder\n"
                                   "fffff7d70000-fffff7f7a000 r-xp 00000000 00:00 0                          placeholder\n"
                                   "fffff7f7a000-fffff7f89000 ---p 00000000 00:00 0                          placeholder\n"
                                   "fffff7f89000-fffff7f94000 r--p 00000000 00:00 0                          placeholder\n"
                                   "fffff7f94000-fffff7f97000 rw-p 00000000 00:00 0                          placeholder\n"
                                   "fffff7f97000-fffff7f9a000 rw-p 00000000 00:00 0\n"
                                   "fffff7fc2000-fffff7fed000 r-xp 00000000 00:00 0                          placeholder\n"
                                   "fffff7fef000-fffff7ff9000 rw-p 00000000 00:00 0\n"
                                   "fffff7ff9000-fffff7ffb000 r--p 00000000 00:00 0                          placeholder\n"
                                   "fffff7ffb000-fffff7ffc000 r-xp 00000000 00:00 0                          placeholder\n"
                                   "fffff7ffc000-fffff7ffe000 r--p 00000000 00:00 0                          placeholder\n"
                                   "fffff7ffe000-fffff8000000 rw-p 00000000 00:00 0                          placeholder\n"
                                   "fffffffd2000-1000000000000 rw-p 00000000 00:00 0                         [stack]\n";

  using namespace Catch::Generators;
  uintptr_t Begin = GENERATE(take(30, random<uintptr_t>(0, 0xffffffffffffffff / 0x1000))) * 0x1000;
  uintptr_t End = GENERATE(take(30, random<uintptr_t>(0, 0xffffffffffffffff / 0x1000))) * 0x1000;
  if (Begin >= End) {
    return;
  }

  auto Mappings = CollectMemoryGaps(RealWorldMappings, Begin, End);
  INFO("CollectMemoryGaps 0x" << std::hex << Begin << "-0x" << End);

  fextl::vector<MemoryRegion> ref {
    FromTo(0x0, 0xaaaaaaaa0000),
    FromTo(0xaaaaaadba000, 0xaaaaaadc9000),
    FromTo(0xaaaaab77a000, 0xaaaaab789000),
    FromTo(0xaaaaab7b7000, 0xaaaaab7c6000),
    FromTo(0xaaaaabcca000, 0xfffff6a00000),
    FromTo(0xfffff7a00000, 0xfffff7af0000),
    FromTo(0xfffff7c99000, 0xfffff7ca0000),
    FromTo(0xfffff7cc5000, 0xfffff7cd0000),
    FromTo(0xfffff7d67000, 0xfffff7d70000),
    FromTo(0xfffff7f9a000, 0xfffff7fc2000),
    FromTo(0xfffff7fed000, 0xfffff7fef000),
    FromTo(0xfffff8000000, 0xfffffffd2000),
    FromTo(0x1000000000000, 0xffffffffffffffff),
  };

  for (auto it = ref.begin(); it != ref.end();) {
    if (reinterpret_cast<uintptr_t>(it->Ptr) + it->Size <= Begin) {
      it = ref.erase(it);
    } else if (reinterpret_cast<uintptr_t>(it->Ptr) >= End) {
      it = ref.erase(it);
    } else {
      ++it;
    }
  }

  if (!ref.empty()) {
    ref.front().Size -= std::max(Begin, reinterpret_cast<uintptr_t>(ref.front().Ptr)) - reinterpret_cast<uintptr_t>(ref.front().Ptr);
    ref.front().Ptr = std::max(reinterpret_cast<void*>(Begin), ref.front().Ptr);
    ref.back().Size = End - reinterpret_cast<uintptr_t>(ref.back().Ptr);
  }

  CHECK_THAT(Mappings, Catch::Matchers::Equals(ref));
}

TEST_CASE("MadviseDontNeedAlignment") {
  using FEXCore::Allocator::IsMadviseDontNeedRangeAligned;
  constexpr uintptr_t Aligned64K = 0x100000;

  // Reject null/zero ranges.
  CHECK_FALSE(IsMadviseDontNeedRangeAligned(nullptr, 0x10000));
  CHECK_FALSE(IsMadviseDontNeedRangeAligned(reinterpret_cast<const void*>(Aligned64K), 0));

  // Reject 4 KiB and 16 KiB sub-64 KiB ranges so MADV_DONTNEED cannot zero trailing bytes
  // in a 16 KiB or 64 KiB host page under Wine's 4 KiB page view.
  CHECK_FALSE(IsMadviseDontNeedRangeAligned(reinterpret_cast<const void*>(Aligned64K), 0x1000));
  CHECK_FALSE(IsMadviseDontNeedRangeAligned(reinterpret_cast<const void*>(Aligned64K), 0x4000));
  CHECK_FALSE(IsMadviseDontNeedRangeAligned(reinterpret_cast<const void*>(Aligned64K), 0x11000));
  CHECK_FALSE(IsMadviseDontNeedRangeAligned(reinterpret_cast<const void*>(Aligned64K + 0x1000), 0x1000));
  CHECK_FALSE(IsMadviseDontNeedRangeAligned(reinterpret_cast<const void*>(Aligned64K + 0x1000), 0x10000));
  CHECK_FALSE(IsMadviseDontNeedRangeAligned(reinterpret_cast<const void*>(Aligned64K + 0x4000), 0x10000));

  // Accept 64 KiB-aligned ranges (including the 4 MiB CallRetStack).
  CHECK(IsMadviseDontNeedRangeAligned(reinterpret_cast<const void*>(Aligned64K), 0x10000));
  CHECK(IsMadviseDontNeedRangeAligned(reinterpret_cast<const void*>(Aligned64K), 4ULL * 1024 * 1024));
}

TEST_CASE("DetermineHostVABits aligns probes to 4K, 16K, and 64K host pages") {
  static size_t ActivePageSize = 0;
  static size_t ActiveMaxVABits = 0;

  auto StrictKernelProbe = [](void* Addr, size_t Size) -> bool {
    const uintptr_t UAddr = reinterpret_cast<uintptr_t>(Addr);
    // Match Linux __get_unmapped_area() + MAP_FIXED_NOREPLACE rules:
    // address and length must be host-page-aligned and fit below TASK_SIZE.
    if ((UAddr & (ActivePageSize - 1)) != 0 || Size == 0 || (Size & (ActivePageSize - 1)) != 0) {
      return false;
    }
    const uintptr_t TaskSize = 1ULL << ActiveMaxVABits;
    return UAddr <= TaskSize - Size;
  };

  for (size_t PageSize : {4096ULL, 16384ULL, 65536ULL}) {
    for (size_t MaxVABits : {48ULL, 47ULL, 39ULL}) {
      ActivePageSize = PageSize;
      ActiveMaxVABits = MaxVABits;
      CHECK(FEXCore::Allocator::DetermineHostVABits(PageSize, StrictKernelProbe) == MaxVABits);
    }
  }

  CHECK(FEXCore::Allocator::GetHostVABits() >= 36);
}

TEST_CASE("CollectMemoryGaps handles short and mid-line reads across a pipe") {
  int PipeFDs[2];
  REQUIRE(pipe(PipeFDs) == 0);

  const std::string MapsData = "00100000-00102000 r--p 00000000 00:00 0 placeholder\n"
                               "00200000-00204000 r-xp 00000000 00:00 0 placeholder\n"
                               "00280000-00290000 rw-p 00000000 00:00 0 placeholder\n";

  std::thread Writer([&]() {
    // Deliver data in small chunks (much smaller than CollectMemoryGaps's 2048-byte buffer)
    // to force short POSIX read() returns, including mid-line splits.
    size_t Offset = 0;
    while (Offset < MapsData.size()) {
      const size_t Chunk = std::min<size_t>(17, MapsData.size() - Offset);
      const ssize_t Written = write(PipeFDs[1], MapsData.data() + Offset, Chunk);
      if (Written <= 0) {
        break;
      }
      Offset += static_cast<size_t>(Written);
      usleep(1000);
    }
    close(PipeFDs[1]);
  });

  auto Mappings = FEXCore::Allocator::CollectMemoryGaps(0x0, 0x300000, PipeFDs[0]);
  close(PipeFDs[0]);
  Writer.join();

  CHECK_THAT(Mappings, Catch::Matchers::Equals(fextl::vector<MemoryRegion> {
                         FromTo(0x0, 0x100000),
                         FromTo(0x102000, 0x200000),
                         FromTo(0x204000, 0x280000),
                         FromTo(0x290000, 0x300000),
                       }));
}

TEST_CASE("CollectMemoryGaps handles overlong lines without hanging") {
  int PipeFDs[2];
  REQUIRE(pipe(PipeFDs) == 0);

  // Two lines exceeding the 2048-byte internal buffer (up to Linux PATH_MAX),
  // including a final line without a trailing newline.
  const std::string MapsData = "00100000-00102000 r--p 00000000 00:00 0 /" + std::string(2500, 'a') + "\n" +
                               "00200000-00204000 r-xp 00000000 00:00 0 /" + std::string(4500, 'b') + "\n" +
                               "00280000-00290000 rw-p 00000000 00:00 0 /" + std::string(2600, 'c');

  // The reader has to run before the write. If the user has many pipes open, Linux gives new ones only 8 KiB or less, and MapsData doesn't fit.
  pid_t Pid = fork();
  REQUIRE(Pid >= 0);
  if (Pid == 0) {
    alarm(5);
    close(PipeFDs[1]);
    auto Mappings = FEXCore::Allocator::CollectMemoryGaps(0x0, 0x300000, PipeFDs[0]);
    const bool Ok = Mappings.size() == 4 && Mappings[0] == FromTo(0x0, 0x100000) && Mappings[1] == FromTo(0x102000, 0x200000) &&
                    Mappings[2] == FromTo(0x204000, 0x280000) && Mappings[3] == FromTo(0x290000, 0x300000);
    _exit(Ok ? 0 : 1);
  }
  close(PipeFDs[0]);

  CHECK(write(PipeFDs[1], MapsData.data(), MapsData.size()) == static_cast<ssize_t>(MapsData.size()));
  close(PipeFDs[1]);

  int Status = 0;
  REQUIRE(waitpid(Pid, &Status, 0) == Pid);
  CHECK(WIFEXITED(Status));
  CHECK(WEXITSTATUS(Status) == 0);
}

TEST_CASE("CollectMemoryGaps handles invalid fd and empty range safely") {
  auto InvalidFDRegions = FEXCore::Allocator::CollectMemoryGaps(0x1000, 0x3000, -1);
  CHECK_THAT(InvalidFDRegions, Catch::Matchers::Equals(fextl::vector<MemoryRegion> {FromTo(0x1000, 0x3000)}));

  auto EmptyRange = FEXCore::Allocator::CollectMemoryGaps(0x3000, 0x3000, -1);
  CHECK(EmptyRange.empty());
}
