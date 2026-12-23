#include <cerrno>
#include <compare>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <elf.h>
#include <fstream>
#include <iterator>
#include <link.h>
#include <map>
#include <sched.h>
#include <stdio.h>
#include <string>
#include <string_view>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>
#include <unwind.h>
#include <utility>

#include <catch2/catch_test_macros.hpp>

using time_type = int (*)(time_t* tloc);
time_type time_vdso = (time_type)::time;

using gettimeofday_type = int (*)(struct timeval* tv, struct timezone* tz);
gettimeofday_type gettimeofday_vdso = (gettimeofday_type)::gettimeofday;

using gettime_type = int (*)(clockid_t, struct timespec*);
gettime_type gettime_vdso = (gettime_type)::clock_gettime;

using getres_type = int (*)(clockid_t, struct timespec*);
getres_type getres_vdso = (getres_type)::clock_getres;

using getcpu_type = int (*)(uint32_t* cpu, uint32_t* node);
getcpu_type getcpu_vdso = (getcpu_type)::getcpu;

#if __SIZEOF_POINTER__ == 4
struct timespec64 {
  int64_t tv_sec;
  int64_t tv_nsec;
};

using gettime64_type = int (*)(clockid_t, struct timespec64*);
gettime64_type gettime64_vdso = nullptr;

using getres64_type = int (*)(clockid_t, struct timespec64*);
#endif

class VDSOParser {
#if __SIZEOF_POINTER__ == 8
  using ELFHeader = Elf64_Ehdr;
  using ELFSectionHeader = Elf64_Shdr;
  using ELFSymbol = Elf64_Sym;
#else
  using ELFHeader = Elf32_Ehdr;
  using ELFSectionHeader = Elf32_Shdr;
  using ELFSymbol = Elf32_Sym;

#endif
public:
  VDSOParser(uint8_t* Ptr) {
    ELFHeader* Header = (ELFHeader*)Ptr;
    uint64_t SectionHeaderOffset = Header->e_shoff;
    uint16_t SectionHeaderCount = Header->e_shnum;
    ELFSectionHeader* SHdrs = (ELFSectionHeader*)(&Ptr[SectionHeaderOffset]);

    const ELFSectionHeader* DynamicSymHeader {nullptr};
    const ELFSectionHeader* DynamicStringHeader {nullptr};
    for (size_t i = 0; i < SectionHeaderCount; ++i) {
      if (SHdrs[i].sh_type == SHT_STRTAB && SHdrs[i].sh_addr) {
        DynamicStringHeader = &SHdrs[i];
      }
      if (SHdrs[i].sh_type == SHT_DYNSYM) {
        DynamicSymHeader = &SHdrs[i];
      }
    }

    size_t NumDynSymSymbols = DynamicSymHeader->sh_size / DynamicSymHeader->sh_entsize;
    const char* DynStrTab = reinterpret_cast<const char*>(&Ptr[DynamicStringHeader->sh_offset]);

    for (size_t i = 0; i < NumDynSymSymbols; ++i) {
      uint64_t offset = DynamicSymHeader->sh_offset + i * DynamicSymHeader->sh_entsize;
      const ELFSymbol* Symbol = reinterpret_cast<const ELFSymbol*>(&Ptr[offset]);

      const char* Name = &DynStrTab[Symbol->st_name];
      if (Symbol->st_info != 0) {
        uint8_t* SymbolPtr = Symbol->st_value + Ptr;
        VDSOSymbols[Name] = SymbolPtr;
        printf("Found VDSO symbol '%s' at %p\n", Name, SymbolPtr);
      }
    }
  }

  uint8_t* GetVDSOSymbol(const char* String) {
    auto it = VDSOSymbols.find(String);
    if (it != VDSOSymbols.end()) {
      return it->second;
    }

    return nullptr;
  }

  std::map<std::string, uint8_t*> VDSOSymbols;
};

static void LoadVDSO() {
  uint64_t Begin = ::getauxval(AT_SYSINFO_EHDR);
  if (!Begin) {
    printf("No VDSO\n");
    return;
  }

  VDSOParser VDSO((uint8_t*)Begin);
  auto it = VDSO.GetVDSOSymbol("__vdso_time");
  if (it) {
    time_vdso = reinterpret_cast<time_type>(it);
  }

  it = VDSO.GetVDSOSymbol("__vdso_gettimeofday");
  if (it) {
    gettimeofday_vdso = reinterpret_cast<gettimeofday_type>(it);
  }

  it = VDSO.GetVDSOSymbol("__vdso_clock_gettime");
  if (it) {
    gettime_vdso = reinterpret_cast<gettime_type>(it);
  }

  it = VDSO.GetVDSOSymbol("__vdso_clock_getres");
  if (it) {
    getres_vdso = reinterpret_cast<getres_type>(it);
  }

  it = VDSO.GetVDSOSymbol("__vdso_getcpu");
  if (it) {
    getcpu_vdso = reinterpret_cast<getcpu_type>(it);
  }

#if __SIZEOF_POINTER__ == 4
  it = VDSO.GetVDSOSymbol("__vdso_clock_gettime64");
  if (it) {
    gettime64_vdso = reinterpret_cast<gettime64_type>(it);
  }
#endif
}


TEST_CASE("VDSO") {
  LoadVDSO();
  REQUIRE(time_vdso != 0);
  REQUIRE(gettimeofday_vdso != 0);
  REQUIRE(gettime_vdso != 0);
  REQUIRE(getres_vdso != 0);
  REQUIRE(getcpu_vdso != 0);

  // There are few strict guarantees on the return values of these functions,
  // so instead we make some educated guesses to check for valid outputs below

  time_t tloc {};
  {
    int result = time_vdso(&tloc);
    printf("time\n");
    CHECK(result != -1);
    printf("\tResult: %d\n", result);
    printf("\tTime_t: 0x%lx\n", tloc);
    CHECK(tloc > 946684800); // Ensure it's later than year 2000
  }

  {
    timeval tv {};
    int result = gettimeofday_vdso(&tv, nullptr);
    printf("gettimeofday\n");
    CHECK(result == 0);
    printf("\tTime: 0x%lx 0x%lx\n", tv.tv_sec, tv.tv_usec);
    // Ensure gettimeofday and time results are consistent
    CHECK(tv.tv_sec >= tloc);
    CHECK(tv.tv_sec <= tloc + 1);
  }

  {
    timespec ts {};
    int result = gettime_vdso(CLOCK_MONOTONIC, &ts);
    printf("clock_gettime\n");
    CHECK(result == 0);
    printf("\tTime: 0x%lx 0x%lx\n", ts.tv_sec, ts.tv_nsec);
  }

  {
    timespec ts {};
    int result = getres_vdso(CLOCK_MONOTONIC, &ts);
    printf("clock_getres\n");
    CHECK(result == 0);
    printf("\tTime: 0x%lx 0x%lx\n", ts.tv_sec, ts.tv_nsec);
    CHECK(ts.tv_sec == 0);
    CHECK(ts.tv_nsec > 0);
  }

  {
    uint32_t cpu, node;
    int result = getcpu_vdso(&cpu, &node);
    printf("getcpu\n");
    CHECK(result == 0);
    printf("\tCPU: 0x%x\n", cpu);
    printf("\tNode: 0x%x\n", node);
  }

#if __SIZEOF_POINTER__ == 4
  if (gettime64_vdso) {
    timespec64 ts {};
    int result = gettime64_vdso(CLOCK_MONOTONIC, &ts);
    printf("clock_gettime64\n");
    CHECK(result == 0);
    printf("\tTime: 0x%llx 0x%llx\n", ts.tv_sec, ts.tv_nsec);
  }
#endif
}

namespace {
#if __SIZEOF_POINTER__ == 8
constexpr const char* SOName = "linux-vdso.so.1";
constexpr int IPRegister = REG_RIP;
#else
constexpr const char* SOName = "linux-gate.so.1";
constexpr int IPRegister = REG_EIP;
#endif

uintptr_t VDSOBase() {
  return ::getauxval(AT_SYSINFO_EHDR);
}

// Returns nullptr if there is none, or no vDSO.
const ElfW(Phdr) * FindProgramHeader(uint32_t Type) {
  if (VDSOBase() == 0) {
    return nullptr;
  }
  const auto Header = reinterpret_cast<const ElfW(Ehdr)*>(VDSOBase());
  const auto Programs = reinterpret_cast<const ElfW(Phdr)*>(VDSOBase() + Header->e_phoff);
  for (size_t i = 0; i < Header->e_phnum; ++i) {
    if (Programs[i].p_type == Type) {
      return &Programs[i];
    }
  }
  return nullptr;
}

bool IsInVDSO(uintptr_t Address) {
  const auto Load = FindProgramHeader(PT_LOAD);
  return Load && Address - VDSOBase() < Load->p_memsz;
}

// What musl and the runtime of Go read from the vDSO, without the dynamic linker.
struct DynamicTables {
  DynamicTables() {
    const auto Dynamic = FindProgramHeader(PT_DYNAMIC);
    REQUIRE(Dynamic != nullptr);
    for (auto Item = reinterpret_cast<const ElfW(Dyn)*>(VDSOBase() + Dynamic->p_vaddr); Item->d_tag != DT_NULL; ++Item) {
      const auto Address = reinterpret_cast<const void*>(VDSOBase() + Item->d_un.d_ptr);
      switch (Item->d_tag) {
      case DT_HASH: Hash = static_cast<const uint32_t*>(Address); break;
      case DT_GNU_HASH: GNUHash = static_cast<const uint32_t*>(Address); break;
      case DT_SYMTAB: Symbols = static_cast<const ElfW(Sym)*>(Address); break;
      case DT_STRTAB: Strings = static_cast<const char*>(Address); break;
      case DT_VERSYM: SymbolVersions = static_cast<const uint16_t*>(Address); break;
      case DT_VERDEF: Versions = static_cast<const ElfW(Verdef)*>(Address); break;
      default: break;
      }
    }
    REQUIRE(Hash != nullptr);
    REQUIRE(GNUHash != nullptr);
    REQUIRE(Symbols != nullptr);
    REQUIRE(Strings != nullptr);
    REQUIRE(SymbolVersions != nullptr);
    REQUIRE(Versions != nullptr);
  }

  // Both return the index of the symbol, or zero.
  uint32_t FindWithHash(std::string_view Name) const {
    uint32_t Value {};
    for (uint8_t Char : Name) {
      Value = (Value << 4) + Char;
      Value = (Value ^ ((Value >> 24) & 0xf0)) & 0x0fff'ffff;
    }
    const uint32_t NumBuckets = Hash[0];
    for (uint32_t i = Hash[2 + Value % NumBuckets]; i != 0; i = Hash[2 + NumBuckets + i]) {
      if (Name == Strings + Symbols[i].st_name) {
        return i;
      }
    }
    return 0;
  }

  uint32_t FindWithGNUHash(std::string_view Name) const {
    uint32_t Value {5381};
    for (uint8_t Char : Name) {
      Value = Value * 33 + Char;
    }

    const uint32_t NumBuckets = GNUHash[0];
    const uint32_t FirstSymbol = GNUHash[1];
    const uint32_t BloomSize = GNUHash[2];
    const uint32_t BloomShift = GNUHash[3];
    const auto Bloom = reinterpret_cast<const uintptr_t*>(&GNUHash[4]);
    const auto Buckets = reinterpret_cast<const uint32_t*>(&Bloom[BloomSize]);
    const auto Chain = &Buckets[NumBuckets];

    constexpr uint32_t WordBits = sizeof(uintptr_t) * 8;
    const auto Mask = (uintptr_t {1} << (Value % WordBits)) | (uintptr_t {1} << ((Value >> BloomShift) % WordBits));
    if ((Bloom[Value / WordBits % BloomSize] & Mask) != Mask) {
      return 0;
    }

    uint32_t i = Buckets[Value % NumBuckets];
    if (i < FirstSymbol) {
      return 0;
    }
    for (;; ++i) {
      const uint32_t Entry = Chain[i - FirstSymbol];
      if ((Entry | 1) == (Value | 1) && Name == Strings + Symbols[i].st_name) {
        return i;
      }
      if (Entry & 1) {
        return 0;
      }
    }
  }

  std::string_view VersionOf(uint32_t Symbol) const {
    const uint32_t Index = SymbolVersions[Symbol] & 0x7fff;
    for (auto Version = Versions;;) {
      const auto Address = reinterpret_cast<uintptr_t>(Version);
      if (!(Version->vd_flags & VER_FLG_BASE) && (Version->vd_ndx & 0x7fff) == Index) {
        return Strings + reinterpret_cast<const ElfW(Verdaux)*>(Address + Version->vd_aux)->vda_name;
      }
      if (Version->vd_next == 0) {
        return {};
      }
      Version = reinterpret_cast<const ElfW(Verdef)*>(Address + Version->vd_next);
    }
  }

  const uint32_t* Hash {};
  const uint32_t* GNUHash {};
  const ElfW(Sym) * Symbols {};
  const char* Strings {};
  const uint16_t* SymbolVersions {};
  const ElfW(Verdef) * Versions {};
};

uintptr_t FindSymbol(std::string_view Name) {
  const DynamicTables Tables {};
  const uint32_t Index = Tables.FindWithHash(Name);
  return Index ? VDSOBase() + Tables.Symbols[Index].st_value : 0;
}

template<typename T>
T Function(const char* Name) {
  return reinterpret_cast<T>(FindSymbol(Name));
}

struct Times {
  int64_t Seconds, Nanoseconds;
  auto operator<=>(const Times&) const = default;
};

// Of the kernel, without the vDSO.
Times KernelTime(clockid_t Clock) {
#if __SIZEOF_POINTER__ == 8
  timespec Time {};
  REQUIRE(::syscall(SYS_clock_gettime, Clock, &Time) == 0);
#else
  timespec64 Time {};
  REQUIRE(::syscall(SYS_clock_gettime64, Clock, &Time) == 0);
#endif
  return {Time.tv_sec, Time.tv_nsec};
}

struct Timer {
  // As fast as the kernel can.
  Timer(void (*Handler)(int, siginfo_t*, void*)) {
    struct sigaction Action {};
    Action.sa_sigaction = Handler;
    Action.sa_flags = SA_SIGINFO | SA_RESTART;
    ::sigaction(SIGALRM, &Action, &OldAction);
    const itimerval Interval {{0, 100}, {0, 100}};
    ::setitimer(ITIMER_REAL, &Interval, nullptr);
  }

  ~Timer() {
    const itimerval Off {};
    ::setitimer(ITIMER_REAL, &Off, nullptr);
    ::sigaction(SIGALRM, &OldAction, nullptr);
  }

  struct sigaction OldAction;
};
} // namespace

constexpr const char* FunctionNames[] = {
  "__vdso_clock_gettime", "__vdso_gettimeofday", "__vdso_time", "__vdso_clock_getres", "__vdso_getcpu",
#if __SIZEOF_POINTER__ == 8
  "__vdso_getrandom",
#else
  "__vdso_clock_gettime64",
  // Since Linux 7.0
  "__vdso_clock_getres_time64",
#endif
};

// Programs look for the vDSO in different ways. All of them have to work without any file.
TEST_CASE("vDSO: Symbols") {
  REQUIRE(VDSOBase() != 0);
  VDSOParser Parser {reinterpret_cast<uint8_t*>(VDSOBase())};
  const DynamicTables Tables {};
  for (auto Name : FunctionNames) {
    INFO(Name);
    CHECK(FindSymbol(Name) != 0);
    CHECK(IsInVDSO(FindSymbol(Name)));
    CHECK(FindSymbol(Name) == reinterpret_cast<uintptr_t>(Parser.GetVDSOSymbol(Name)));
    CHECK(Tables.FindWithHash(Name) == Tables.FindWithGNUHash(Name));
    CHECK(Tables.VersionOf(Tables.FindWithHash(Name)) == "LINUX_2.6");
    CHECK(ELF32_ST_TYPE(Tables.Symbols[Tables.FindWithHash(Name)].st_info) == STT_FUNC);
  }
  CHECK(Tables.FindWithHash("__vdso_none") == 0);
  CHECK(Tables.FindWithGNUHash("__vdso_none") == 0);

  // Only in 64 bit the kernel also has the names of the C library.
  const bool Is64Bit = __SIZEOF_POINTER__ == 8;
  CHECK((Tables.FindWithHash("clock_gettime") != 0) == Is64Bit);
  CHECK((Tables.FindWithGNUHash("getcpu") != 0) == Is64Bit);
#if __SIZEOF_POINTER__ == 4
  CHECK(Tables.VersionOf(Tables.FindWithGNUHash("__kernel_vsyscall")) == "LINUX_2.5");
#endif
}

TEST_CASE("vDSO: Dynamic linker") {
  if (::getauxval(AT_BASE) == 0) {
    SKIP("Static program");
  }

  const auto Handle = ::dlopen(SOName, RTLD_LAZY | RTLD_NOLOAD);
  REQUIRE(Handle != nullptr);
  for (auto Name : FunctionNames) {
    INFO(Name);
    const auto Symbol = ::dlvsym(Handle, Name, "LINUX_2.6");
    REQUIRE(Symbol != nullptr);
    CHECK(reinterpret_cast<uintptr_t>(Symbol) == FindSymbol(Name));

    Dl_info Info {};
    REQUIRE(::dladdr(Symbol, &Info) != 0);
    CHECK(Info.dli_fbase == reinterpret_cast<void*>(VDSOBase()));
    CHECK(Info.dli_saddr == Symbol);
  }
  CHECK(::dlvsym(Handle, "__vdso_clock_gettime", "LINUX_1.0") == nullptr);
  CHECK(::dlvsym(Handle, "__vdso_none", "LINUX_2.6") == nullptr);
#if __SIZEOF_POINTER__ == 4
  for (auto Name : {"__kernel_vsyscall", "__kernel_sigreturn", "__kernel_rt_sigreturn"}) {
    INFO(Name);
    CHECK(reinterpret_cast<uintptr_t>(::dlvsym(Handle, Name, "LINUX_2.5")) == FindSymbol(Name));
  }
#endif
}

TEST_CASE("vDSO: Map file") {
  std::ifstream Maps {"/proc/self/maps"};
  std::string Line, Found;
  while (std::getline(Maps, Line)) {
    if (Line.ends_with("[vdso]")) {
      CHECK(Found.empty());
      Found = Line;
    }
  }
  INFO(Found);
  CHECK(::strtoull(Found.c_str(), nullptr, 16) == VDSOBase());
  CHECK(Found.find(" r-xp ") != std::string::npos);
}

TEST_CASE("vDSO: Same results as system calls") {
  const auto GetTime = Function<gettime_type>("__vdso_clock_gettime");
  const auto GetRes = Function<getres_type>("__vdso_clock_getres");
  REQUIRE(GetTime != nullptr);
  REQUIRE(GetRes != nullptr);

  for (clockid_t Clock : {CLOCK_REALTIME, CLOCK_MONOTONIC, CLOCK_PROCESS_CPUTIME_ID, CLOCK_THREAD_CPUTIME_ID, CLOCK_MONOTONIC_RAW,
                          CLOCK_REALTIME_COARSE, CLOCK_MONOTONIC_COARSE, CLOCK_BOOTTIME, CLOCK_TAI}) {
    INFO("Clock " << Clock);
    const auto Before = KernelTime(Clock);
    timespec Time {};
    REQUIRE(GetTime(Clock, &Time) == 0);
    const Times Now {Time.tv_sec, Time.tv_nsec};
    CHECK(Before <= Now);
#if __SIZEOF_POINTER__ == 4
    timespec64 Time64 {};
    REQUIRE(Function<gettime64_type>("__vdso_clock_gettime64")(Clock, &Time64) == 0);
    const Times Now64 {Time64.tv_sec, Time64.tv_nsec};
    CHECK(Now <= Now64);
    CHECK(Now64 <= KernelTime(Clock));
#else
    CHECK(Now <= KernelTime(Clock));
#endif

    timespec Expected {}, Resolution {};
    REQUIRE(::syscall(SYS_clock_getres, Clock, &Expected) == 0);
    REQUIRE(GetRes(Clock, &Resolution) == 0);
    CHECK(Resolution.tv_sec == Expected.tv_sec);
    CHECK(Resolution.tv_nsec == Expected.tv_nsec);
    CHECK(GetRes(Clock, nullptr) == 0);
#if __SIZEOF_POINTER__ == 4
    const auto GetRes64 = Function<getres64_type>("__vdso_clock_getres_time64");
    REQUIRE(GetRes64 != nullptr);
    timespec64 Expected64 {}, Resolution64 {};
    REQUIRE(::syscall(SYS_clock_getres_time64, Clock, &Expected64) == 0);
    REQUIRE(GetRes64(Clock, &Resolution64) == 0);
    CHECK(Resolution64.tv_sec == Expected64.tv_sec);
    CHECK(Resolution64.tv_nsec == Expected64.tv_nsec);
    CHECK(GetRes64(Clock, nullptr) == 0);
#endif
  }

  // The error comes back directly, not in errno.
  timespec Time {};
  errno = 0;
  CHECK(GetTime(1234, &Time) == -EINVAL);
  CHECK(GetRes(1234, &Time) == -EINVAL);
  // The clock is checked before the address.
  CHECK(GetTime(1234, nullptr) == -EINVAL);
  CHECK(GetTime(CLOCK_PROCESS_CPUTIME_ID, nullptr) == -EFAULT);
#if __SIZEOF_POINTER__ == 4
  CHECK(Function<getres64_type>("__vdso_clock_getres_time64")(1234, nullptr) == -EINVAL);
#endif
  CHECK(errno == 0);

  const auto GetTimeOfDay = Function<gettimeofday_type>("__vdso_gettimeofday");
  REQUIRE(GetTimeOfDay != nullptr);
  timeval TimeOfDay {};
  struct timezone Zone {-1, -1}, ExpectedZone {};
  const auto Before = KernelTime(CLOCK_REALTIME);
  REQUIRE(GetTimeOfDay(&TimeOfDay, &Zone) == 0);
  const auto After = KernelTime(CLOCK_REALTIME);
  CHECK(Times {Before.Seconds, Before.Nanoseconds / 1000} <= Times {TimeOfDay.tv_sec, TimeOfDay.tv_usec});
  CHECK(Times {TimeOfDay.tv_sec, TimeOfDay.tv_usec} <= Times {After.Seconds, After.Nanoseconds / 1000});
  REQUIRE(::syscall(SYS_gettimeofday, nullptr, &ExpectedZone) == 0);
  CHECK(Zone.tz_minuteswest == ExpectedZone.tz_minuteswest);
  CHECK(Zone.tz_dsttime == ExpectedZone.tz_dsttime);
  CHECK(GetTimeOfDay(nullptr, nullptr) == 0);

  using time_function = time_t (*)(time_t*);
  const auto GetSeconds = Function<time_function>("__vdso_time");
  REQUIRE(GetSeconds != nullptr);
  const time_t SecondsBefore = ::syscall(SYS_time, nullptr);
  time_t Stored {};
  const time_t Seconds = GetSeconds(&Stored);
  const time_t SecondsAfter = GetSeconds(nullptr);
  CHECK(SecondsBefore <= Seconds);
  CHECK(Seconds == Stored);
  CHECK(Seconds <= SecondsAfter);
  CHECK(SecondsAfter <= ::syscall(SYS_time, nullptr));
}

TEST_CASE("vDSO: getcpu") {
  using getcpu_function = int (*)(unsigned*, unsigned*, void*);
  const auto GetCPU = Function<getcpu_function>("__vdso_getcpu");
  REQUIRE(GetCPU != nullptr);

  cpu_set_t Old {};
  REQUIRE(::sched_getaffinity(0, sizeof(Old), &Old) == 0);
  for (int i = 0; i < CPU_SETSIZE; ++i) {
    if (!CPU_ISSET(i, &Old)) {
      continue;
    }
    cpu_set_t One {};
    CPU_SET(i, &One);
    if (::sched_setaffinity(0, sizeof(One), &One) != 0) {
      continue;
    }

    unsigned ExpectedCPU {}, ExpectedNode {};
    REQUIRE(::syscall(SYS_getcpu, &ExpectedCPU, &ExpectedNode, nullptr) == 0);
    unsigned CPU {~0U}, Node {~0U};
    CHECK(GetCPU(&CPU, &Node, nullptr) == 0);
    CHECK(CPU == ExpectedCPU);
    CHECK(Node == ExpectedNode);

    CPU = Node = ~0U;
    CHECK(GetCPU(&CPU, nullptr, nullptr) == 0);
    CHECK(CPU == ExpectedCPU);
    CHECK(GetCPU(nullptr, &Node, nullptr) == 0);
    CHECK(Node == ExpectedNode);
    CHECK(GetCPU(nullptr, nullptr, nullptr) == 0);
  }
  REQUIRE(::sched_setaffinity(0, sizeof(Old), &Old) == 0);
}

#if __SIZEOF_POINTER__ == 8
using getrandom_type = ssize_t (*)(void*, size_t, unsigned, void*, size_t);

// Returns a page for the state of __vdso_getrandom and the size of the state. The same steps as in glibc and Go.
static std::pair<void*, size_t> MapRandomState(getrandom_type GetRandom) {
  struct {
    uint32_t StateSize;
    uint32_t Protection;
    uint32_t Flags;
    uint32_t Reserved[13];
  } Parameters {};
  REQUIRE(GetRandom(nullptr, 0, 0, &Parameters, ~size_t {}) == 0);
  REQUIRE(Parameters.StateSize > 0);
  REQUIRE(Parameters.StateSize <= 4096);

  void* State = ::mmap(nullptr, 4096, Parameters.Protection, Parameters.Flags, -1, 0);
  REQUIRE(State != MAP_FAILED);
  return {State, Parameters.StateSize};
}

TEST_CASE("vDSO: getrandom") {
  const auto GetRandom = Function<getrandom_type>("__vdso_getrandom");
  REQUIRE(GetRandom != nullptr);
  const auto [State, StateSize] = MapRandomState(GetRandom);
  uint8_t Bytes[3][64] {};
  for (auto& Block : Bytes) {
    CHECK(GetRandom(Block, sizeof(Block), 0, State, StateSize) == sizeof(Block));
  }
  CHECK(::memcmp(Bytes[0], Bytes[1], sizeof(Bytes[0])) != 0);
  CHECK(::memcmp(Bytes[1], Bytes[2], sizeof(Bytes[0])) != 0);
  CHECK(::munmap(State, 4096) == 0);
}
#else
TEST_CASE("vDSO: __kernel_vsyscall") {
  const uintptr_t Entry = ::getauxval(AT_SYSINFO);
  REQUIRE(Entry != 0);

  // First, as musl and older static programs call this without looking for a vDSO.
  int Result = SYS_getpid;
  asm volatile("call ecx" : "+a"(Result) : "c"(Entry) : "memory", "cc");
  CHECK(Result == ::syscall(SYS_getpid));

  Result = SYS_close;
  asm volatile("push ebx; mov ebx, -1; call ecx; pop ebx" : "+a"(Result) : "c"(Entry) : "memory", "cc");
  CHECK(Result == -EBADF);

  REQUIRE(VDSOBase() != 0);
  CHECK(IsInVDSO(Entry));
  CHECK(Entry == FindSymbol("__kernel_vsyscall"));
  CHECK(Entry == VDSOBase() + reinterpret_cast<const ElfW(Ehdr)*>(VDSOBase())->e_entry);
}

TEST_CASE("vDSO: Code to return from signals") {
  // Unwinders look for exactly these bytes.
  const uint8_t SigReturn[] = {0x58, 0xb8, 0x77, 0x00, 0x00, 0x00, 0xcd, 0x80};
  const uint8_t RTSigReturn[] = {0xb8, 0xad, 0x00, 0x00, 0x00, 0xcd, 0x80};
  const auto SigReturnPtr = Function<const void*>("__kernel_sigreturn");
  const auto RTSigReturnPtr = Function<const void*>("__kernel_rt_sigreturn");
  REQUIRE(SigReturnPtr != nullptr);
  REQUIRE(RTSigReturnPtr != nullptr);
  CHECK(::memcmp(SigReturnPtr, SigReturn, sizeof(SigReturn)) == 0);
  CHECK(::memcmp(RTSigReturnPtr, RTSigReturn, sizeof(RTSigReturn)) == 0);
}
#endif

// Profilers and crash handlers unwind through the vDSO.
static uintptr_t UnwindFunction;
static volatile sig_atomic_t UnwindsInVDSO, UnwindsToCaller;

// The function that calls the vDSO, while it does. The C library's syscall() of 32-bit programs calls the vDSO too, with other callers.
static void (*volatile UnwindCaller)();

__attribute__((noinline)) static void ReadClocks() {
  UnwindCaller = ReadClocks;
  timespec Time;
  // Enough for several signals in one call of this function. FEX could show RIP of one signal to the next one, until a system call hid that.
  for (int i = 0; i < 20'000; ++i) {
    reinterpret_cast<gettime_type>(UnwindFunction)(CLOCK_MONOTONIC, &Time);
  }
  UnwindCaller = nullptr;
}

#if __SIZEOF_POINTER__ == 8
static std::pair<void*, size_t> RandomState;

__attribute__((noinline)) static void ReadRandom() {
  UnwindCaller = ReadRandom;
  uint8_t Bytes[64];
  for (int i = 0; i < 20'000; ++i) {
    reinterpret_cast<getrandom_type>(UnwindFunction)(Bytes, sizeof(Bytes), 0, RandomState.first, RandomState.second);
  }
  UnwindCaller = nullptr;
}
#else
__attribute__((noinline)) static void CallKernelVSyscall() {
  UnwindCaller = CallKernelVSyscall;
  for (int i = 0; i < 1000; ++i) {
    int Result = SYS_getpid;
    asm volatile("call ecx" : "+a"(Result) : "c"(UnwindFunction) : "memory", "cc");
  }
  UnwindCaller = nullptr;
}
#endif

static void UnwindHandler(int, siginfo_t*, void* Context) {
  struct {
    void* Caller;
    bool Found;
  } Search {reinterpret_cast<void*>(UnwindCaller), false};
  if (!Search.Caller || !IsInVDSO(static_cast<ucontext_t*>(Context)->uc_mcontext.gregs[IPRegister])) {
    return;
  }

  ::_Unwind_Backtrace(
    [](_Unwind_Context* Frame, void* Data) {
      auto& Result = *static_cast<decltype(Search)*>(Data);
      if (::_Unwind_FindEnclosingFunction(reinterpret_cast<void*>(::_Unwind_GetIP(Frame) - 1)) == Result.Caller) {
        Result.Found = true;
        return _URC_END_OF_STACK;
      }
      return _URC_NO_REASON;
    },
    &Search);
  UnwindsInVDSO = UnwindsInVDSO + 1;
  UnwindsToCaller = UnwindsToCaller + Search.Found;
}

static void CheckUnwind(uintptr_t Function, void (*Caller)()) {
  REQUIRE(Function != 0);
  UnwindFunction = Function;
  UnwindsInVDSO = UnwindsToCaller = 0;

  {
    Timer Signals {UnwindHandler};
    const auto End = KernelTime(CLOCK_MONOTONIC).Seconds + 10;
    while (UnwindsInVDSO < 200 && KernelTime(CLOCK_MONOTONIC).Seconds < End) {
      Caller();
    }
  }
  CHECK(int {UnwindsInVDSO} > 0);
  CHECK(int {UnwindsToCaller} == int {UnwindsInVDSO});
}

TEST_CASE("vDSO: Unwind") {
  CheckUnwind(FindSymbol("__vdso_clock_gettime"), ReadClocks);
}

#if __SIZEOF_POINTER__ == 8
// FEX has a shorter way to call the host's functions for the clocks. It never takes that for this one, also without the disk cache.
TEST_CASE("vDSO: Unwind from getrandom") {
  const auto GetRandom = Function<getrandom_type>("__vdso_getrandom");
  REQUIRE(GetRandom != nullptr);
  RandomState = MapRandomState(GetRandom);
  CheckUnwind(reinterpret_cast<uintptr_t>(GetRandom), ReadRandom);
  CHECK(::munmap(RandomState.first, 4096) == 0);
}
#else
TEST_CASE("vDSO: Unwind from __kernel_vsyscall") {
  CheckUnwind(::getauxval(AT_SYSINFO), CallKernelVSyscall);
}
#endif

// FEX leaves the vector registers of the guest in the host's registers while it reads a clock. A signal has to find them there, and the
// handler may not change them.
static volatile sig_atomic_t SignalsInVDSO, WrongRegistersInHandler;

struct alignas(16) VectorRegisters {
#if __SIZEOF_POINTER__ == 8
  uint64_t Data[16][2];
#else
  uint64_t Data[8][2];
#endif
  bool operator==(const VectorRegisters&) const = default;
};
static VectorRegisters Expected;

static void ReadClockWithRegisters(gettime_type Function, timespec* Time, VectorRegisters* Result) {
#if __SIZEOF_POINTER__ == 8
  uint64_t Clock = CLOCK_MONOTONIC;
  asm volatile(R"(
    movaps xmm0, [rbx + 0x00]
    movaps xmm1, [rbx + 0x10]
    movaps xmm2, [rbx + 0x20]
    movaps xmm3, [rbx + 0x30]
    movaps xmm4, [rbx + 0x40]
    movaps xmm5, [rbx + 0x50]
    movaps xmm6, [rbx + 0x60]
    movaps xmm7, [rbx + 0x70]
    movaps xmm8, [rbx + 0x80]
    movaps xmm9, [rbx + 0x90]
    movaps xmm10, [rbx + 0xa0]
    movaps xmm11, [rbx + 0xb0]
    movaps xmm12, [rbx + 0xc0]
    movaps xmm13, [rbx + 0xd0]
    movaps xmm14, [rbx + 0xe0]
    movaps xmm15, [rbx + 0xf0]
    # The compiler may have data below the stack pointer.
    lea rsp, [rsp - 128]
    push rdx
    call rax
    pop rdx
    lea rsp, [rsp + 128]
    movaps [rdx + 0x00], xmm0
    movaps [rdx + 0x10], xmm1
    movaps [rdx + 0x20], xmm2
    movaps [rdx + 0x30], xmm3
    movaps [rdx + 0x40], xmm4
    movaps [rdx + 0x50], xmm5
    movaps [rdx + 0x60], xmm6
    movaps [rdx + 0x70], xmm7
    movaps [rdx + 0x80], xmm8
    movaps [rdx + 0x90], xmm9
    movaps [rdx + 0xa0], xmm10
    movaps [rdx + 0xb0], xmm11
    movaps [rdx + 0xc0], xmm12
    movaps [rdx + 0xd0], xmm13
    movaps [rdx + 0xe0], xmm14
    movaps [rdx + 0xf0], xmm15
  )"
               : "+a"(Function), "+D"(Clock), "+S"(Time), "+d"(Result)
               : "b"(&Expected)
               : "rcx", "r8", "r9", "r10", "r11", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10",
                 "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "memory", "cc");
#else
  int Clock = CLOCK_MONOTONIC;
  asm volatile(R"(
    movaps xmm0, [esi + 0x00]
    movaps xmm1, [esi + 0x10]
    movaps xmm2, [esi + 0x20]
    movaps xmm3, [esi + 0x30]
    movaps xmm4, [esi + 0x40]
    movaps xmm5, [esi + 0x50]
    movaps xmm6, [esi + 0x60]
    movaps xmm7, [esi + 0x70]
    push edx
    push ecx
    call eax
    add esp, 8
    movaps [edi + 0x00], xmm0
    movaps [edi + 0x10], xmm1
    movaps [edi + 0x20], xmm2
    movaps [edi + 0x30], xmm3
    movaps [edi + 0x40], xmm4
    movaps [edi + 0x50], xmm5
    movaps [edi + 0x60], xmm6
    movaps [edi + 0x70], xmm7
  )"
               : "+a"(Function), "+c"(Clock), "+d"(Time)
               : "S"(&Expected), "D"(Result)
               : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "memory", "cc");
#endif
}

static void RegisterHandler(int, siginfo_t*, void* Context) {
  const auto& State = static_cast<ucontext_t*>(Context)->uc_mcontext;
  if (IsInVDSO(State.gregs[IPRegister])) {
    SignalsInVDSO = SignalsInVDSO + 1;
#if __SIZEOF_POINTER__ == 8
    if (::memcmp(State.fpregs->_xmm, &Expected, sizeof(Expected)) != 0) {
      WrongRegistersInHandler = WrongRegistersInHandler + 1;
    }
#endif
  }

  asm volatile(R"(
    pcmpeqd xmm0, xmm0
    pcmpeqd xmm1, xmm1
    pcmpeqd xmm2, xmm2
    pcmpeqd xmm3, xmm3
    pcmpeqd xmm4, xmm4
    pcmpeqd xmm5, xmm5
    pcmpeqd xmm6, xmm6
    pcmpeqd xmm7, xmm7
  )" ::
                 : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7");
#if __SIZEOF_POINTER__ == 8
  asm volatile(R"(
    pcmpeqd xmm8, xmm8
    pcmpeqd xmm9, xmm9
    pcmpeqd xmm10, xmm10
    pcmpeqd xmm11, xmm11
    pcmpeqd xmm12, xmm12
    pcmpeqd xmm13, xmm13
    pcmpeqd xmm14, xmm14
    pcmpeqd xmm15, xmm15
  )" ::
                 : "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
#endif
}

TEST_CASE("vDSO: Signals while reading a clock") {
  const auto GetTime = Function<gettime_type>("__vdso_clock_gettime");
  REQUIRE(GetTime != nullptr);
  for (size_t i = 0; i < std::size(Expected.Data); ++i) {
    Expected.Data[i][0] = 0x0123'4567'89ab'cdefULL * (i + 1);
    Expected.Data[i][1] = 0xfedc'ba98'7654'3211ULL * (i + 1);
  }
  SignalsInVDSO = WrongRegistersInHandler = 0;

  uint64_t WrongRegisters {}, WentBack {};
  {
    Timer Signals {RegisterHandler};
    const auto End = KernelTime(CLOCK_MONOTONIC).Seconds + 10;
    timespec Last {};
    while (SignalsInVDSO < 1000 && KernelTime(CLOCK_MONOTONIC).Seconds < End) {
      for (int i = 0; i < 1000; ++i) {
        VectorRegisters Result {};
        timespec Now {};
        ReadClockWithRegisters(GetTime, &Now, &Result);
        WrongRegisters += !(Result == Expected);
        WentBack += Now.tv_sec < Last.tv_sec || (Now.tv_sec == Last.tv_sec && Now.tv_nsec < Last.tv_nsec);
        Last = Now;
      }
    }
  }
  CHECK(int {SignalsInVDSO} > 0);
  CHECK(int {WrongRegistersInHandler} == 0);
  CHECK(WrongRegisters == 0);
  CHECK(WentBack == 0);
}

TEST_CASE("vDSO: After fork") {
  const auto GetTime = Function<gettime_type>("__vdso_clock_gettime");
  REQUIRE(GetTime != nullptr);
  timespec Before {};
  REQUIRE(GetTime(CLOCK_MONOTONIC, &Before) == 0);

  const pid_t Child = ::fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    timespec Now {};
    const bool Good = GetTime(CLOCK_MONOTONIC, &Now) == 0 && Now.tv_sec >= Before.tv_sec && VDSOBase() != 0;
    ::_exit(Good ? 42 : 1);
  }
  int Status {};
  REQUIRE(::waitpid(Child, &Status, 0) == Child);
  CHECK(WIFEXITED(Status));
  CHECK(WEXITSTATUS(Status) == 42);
}
