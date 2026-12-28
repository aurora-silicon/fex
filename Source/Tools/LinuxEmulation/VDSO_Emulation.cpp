// SPDX-License-Identifier: MIT
#include "VDSO_Emulation.h"
#include "VDSO_Image.h"

#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/x32/Types.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/Utils/VDSOLayout.h>
#include <FEXCore/fextl/map.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <elf.h>
#include <span>
#include <string_view>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <time.h>
#include <type_traits>
#include <unistd.h>

namespace FEX::VDSO {
static VDSOEntrypoints VDSOPointers {};

namespace VDSOHandlers {
  using GetTimeOfDayType = decltype(::gettimeofday)*;
  using ClockGetTimeType = decltype(::clock_gettime)*;
  using ClockGetResType = decltype(::clock_getres)*;
  using GetRandomType = ssize_t (*)(void*, size_t, uint32_t, void*, size_t);

  static GetTimeOfDayType GetTimeOfDayPtr;
  static ClockGetTimeType ClockGetTimePtr;
  static ClockGetResType ClockGetResPtr;
  static GetRandomType GetRandomPtr;
} // namespace VDSOHandlers

#if defined(ARCHITECTURE_arm64) && defined(__clang__)
#define FEX_VDSO_NOFP_ATTR __attribute__((target("+nofp,+nosimd")))
#elif defined(ARCHITECTURE_arm64) && defined(__GNUC__)
#define FEX_VDSO_NOFP_ATTR __attribute__((target("+nofp+nosimd")))
#else
#define FEX_VDSO_NOFP_ATTR
#endif

// A page with translated code is write-protected. A store by the vDSO faults, which makes the page writable, but if the vDSO makes a system
// call instead, the kernel's store fails with EFAULT. So then make the memory writable with a store from here, and do the call again.
// Returns false if the memory really can't be written. This has the attribute as handlers that have it call it.
FEX_VDSO_NOFP_ATTR static bool MakeWritable(uint64_t Memory, size_t Size) {
  namespace UserMem = FEX::HLE::FaultSafeUserMemAccess;
  if (!Memory || !Size) {
    // Not used by the call
    return true;
  }

  const uint64_t Last = Memory + Size - 1;
  for (uint64_t Address = Memory; Address <= Last; Address = (Address | (FEXCore::Utils::FEX_PAGE_SIZE - 1)) + 1) {
    uint8_t Value;
    if (UserMem::CopyFromUser(&Value, reinterpret_cast<void*>(Address), 1) != 0 ||
        UserMem::CopyToUser(reinterpret_cast<void*>(Address), &Value, 1) != 0) {
      return false;
    }
  }
  return true;
}

// getrandom() returns all bytes that were asked for if it's not more than 256. Fewer mean that the rest of the buffer is in a page that the
// kernel couldn't write. For more bytes a short result is allowed, so it's enough to get the first ones through.
static bool ShouldRepeatGetRandom(int64_t Result, uint64_t Buffer, size_t Size) {
  constexpr size_t AlwaysComplete = 256;
  const bool Stopped = Result == -EFAULT || (Size <= AlwaysComplete && Result >= 0 && static_cast<size_t>(Result) < Size);
  return Stopped && MakeWritable(Buffer, std::min(Size, AlwaysComplete));
}

// The code in VDSO_Image.cpp calls these. It passes the guest's arguments in an array of registers of the guest's size.
//
// For each function there is one that uses the host's libc, and one that uses the vDSO of the host's kernel. The latter ones are compiled
// without FP and SIMD on ARM64, so that DEF_OP(Thunk) can leave those registers alone.
//
// The guest's pointers are used directly. A bad one raises SIGSEGV, as it does in the vDSO on x86.
using HandlerPtr = void (*)(void*);
namespace x64 {
  // Behind the last argument.
  template<size_t NumArgs>
  static void SetResult(uint64_t* Args, int64_t Result) {
    Args[NumArgs] = Result == -1 ? -errno : Result;
  }

  FEX_VDSO_NOFP_ATTR static bool IsEFAULT(uint64_t Result) {
    return static_cast<int64_t>(Result) == -EFAULT;
  }

  namespace glibc {
    static void time(void* Data) {
      auto Args = reinterpret_cast<uint64_t*>(Data);
      SetResult<1>(Args, ::time(reinterpret_cast<time_t*>(Args[0])));
    }

    static void gettimeofday(void* Data) {
      auto Args = reinterpret_cast<uint64_t*>(Data);
      SetResult<2>(Args, ::gettimeofday(reinterpret_cast<struct timeval*>(Args[0]), reinterpret_cast<struct timezone*>(Args[1])));
      if (IsEFAULT(Args[2]) && MakeWritable(Args[0], sizeof(struct timeval)) && MakeWritable(Args[1], sizeof(struct timezone))) {
        SetResult<2>(Args, ::gettimeofday(reinterpret_cast<struct timeval*>(Args[0]), reinterpret_cast<struct timezone*>(Args[1])));
      }
    }

    static void clock_gettime(void* Data) {
      auto Args = reinterpret_cast<uint64_t*>(Data);
      SetResult<2>(Args, ::clock_gettime(static_cast<clockid_t>(Args[0]), reinterpret_cast<struct timespec*>(Args[1])));
      if (IsEFAULT(Args[2]) && MakeWritable(Args[1], sizeof(struct timespec))) {
        SetResult<2>(Args, ::clock_gettime(static_cast<clockid_t>(Args[0]), reinterpret_cast<struct timespec*>(Args[1])));
      }
    }

    static void clock_getres(void* Data) {
      auto Args = reinterpret_cast<uint64_t*>(Data);
      SetResult<2>(Args, ::clock_getres(static_cast<clockid_t>(Args[0]), reinterpret_cast<struct timespec*>(Args[1])));
      if (IsEFAULT(Args[2]) && MakeWritable(Args[1], sizeof(struct timespec))) {
        SetResult<2>(Args, ::clock_getres(static_cast<clockid_t>(Args[0]), reinterpret_cast<struct timespec*>(Args[1])));
      }
    }

    static void getrandom(void* Data) {
      struct vgetrandom_opaque_params {
        uint32_t size_of_opaque_state;
        uint32_t mmap_prot;
        uint32_t mmap_flags;
        uint32_t reserved[13];
      };
      static_assert(sizeof(vgetrandom_opaque_params) == sizeof(uint32_t[16]));

      auto Args = reinterpret_cast<uint64_t*>(Data);
      auto Buffer = reinterpret_cast<void*>(Args[0]);
      const size_t Length = Args[1];
      const uint32_t Flags = Args[2];
      auto OpaqueState = reinterpret_cast<vgetrandom_opaque_params*>(Args[3]);
      const size_t OpaqueLength = Args[4];

      if (Buffer == nullptr && Length == 0 && Flags == 0 && OpaqueLength == ~0ULL) [[unlikely]] {
        // Special case querying for flags
        // Since this is the syscall implementation, we need to return valid but unused data.
        // This will cause glibc to allocate a page of memory, but it ends up being unused.
        OpaqueState->size_of_opaque_state = FEXCore::Utils::FEX_PAGE_SIZE;
        OpaqueState->mmap_prot = PROT_NONE;
        OpaqueState->mmap_flags = MAP_NORESERVE | MAP_ANONYMOUS | MAP_PRIVATE;
        SetResult<5>(Args, 0);
        return;
      }

      SetResult<5>(Args, ::syscall(SYS_getrandom, Buffer, Length, Flags));
      if (ShouldRepeatGetRandom(Args[5], Args[0], Length)) {
        SetResult<5>(Args, ::syscall(SYS_getrandom, Buffer, Length, Flags));
      }
    }
  } // namespace glibc

  namespace VDSO {
    // The kernel's ones return the error number themselves.
    FEX_VDSO_NOFP_ATTR static void time(void* Data) {
      // ARM64 has no vDSO function for this. The coarse clock has the same second as time.
      auto Args = reinterpret_cast<uint64_t*>(Data);
      struct timespec Now {};
      VDSOHandlers::ClockGetTimePtr(CLOCK_REALTIME_COARSE, &Now);
      if (Args[0]) {
        *reinterpret_cast<time_t*>(Args[0]) = Now.tv_sec;
      }
      Args[1] = Now.tv_sec;
    }

    FEX_VDSO_NOFP_ATTR static void gettimeofday(void* Data) {
      auto Args = reinterpret_cast<uint64_t*>(Data);
      Args[2] = VDSOHandlers::GetTimeOfDayPtr(reinterpret_cast<struct timeval*>(Args[0]), reinterpret_cast<struct timezone*>(Args[1]));
      if (IsEFAULT(Args[2]) && MakeWritable(Args[0], sizeof(struct timeval)) && MakeWritable(Args[1], sizeof(struct timezone))) {
        Args[2] = VDSOHandlers::GetTimeOfDayPtr(reinterpret_cast<struct timeval*>(Args[0]), reinterpret_cast<struct timezone*>(Args[1]));
      }
    }

    FEX_VDSO_NOFP_ATTR static void clock_gettime(void* Data) {
      auto Args = reinterpret_cast<uint64_t*>(Data);
      Args[2] = VDSOHandlers::ClockGetTimePtr(static_cast<clockid_t>(Args[0]), reinterpret_cast<struct timespec*>(Args[1]));
      if (IsEFAULT(Args[2]) && MakeWritable(Args[1], sizeof(struct timespec))) {
        Args[2] = VDSOHandlers::ClockGetTimePtr(static_cast<clockid_t>(Args[0]), reinterpret_cast<struct timespec*>(Args[1]));
      }
    }

    FEX_VDSO_NOFP_ATTR static void clock_getres(void* Data) {
      auto Args = reinterpret_cast<uint64_t*>(Data);
      Args[2] = VDSOHandlers::ClockGetResPtr(static_cast<clockid_t>(Args[0]), reinterpret_cast<struct timespec*>(Args[1]));
      if (IsEFAULT(Args[2]) && MakeWritable(Args[1], sizeof(struct timespec))) {
        Args[2] = VDSOHandlers::ClockGetResPtr(static_cast<clockid_t>(Args[0]), reinterpret_cast<struct timespec*>(Args[1]));
      }
    }

    static void getrandom(void* Data) {
      auto Args = reinterpret_cast<uint64_t*>(Data);
      Args[5] = VDSOHandlers::GetRandomPtr(reinterpret_cast<void*>(Args[0]), Args[1], static_cast<uint32_t>(Args[2]),
                                           reinterpret_cast<void*>(Args[3]), Args[4]);
      if (ShouldRepeatGetRandom(Args[5], Args[0], Args[1])) {
        Args[5] = VDSOHandlers::GetRandomPtr(reinterpret_cast<void*>(Args[0]), Args[1], static_cast<uint32_t>(Args[2]),
                                             reinterpret_cast<void*>(Args[3]), Args[4]);
      }
    }
  } // namespace VDSO
} // namespace x64

namespace x32 {
  using HLE::x32::old_time32_t;
  using HLE::x32::timespec32;
  using HLE::x32::timeval32;

  template<typename T>
  FEX_VDSO_NOFP_ATTR static T* Pointer(uint32_t Arg) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(Arg));
  }

  // In place of the first argument, so read all of them before.
  static void SetResult(uint32_t* Args, int Result) {
    Args[0] = Result == -1 ? -errno : Result;
  }

  namespace glibc {
    static void time(void* Data) {
      auto Args = reinterpret_cast<uint32_t*>(Data);
      const time_t Host = ::time(nullptr);
      if (Args[0]) {
        *Pointer<old_time32_t>(Args[0]) = Host;
      }
      Args[0] = Host;
    }

    static void gettimeofday(void* Data) {
      auto Args = reinterpret_cast<uint32_t*>(Data);
      auto tv = Pointer<timeval32>(Args[0]);

      struct timeval tv64 {};
      const int Result = ::gettimeofday(tv ? &tv64 : nullptr, Pointer<struct timezone>(Args[1]));
      SetResult(Args, Result);
      if (Result != -1 && tv) {
        *tv = tv64;
      }
    }

    static void clock_gettime(void* Data) {
      auto Args = reinterpret_cast<uint32_t*>(Data);
      auto tp = Pointer<timespec32>(Args[1]);

      struct timespec tp64 {};
      const int Result = ::clock_gettime(static_cast<clockid_t>(Args[0]), &tp64);
      SetResult(Args, Result);
      if (Result == -1) {
        return;
      }
      if (!tp) {
        Args[0] = -EFAULT;
        return;
      }
      *tp = tp64;
    }

    static void clock_gettime64(void* Data) {
      auto Args = reinterpret_cast<uint32_t*>(Data);
      const auto Clock = static_cast<clockid_t>(Args[0]);
      SetResult(Args, ::clock_gettime(Clock, Pointer<struct timespec>(Args[1])));
      if (static_cast<int>(Args[0]) == -EFAULT && MakeWritable(Args[1], sizeof(struct timespec))) {
        SetResult(Args, ::clock_gettime(Clock, Pointer<struct timespec>(Args[1])));
      }
    }

    static void clock_getres(void* Data) {
      auto Args = reinterpret_cast<uint32_t*>(Data);
      auto tp = Pointer<timespec32>(Args[1]);

      struct timespec tp64 {};
      const int Result = ::clock_getres(static_cast<clockid_t>(Args[0]), &tp64);
      SetResult(Args, Result);
      if (Result != -1 && tp) {
        *tp = tp64;
      }
    }

    static void clock_getres_time64(void* Data) {
      auto Args = reinterpret_cast<uint32_t*>(Data);
      const auto Clock = static_cast<clockid_t>(Args[0]);
      SetResult(Args, ::clock_getres(Clock, Pointer<struct timespec>(Args[1])));
      if (static_cast<int>(Args[0]) == -EFAULT && MakeWritable(Args[1], sizeof(struct timespec))) {
        SetResult(Args, ::clock_getres(Clock, Pointer<struct timespec>(Args[1])));
      }
    }
  } // namespace glibc

  namespace VDSO {
    // Writes the fields one by one: the conversions of these types aren't compiled without FP and SIMD.
    FEX_VDSO_NOFP_ATTR static void time(void* Data) {
      auto Args = reinterpret_cast<uint32_t*>(Data);
      struct timespec Now {};
      VDSOHandlers::ClockGetTimePtr(CLOCK_REALTIME_COARSE, &Now);
      if (Args[0]) {
        *Pointer<old_time32_t>(Args[0]) = Now.tv_sec;
      }
      Args[0] = Now.tv_sec;
    }

    FEX_VDSO_NOFP_ATTR static void gettimeofday(void* Data) {
      auto Args = reinterpret_cast<uint32_t*>(Data);
      auto tv = Pointer<timeval32>(Args[0]);

      struct timeval tv64 {};
      const int Result = VDSOHandlers::GetTimeOfDayPtr(tv ? &tv64 : nullptr, Pointer<struct timezone>(Args[1]));
      Args[0] = Result;
      if (Result == 0 && tv) {
        tv->tv_sec = tv64.tv_sec;
        tv->tv_usec = tv64.tv_usec;
      }
    }

    FEX_VDSO_NOFP_ATTR static void clock_gettime(void* Data) {
      auto Args = reinterpret_cast<uint32_t*>(Data);
      auto tp = Pointer<timespec32>(Args[1]);

      struct timespec tp64 {};
      const int Result = VDSOHandlers::ClockGetTimePtr(static_cast<clockid_t>(Args[0]), &tp64);
      Args[0] = Result;
      if (Result != 0) {
        return;
      }
      if (!tp) {
        Args[0] = -EFAULT;
        return;
      }
      tp->tv_sec = tp64.tv_sec;
      tp->tv_nsec = tp64.tv_nsec;
    }

    FEX_VDSO_NOFP_ATTR static void clock_gettime64(void* Data) {
      auto Args = reinterpret_cast<uint32_t*>(Data);
      const auto Clock = static_cast<clockid_t>(Args[0]);
      Args[0] = VDSOHandlers::ClockGetTimePtr(Clock, Pointer<struct timespec>(Args[1]));
      if (static_cast<int>(Args[0]) == -EFAULT && MakeWritable(Args[1], sizeof(struct timespec))) {
        Args[0] = VDSOHandlers::ClockGetTimePtr(Clock, Pointer<struct timespec>(Args[1]));
      }
    }

    FEX_VDSO_NOFP_ATTR static void clock_getres(void* Data) {
      auto Args = reinterpret_cast<uint32_t*>(Data);
      auto tp = Pointer<timespec32>(Args[1]);

      struct timespec tp64 {};
      const int Result = VDSOHandlers::ClockGetResPtr(static_cast<clockid_t>(Args[0]), &tp64);
      Args[0] = Result;
      if (Result == 0 && tp) {
        tp->tv_sec = tp64.tv_sec;
        tp->tv_nsec = tp64.tv_nsec;
      }
    }

    FEX_VDSO_NOFP_ATTR static void clock_getres_time64(void* Data) {
      auto Args = reinterpret_cast<uint32_t*>(Data);
      const auto Clock = static_cast<clockid_t>(Args[0]);
      Args[0] = VDSOHandlers::ClockGetResPtr(Clock, Pointer<struct timespec>(Args[1]));
      if (static_cast<int>(Args[0]) == -EFAULT && MakeWritable(Args[1], sizeof(struct timespec))) {
        Args[0] = VDSOHandlers::ClockGetResPtr(Clock, Pointer<struct timespec>(Args[1]));
      }
    }
  } // namespace VDSO
} // namespace x32

class VDSOParser final {
public:
  VDSOParser(const uint8_t* HeaderBase);

  void* FindSymbol(std::string_view Name) const {
    auto it = Symbols.find(Name);
    if (it == Symbols.end()) {
      return nullptr;
    }
    return it->second;
  }
private:
  fextl::map<std::string_view, void*> Symbols;
};

VDSOParser::VDSOParser(const uint8_t* HeaderBase) {
  // Minimal ELF parser that only knows how to scan for dynamic symbols from VDSO.
  auto Header = reinterpret_cast<const Elf64_Ehdr*>(HeaderBase);
  if (Header->e_ident[EI_MAG0] != ELFMAG0 || Header->e_ident[EI_MAG1] != ELFMAG1 || Header->e_ident[EI_MAG2] != ELFMAG2 ||
      Header->e_ident[EI_MAG3] != ELFMAG3 || Header->e_ident[EI_CLASS] != ELFCLASS64 || Header->e_shoff == 0 || Header->e_shnum == 0 ||
      Header->e_shentsize < sizeof(Elf64_Shdr)) {
    LogMan::Msg::DFmt("Couldn't parse host VDSO header. Falling back to glibc implementations.");
    return;
  }

  auto SectionHeaderOffset = Header->e_shoff;
  auto SectionHeaderCount = Header->e_shnum;
  auto SectionHeaders = reinterpret_cast<const Elf64_Shdr*>(&HeaderBase[SectionHeaderOffset]);

  // Scan for the dynamic symbol table and resolve its linked string table via sh_link.
  const Elf64_Shdr* DynamicSymbolHeader {};
  const Elf64_Shdr* DynamicStringHeader {};
  for (size_t i = 0; i < SectionHeaderCount; ++i) {
    if (SectionHeaders[i].sh_type == SHT_DYNSYM) {
      DynamicSymbolHeader = &SectionHeaders[i];
      if (DynamicSymbolHeader->sh_link < SectionHeaderCount && SectionHeaders[DynamicSymbolHeader->sh_link].sh_type == SHT_STRTAB) {
        DynamicStringHeader = &SectionHeaders[DynamicSymbolHeader->sh_link];
      }
      break;
    }
  }

  if (!DynamicSymbolHeader || !DynamicStringHeader) {
    LogMan::Msg::DFmt("Couldn't parse host VDSO symbols. Falling back to glibc implementations.");
    return;
  }

  const size_t NumberOfDynamicSymbols =
    FEXCore::Utils::ComputeVDSOSymbolCount(DynamicSymbolHeader->sh_size, DynamicSymbolHeader->sh_entsize, sizeof(Elf64_Sym));
  const char* DynamicStringTable = reinterpret_cast<const char*>(&HeaderBase[DynamicStringHeader->sh_offset]);
  const size_t DynamicStringSize = static_cast<size_t>(DynamicStringHeader->sh_size);

  const auto LoadBias = FEXCore::Utils::ComputeVDSOLoadBias(
    reinterpret_cast<uint64_t>(HeaderBase),
    std::span {reinterpret_cast<const Elf64_Phdr*>(&HeaderBase[Header->e_phoff]), static_cast<size_t>(Header->e_phnum)});

  // Scan all the symbols and populate the look-up table.
  for (size_t i = 0; i < NumberOfDynamicSymbols; ++i) {
    auto Offset = DynamicSymbolHeader->sh_offset + (i * DynamicSymbolHeader->sh_entsize);
    auto Symbol = reinterpret_cast<const Elf64_Sym*>(&HeaderBase[Offset]);

    if (Symbol->st_info != 0 && Symbol->st_shndx != SHN_UNDEF) {
      const auto Name = FEXCore::Utils::ReadVDSOBoundedString(DynamicStringTable, DynamicStringSize, Symbol->st_name);
      if (Name && !Name->empty()) {
        Symbols[*Name] = reinterpret_cast<void*>(LoadBias + Symbol->st_value);
      }
    }
  }
}

// Finds the functions of the host kernel's vDSO.
static void LoadHostVDSO() {
  // Linux gives the VDSO ELF header base in the auxv value AT_SYSINFO_EHDR.
  auto VDSOHeader = ::getauxval(AT_SYSINFO_EHDR);

  if (!VDSOHeader) {
    // We couldn't load VDSO, fallback to C implementations. Which will still be faster than emulated libc versions.
    LogMan::Msg::IFmt("linux-vdso implementation falling back to libc. Consider enabling VDSO in your kernel.");
    return;
  }

  const auto VDSO = VDSOParser(reinterpret_cast<const uint8_t*>(VDSOHeader));
  // The names on ARM64 and on x86.
  const auto Find = [&VDSO](auto& Pointer, std::string_view KernelName, std::string_view VDSOName) {
    auto Symbol = VDSO.FindSymbol(KernelName);
    if (!Symbol) {
      Symbol = VDSO.FindSymbol(VDSOName);
    }
    Pointer = reinterpret_cast<std::remove_reference_t<decltype(Pointer)>>(Symbol);
  };
  Find(VDSOHandlers::GetTimeOfDayPtr, "__kernel_gettimeofday", "__vdso_gettimeofday");
  Find(VDSOHandlers::ClockGetTimePtr, "__kernel_clock_gettime", "__vdso_clock_gettime");
  Find(VDSOHandlers::ClockGetResPtr, "__kernel_clock_getres", "__vdso_clock_getres");
  Find(VDSOHandlers::GetRandomPtr, "__kernel_getrandom", "__vdso_getrandom");
}

// getcpu isn't here, as the guest's vDSO has code of its own for it.
constexpr static std::array<ThunkedFunction, 5> Functions64 {{
  // sha256(libVDSO:time)
  {"__vdso_time", 1, {{0x37, 0x63, 0x46, 0xb0, 0x79, 0x06, 0x5f, 0x9d, 0x00, 0xb6, 0x8d, 0xfd, 0x9e, 0x4a, 0x62, 0xcd,
                       0x1e, 0x6c, 0xcc, 0x22, 0xcd, 0xb2, 0xc0, 0x17, 0x7d, 0x42, 0x6a, 0x40, 0xd1, 0xeb, 0xfa, 0xe0}}},
  // sha256(libVDSO:gettimeofday)
  {"__vdso_gettimeofday", 2, {{0x77, 0x2a, 0xde, 0x1c, 0x13, 0x2d, 0xe9, 0x48, 0xaf, 0xe0, 0xba, 0xcc, 0x6a, 0x89, 0xff, 0xca,
                               0x4a, 0xdc, 0xd5, 0x63, 0x2c, 0xc5, 0x62, 0x8b, 0x5d, 0xde, 0x0b, 0x15, 0x35, 0xc6, 0xc7, 0x14}}},
  // sha256(libVDSO:clock_gettime)
  {"__vdso_clock_gettime", 2, {{0x3c, 0x96, 0x9b, 0x2d, 0xc3, 0xad, 0x2b, 0x3b, 0x9c, 0x4e, 0x4d, 0xca, 0x1c, 0xe8, 0x18, 0x4a,
                                0x12, 0x8a, 0xe4, 0xc1, 0x56, 0x92, 0x73, 0xce, 0x65, 0x85, 0x5f, 0x65, 0x7e, 0x94, 0x26, 0xbe}}},
  // sha256(libVDSO:clock_getres)
  {"__vdso_clock_getres", 2, {{0xe4, 0xa1, 0xf6, 0x23, 0x35, 0xae, 0xb7, 0xb6, 0xb0, 0x37, 0xc5, 0xc3, 0xa3, 0xfd, 0xbf, 0xa2,
                               0xa1, 0xc8, 0x95, 0x78, 0xe5, 0x76, 0x86, 0xdb, 0x3e, 0x6c, 0x54, 0xd5, 0x02, 0x60, 0xd8, 0x6d}}},
  // sha256(libVDSO:getrandom)
  {"__vdso_getrandom", 5, {{0xf8, 0x03, 0xe2, 0x70, 0xe3, 0xf1, 0xbb, 0xc1, 0x7d, 0xa7, 0x8b, 0xb3, 0x1f, 0x3e, 0xbd, 0xc6,
                            0x8a, 0x50, 0xd3, 0x4a, 0x1f, 0xb3, 0x4b, 0x7e, 0x32, 0xcb, 0x1e, 0x18, 0x3b, 0x7c, 0xeb, 0x4b}}},
}};

constexpr static std::array<ThunkedFunction, 6> Functions32 {{
  // sha256(libVDSO:time)
  {"__vdso_time", 1, {{0x37, 0x63, 0x46, 0xb0, 0x79, 0x06, 0x5f, 0x9d, 0x00, 0xb6, 0x8d, 0xfd, 0x9e, 0x4a, 0x62, 0xcd,
                       0x1e, 0x6c, 0xcc, 0x22, 0xcd, 0xb2, 0xc0, 0x17, 0x7d, 0x42, 0x6a, 0x40, 0xd1, 0xeb, 0xfa, 0xe0}}},
  // sha256(libVDSO:gettimeofday)
  {"__vdso_gettimeofday", 2, {{0x77, 0x2a, 0xde, 0x1c, 0x13, 0x2d, 0xe9, 0x48, 0xaf, 0xe0, 0xba, 0xcc, 0x6a, 0x89, 0xff, 0xca,
                               0x4a, 0xdc, 0xd5, 0x63, 0x2c, 0xc5, 0x62, 0x8b, 0x5d, 0xde, 0x0b, 0x15, 0x35, 0xc6, 0xc7, 0x14}}},
  // sha256(libVDSO:clock_gettime)
  {"__vdso_clock_gettime", 2, {{0x3c, 0x96, 0x9b, 0x2d, 0xc3, 0xad, 0x2b, 0x3b, 0x9c, 0x4e, 0x4d, 0xca, 0x1c, 0xe8, 0x18, 0x4a,
                                0x12, 0x8a, 0xe4, 0xc1, 0x56, 0x92, 0x73, 0xce, 0x65, 0x85, 0x5f, 0x65, 0x7e, 0x94, 0x26, 0xbe}}},
  // sha256(libVDSO:clock_getres)
  {"__vdso_clock_getres", 2, {{0xe4, 0xa1, 0xf6, 0x23, 0x35, 0xae, 0xb7, 0xb6, 0xb0, 0x37, 0xc5, 0xc3, 0xa3, 0xfd, 0xbf, 0xa2,
                               0xa1, 0xc8, 0x95, 0x78, 0xe5, 0x76, 0x86, 0xdb, 0x3e, 0x6c, 0x54, 0xd5, 0x02, 0x60, 0xd8, 0x6d}}},
  // sha256(libVDSO:clock_gettime64)
  {"__vdso_clock_gettime64", 2, {{0xba, 0xe9, 0x6d, 0x30, 0xc0, 0x68, 0xc6, 0xd7, 0x59, 0x04, 0xf7, 0x10, 0x06, 0x72, 0x88, 0xfd,
                                  0x4c, 0x57, 0x0f, 0x31, 0xa5, 0xea, 0xa9, 0xb9, 0xd3, 0x8d, 0x03, 0x81, 0x50, 0x16, 0x22, 0x71}}},
  // sha256(libVDSO:clock_getres_time64)
  {"__vdso_clock_getres_time64", 2, {{0x99, 0xd0, 0x78, 0x96, 0xea, 0xa8, 0x74, 0x56, 0x89, 0xe9, 0xfc, 0x1e, 0xb4, 0x98, 0xfc, 0x8d,
                                      0x37, 0x30, 0x56, 0x48, 0x2a, 0xca, 0x08, 0x2e, 0xf6, 0xf8, 0xcb, 0xb1, 0x6d, 0x67, 0x92, 0xaa}}},
}};

static std::span<const ThunkedFunction> GetFunctions(bool Is64Bit) {
  return Is64Bit ? std::span<const ThunkedFunction> {Functions64} : std::span<const ThunkedFunction> {Functions32};
}

static std::array<FEXCore::IR::ThunkDefinition, std::max(Functions64.size(), Functions32.size())> VDSODefinitions;
static size_t NumVDSODefinitions {};

static void SetThunks(bool Is64Bit) {
  // Linux ARM64 kernel vDSO timekeeping helpers are built with -mgeneral-regs-only,
  // are non-blocking, and never touch FP/SIMD registers or FPCR. Only enable the NoFP
  // leaf fast path when the corresponding kernel vDSO symbol was actually resolved
  // (never for glibc fallbacks, which may use SIMD or PLT lazy resolution).
#ifdef ARCHITECTURE_arm64
  constexpr bool KernelIsNoFPLeaf = true;
#else
  constexpr bool KernelIsNoFPLeaf = false;
#endif
  const auto Functions = GetFunctions(Is64Bit);
  NumVDSODefinitions = Functions.size();
  const auto Set = [Functions](size_t Index, bool InKernel, bool IsNoFPLeaf, HandlerPtr Kernel, HandlerPtr Libc) {
    VDSODefinitions[Index] = {
      .Sum = Functions[Index].Thunk,
      .ThunkFunction = InKernel ? Kernel : Libc,
      .IsNoFPLeaf = InKernel && IsNoFPLeaf,
    };
  };

  const bool HasClockGetTime = VDSOHandlers::ClockGetTimePtr != nullptr;
  const bool HasGetTimeOfDay = VDSOHandlers::GetTimeOfDayPtr != nullptr;
  const bool HasClockGetRes = VDSOHandlers::ClockGetResPtr != nullptr;
  if (Is64Bit) {
    Set(0, HasClockGetTime, KernelIsNoFPLeaf, x64::VDSO::time, x64::glibc::time);
    Set(1, HasGetTimeOfDay, KernelIsNoFPLeaf, x64::VDSO::gettimeofday, x64::glibc::gettimeofday);
    Set(2, HasClockGetTime, KernelIsNoFPLeaf, x64::VDSO::clock_gettime, x64::glibc::clock_gettime);
    Set(3, HasClockGetRes, KernelIsNoFPLeaf, x64::VDSO::clock_getres, x64::glibc::clock_getres);
    Set(4, VDSOHandlers::GetRandomPtr != nullptr, false, x64::VDSO::getrandom, x64::glibc::getrandom);
  } else {
    Set(0, HasClockGetTime, KernelIsNoFPLeaf, x32::VDSO::time, x32::glibc::time);
    Set(1, HasGetTimeOfDay, KernelIsNoFPLeaf, x32::VDSO::gettimeofday, x32::glibc::gettimeofday);
    Set(2, HasClockGetTime, KernelIsNoFPLeaf, x32::VDSO::clock_gettime, x32::glibc::clock_gettime);
    Set(3, HasClockGetRes, KernelIsNoFPLeaf, x32::VDSO::clock_getres, x32::glibc::clock_getres);
    Set(4, HasClockGetTime, KernelIsNoFPLeaf, x32::VDSO::clock_gettime64, x32::glibc::clock_gettime64);
    Set(5, HasClockGetRes, KernelIsNoFPLeaf, x32::VDSO::clock_getres_time64, x32::glibc::clock_getres_time64);
  }
}

void UnloadVDSOMapping(FEXCore::Core::InternalThreadState* Thread, FEX::HLE::SyscallHandler* const Handler, const VDSOMapping& Mapping) {
  if (Mapping.VDSOBase) {
    Handler->GuestMunmap(Thread, Mapping.VDSOBase, Mapping.VDSOSize);
  }
}

VDSOMapping LoadVDSO(FEXCore::Core::InternalThreadState* Thread, bool Is64Bit, FEX::HLE::SyscallHandler* const Handler) {
  LoadHostVDSO();
  SetThunks(Is64Bit);

  const auto Image = BuildVDSOImage(Is64Bit, GetFunctions(Is64Bit));

  // Scan top down and try to allocate a host-page-aligned location. The code for returning from a signal has to be in the lower 32 bits of
  // the memory space for 32-bit guests.
  const auto ScanPlan = FEXCore::Utils::ComputeVDSOScanPlan(Is64Bit, FEXCore::Allocator::GetHostVABits(), Image.Data.size(),
                                                            FEXCore::Utils::NormalizeVDSOHostPageSize(sysconf(_SC_PAGESIZE)));
  void* Base = FEXCore::Utils::ScanVDSOTopDown(ScanPlan, [&](uint64_t Hint, uint64_t MapSize) {
    return Handler->GuestMmap(Is64Bit, Thread, reinterpret_cast<void*>(Hint), MapSize, PROT_READ | PROT_WRITE,
                              MAP_FIXED_NOREPLACE | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  });
  if (FEX::HLE::HasSyscallError(Base)) {
    // The process has nothing else in its memory yet, so there is no memory for the program either.
    ERROR_AND_DIE_FMT("Couldn't map the vDSO: {}", strerror(-static_cast<int>(reinterpret_cast<intptr_t>(Base))));
  }

  FEXCore::Allocator::VirtualName("FEXMem_VDSO", Base, ScanPlan.MapSize);
  memcpy(Base, Image.Data.data(), Image.Data.size());
  Handler->GuestMprotect(Thread, Base, ScanPlan.MapSize, PROT_READ | PROT_EXEC);

  const auto Address = [Base](uint32_t Offset) -> void* {
    return Offset ? reinterpret_cast<uint8_t*>(Base) + Offset : nullptr;
  };
  VDSOPointers.VDSO_Base = Base;
  VDSOPointers.VDSO_kernel_sigreturn = Address(Image.SigReturn);
  VDSOPointers.VDSO_kernel_rt_sigreturn = Address(Image.RTSigReturn);
  VDSOPointers.VDSO_FEX_CallbackRET = Address(Image.CallbackRet);

  return {.VDSOBase = Base, .VDSOSize = ScanPlan.MapSize};
}

uint64_t GetVSyscallEntry(const void* VDSOBase) {
  // Extract the vsyscall location from the VDSO header.
  return reinterpret_cast<uint64_t>(VDSOBase) + reinterpret_cast<const Elf32_Ehdr*>(VDSOBase)->e_entry;
}

std::span<const FEXCore::IR::ThunkDefinition> GetVDSOThunkDefinitions() {
  return std::span {VDSODefinitions}.first(NumVDSODefinitions);
}

const VDSOEntrypoints& GetVDSOSymbols() {
  return VDSOPointers;
}
} // namespace FEX::VDSO
