// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <elf.h>
#include <limits>
#include <span>

namespace FEX::Loader {
struct ELFLoadLayout {
  size_t PageSize {FEXCore::Utils::FEX_PAGE_SIZE};

  constexpr uint64_t Start(uint64_t Address) const {
    return FEXCore::AlignDownPowerOf2(Address, PageSize);
  }

  constexpr uint64_t End(uint64_t Address) const {
    return FEXCore::AlignUpPowerOf2(Address, PageSize);
  }

  constexpr uint64_t Offset(uint64_t Address) const {
    return Address - Start(Address);
  }

  // A direct file mapping needs matching offsets within a host page. Rounding a
  // later MAP_FIXED segment down must never replace part of an earlier segment.
  // Keep the existing guest layout for images that need subpage emulation.
  static constexpr ELFLoadLayout ForImage(std::span<const Elf64_Phdr> Headers, size_t HostPageSize) {
    if (HostPageSize <= FEXCore::Utils::FEX_PAGE_SIZE || !std::has_single_bit(HostPageSize)) {
      return {};
    }

    const ELFLoadLayout Host {HostPageSize};
    uint64_t PreviousEnd {};
    bool HasLoad {};
    for (const auto& Header : Headers) {
      // An interpreter may load libraries built for a smaller page size.
      if (Header.p_type == PT_INTERP) {
        return {};
      }
      if (Header.p_type == PT_GNU_RELRO) {
        // Rounding the end down in libc must not leave a protected page writable.
        if (Header.p_memsz > std::numeric_limits<uint64_t>::max() - Header.p_vaddr || Host.Offset(Header.p_vaddr + Header.p_memsz) != 0) {
          return {};
        }
      }
      if (Header.p_type != PT_LOAD) {
        continue;
      }
      HasLoad = true;
      if (Header.p_align < HostPageSize || !std::has_single_bit(Header.p_align) || Header.p_filesz > Header.p_memsz ||
          Header.p_memsz > std::numeric_limits<uint64_t>::max() - Header.p_vaddr ||
          Host.Offset(Header.p_vaddr) != Host.Offset(Header.p_offset) || Host.Start(Header.p_vaddr) < PreviousEnd) {
        return {};
      }
      const uint64_t End = Header.p_vaddr + Header.p_memsz;
      PreviousEnd = Host.End(End);
      if (PreviousEnd < End) {
        return {};
      }
    }
    return HasLoad ? Host : ELFLoadLayout {};
  }
};
} // namespace FEX::Loader
