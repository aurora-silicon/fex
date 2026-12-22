// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace FEXCore::WinCRTIO {

inline constexpr int32_t NTSTATUS_END_OF_FILE = static_cast<int32_t>(0xC0000011U);

inline constexpr uint32_t WIN_FILE_READ_ATTRIBUTES = 0x00000080U;
inline constexpr uint32_t WIN_DELETE = 0x00010000U;
inline constexpr uint32_t WIN_SYNCHRONIZE = 0x00100000U;

inline constexpr uint32_t WIN_FILE_ATTRIBUTE_NORMAL = 0x00000080U;
// Valid CreateFileW attribute bits (excluding DIRECTORY, DEVICE, REPARSE_POINT).
inline constexpr uint32_t WIN_FILE_ATTRIBUTE_CREATE_MASK = 0x00007BA7U;

inline constexpr uint32_t WIN_FILE_FLAG_BACKUP_SEMANTICS = 0x02000000U;
inline constexpr uint32_t WIN_FILE_FLAG_DELETE_ON_CLOSE = 0x04000000U;
inline constexpr uint32_t WIN_FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000U;
inline constexpr uint32_t WIN_FILE_FLAG_RANDOM_ACCESS = 0x10000000U;
inline constexpr uint32_t WIN_FILE_FLAG_NO_BUFFERING = 0x20000000U;
inline constexpr uint32_t WIN_FILE_FLAG_WRITE_THROUGH = 0x80000000U;

inline constexpr uint32_t NT_FILE_WRITE_THROUGH = 0x00000002U;
inline constexpr uint32_t NT_FILE_SEQUENTIAL_ONLY = 0x00000004U;
inline constexpr uint32_t NT_FILE_NO_INTERMEDIATE_BUFFERING = 0x00000008U;
inline constexpr uint32_t NT_FILE_SYNCHRONOUS_IO_NONALERT = 0x00000020U;
inline constexpr uint32_t NT_FILE_RANDOM_ACCESS = 0x00000800U;
inline constexpr uint32_t NT_FILE_DELETE_ON_CLOSE = 0x00001000U;
inline constexpr uint32_t NT_FILE_OPEN_FOR_BACKUP_INTENT = 0x00004000U;

struct CreateFileNTParams {
  uint32_t DesiredAccess {};
  uint32_t FileAttributes {};
  uint32_t CreateOptions {};
};

// Translates CRT open flags (_O_RDONLY=0, _O_WRONLY=1, _O_RDWR=2) into Win32 access rights.
// Masking by (RdOnly | WrOnly | RdWr) is required because _O_RDONLY is 0 and cannot be tested with bitwise AND.
constexpr uint32_t TranslateOpenFlagToAccess(int OpenFlag, int RdOnly, int WrOnly, int RdWr, uint32_t GenericRead, uint32_t GenericWrite) {
  const int AccessMode = OpenFlag & (RdOnly | WrOnly | RdWr);
  if (AccessMode == RdOnly) {
    return GenericRead;
  }
  if (AccessMode == WrOnly) {
    return GenericWrite;
  }
  if (AccessMode == RdWr) {
    return GenericRead | GenericWrite;
  }
  return 0;
}

// Translates CRT _SH_DENY* sharing flags into Win32 FILE_SHARE_* flags.
constexpr uint32_t TranslateShareFlagToWin32(int ShareFlag, int DenyRW, int DenyWR, int DenyRD, uint32_t ShareRead, uint32_t ShareWrite) {
  if (ShareFlag == DenyRW) {
    return 0;
  }
  if (ShareFlag == DenyWR) {
    return ShareRead;
  }
  if (ShareFlag == DenyRD) {
    return ShareWrite;
  }
  return ShareRead | ShareWrite;
}

// Splits Win32 CreateFileW DesiredAccess and dwFlagsAndAttributes into the distinct
// NtCreateFile DesiredAccess, FileAttributes, and CreateOptions parameters.
constexpr CreateFileNTParams TranslateCreateFileParams(uint32_t DesiredAccess, uint32_t FlagsAndAttributes) {
  uint32_t NTCreateOptions = NT_FILE_SYNCHRONOUS_IO_NONALERT;
  if (FlagsAndAttributes & WIN_FILE_FLAG_BACKUP_SEMANTICS) {
    NTCreateOptions |= NT_FILE_OPEN_FOR_BACKUP_INTENT;
  }
  if (FlagsAndAttributes & WIN_FILE_FLAG_DELETE_ON_CLOSE) {
    NTCreateOptions |= NT_FILE_DELETE_ON_CLOSE;
  }
  if (FlagsAndAttributes & WIN_FILE_FLAG_NO_BUFFERING) {
    NTCreateOptions |= NT_FILE_NO_INTERMEDIATE_BUFFERING;
  }
  if (FlagsAndAttributes & WIN_FILE_FLAG_RANDOM_ACCESS) {
    NTCreateOptions |= NT_FILE_RANDOM_ACCESS;
  }
  if (FlagsAndAttributes & WIN_FILE_FLAG_SEQUENTIAL_SCAN) {
    NTCreateOptions |= NT_FILE_SEQUENTIAL_ONLY;
  }
  if (FlagsAndAttributes & WIN_FILE_FLAG_WRITE_THROUGH) {
    NTCreateOptions |= NT_FILE_WRITE_THROUGH;
  }

  uint32_t NTFileAttributes = FlagsAndAttributes & WIN_FILE_ATTRIBUTE_CREATE_MASK;
  if (NTFileAttributes == 0) {
    NTFileAttributes = WIN_FILE_ATTRIBUTE_NORMAL;
  }

  uint32_t NTDesiredAccess = DesiredAccess | WIN_FILE_READ_ATTRIBUTES | WIN_SYNCHRONIZE;
  if (FlagsAndAttributes & WIN_FILE_FLAG_DELETE_ON_CLOSE) {
    NTDesiredAccess |= WIN_DELETE;
  }

  return {
    .DesiredAccess = NTDesiredAccess,
    .FileAttributes = NTFileAttributes,
    .CreateOptions = NTCreateOptions,
  };
}

struct NTTransferResult {
  bool Success {};
  uint32_t BytesTransferred {};
  bool IsEOF {};
};

// Translates synchronous NtReadFile status + IOSB.Information to Win32 ReadFile semantics:
// STATUS_END_OF_FILE succeeds with 0 bytes read; failures clear BytesTransferred.
constexpr NTTransferResult TranslateNTReadResult(int32_t Status, uintptr_t IosbInformation) {
  if (Status == NTSTATUS_END_OF_FILE) {
    return {.Success = true, .BytesTransferred = 0, .IsEOF = true};
  }
  if (Status >= 0) {
    return {.Success = true, .BytesTransferred = static_cast<uint32_t>(IosbInformation), .IsEOF = false};
  }
  return {.Success = false, .BytesTransferred = 0, .IsEOF = false};
}

// Translates synchronous NtWriteFile status + IOSB.Information to Win32 WriteFile semantics:
// failures clear BytesTransferred so callers never observe uninitialized stack data.
constexpr NTTransferResult TranslateNTWriteResult(int32_t Status, uintptr_t IosbInformation) {
  if (Status >= 0) {
    return {.Success = true, .BytesTransferred = static_cast<uint32_t>(IosbInformation), .IsEOF = false};
  }
  return {.Success = false, .BytesTransferred = 0, .IsEOF = false};
}

// Overflow-checked seek position computation; returns nullopt for negative targets or overflow.
constexpr std::optional<int64_t> ComputeSeekTarget(int64_t BasePos, int64_t Distance) {
  constexpr int64_t MaxI64 = (std::numeric_limits<int64_t>::max)();
  constexpr int64_t MinI64 = (std::numeric_limits<int64_t>::min)();
  if ((Distance > 0 && BasePos > MaxI64 - Distance) || (Distance < 0 && BasePos < MinI64 - Distance)) {
    return std::nullopt;
  }
  const int64_t Target = BasePos + Distance;
  if (Target < 0) {
    return std::nullopt;
  }
  return Target;
}

constexpr bool IsValidFDIndex(int FileHandle, size_t TableSize) {
  return FileHandle >= 0 && static_cast<size_t>(FileHandle) < TableSize;
}

// Transfers ElementSize * Count bytes in <= INT32_MAX-byte chunks and returns whole elements transferred.
template<typename TransferChunkFn>
inline size_t StreamTransferElements(size_t ElementSize, size_t Count, TransferChunkFn&& TransferChunk) {
  if (ElementSize == 0 || Count == 0) {
    return 0;
  }
  if (ElementSize > (std::numeric_limits<size_t>::max)() / Count) {
    return 0;
  }

  const size_t TotalBytes = ElementSize * Count;
  constexpr size_t MaxChunkBytes = 0x7FFFFFFFU;
  size_t TotalTransferred = 0;

  while (TotalTransferred < TotalBytes) {
    const uint32_t ChunkBytes = static_cast<uint32_t>((std::min)(TotalBytes - TotalTransferred, MaxChunkBytes));
    uint32_t Transferred = 0;
    if (!TransferChunk(TotalTransferred, ChunkBytes, Transferred) || Transferred == 0) {
      break;
    }
    TotalTransferred += Transferred;
    if (Transferred < ChunkBytes) {
      break;
    }
  }

  return TotalTransferred / ElementSize;
}

// Implements C99 vsnprintf truncation and Count == 0 length-query semantics on top of legacy _vsnprintf.
template<typename FormatFn, typename MeasureFn>
inline int SafeVsnprintfAdapter(char* Dest, size_t Count, FormatFn&& FormatInto, MeasureFn&& MeasureLen) {
  if (Count == 0 || !Dest) {
    return MeasureLen();
  }

  int Ret = FormatInto(Dest, Count);
  if (Ret < 0) {
    Dest[Count - 1] = '\0';
    return MeasureLen();
  }
  if (static_cast<size_t>(Ret) >= Count) {
    Dest[Count - 1] = '\0';
  }
  return Ret;
}

} // namespace FEXCore::WinCRTIO
