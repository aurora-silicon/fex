// SPDX-License-Identifier: MIT
#define _FILE_DEFINED
struct FILE;
#define _SECIMP
#define _CRTIMP

#include <memory>
#include <vector>
#include <mutex>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <cerrno>
#include <io.h>
#include <ctype.h>
#include <stdarg.h>
#include <wchar.h>
#include <windef.h>
#include <winternl.h>
#include <winbase.h>
#include <winerror.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <handleapi.h>
#include <fileapi.h>
#include <errhandlingapi.h>
#include <wine/debug.h>
#include "../Priv.h"
#include <FEXCore/Utils/WinCRTIOHelpers.h>

struct FILE {
  HANDLE Handle {INVALID_HANDLE_VALUE};
  int FileHandle {-1};
  bool Append {false};

  FILE(HANDLE Handle, int FileHandle, bool Append)
    : Handle {Handle}
    , FileHandle {FileHandle}
    , Append {Append} {}

  ~FILE() {
    CloseHandle(Handle);
  }
};

namespace {
std::mutex FileTableLock;
std::vector<std::unique_ptr<FILE>> OpenFileTable;
std::vector<int> FreeFileHandles;


int ErrnoReturn(int Value) {
  errno = Value;
  return -1;
}

DWORD OpenFlagToAccess(int OpenFlag) {
  return FEXCore::WinCRTIO::TranslateOpenFlagToAccess(OpenFlag, _O_RDONLY, _O_WRONLY, _O_RDWR, GENERIC_READ, GENERIC_WRITE);
}

DWORD OpenFlagToCreation(int OpenFlag) {
  if ((OpenFlag & (_O_TRUNC | _O_CREAT)) == (_O_TRUNC | _O_CREAT)) {
    return CREATE_ALWAYS;
  }
  if ((OpenFlag & (_O_EXCL | _O_CREAT)) == (_O_EXCL | _O_CREAT)) {
    return CREATE_NEW;
  }
  if (OpenFlag & _O_TRUNC) {
    return TRUNCATE_EXISTING;
  }
  if (OpenFlag & _O_CREAT) {
    return OPEN_ALWAYS;
  }
  return OPEN_EXISTING;
}

FILE* AllocateFile(std::unique_ptr<FILE>&& File) {
  std::scoped_lock Lock {FileTableLock};
  int HandleIdx = -1;
  if (!FreeFileHandles.empty()) {
    HandleIdx = FreeFileHandles.back();
    FreeFileHandles.pop_back();
    File->FileHandle = HandleIdx;
    FILE* Ptr = File.get();
    OpenFileTable[static_cast<size_t>(HandleIdx)] = std::move(File);
    return Ptr;
  }
  const size_t Idx = OpenFileTable.size();
  if (Idx >= std::numeric_limits<int>::max()) {
    std::terminate();
  }
  HandleIdx = static_cast<int>(Idx);
  File->FileHandle = HandleIdx;
  FILE* Ptr = File.get();
  OpenFileTable.emplace_back(std::move(File));
  return Ptr;
}

FILE* GetFile(int FileHandle) {
  std::scoped_lock Lock {FileTableLock};
  if (!FEXCore::WinCRTIO::IsValidFDIndex(FileHandle, OpenFileTable.size())) {
    return nullptr;
  }
  return OpenFileTable[FileHandle].get();
}

bool RemoveFile(int FileHandle) {
  std::unique_ptr<FILE> Removed;
  {
    std::scoped_lock Lock {FileTableLock};
    if (!FEXCore::WinCRTIO::IsValidFDIndex(FileHandle, OpenFileTable.size()) || !OpenFileTable[FileHandle]) {
      return false;
    }
    Removed = std::move(OpenFileTable[FileHandle]);
    FreeFileHandles.push_back(FileHandle);
  }
  // CloseHandle runs via ~FILE() after releasing FileTableLock.
  return true;
}

template<typename Fn>
auto WithWidePath(const char* Path, Fn&& Callback) {
  if (Path) {
    // 7-bit ASCII paths (< 0x80) map identically to UTF-16 under all Windows ANSI code pages,
    // avoiding a heap-allocated UNICODE_STRING roundtrip on common paths.
    constexpr size_t StackBufSize = 260;
    wchar_t StackBuf[StackBufSize];
    for (size_t i = 0; i < StackBufSize; ++i) {
      const unsigned char C = static_cast<unsigned char>(Path[i]);
      if (C >= 0x80U) {
        break;
      }
      StackBuf[i] = static_cast<wchar_t>(C);
      if (C == 0) {
        return Callback(StackBuf);
      }
    }
  }
  UNICODE_STRING PathW {};
  if (!RtlCreateUnicodeStringFromAsciiz(&PathW, Path)) {
    return Callback(static_cast<const wchar_t*>(nullptr));
  }
  auto Ret = Callback(PathW.Buffer);
  RtlFreeUnicodeString(&PathW);
  return Ret;
}

FILE* OpenWideFile(const wchar_t* Filename, int OpenFlag, int ShareFlag, int PermMode) {
  DWORD Attrs = 0;
  if ((OpenFlag & _O_CREAT) && !(PermMode & _S_IWRITE)) {
    Attrs = FILE_ATTRIBUTE_READONLY;
  }
  const auto Access = OpenFlagToAccess(OpenFlag);
  const ULONG Sharing =
    FEXCore::WinCRTIO::TranslateShareFlagToWin32(ShareFlag, _SH_DENYRW, _SH_DENYWR, _SH_DENYRD, FILE_SHARE_READ, FILE_SHARE_WRITE);

  HANDLE Handle = CreateFileW(Filename, Access, Sharing, nullptr, OpenFlagToCreation(OpenFlag), Attrs, nullptr);
  if (Handle != INVALID_HANDLE_VALUE) {
    return AllocateFile(std::make_unique<FILE>(Handle, -1, (OpenFlag & _O_APPEND) != 0));
  }

  switch (GetLastError()) {
  case ERROR_FILE_EXISTS: errno = EEXIST; break;
  case ERROR_ACCESS_DENIED: errno = EACCES; break;
  case ERROR_FILE_NOT_FOUND:
  default: errno = ENOENT; break;
  }
  return nullptr;
}

DWORD OriginToMoveMethod(int Origin) {
  switch (Origin) {
  case SEEK_SET: return FILE_BEGIN;
  case SEEK_CUR: return FILE_CURRENT;
  case SEEK_END: return FILE_END;
  }
  UNIMPLEMENTED();
}
} // namespace

// io.h File Operatons
DLLEXPORT_FUNC(int, _wsopen, (const wchar_t* Filename, int OpenFlag, int ShareFlag, ...)) {
  int PermMode = 0;
  if (OpenFlag & _O_CREAT) {
    va_list VA;
    va_start(VA, ShareFlag);
    PermMode = va_arg(VA, int);
    va_end(VA);
  }
  FILE* File = OpenWideFile(Filename, OpenFlag, ShareFlag, PermMode);
  return File ? File->FileHandle : -1;
}

DLLEXPORT_FUNC(int, _wopen, (const wchar_t* Filename, int OpenFlag, ...)) {
  if (OpenFlag & _O_CREAT) {
    va_list VA;
    int PermMode;
    va_start(VA, OpenFlag);
    PermMode = va_arg(VA, int);
    va_end(VA);
    return _wsopen(Filename, OpenFlag, _SH_DENYNO, PermMode);
  }
  return _wsopen(Filename, OpenFlag, _SH_DENYNO);
}

DLLEXPORT_FUNC(int, _sopen, (const char* Filename, int OpenFlag, int ShareFlag, ...)) {
  int PermMode = 0;
  if (OpenFlag & _O_CREAT) {
    va_list VA;
    va_start(VA, ShareFlag);
    PermMode = va_arg(VA, int);
    va_end(VA);
  }
  return WithWidePath(Filename, [&](const wchar_t* FilenameW) -> int {
    if (!FilenameW) {
      return ErrnoReturn(EINVAL);
    }
    FILE* File = OpenWideFile(FilenameW, OpenFlag, ShareFlag, PermMode);
    return File ? File->FileHandle : -1;
  });
}

DLLEXPORT_FUNC(int, _open, (const char* Filename, int OpenFlag, ...)) {
  if (OpenFlag & _O_CREAT) {
    va_list VA;
    int PermMode;
    va_start(VA, OpenFlag);
    PermMode = va_arg(VA, int);
    va_end(VA);
    return _sopen(Filename, OpenFlag, _SH_DENYNO, PermMode);
  }
  return _sopen(Filename, OpenFlag, _SH_DENYNO);
}

DLLEXPORT_FUNC(int, open, (const char* Filename, int OpenFlag, ...)) {
  if (OpenFlag & _O_CREAT) {
    va_list VA;
    int PermMode;
    va_start(VA, OpenFlag);
    PermMode = va_arg(VA, int);
    va_end(VA);
    return _open(Filename, OpenFlag, PermMode);
  }
  return _open(Filename, OpenFlag);
}

DLLEXPORT_FUNC(int, _close, (int FileHandle)) {
  if (!RemoveFile(FileHandle)) {
    return ErrnoReturn(EBADF);
  }
  return 0;
}

int close(int FileHandle) {
  return _close(FileHandle);
}

int64_t _lseeki64(int FileHandle, int64_t Offset, int Origin) {
  FILE* File = GetFile(FileHandle);
  if (!File) {
    return ErrnoReturn(EBADF);
  }
  LARGE_INTEGER Res {};
  if (!SetFilePointerEx(File->Handle, LARGE_INTEGER {.QuadPart = Offset}, &Res, OriginToMoveMethod(Origin))) {
    return ErrnoReturn(EINVAL);
  }
  return Res.QuadPart;
}

DLLEXPORT_FUNC(long, _lseek, (int FileHandle, long Offset, int Origin)) {
  const int64_t Res = _lseeki64(FileHandle, Offset, Origin);
  return Res < 0 ? -1L : static_cast<long>(Res);
}

long lseek(int FileHandle, long Offset, int Origin) {
  return _lseek(FileHandle, Offset, Origin);
}

int64_t _telli64(int FileHandle) {
  return _lseeki64(FileHandle, 0, SEEK_CUR);
}

DLLEXPORT_FUNC(int, _read, (int FileHandle, void* DstBuf, unsigned int MaxCharCount)) {
  FILE* File = GetFile(FileHandle);
  if (!File) {
    return ErrnoReturn(EBADF);
  }
  DWORD Read = 0;
  if (!ReadFile(File->Handle, DstBuf, MaxCharCount, &Read, nullptr)) {
    return ErrnoReturn(EIO);
  }
  return static_cast<int>(Read);
}

int read(int FileHandle, void* DstBuf, unsigned int MaxCharCount) {
  return _read(FileHandle, DstBuf, MaxCharCount);
}

DLLEXPORT_FUNC(int, _write, (int FileHandle, const void* Buf, unsigned int MaxCharCount)) {
  FILE* File = GetFile(FileHandle);
  if (!File) {
    return ErrnoReturn(EBADF);
  }
  DWORD Written = 0;
  if (File->Append && !SetFilePointerEx(File->Handle, LARGE_INTEGER {}, nullptr, FILE_END)) {
    return ErrnoReturn(EIO);
  }
  if (!WriteFile(File->Handle, Buf, MaxCharCount, &Written, nullptr)) {
    return ErrnoReturn(EIO);
  }
  return static_cast<int>(Written);
}

int write(int FileHandle, const void* Buf, unsigned int MaxCharCount) {
  return _write(FileHandle, Buf, MaxCharCount);
}

DLLEXPORT_FUNC(int, ftruncate, (int FileHandle, off_t Length)) {
  FILE* File = GetFile(FileHandle);
  if (!File) {
    return ErrnoReturn(EBADF);
  }
  FILE_END_OF_FILE_INFO Info {.EndOfFile = {.QuadPart = Length}};
  if (!SetFileInformationByHandle(File->Handle, FileEndOfFileInfo, &Info, sizeof(Info))) {
    return ErrnoReturn(EINVAL);
  }
  return 0;
}

int _chsize(int FileHandle, long Length) {
  return ftruncate(FileHandle, Length);
}

DLLEXPORT_FUNC(int, _isatty, (int _FileHandle)) {
  return 0;
}

DLLEXPORT_FUNC(intptr_t, _get_osfhandle, (int _FileHandle)) {
  UNIMPLEMENTED();
}

namespace {
template<typename TChar>
int ModeToOpenFlag(const TChar* Mode) {
  bool HasA = false;
  bool HasR = false;
  bool HasPlus = false;
  bool HasX = false;
  for (const TChar* P = Mode; *P != 0; ++P) {
    switch (*P) {
    case static_cast<TChar>('a'): HasA = true; break;
    case static_cast<TChar>('r'): HasR = true; break;
    case static_cast<TChar>('+'): HasPlus = true; break;
    case static_cast<TChar>('x'): HasX = true; break;
    default: break;
    }
  }
  int OpenFlag = 0;
  if (HasA) {
    OpenFlag |= _O_RDWR | _O_CREAT | _O_APPEND;
  } else if (HasR) {
    OpenFlag |= HasPlus ? _O_RDWR : _O_RDONLY;
  } else {
    OpenFlag |= _O_RDWR | _O_CREAT | _O_TRUNC;
  }
  if (HasX) {
    OpenFlag |= _O_EXCL;
  }
  return OpenFlag;
}
} // namespace

// stdio.h File Operations
DLLEXPORT_FUNC(FILE*, _wfopen, (const wchar_t* __restrict__ Filename, const wchar_t* __restrict__ Mode)) {
  const int OpenFlag = ModeToOpenFlag(Mode);
  return OpenWideFile(Filename, OpenFlag, _SH_DENYNO, _S_IWRITE | _S_IREAD);
}

FILE* fopen(const char* __restrict__ Filename, const char* __restrict__ Mode) {
  const int OpenFlag = ModeToOpenFlag(Mode);
  return WithWidePath(Filename, [&](const wchar_t* FilenameW) -> FILE* {
    if (!FilenameW) {
      errno = EINVAL;
      return nullptr;
    }
    return OpenWideFile(FilenameW, OpenFlag, _SH_DENYNO, _S_IWRITE | _S_IREAD);
  });
}

FILE* fdopen(int _FileHandle, const char* _Mode) {
  UNIMPLEMENTED();
}

int fclose(FILE* File) {
  if (!File || !RemoveFile(File->FileHandle)) {
    errno = EBADF;
    return EOF;
  }
  return 0;
}

DLLEXPORT_FUNC(int, _fseeki64, (FILE * File, _off64_t Offset, int Origin)) {
  if (!File) {
    return ErrnoReturn(EBADF);
  }
  if (!SetFilePointerEx(File->Handle, LARGE_INTEGER {.QuadPart = Offset}, nullptr, OriginToMoveMethod(Origin))) {
    return ErrnoReturn(EINVAL);
  }
  return 0;
}

int fseek(FILE* File, long Offset, int Origin) {
  return _fseeki64(File, Offset, Origin);
}

DLLEXPORT_FUNC(_off64_t, _ftelli64, (FILE * File)) {
  if (!File) {
    return ErrnoReturn(EBADF);
  }
  LARGE_INTEGER Res {};
  if (!SetFilePointerEx(File->Handle, LARGE_INTEGER {}, &Res, FILE_CURRENT)) {
    return ErrnoReturn(EINVAL);
  }
  return Res.QuadPart;
}

long ftell(FILE* File) {
  const _off64_t Pos = _ftelli64(File);
  return Pos < 0 ? -1L : static_cast<long>(Pos);
}

size_t fread(void* __restrict__ DstBuf, size_t ElementSize, size_t Count, FILE* __restrict__ File) {
  if (!File) {
    errno = EBADF;
    return 0;
  }
  auto* Dst = static_cast<uint8_t*>(DstBuf);
  return FEXCore::WinCRTIO::StreamTransferElements(ElementSize, Count, [&](size_t Offset, uint32_t ChunkBytes, uint32_t& OutRead) {
    DWORD Read = 0;
    if (!ReadFile(File->Handle, Dst + Offset, ChunkBytes, &Read, nullptr)) {
      return false;
    }
    OutRead = Read;
    return true;
  });
}

size_t fwrite(const void* __restrict__ Str, size_t Size, size_t Count, FILE* __restrict__ File) {
  if (!File) {
    errno = EBADF;
    return 0;
  }
  if (File->Append && !SetFilePointerEx(File->Handle, LARGE_INTEGER {}, nullptr, FILE_END)) {
    return 0;
  }
  const auto* Src = static_cast<const uint8_t*>(Str);
  return FEXCore::WinCRTIO::StreamTransferElements(Size, Count, [&](size_t Offset, uint32_t ChunkBytes, uint32_t& OutWritten) {
    DWORD Written = 0;
    if (!WriteFile(File->Handle, Src + Offset, ChunkBytes, &Written, nullptr)) {
      return false;
    }
    OutWritten = Written;
    return true;
  });
}

void setbuf(FILE* __restrict__ _File, char* __restrict__ _Buffer) {
  UNIMPLEMENTED();
}

int fflush(FILE* _File) {
  UNIMPLEMENTED();
}

int fprintf(FILE* __restrict__, const char* __restrict__, ...) {
  UNIMPLEMENTED();
}

int vfprintf(FILE* __restrict__, const char* __restrict__, va_list) {
  UNIMPLEMENTED();
}

int ungetc(int _Ch, FILE* _File) {
  UNIMPLEMENTED();
}

wint_t fgetwc(FILE* _File) {
  UNIMPLEMENTED();
}

wint_t fputwc(wchar_t _Ch, FILE* _File) {
  UNIMPLEMENTED();
}

int fputc(int _Ch, FILE* _File) {
  UNIMPLEMENTED();
}

int fputs(const char* __restrict__ _Str, FILE* __restrict__ _File) {
  UNIMPLEMENTED();
}

int getc(FILE* _File) {
  UNIMPLEMENTED();
}

void _lock_file(FILE* _File) {
  UNIMPLEMENTED();
}

wint_t ungetwc(wint_t _Ch, FILE* _File) {
  UNIMPLEMENTED();
}

void _unlock_file(FILE* _File) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(FILE*, __acrt_iob_func, (unsigned index)) {
  return nullptr;
}

DLLEXPORT_FUNC(int, _fileno, (FILE * _File)) {
  UNIMPLEMENTED();
}

int access(const char* Path, int AccessMode) {
  return WithWidePath(Path, [&](const wchar_t* PathW) -> int {
    if (!PathW) {
      return ErrnoReturn(EINVAL);
    }

    UNICODE_STRING NTPath;
    if (!RtlDosPathNameToNtPathName_U(PathW, &NTPath, nullptr, nullptr)) {
      return ErrnoReturn(EINVAL);
    }

    OBJECT_ATTRIBUTES ObjAttributes;
    InitializeObjectAttributes(&ObjAttributes, &NTPath, OBJ_CASE_INSENSITIVE, nullptr, nullptr);

    FILE_BASIC_INFORMATION Info;
    const bool Success = !NtQueryAttributesFile(&ObjAttributes, &Info);
    RtlFreeUnicodeString(&NTPath);

    if (!Success) {
      return ErrnoReturn(ENOENT);
    }

    if ((AccessMode & W_OK) && (Info.FileAttributes & FILE_ATTRIBUTE_READONLY)) {
      return ErrnoReturn(EACCES);
    }

    return 0;
  });
}

int rename(const char* _OldFilename, const char* _NewFilename) {
  UNIMPLEMENTED();
}

int printf(const char* Format, ...) {
  UNIMPLEMENTED();
}

int puts(const char* Str) {
  UNIMPLEMENTED();
}
