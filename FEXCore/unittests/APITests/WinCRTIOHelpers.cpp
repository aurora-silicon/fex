// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>
#include <FEXCore/Utils/WinCRTIOHelpers.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

using namespace FEXCore::WinCRTIO;

namespace {
constexpr int TEST_O_RDONLY = 0x0000;
constexpr int TEST_O_WRONLY = 0x0001;
constexpr int TEST_O_RDWR = 0x0002;
constexpr int TEST_O_APPEND = 0x0008;
constexpr int TEST_O_CREAT = 0x0100;
constexpr int TEST_O_TRUNC = 0x0200;

constexpr int TEST_SH_DENYRW = 0x10;
constexpr int TEST_SH_DENYWR = 0x20;
constexpr int TEST_SH_DENYRD = 0x30;
constexpr int TEST_SH_DENYNO = 0x40;

constexpr uint32_t TEST_GENERIC_READ = 0x80000000U;
constexpr uint32_t TEST_GENERIC_WRITE = 0x40000000U;
constexpr uint32_t TEST_FILE_SHARE_READ = 0x00000001U;
constexpr uint32_t TEST_FILE_SHARE_WRITE = 0x00000002U;
constexpr uint32_t TEST_FILE_ATTRIBUTE_READONLY = 0x00000001U;
constexpr uint32_t TEST_FILE_ATTRIBUTE_HIDDEN = 0x00000002U;
constexpr uint32_t TEST_FILE_ATTRIBUTE_ARCHIVE = 0x00000020U;
} // namespace

TEST_CASE("WinCRTIO - OpenFlagToAccess handles O_RDONLY == 0", "[WinCRTIO]") {
  // Negative control: bitwise AND with O_RDONLY (0) was always false.
  CHECK((TEST_O_RDONLY & TEST_O_RDONLY) == 0);

  CHECK(TranslateOpenFlagToAccess(TEST_O_RDONLY, TEST_O_RDONLY, TEST_O_WRONLY, TEST_O_RDWR, TEST_GENERIC_READ, TEST_GENERIC_WRITE) ==
        TEST_GENERIC_READ);
  CHECK(TranslateOpenFlagToAccess(TEST_O_RDONLY | TEST_O_CREAT, TEST_O_RDONLY, TEST_O_WRONLY, TEST_O_RDWR, TEST_GENERIC_READ,
                                  TEST_GENERIC_WRITE) == TEST_GENERIC_READ);
  CHECK(TranslateOpenFlagToAccess(TEST_O_WRONLY | TEST_O_CREAT | TEST_O_TRUNC | TEST_O_APPEND, TEST_O_RDONLY, TEST_O_WRONLY, TEST_O_RDWR,
                                  TEST_GENERIC_READ, TEST_GENERIC_WRITE) == TEST_GENERIC_WRITE);
  CHECK(TranslateOpenFlagToAccess(TEST_O_RDWR | TEST_O_CREAT, TEST_O_RDONLY, TEST_O_WRONLY, TEST_O_RDWR, TEST_GENERIC_READ,
                                  TEST_GENERIC_WRITE) == (TEST_GENERIC_READ | TEST_GENERIC_WRITE));
  // Invalid access mode (both WRONLY and RDWR bits set) returns 0.
  CHECK(TranslateOpenFlagToAccess(TEST_O_WRONLY | TEST_O_RDWR, TEST_O_RDONLY, TEST_O_WRONLY, TEST_O_RDWR, TEST_GENERIC_READ,
                                  TEST_GENERIC_WRITE) == 0U);
}

TEST_CASE("WinCRTIO - ShareFlag translation matches CRT semantics", "[WinCRTIO]") {
  CHECK(TranslateShareFlagToWin32(TEST_SH_DENYRW, TEST_SH_DENYRW, TEST_SH_DENYWR, TEST_SH_DENYRD, TEST_FILE_SHARE_READ,
                                  TEST_FILE_SHARE_WRITE) == 0U);
  CHECK(TranslateShareFlagToWin32(TEST_SH_DENYWR, TEST_SH_DENYRW, TEST_SH_DENYWR, TEST_SH_DENYRD, TEST_FILE_SHARE_READ,
                                  TEST_FILE_SHARE_WRITE) == TEST_FILE_SHARE_READ);
  CHECK(TranslateShareFlagToWin32(TEST_SH_DENYRD, TEST_SH_DENYRW, TEST_SH_DENYWR, TEST_SH_DENYRD, TEST_FILE_SHARE_READ,
                                  TEST_FILE_SHARE_WRITE) == TEST_FILE_SHARE_WRITE);
  CHECK(TranslateShareFlagToWin32(TEST_SH_DENYNO, TEST_SH_DENYRW, TEST_SH_DENYWR, TEST_SH_DENYRD, TEST_FILE_SHARE_READ,
                                  TEST_FILE_SHARE_WRITE) == (TEST_FILE_SHARE_READ | TEST_FILE_SHARE_WRITE));
}

TEST_CASE("WinCRTIO - CreateFileW separates FileAttributes and CreateOptions", "[WinCRTIO]") {
  // Write-only open with FILE_FLAG_DELETE_ON_CLOSE and FILE_FLAG_WRITE_THROUGH + READONLY attribute.
  const auto Params = TranslateCreateFileParams(
    TEST_GENERIC_WRITE, TEST_FILE_ATTRIBUTE_READONLY | WIN_FILE_FLAG_DELETE_ON_CLOSE | WIN_FILE_FLAG_WRITE_THROUGH | WIN_FILE_FLAG_BACKUP_SEMANTICS);

  // Must not force GENERIC_READ on write-only opens, must include DELETE for DELETE_ON_CLOSE + FILE_READ_ATTRIBUTES | SYNCHRONIZE.
  CHECK((Params.DesiredAccess & TEST_GENERIC_READ) == 0U);
  CHECK((Params.DesiredAccess & TEST_GENERIC_WRITE) == TEST_GENERIC_WRITE);
  CHECK((Params.DesiredAccess & WIN_DELETE) == WIN_DELETE);
  CHECK((Params.DesiredAccess & WIN_FILE_READ_ATTRIBUTES) == WIN_FILE_READ_ATTRIBUTES);
  CHECK((Params.DesiredAccess & WIN_SYNCHRONIZE) == WIN_SYNCHRONIZE);

  // FileAttributes must contain only the requested attribute bit, never NT CreateOptions bits.
  CHECK(Params.FileAttributes == TEST_FILE_ATTRIBUTE_READONLY);

  // CreateOptions must carry SYNCHRONOUS_IO_NONALERT plus mapped FILE_FLAG_* options.
  CHECK(Params.CreateOptions ==
        (NT_FILE_SYNCHRONOUS_IO_NONALERT | NT_FILE_DELETE_ON_CLOSE | NT_FILE_WRITE_THROUGH | NT_FILE_OPEN_FOR_BACKUP_INTENT));

  // Default attributes become FILE_ATTRIBUTE_NORMAL when no attribute bits are passed.
  const auto DefaultParams = TranslateCreateFileParams(TEST_GENERIC_READ, WIN_FILE_FLAG_SEQUENTIAL_SCAN | WIN_FILE_FLAG_NO_BUFFERING);
  CHECK(DefaultParams.FileAttributes == WIN_FILE_ATTRIBUTE_NORMAL);
  CHECK(DefaultParams.CreateOptions == (NT_FILE_SYNCHRONOUS_IO_NONALERT | NT_FILE_SEQUENTIAL_ONLY | NT_FILE_NO_INTERMEDIATE_BUFFERING));

  // Explicit attribute bits (HIDDEN | ARCHIVE) are preserved.
  const auto AttrParams = TranslateCreateFileParams(0, TEST_FILE_ATTRIBUTE_HIDDEN | TEST_FILE_ATTRIBUTE_ARCHIVE | WIN_FILE_FLAG_RANDOM_ACCESS);
  CHECK(AttrParams.FileAttributes == (TEST_FILE_ATTRIBUTE_HIDDEN | TEST_FILE_ATTRIBUTE_ARCHIVE));
  CHECK(AttrParams.CreateOptions == (NT_FILE_SYNCHRONOUS_IO_NONALERT | NT_FILE_RANDOM_ACCESS));

  // Read-only / non-creatable attributes such as FILE_ATTRIBUTE_REPARSE_POINT (0x400) are stripped
  // before forwarding FileAttributes to NtCreateFile; if nothing remains, fallback to NORMAL.
  constexpr uint32_t TEST_FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400U;
  const auto ReparseParams = TranslateCreateFileParams(0, TEST_FILE_ATTRIBUTE_REPARSE_POINT);
  CHECK(ReparseParams.FileAttributes == WIN_FILE_ATTRIBUTE_NORMAL);
  const auto ReparseWithArchive = TranslateCreateFileParams(0, TEST_FILE_ATTRIBUTE_REPARSE_POINT | TEST_FILE_ATTRIBUTE_ARCHIVE);
  CHECK(ReparseWithArchive.FileAttributes == TEST_FILE_ATTRIBUTE_ARCHIVE);
}

TEST_CASE("WinCRTIO - ReadFile/WriteFile status translation handles EOF and clears garbage on failure", "[WinCRTIO]") {
  // STATUS_END_OF_FILE succeeds with 0 bytes read (even if IOSB.Information had stale garbage).
  const auto EofRes = TranslateNTReadResult(NTSTATUS_END_OF_FILE, 0xDEADBEEFU);
  CHECK(EofRes.Success);
  CHECK(EofRes.IsEOF);
  CHECK(EofRes.BytesTransferred == 0U);

  // Successful read preserves IOSB.Information.
  const auto OkRead = TranslateNTReadResult(0, 512U);
  CHECK(OkRead.Success);
  CHECK_FALSE(OkRead.IsEOF);
  CHECK(OkRead.BytesTransferred == 512U);

  // Failed read/write clears BytesTransferred so callers never read uninitialized stack IOSB data.
  constexpr int32_t STATUS_ACCESS_DENIED_VAL = static_cast<int32_t>(0xC0000022U);
  const auto FailRead = TranslateNTReadResult(STATUS_ACCESS_DENIED_VAL, 0x12345678U);
  CHECK_FALSE(FailRead.Success);
  CHECK(FailRead.BytesTransferred == 0U);

  const auto FailWrite = TranslateNTWriteResult(STATUS_ACCESS_DENIED_VAL, 0x87654321U);
  CHECK_FALSE(FailWrite.Success);
  CHECK(FailWrite.BytesTransferred == 0U);

  const auto OkWrite = TranslateNTWriteResult(0, 1024U);
  CHECK(OkWrite.Success);
  CHECK(OkWrite.BytesTransferred == 1024U);
}

TEST_CASE("WinCRTIO - ComputeSeekTarget rejects negative targets and overflow", "[WinCRTIO]") {
  CHECK(ComputeSeekTarget(0, 0) == 0);
  CHECK(ComputeSeekTarget(100, -40) == 60);
  CHECK(ComputeSeekTarget(100, -100) == 0);
  CHECK_FALSE(ComputeSeekTarget(100, -101).has_value());
  CHECK_FALSE(ComputeSeekTarget(0, -1).has_value());
  CHECK_FALSE(ComputeSeekTarget(std::numeric_limits<int64_t>::max(), 1).has_value());
  CHECK_FALSE(ComputeSeekTarget(std::numeric_limits<int64_t>::min(), -1).has_value());
}

TEST_CASE("WinCRTIO - IsValidFDIndex guards negative and out-of-range handles", "[WinCRTIO]") {
  CHECK_FALSE(IsValidFDIndex(-1, 4));
  CHECK_FALSE(IsValidFDIndex(std::numeric_limits<int>::min(), 4));
  CHECK_FALSE(IsValidFDIndex(0, 0));
  CHECK(IsValidFDIndex(0, 4));
  CHECK(IsValidFDIndex(3, 4));
  CHECK_FALSE(IsValidFDIndex(4, 4));
}

TEST_CASE("WinCRTIO - StreamTransferElements returns element count rather than byte count", "[WinCRTIO]") {
  // ElementSize == 16, Count == 3 -> 48 bytes transferred, must return 3 elements (not 48).
  size_t SeenBytes = 0;
  const size_t FullElements = StreamTransferElements(16, 3, [&](size_t Offset, uint32_t Chunk, uint32_t& Out) {
    CHECK(Offset == 0);
    CHECK(Chunk == 48);
    Out = Chunk;
    SeenBytes += Out;
    return true;
  });
  CHECK(SeenBytes == 48);
  CHECK(FullElements == 3);

  // Partial read of 39 bytes with ElementSize == 16 returns 2 complete elements.
  const size_t PartialElements = StreamTransferElements(16, 3, [&](size_t, uint32_t, uint32_t& Out) {
    Out = 39;
    return true;
  });
  CHECK(PartialElements == 2);

  // Immediate failure returns 0.
  const size_t FailedElements = StreamTransferElements(8, 4, [&](size_t, uint32_t, uint32_t& Out) {
    Out = 32;
    return false;
  });
  CHECK(FailedElements == 0);

  // Zero size, zero count, and size*count overflow safely return 0 without calling callback.
  bool Called = false;
  auto FailIfCalled = [&](size_t, uint32_t, uint32_t&) {
    Called = true;
    return true;
  };
  CHECK(StreamTransferElements(0, 10, FailIfCalled) == 0);
  CHECK(StreamTransferElements(10, 0, FailIfCalled) == 0);
  CHECK(StreamTransferElements(std::numeric_limits<size_t>::max() / 2 + 1, 2, FailIfCalled) == 0);
  CHECK_FALSE(Called);
}

TEST_CASE("WinCRTIO - SafeVsnprintfAdapter handles Count == 0, exact fill, and truncation", "[WinCRTIO]") {
  const std::string Full = "hello world";
  // Simulate legacy _vsnprintf: NEVER supports (nullptr, 0) length queries (returns -1).
  auto FakeLegacyVsnprintf = [&](char* Buf, size_t Size) -> int {
    if (!Buf || Size == 0) {
      return -1;
    }
    if (Full.size() > Size) {
      std::memcpy(Buf, Full.data(), Size);
      return -1;
    }
    std::memcpy(Buf, Full.data(), Full.size());
    if (Full.size() < Size) {
      Buf[Full.size()] = '\0';
    }
    return static_cast<int>(Full.size());
  };
  // Simulate _vscprintf, which returns the exact needed length without requiring a buffer.
  auto FakeVscprintf = [&]() -> int { return static_cast<int>(Full.size()); };

  // Count == 0 length query must not dereference Dest or write Dest[-1].
  const int QueryLen = SafeVsnprintfAdapter(nullptr, 0, FakeLegacyVsnprintf, FakeVscprintf);
  CHECK(QueryLen == static_cast<int>(Full.size()));

  // Truncation: NUL-terminates Dest[Count - 1] and returns full needed length.
  std::array<char, 6> SmallBuf {};
  SmallBuf.fill('X');
  const int TruncLen = SafeVsnprintfAdapter(SmallBuf.data(), SmallBuf.size(), FakeLegacyVsnprintf, FakeVscprintf);
  CHECK(TruncLen == static_cast<int>(Full.size()));
  CHECK(std::string(SmallBuf.data()) == "hello");

  // Exact fill (Full.size() == Count): legacy _vsnprintf leaves buffer non-NUL-terminated; adapter NUL-terminates it.
  std::array<char, 11> ExactBuf {};
  ExactBuf.fill('Y');
  const int ExactLen = SafeVsnprintfAdapter(ExactBuf.data(), ExactBuf.size(), FakeLegacyVsnprintf, FakeVscprintf);
  CHECK(ExactLen == static_cast<int>(Full.size()));
  CHECK(ExactBuf[10] == '\0');
  CHECK(std::string(ExactBuf.data()) == "hello worl");

  // Spacious buffer: full string preserved.
  std::array<char, 32> LargeBuf {};
  const int OkLen = SafeVsnprintfAdapter(LargeBuf.data(), LargeBuf.size(), FakeLegacyVsnprintf, FakeVscprintf);
  CHECK(OkLen == static_cast<int>(Full.size()));
  CHECK(std::string(LargeBuf.data()) == Full);
}
