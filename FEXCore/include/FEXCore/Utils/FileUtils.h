// SPDX-License-Identifier: MIT
#pragma once
#include <FEXCore/fextl/functional.h>
#include <FEXCore/fextl/string.h>

#include <FEXCore/Utils/CompilerDefs.h>

#include <cstdint>
#include <optional>

namespace FEXCore::FileUtils {
struct PathInfo {
  enum class PathType {
    Regular,
    Directory,
    Other,
  } Type;
  // Negative if the time of the last write is in the future.
  int64_t SecondsSinceWrite;
  // In bytes, for a regular file
  uint64_t Size;
  // Always true on Windows
  bool BelongsToUser;
};

/**
 * @brief Returns the type, the age, the size and the owner of what is at the path. Links aren't followed, they are of the type Other.
 *
 * Path must not end with a separator, or a link to a directory would be followed.
 */
FEX_DEFAULT_VISIBILITY std::optional<PathInfo> GetPathInfo(const fextl::string& Path);

/**
 * @brief Returns if this process runs as root and the path is in a folder of another user, who can't access what root creates there.
 *
 * All folders on the path count: one of root in there is from an earlier program that ran as root. Always false on Windows.
 */
FEX_DEFAULT_VISIBILITY bool IsRootInFolderOfUser(fextl::string Path);

/**
 * @brief Sets the time of the last write to the current time. Changes nothing else.
 */
FEX_DEFAULT_VISIBILITY bool SetWriteTimeToNow(const fextl::string& Path);

/**
 * @brief Removes one file, or the link itself if it is one.
 */
FEX_DEFAULT_VISIBILITY bool RemoveFile(const fextl::string& Path);

/**
 * @brief Removes a directory if nothing is in it.
 */
FEX_DEFAULT_VISIBILITY bool RemoveEmptyDirectory(const fextl::string& Path);

/**
 * @brief Removes an entirely directory passed in. Including the path itself.
 *
 * @return True if the directory didn't exist or was deleted.
 */
FEX_DEFAULT_VISIBILITY bool RecursiveRemoveDirectory(const fextl::string& Directory);

FEX_DEFAULT_VISIBILITY void WalkDirectory(std::string_view Directory,
                                          fextl::move_only_function<void(std::string_view name, bool is_dir, const void* user_data)> Callback,
                                          const void* user_data);
} // namespace FEXCore::FileUtils
