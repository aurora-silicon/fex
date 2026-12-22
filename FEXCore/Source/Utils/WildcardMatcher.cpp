// SPDX-License-Identifier: MIT

#include <FEXCore/Utils/WildcardMatcher.h>

namespace FEXCore::Utils::Wildcard {
bool Matches(std::string_view pattern, std::string_view text) {
  size_t p_idx = 0;
  size_t t_idx = 0;
  size_t star_p = std::string_view::npos;
  size_t star_t = 0;

  while (t_idx < text.size()) {
    if (p_idx < pattern.size() && pattern[p_idx] == '*') {
      // Collapse consecutive '*' wildcards and record backtrack position.
      while (p_idx < pattern.size() && pattern[p_idx] == '*') {
        ++p_idx;
      }
      star_p = p_idx;
      star_t = t_idx;
    } else if (p_idx < pattern.size() && pattern[p_idx] == text[t_idx]) {
      ++p_idx;
      ++t_idx;
    } else if (star_p != std::string_view::npos) {
      // Advance the match consumed by the last '*' by one character.
      ++star_t;
      t_idx = star_t;
      p_idx = star_p;
    } else {
      return false;
    }
  }

  while (p_idx < pattern.size() && pattern[p_idx] == '*') {
    ++p_idx;
  }

  return p_idx == pattern.size();
}

} // namespace FEXCore::Utils::Wildcard
