// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <string_view>

namespace FHU {
// The start of a file, where the kernel looks for its format. A shorter file has zeros behind it.
using FileHeader = std::array<char, 256>;

// The interpreter of a script can be a script too. The kernel follows this many #! lines, with the one of the started script.
// One more fails with ELOOP.
constexpr int MaxScripts = 5;

struct Shebang {
  std::string_view Interpreter;
  // Everything behind the interpreter, also with spaces in it, is one argument.
  std::optional<std::string_view> Argument {};
};

// Reads the first line of a script like load_script in the kernel. The result points into Header.
// Returns std::nullopt if this isn't a script, or one that the kernel can't start.
inline std::optional<Shebang> ParseShebang(const FileHeader& Header) {
  static constexpr std::string_view Blanks = " \t";
  std::string_view Line(Header.data(), Header.size());
  if (!Line.starts_with("#!")) {
    return std::nullopt;
  }
  Line.remove_prefix(2);

  // A NUL ends the line too.
  const auto NewLine = Line.substr(0, Line.find('\0')).find('\n');
  if (NewLine == Line.npos && Line.find_first_of(std::string_view {" \t\0", 3}, Line.find_first_not_of(Blanks)) == Line.npos) {
    // The end of the header may cut off an argument, but not the name of the interpreter.
    return std::nullopt;
  }

  // Without a newline the kernel ends the line with the last byte. It trims the blanks from there, before it looks for a NUL.
  Line = Line.substr(0, std::min(NewLine, Line.size() - 1));
  Line = Line.substr(0, Line.find_last_not_of(Blanks) + 1);
  Line = Line.substr(0, Line.find('\0'));

  const auto SkipBlanks = [](std::string_view String) {
    return String.substr(std::min(String.find_first_not_of(Blanks), String.size()));
  };
  Line = SkipBlanks(Line);
  const auto InterpreterSize = std::min(Line.find_first_of(Blanks), Line.size());
  if (InterpreterSize == 0) {
    return std::nullopt;
  }
  Shebang Script {.Interpreter = Line.substr(0, InterpreterSize)};
  if (InterpreterSize < Line.size()) {
    Script.Argument = SkipBlanks(Line.substr(InterpreterSize));
  }
  return Script;
}
} // namespace FHU
