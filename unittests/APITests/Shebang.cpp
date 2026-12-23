// SPDX-License-Identifier: MIT
#include <FEXHeaderUtils/Shebang.h>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

TEST_CASE("ParseShebang reads the first line of a script like the kernel") {
  constexpr size_t HeaderSize = std::tuple_size_v<FHU::FileHeader>;
  using Result = std::pair<std::string, std::optional<std::string>>;
  const auto Parse = [](std::string_view File) -> std::optional<Result> {
    FHU::FileHeader Header {};
    File.copy(Header.data(), Header.size());
    const auto Script = FHU::ParseShebang(Header);
    if (!Script) {
      return std::nullopt;
    }
    return Result {Script->Interpreter, Script->Argument};
  };

  for (const std::string_view File : {"", "#", "#!", "#!\n", "#! \t\n/bin/sh\n",
                                      "\x7f"
                                      "ELF"}) {
    CAPTURE(File);
    CHECK(Parse(File) == std::nullopt);
  }

  CHECK(Parse("#!/bin/sh") == Result {"/bin/sh", std::nullopt});
  CHECK(Parse("#!/bin/sh\necho hi\n") == Result {"/bin/sh", std::nullopt});
  CHECK(Parse("#!/usr/bin/env bash\n") == Result {"/usr/bin/env", "bash"});
  // Only one argument
  CHECK(Parse("#! \t/bin/sed \t-n s/a\t/b c/ \t\n") == Result {"/bin/sed", "-n s/a\t/b c/"});

  // Blanks at the end of the file stay, so there can be an empty argument.
  CHECK(Parse("#!/bin/sh a ") == Result {"/bin/sh", "a "});
  CHECK(Parse("#!/bin/sh ") == Result {"/bin/sh", ""});

  // A NUL ends the line too.
  const std::string WithNUL("#!/bin/sh\0", 10);
  CHECK(Parse(WithNUL + " argument\n") == Result {"/bin/sh", std::nullopt});
  CHECK(Parse(WithNUL + std::string(300, 'x')) == Result {"/bin/sh", std::nullopt});

  // The interpreter needs an end in the header, which the last byte can be.
  const std::string Longest(HeaderSize - 3, 'x');
  CHECK(Parse("#!" + Longest + "\n") == Result {Longest, std::nullopt});
  CHECK(Parse("#!" + Longest + " argument\n") == Result {Longest, std::nullopt});
  CHECK(Parse("#!" + Longest + "x\n") == std::nullopt);
  CHECK(Parse("#!" + Longest) == Result {Longest, std::nullopt});

  // An argument is cut off, and the last byte of the header isn't a part of it.
  const std::string Start = "#!/bin/sh ";
  CHECK(Parse(Start + std::string(300, 'x')) == Result {"/bin/sh", std::string(HeaderSize - 1 - Start.size(), 'x')});
}
