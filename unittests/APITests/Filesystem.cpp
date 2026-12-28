#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <FEXHeaderUtils/Filesystem.h>

TEST_CASE("LexicallyNormal") {
  auto Path = GENERATE("", "/", "/./", "//.", "//./", "//.//",

                       ".", "..", ".//", "../../", "././", "./../", "./../", "./.././.././.", "./.././.././..",

                       "./foo1/../", "foo4/.///bar/../", "foo5/././",

                       "foo6/", "foo7/test", "foo8/test/", "foo9/./../test/",

                       "/../..", "...", "/...", "foo10/...", "/..", "/foo11/../../bar");

  REQUIRE(std::string_view(FHU::Filesystem::LexicallyNormal(Path)) == std::string_view(std::filesystem::path(Path).lexically_normal().string()));
}

TEST_CASE("LexicallyNormalDifferences", "[!shouldfail]") {
  auto Path = GENERATE("",
                       // std::fs here keeps the `/` after `foo2/`
                       // FEX algorithm doesn't keep behaviour here.
                       "foo2/./bar/..",  // std::fs -> "foo2/"
                       "foo2/.///bar/.." // std::fs -> "foo3/"
  );

  REQUIRE(std::string_view(FHU::Filesystem::LexicallyNormal(Path)) == std::string_view(std::filesystem::path(Path).lexically_normal().string()));
}

TEST_CASE("ParentPath") {
  auto Path = GENERATE("", "/", "/./", "//.", "//./", "//.//",

                       ".", "..", ".//", "../../", "././", "./../", "./../", "./.././.././.", "./.././.././..",

                       "./foo/../", "foo/./bar/..", "foo/.///bar/..", "foo/.///bar/../",
                       "foo/././"
                       "...",
                       "/...", "foo/...", "/..", "/foo/../../bar");

  REQUIRE(std::string_view(FHU::Filesystem::ParentPath(Path)) == std::string_view(std::filesystem::path(Path).parent_path().string()));
}

TEST_CASE("CreatePrivateDirectory") {
  char Template[] = "/tmp/fex-private-directory-XXXXXX";
  REQUIRE(mkdtemp(Template) != nullptr);
  const std::filesystem::path Root = Template;
  // SKIP leaves the test early too.
  const struct RemoveRoot {
    std::filesystem::path Root;
    ~RemoveRoot() {
      std::error_code Error;
      std::filesystem::remove_all(Root, Error);
    }
  } Cleanup {Root};
  const auto Path = Root / "private";
  const auto Create = [&Path] {
    return FHU::Filesystem::CreatePrivateDirectory(Path.c_str());
  };

  SECTION("New and existing") {
    CHECK(Create());
    struct stat Stat {};
    REQUIRE(lstat(Path.c_str(), &Stat) == 0);
    CHECK((Stat.st_mode & 07777) == 0700);
    CHECK(Create());
  }

  SECTION("Open to others") {
    REQUIRE(mkdir(Path.c_str(), 0700) == 0);
    REQUIRE(chmod(Path.c_str(), 0711) == 0);
    CHECK_FALSE(Create());
  }

  SECTION("Special mode bits") {
    REQUIRE(mkdir(Path.c_str(), 0700) == 0);
    // Restricted sandboxes (e.g. unprivileged user namespaces or syscall filters) may reject or strip
    // setgid (02700); fall back to the sticky bit (01700), which exercises the same mode check.
    auto TrySpecialMode = [&Path](mode_t Mode) {
      if (chmod(Path.c_str(), Mode) != 0) {
        REQUIRE((errno == EPERM || errno == EINVAL || errno == EOPNOTSUPP || errno == EACCES));
        return false;
      }
      struct stat Stat {};
      REQUIRE(lstat(Path.c_str(), &Stat) == 0);
      return (Stat.st_mode & 07000) != 0;
    };
    if (!TrySpecialMode(02700) && !TrySpecialMode(01700)) {
      SKIP("Environment does not permit special mode bits on directories");
    }
    CHECK_FALSE(Create());
  }

  SECTION("Link to a private directory") {
    REQUIRE(mkdir((Root / "target").c_str(), 0700) == 0);
    std::filesystem::create_directory_symlink(Root / "target", Path);
    CHECK_FALSE(Create());
    CHECK_FALSE(FHU::Filesystem::CreatePrivateDirectory((Path.string() + "/").c_str()));
  }

  SECTION("File") {
    std::ofstream(Path).close();
    REQUIRE(chmod(Path.c_str(), 0700) == 0);
    CHECK_FALSE(Create());
  }

  SECTION("Directory of another user") {
    if (geteuid() != 0) {
      SKIP("Needs root");
    }
    REQUIRE(mkdir(Path.c_str(), 0700) == 0);
    REQUIRE(chown(Path.c_str(), 1234, 1234) == 0);
    CHECK_FALSE(Create());
  }

  SECTION("No parent") {
    CHECK_FALSE(FHU::Filesystem::CreatePrivateDirectory((Root / "missing" / "private").c_str()));
  }
}
