#!/usr/bin/python3
# SPDX-License-Identifier: MIT
import os
import re
import subprocess
import sys
import tempfile
import unittest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../Scripts/disk_cache_version.py")

SOURCES = {
    "Emitter/Emitter.h": "int Emit();\n",
    "Source/JIT.cpp": "int A;\nint B;\n",
    "Source/IR/IR.json": "{}\n",
    "Other/VolatileMetadata.cpp": "int C;\n",
    "Other/NotListed.cpp": "int D;\n",
}
INPUTS = ["Emitter", "Source", "Other/VolatileMetadata.cpp"]


class DiskCacheVersion(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        # Characters that need care in a depfile
        self.root = os.path.join(temp_dir.name, "a #1 $folder")
        self.output = os.path.join(temp_dir.name, "version.cpp")
        self.depfile = os.path.join(temp_dir.name, "version.cpp.d")
        for name, text in SOURCES.items():
            self.write(name, text)
        self.first = self.version()

    def write(self, name, text, root=None):
        path = os.path.join(root or self.root, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as file:
            file.write(text)

    def run_script(self, inputs, options=(), root=None):
        options = [arg for option in options for arg in ("--option", option)]
        return subprocess.run([sys.executable, "-S", "-B", SCRIPT, "--root", root or self.root, "--output", self.output,
                               "--depfile", self.depfile, *options, *inputs], stderr=subprocess.PIPE, text=True)

    def version(self, inputs=INPUTS, **kwargs):
        result = self.run_script(inputs, **kwargs)
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(self.output, encoding="utf-8") as file:
            return re.search(r"return 0x([0-9a-f]{16})ULL;", file.read()).group(1)

    def test_same_sources_give_the_same_version(self):
        self.assertEqual(self.version(), self.first)
        self.assertEqual(self.version(inputs=INPUTS[::-1]), self.first)
        with tempfile.TemporaryDirectory() as other_root:
            for name, text in reversed(SOURCES.items()):
                self.write(name, text.replace("\n", "\r\n"), other_root)
            self.assertEqual(self.version(root=other_root), self.first)

    def test_other_files_do_not_count(self):
        self.write("Other/NotListed.cpp", "int E;\n")
        for name in (".JIT.cpp.swp", ".git/HEAD", "JIT.cpp~", "JIT.cpp.orig", "__pycache__/script.cpython-314.pyc"):
            self.write("Source/" + name, "text")
        self.assertEqual(self.version(), self.first)

    def test_each_change_gives_another_version(self):
        versions = [self.first]
        self.write("Source/JIT.cpp", "int A;\nint B; // A comment\n")
        versions.append(self.version())
        self.write("Other/VolatileMetadata.cpp", "int F;\n")
        versions.append(self.version())
        self.write("Source/New/New.inl", "")
        versions.append(self.version())
        os.rename(os.path.join(self.root, "Source/New/New.inl"), os.path.join(self.root, "Source/New/Newer.inl"))
        versions.append(self.version())
        os.remove(os.path.join(self.root, "Source/IR/IR.json"))
        versions.append(self.version())
        # The last line of one file becomes the first one of the next file.
        self.write("Source/A.h", "1\n2\n")
        self.write("Source/B.h", "3\n")
        versions.append(self.version())
        self.write("Source/A.h", "1\n")
        self.write("Source/B.h", "2\n3\n")
        versions.append(self.version())
        versions.append(self.version(options=["TELEMETRY=0"]))
        versions.append(self.version(options=["TELEMETRY=1"]))
        self.assertEqual(len(set(versions)), len(versions), versions)

    def test_the_output_is_only_written_for_another_version(self):
        os.utime(self.output, (1000, 1000))
        self.version()
        self.assertEqual(os.stat(self.output).st_mtime, 1000)
        self.write("Source/JIT.cpp", "int A;\n")
        self.version()
        self.assertNotEqual(os.stat(self.output).st_mtime, 1000)

    def test_the_depfile_lists_files_and_folders(self):
        with open(self.depfile, encoding="utf-8") as file:
            target, *inputs = file.read().rstrip("\n").split(" \\\n  ")
        self.assertEqual(target, self.output + ":")
        inputs = [name.replace("\\ ", " ").replace("\\#", "#").replace("$$", "$") for name in inputs]
        expected = [name for name in SOURCES if name != "Other/NotListed.cpp"] + ["Emitter", "Source", "Source/IR"]
        self.assertEqual(sorted(inputs), sorted(os.path.join(self.root, name) for name in expected))

    def test_a_missing_input_is_an_error(self):
        result = self.run_script(INPUTS + ["Source/Moved.cpp"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Moved.cpp", result.stderr)


if __name__ == "__main__":
    unittest.main()
