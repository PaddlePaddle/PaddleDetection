# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests for issue #9501: tar path traversal in download utilities.

Self-contained: loads the helper functions from source by file path, so
PaddlePaddle is not required. Uses only stdlib.
"""

import io
import importlib.util
import os
import tarfile
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

spec = importlib.util.spec_from_file_location(
    "ppdet.utils._download_under_test", os.path.join(ROOT, "ppdet/utils/download.py"))
# The module imports paddle at import time; stub the heavy deps so we can load
# only the security helpers without a full PaddlePaddle install.
import sys
import types

for name in ("paddle", "paddle.utils", "paddle.utils.download"):
    if name not in sys.modules:
        m = types.ModuleType(name)
        if name == "paddle.utils.download":
            m._get_unique_endpoints = lambda x: x
        sys.modules[name] = m
# Stub ppdet internals so importing download.py does not pull in cv2/pycocotools.
for name in ("ppdet", "ppdet.core", "ppdet.core.workspace", "ppdet.utils",
             "ppdet.utils.logger", "ppdet.utils.voc_utils"):
    if name not in sys.modules:
        m = types.ModuleType(name)
        if name == "ppdet.core.workspace":
            m.BASE_KEY = "_BASE_"
        elif name == "ppdet.utils.logger":
            m.setup_logger = lambda n: types.SimpleNamespace(info=lambda *a: None)
        elif name == "ppdet.utils.voc_utils":
            m.create_list = lambda *a, **k: None
        sys.modules[name] = m

# requests / tqdm are optional for these helpers.
for name in ("requests", "tqdm"):
    if name not in sys.modules:
        try:
            importlib.import_module(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)

mod = importlib.util.module_from_spec(spec)
sys.modules["ppdet.utils._download_under_test"] = mod
spec.loader.exec_module(mod)
is_safe_tar_member = mod.is_safe_tar_member
safe_extract_tar = mod.safe_extract_tar


def make_tar(members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, payload, kind in members:
            info = tarfile.TarInfo(name=name)
            if kind == "sym":
                info.type = tarfile.SYMTYPE
                info.linkname = payload
                tf.addfile(info)
            elif kind == "hard":
                info.type = tarfile.LNKTYPE
                info.linkname = payload
                tf.addfile(info)
            else:
                data = payload.encode()
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    buf.seek(0)
    return buf


class TestSafeExtractTar(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        self.target = os.path.join(self.base, "target")
        os.makedirs(self.target)

    def test_dotdot_member_rejected(self):
        buf = make_tar([("../pwned.txt", "pwned", "file")])
        with tarfile.open(fileobj=buf, mode="r:") as tf:
            with self.assertRaises(RuntimeError):
                safe_extract_tar(tf, self.target)
        self.assertFalse(os.path.exists(os.path.join(self.base, "pwned.txt")))

    def test_absolute_path_member_rejected(self):
        abs_path = os.path.join(self.base, "absolute.txt")
        buf = make_tar([(abs_path, "pwned", "file")])
        with tarfile.open(fileobj=buf, mode="r:") as tf:
            with self.assertRaises(RuntimeError):
                safe_extract_tar(tf, self.target)
        self.assertFalse(os.path.exists(abs_path))

    def test_symlink_escape_rejected(self):
        buf = make_tar([
            ("link", "../outside", "sym"),
            ("link/pwned.txt", "pwned", "file"),
        ])
        with tarfile.open(fileobj=buf, mode="r:") as tf:
            with self.assertRaises(RuntimeError):
                safe_extract_tar(tf, self.target)

    def test_hardlink_outside_rejected(self):
        outside = os.path.join(self.base, "secret.txt")
        with open(outside, "w") as f:
            f.write("secret")
        buf = make_tar([("hardlink.txt", outside, "hard")])
        with tarfile.open(fileobj=buf, mode="r:") as tf:
            with self.assertRaises(RuntimeError):
                safe_extract_tar(tf, self.target)

    def test_benign_members_extracted(self):
        buf = make_tar([
            ("good.txt", "hello", "file"),
            ("sub/inner.txt", "world", "file"),
        ])
        with tarfile.open(fileobj=buf, mode="r:") as tf:
            safe_extract_tar(tf, self.target)
        self.assertEqual(open(os.path.join(self.target, "good.txt")).read(), "hello")
        self.assertEqual(open(os.path.join(self.target, "sub/inner.txt")).read(), "world")


if __name__ == "__main__":
    unittest.main()
