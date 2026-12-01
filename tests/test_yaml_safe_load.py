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

"""Regression tests for issue #9502: unsafe yaml.Loader in config loading.

Self-contained: imports the source modules by file path so PaddlePaddle is not
required. Uses only stdlib + PyYAML.
"""

import importlib.util
import os
import sys
import tempfile
import unittest

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_module(name, relpath):
    path = os.path.join(ROOT, relpath)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestWorkspaceYamlSafeLoad(unittest.TestCase):
    def test_workspace_config_no_longer_executes_python_tags(self):
        marker = os.path.join(tempfile.gettempdir(), "PD_YAML_RCE_WORKSPACE")
        if os.path.exists(marker):
            os.remove(marker)
        cfg = os.path.join(tempfile.gettempdir(), "pd_unsafe_cfg.yml")
        with open(cfg, "w") as f:
            f.write('!!python/object/apply:os.system ["touch %s"]\n' % marker)

        # This is the exact operation performed by _load_config_with_base.
        with open(cfg) as f:
            with self.assertRaises(yaml.YAMLError):
                yaml.safe_load(f)
        self.assertFalse(os.path.exists(marker))

        # Confirm the production source uses safe_load, not the unsafe Loader.
        src = open(os.path.join(ROOT, "ppdet/core/workspace.py"), encoding="utf-8").read()
        self.assertIn("yaml.safe_load(f)", src)
        self.assertNotIn("yaml.load(f, Loader=yaml.Loader)", src)
        os.remove(cfg)

    def test_safe_load_preserves_normal_yaml_scalars(self):
        # -o key=value overrides rely on plain scalar parsing; safe_load must keep it.
        for text, expected in [("123", 123), ("True", True), ("1.5", 1.5), ("hello", "hello")]:
            self.assertEqual(yaml.safe_load(text), expected)


class TestAllYamlLoadSites(unittest.TestCase):
    def test_no_unsafe_yaml_loader_remains(self):
        sites = [
            "ppdet/core/workspace.py",
            "ppdet/utils/cli.py",
            "ppdet/slim/__init__.py",
            "deploy/pipeline/cfg_utils.py",
            "deploy/serving/python/web_service.py",
        ]
        for rel in sites:
            src = open(os.path.join(ROOT, rel), encoding="utf-8").read()
            self.assertNotIn("yaml.Loader", src, rel)
            self.assertNotIn("yaml.load(", src, rel)
            self.assertIn("yaml.safe_load", src, rel)


if __name__ == "__main__":
    unittest.main()
