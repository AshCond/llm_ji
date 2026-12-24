"""Package-level checks: schema groups, defaults, metadata and docs."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.schema = json.loads((ROOT / "_conf_schema.json").read_text(encoding="utf-8"))
        self.metadata_text = (ROOT / "metadata.yaml").read_text(encoding="utf-8")
        self.readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")

    def test_schema_groups_are_foldable_objects(self):
        expected_groups = [
            "总开关与模式",
            "每日预算",
            "资源节省",
            "临时停用",
            "按来源限额（可选）",
            "报错熔断",
        ]
        self.assertEqual(list(self.schema.keys()), expected_groups)
        for group in self.schema.values():
            self.assertEqual(group["type"], "object")
            self.assertTrue(group["foldable"])
            self.assertIsInstance(group["collapsed"], bool)

    def test_mode_checkboxes_and_defaults(self):
        modes = self.schema["总开关与模式"]["items"]["modes"]
        self.assertEqual(modes["type"], "list")
        self.assertEqual(modes["render_type"], "checkbox")
        self.assertEqual(
            modes["options"],
            ["manual_pause", "resource_saving", "daily_budget", "error_guard"],
        )
        self.assertEqual(modes["default"], ["daily_budget", "error_guard"])
        self.assertFalse(
            self.schema["总开关与模式"]["items"]["block_plugin_calls"]["default"]
        )
        self.assertEqual(
            self.schema["每日预算"]["items"]["daily_token_limit"]["default"],
            40_000_000,
        )
        self.assertEqual(
            self.schema["每日预算"]["items"]["daily_reset_time"]["default"], "00:00"
        )
        self.assertEqual(
            self.schema["报错熔断"]["items"]["error_pause_minutes"]["default"], 30
        )
        self.assertEqual(
            self.schema["报错熔断"]["items"]["error_codes"]["default"],
            [400, 402, 403, 429],
        )
        self.assertEqual(
            self.schema["临时停用"]["items"]["manual_pause_hours"]["default"], 1
        )
        self.assertEqual(
            self.schema["按来源限额（可选）"]["items"]["source_limits"]["default"], []
        )

    def test_metadata_and_docs_core(self):
        self.assertIn("name: llm_ji", self.metadata_text)
        self.assertIn("display_name: 预算控制", self.metadata_text)
        self.assertIn("version: 1.2.1", self.metadata_text)
        self.assertIn("astrbot_version: \">=4.30.0\"", self.metadata_text)
        self.assertIn(
            "repo: https://github.com/AshCond/llm_ji",
            self.metadata_text,
        )
        self.assertIn("为什么做这个插件", self.readme)
        self.assertIn("查看限制", self.readme)
        self.assertIn("报错熔断", self.readme)
        self.assertIn("临时停用", self.readme)
        self.assertIn("## [1.0.1] - 2026-12-21", self.changelog)
        self.assertIn("## [1.1.0] - 2026-12-23", self.changelog)
        self.assertIn("## [1.2.1] - 2026-12-24", self.changelog)
        self.assertIn("## [1.2.0] - 2026-12-23", self.changelog)
        self.assertIn("## [1.0.0] - 2026-12-20", self.changelog)
        self.assertIn("Keep a Changelog", self.changelog)

    def test_logo_present(self):
        logo = ROOT / "logo.png"
        self.assertTrue(logo.is_file())
        self.assertGreater(logo.stat().st_size, 1000)
        self.assertEqual(logo.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_no_burst_remnant_in_schema_and_metadata(self):
        combined = json.dumps(self.schema, ensure_ascii=False) + self.metadata_text
        self.assertNotIn("burst", combined.lower())
        self.assertNotIn("短时爆发", combined)

    def test_no_automatic_message_options(self):
        combined = json.dumps(self.schema, ensure_ascii=False)
        for removed in ("提示与冷却", "block_reply", "error_notify"):
            self.assertNotIn(removed, combined)
        self.assertNotIn("通知", self.metadata_text)


if __name__ == "__main__":
    unittest.main()
