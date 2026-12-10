"""Regression tests for caller-selected grounding thresholds in offline mode."""

import os
import unittest
from unittest import mock

import httpx
from openai import APIConnectionError

from src.regbot.compliance import analyze_compliance

CHUNKS = [
    {
        "id": "policy_c1",
        "text": "Secondary uses require review.",
        "metadata": {"source": "policy.txt", "page": 0},
    }
]


class TestFallbackOverlapThreshold(unittest.TestCase):
    def _analyze(self, *, api_key=None, min_token_overlap=None):
        with (
            mock.patch.dict(os.environ, {"REGBOT_LLM_PROVIDER": "openai"}),
            mock.patch("src.regbot.compliance.MIN_TOKEN_OVERLAP", 0.06),
            mock.patch("src.regbot.compliance.OpenAI") as client,
        ):
            completion = client.return_value.chat.completions.create
            completion.side_effect = APIConnectionError(
                request=httpx.Request("POST", "https://example.invalid/v1/chat/completions")
            )
            report = analyze_compliance(
                "Participants consent to genomic research.",
                CHUNKS,
                study_type="genomic_research",
                api_key=api_key,
                min_token_overlap=min_token_overlap,
            )
        self.assertEqual(completion.call_count, 1 if api_key else 0)
        return report

    def test_default_threshold_keeps_lexically_supported_recommendation(self) -> None:
        report = self._analyze()
        self.assertEqual(report["grounding"]["overlap"]["min_threshold"], 0.06)
        self.assertGreater(len(report["recommendations"]), 0)
        for recommendation in report["recommendations"]:
            self.assertLess(recommendation["token_overlap_score"], 0.95)

    def test_direct_offline_path_honors_custom_threshold(self) -> None:
        report = self._analyze(min_token_overlap=0.95)
        self.assertEqual(report["recommendations"], [])
        self.assertEqual(report["grounding"]["overlap"]["min_threshold"], 0.95)
        self.assertTrue(report["needs_human_review"])

    def test_connection_error_fallback_honors_custom_threshold(self) -> None:
        report = self._analyze(api_key="test-key", min_token_overlap=0.95)
        self.assertIn("OPENAI_UNAVAILABLE", report["notes"])
        self.assertEqual(report["recommendations"], [])
        self.assertEqual(report["grounding"]["overlap"]["min_threshold"], 0.95)
        self.assertTrue(report["needs_human_review"])


if __name__ == "__main__":
    unittest.main()
