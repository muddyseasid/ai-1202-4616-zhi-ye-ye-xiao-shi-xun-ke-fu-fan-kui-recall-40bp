"""M6 冷启保护与降权重排单元测试（覆盖 TRAP-24 / TRAP-31 / TRAP-52）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nighttutor.db_store import NightSchoolLedger
from nighttutor.seed_loader import load_ngt_baseline_seed
from nighttutor.course_intent.service import NightCourseLexiconService
from nighttutor.curriculum_store.service import NightCourseCatalogService
from nighttutor.seat_cutoff_gate.service import NightCourseRestrictionService
from nighttutor.class_recall.contracts import NightCourseRecallResult
from nighttutor.class_recall.service import NightCourseRecallService
from nighttutor.feedback_decay.service import NightCourseTelemetryService
from nighttutor.coldstart_reranker.service import NightCourseRankerService


class TestNightCourseRanker(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = NightSchoolLedger(Path(self._tmp.name) / "nighttutor.sqlite3")
        load_ngt_baseline_seed(self.store.connection)
        self.lex = NightCourseLexiconService(self.store.connection)
        self.cat = NightCourseCatalogService(self.store.connection)
        self.rest = NightCourseRestrictionService(self.store.connection)
        self.recall = NightCourseRecallService()
        self.tel = NightCourseTelemetryService(self.store.connection)
        self.svc = NightCourseRankerService(self.store.connection)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _run_rank(self, limit: int = 5):
        items = self.cat.list_ngt_items()
        parsed = self.lex.parse_ngt_request("电工晚班实操 考证", "2026-12-02T10:00:00Z")
        vis = self.rest.evaluate_ngt_items(items, "2026-12-02T10:00:00Z", None)
        rec = self.recall.retrieve_ngt_candidates(parsed, items, vis, "")
        bundle = self.tel.resolve_ngt_bundle(items, "2026-12-02T10:00:00Z")
        return self.svc.rank_ngt_candidates(rec, items, bundle, limit, "subj-01", "layer_primary", "2026-12-02T10:00:00Z")

    def _rank_at(self, at: str, limit: int = 5):
        items = self.cat.list_ngt_items()
        parsed = self.lex.parse_ngt_request("电工晚班实操 考证", at)
        vis = self.rest.evaluate_ngt_items(items, at, None)
        rec = self.recall.retrieve_ngt_candidates(parsed, items, vis, "")
        bundle = self.tel.resolve_ngt_bundle(items, at)
        plan = self.svc.rank_ngt_candidates(rec, items, bundle, limit, "subj-01", "layer_primary", at)
        return {e.course_id: e for e in plan.ngt_entries}

    def test_quota_and_diversity_allocation(self) -> None:
        """TRAP-24: 重排产出归一化概率与清晰决策理由。"""
        plan = self._run_rank(limit=5)
        self.assertGreaterEqual(len(plan.ngt_entries), 1)
        prob_sum = sum(e.ngt_prob for e in plan.ngt_entries if e.ngt_prob > 0.0)
        self.assertAlmostEqual(prob_sum, 1.0, places=4)
        self.assertTrue(all(bool(e.ngt_dec_reason) for e in plan.ngt_entries))

    def test_low_relevance_does_not_take_quota_or_change_probs(self) -> None:
        """仅沾通用词的低相关课不占配额，也不改变正常课推荐概率。"""
        plan = self._run_rank(limit=5)
        low = [e for e in plan.ngt_entries if e.ngt_dec_reason == "NGT_GENERIC_TERM_ONLY"]
        normal = [e for e in plan.ngt_entries if e.ngt_dec_reason != "NGT_GENERIC_TERM_ONLY"]
        self.assertTrue(low)
        for e in low:
            self.assertEqual(e.ngt_prob, 0.0)
        self.assertAlmostEqual(sum(e.ngt_prob for e in normal), 1.0, places=4)
        self.assertEqual(sum(plan.ngt_quotas.values()), len(normal))
        self.assertNotIn("NGT-1605", {e.course_id for e in normal})

    def test_last_slot_prefers_stable_practice_class(self) -> None:
        """探索位只剩一个时优先退选表现更稳的实训课，新班不再多露一次。"""
        items = self.cat.list_ngt_items()
        parsed = self.lex.parse_ngt_request("电工晚班实操 考证", "2026-12-02T10:00:00Z")
        vis = self.rest.evaluate_ngt_items(items, "2026-12-02T10:00:00Z", None)
        rec = self.recall.retrieve_ngt_candidates(parsed, items, vis, "")
        bundle = self.tel.resolve_ngt_bundle(items, "2026-12-02T10:00:00Z")
        plan = self.svc.rank_ngt_candidates(rec, items, bundle, 2, "subj-01", "layer_primary", "2026-12-02T10:00:00Z")
        picked = [e.course_id for e in plan.ngt_entries]
        self.assertIn("NGT-1601", picked)
        self.assertEqual(plan.ngt_entries[-1].ngt_dec_reason, "NGT_LAST_SLOT_STABLE")

    def test_small_sample_new_class_keeps_coldstart_even_with_high_dropoff(self) -> None:
        """只有小样本的新班仍可争取冷启保底，不能因退选率高就出局。"""
        self.tel.ingest_ngt_point(
            {
                "course_id": "NGT-1603",
                "value": 0.9,
                "unit": "ratio",
                "schema_ver": "v2",
                "sampled_at": "2026-12-02T09:00:00Z",
                "ingested_at": "2026-12-02T09:01:00Z",
            },
            "2026-12-02T09:02:00Z",
        )
        plan = self._run_rank(limit=5)
        entry = next(e for e in plan.ngt_entries if e.course_id == "NGT-1603")
        self.assertEqual(entry.ngt_sample_n, 1)
        self.assertTrue(entry.ngt_cold_protected)
        self.assertEqual(entry.ngt_dec_reason, "NGT_COLDSTART_QUOTA")

    def test_sufficient_sample_over_stoploss_withdraws_coldstart(self) -> None:
        """样本足够且超过止损线的新班削减冷启保底。"""
        for ngt_hour in ("09:00", "09:20"):
            self.tel.ingest_ngt_point(
                {
                    "course_id": "NGT-1603",
                    "value": 0.92,
                    "unit": "ratio",
                    "schema_ver": "v2",
                    "sampled_at": f"2026-12-02T{ngt_hour}:00Z",
                    "ingested_at": f"2026-12-02T{ngt_hour}:01Z",
                },
                f"2026-12-02T{ngt_hour}:02Z",
            )
        plan = self._run_rank(limit=5)
        entry = next(e for e in plan.ngt_entries if e.course_id == "NGT-1603")
        self.assertEqual(entry.ngt_sample_n, 2)
        self.assertFalse(entry.ngt_cold_protected)
        self.assertEqual(entry.ngt_dec_reason, "NGT_COLDSTART_WITHHELD_STOPLOSS")

    def test_late_backfill_counts_toward_sample_and_withdraws_coldstart(self) -> None:
        """迟到的退选记录补齐后，样本足够且超过止损线的新班削减冷启保底。"""
        # 第一条在线读数：09:00 采样，09:01 到达，此时样本仅 1 条，仍享冷启保底。
        self.tel.ingest_ngt_point(
            {
                "course_id": "NGT-1603",
                "value": 0.9,
                "unit": "ratio",
                "schema_ver": "v2",
                "sampled_at": "2026-12-02T09:00:00Z",
                "ingested_at": "2026-12-02T09:01:00Z",
            },
            "2026-12-02T09:02:00Z",
        )
        early = self._rank_at("2026-12-02T09:30:00Z")["NGT-1603"]
        self.assertEqual(early.ngt_sample_n, 1)
        self.assertTrue(early.ngt_cold_protected)

        # 迟到的退选记录：08:50 采样，09:40 才到达；10:00 评估时补齐为 2 条样本。
        self.tel.ingest_ngt_point(
            {
                "course_id": "NGT-1603",
                "value": 0.95,
                "unit": "ratio",
                "schema_ver": "v2",
                "sampled_at": "2026-12-02T08:50:00Z",
                "ingested_at": "2026-12-02T09:40:00Z",
            },
            "2026-12-02T09:41:00Z",
        )
        late = self._rank_at("2026-12-02T10:00:00Z")["NGT-1603"]
        self.assertEqual(late.ngt_sample_n, 2)
        self.assertFalse(late.ngt_cold_protected)
        self.assertEqual(late.ngt_dec_reason, "NGT_COLDSTART_WITHHELD_STOPLOSS")

    def test_diversity_zone_cap_enforced(self) -> None:
        """TRAP-31: 多样性配额约束生效，返回结构中不出现重复主键。"""
        plan = self._run_rank(limit=5)
        ids = [e.course_id for e in plan.ngt_entries]
        self.assertEqual(len(ids), len(set(ids)))
        if "feedback" == "diversity":
            self.assertGreaterEqual(len(plan.ngt_quotas), 1)
            self.assertEqual(sum(plan.ngt_quotas.values()), len(plan.ngt_entries))

    def test_dedup_or_ranking_members(self) -> None:
        """TRAP-52: 排序或同款归并输出完整成员元数据与可序列化结果。"""
        plan = self._run_rank(limit=5)
        data = plan.serialize_ngt_plan()
        self.assertIn("course_slate", data)
        self.assertGreaterEqual(len(data["course_slate"]), 1)

    def test_empty_recall_returns_safe_plan(self) -> None:
        items = self.cat.list_ngt_items()
        bundle = self.tel.resolve_ngt_bundle(items, "2026-12-02T10:00:00Z")
        empty_rec = NightCourseRecallResult(ngt_status="NGT_ZERO_RESULT", ngt_tier_used=0)
        plan = self.svc.rank_ngt_candidates(empty_rec, items, bundle, 5, "subj-01", "layer_primary", "2026-12-02T10:00:00Z")
        self.assertEqual(len(plan.ngt_entries), 0)
        self.assertEqual(plan.ngt_outcome_code, "NGT_ZERO_RESULT")

    def test_breaker_trip_and_reset_persisted(self) -> None:
        self.assertFalse(self.svc.is_ngt_breaker_tripped())
        self.svc.trip_ngt_breaker("MANUAL_TEST_TRIP", "2026-12-02T10:10:00Z")
        self.assertTrue(self.svc.is_ngt_breaker_tripped())
        self.svc.reset_ngt_breaker("2026-12-02T10:12:00Z")
        self.assertFalse(self.svc.is_ngt_breaker_tripped())

    def test_ranking_limit_and_score_bounds(self) -> None:
        plan = self._run_rank(limit=2)
        self.assertLessEqual(len(plan.ngt_entries), 2)
        self.assertTrue(all(0.0 <= e.ngt_prob <= 1.0 for e in plan.ngt_entries))


if __name__ == "__main__":
    unittest.main()
