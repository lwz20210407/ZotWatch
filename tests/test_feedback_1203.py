"""Replay owner feedback and archived papers from the December 3 digest."""
import json
import unittest
from pathlib import Path

from src.author_watch import author_news
from src.models import CandidateWork, RankedWork
from src.research_features import FeedbackEntry, FeedbackModel, feedback_delivery_candidates
from src.settings import load_settings
from src.topic_matching import research_priority

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "tests/fixtures/feedback_20261203.json").read_text(encoding="utf-8"))


def candidate(case):
    doi = case["feedback"]["doi"]
    return CandidateWork(source="fixture", identifier=doi, doi=doi, title=case["title"], abstract=case["abstract"])


def ranked(case, score, multiplier):
    return RankedWork(**candidate(case).model_dump(exclude={"extra"}), score=score,
                      similarity=0.8, recency_score=1, metric_score=0, author_bonus=0,
                      venue_bonus=0, label="consider" if score >= 0.52 else "ignore",
                      extra={"watched_authors": [{"name": "Fixture"}], "priority_multiplier": multiplier})


class DecemberFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = load_settings(ROOT)

    def test_reported_topic_patterns_are_demoted(self):
        for case in CASES:
            with self.subTest(issue=case["issue"]):
                _, multiplier = research_priority(candidate(case), self.settings.scoring)
                if case["issue"] == 42:
                    self.assertEqual(multiplier, case["previous_multiplier"])
                    continue  # A paper-level rejection does not rule out this research direction.
                self.assertEqual(multiplier, 0.55)
                score = case["previous_score"] * multiplier / case["previous_multiplier"]
                self.assertLess(score, self.settings.scoring.thresholds.consider)

    def test_author_lane_cannot_override_a_strong_topic_demotion(self):
        fatigue = next(case for case in CASES if case["issue"] == 48)
        mechanics = next(case for case in CASES if case["issue"] == 42)
        candidates = [ranked(fatigue, 0.30, 0.55), ranked(mechanics, 0.48, 0.85)]
        self.assertEqual(author_news(candidates, self.settings.author_watch), candidates[1:])

    def test_all_eight_owner_rejections_remain_suppressed(self):
        entries = [FeedbackEntry.model_validate(case["feedback"]) for case in CASES]
        model = FeedbackModel(entries, self.settings.research)
        original = [ranked(case, 0.90, 1.0) for case in CASES]
        tagged = model.apply(original, self.settings.scoring.thresholds)
        self.assertTrue(all(work.extra["feedback_suppressed"] for work in tagged))
        self.assertEqual(feedback_delivery_candidates(tagged), [])
        self.assertEqual(author_news(tagged, self.settings.author_watch), [])

    def test_relevant_mechanics_still_keeps_its_existing_weight(self):
        examples = (
            ("Thermoviscoplastic constitutive modelling of Ti-6Al-4V under dynamic loading", "", 1.0),
            ("Ductile fracture of LPBF Ti6Al4V under stress triaxiality and varying strain rate", "", 1.0),
            ("Stress-state-dependent plasticity of dual-phase steel", "We use crystal plasticity to model interphase strain partitioning.", 0.85),
            ("LS-OPT inverse identification of steel flow stress", "", 1.0),
            ("Damage regularization for post-necking ductile fracture of aluminum", "", 1.0),
            ("A constitutive model for dynamic fracture and creep relaxation in steel under high strain rate", "", 1.0),
            ("Ductile fracture calibration of warm-formed alloys", "Fatigue life prediction was outside the scope of the present work.", 1.0),
        )
        for title, abstract, expected in examples:
            with self.subTest(title=title):
                work = CandidateWork(source="fixture", identifier=title, title=title, abstract=abstract)
                self.assertEqual(research_priority(work, self.settings.scoring)[1], expected)


if __name__ == "__main__":
    unittest.main()
