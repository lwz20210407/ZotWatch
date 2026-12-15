"""Replay the December 10 recommendations reported in issues #51–#53."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.author_watch import author_news
from src.models import CandidateWork, RankedWork
from src.research_features import FeedbackModel, feedback_delivery_candidates, load_feedback
from src.settings import load_settings
from src.topic_matching import research_priority

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    (51, "10.1002/rar2.70768", "Enhanced Dynamic Compressive Response in an Electron‐Beam "
     "Additively Manufactured High‐Entropy Alloy via Martensitic Transformation and Precipitate Order–Disorder Transition",
     0.63, 1.0, "高熵合金相变强化主导", ["temperature", "strain_rate", "plasticity_hardening", "ductile_fracture", "other_metals"]),
    (52, "10.1016/j.mechmat.2026.105945", "Temperature-dependent uniaxial creep-ratchetting interaction "
     "of TA2 pure titanium: Experiments and constitutive model",
     0.63, 0.90, "工业纯钛单轴蠕变棘轮", []),
    (53, "10.1002/adma.75581", "Gigacycle Fatigue Resistance and Cyclic Phase Separation in "
     "Metastable Nanocrystalline Cu–Ag Alloy Thin Films",
     0.48, 0.90, "金属薄膜超高周疲劳", []),
)


def ranked(doi, title, score, multiplier, threshold):
    return RankedWork(doi=doi, title=title, source="fixture", identifier=doi,
                      score=score, similarity=0.8, recency_score=1, metric_score=0,
                      author_bonus=0, venue_bonus=0, label="consider" if score >= threshold else "ignore",
                      extra={"watched_authors": [{"name": "Fixture"}], "priority_multiplier": multiplier})


class December10FeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = load_settings(ROOT)

    def test_topic_demotions_also_protect_the_author_lane(self):
        threshold = self.settings.scoring.thresholds.consider
        works = []
        for issue, doi, title, previous, old_multiplier, rule, _ in CASES:
            with self.subTest(issue=issue):
                work = CandidateWork(doi=doi, title=title, source="fixture", identifier=doi)
                name, multiplier = research_priority(work, self.settings.scoring)
                self.assertEqual((name, multiplier), (rule, 0.55))
                projected = previous / old_multiplier * multiplier
                self.assertLess(projected, threshold)
                works.append(ranked(doi, title, projected, multiplier, threshold))
        genuine = ranked("10.1234/method", "Inverse calibration of aluminum ductile fracture", 0.64, 1.0, threshold)
        self.assertEqual(author_news([*works, genuine], self.settings.author_watch), [genuine])

    def test_closed_issues_still_suppress_by_doi_without_sent_history(self):
        config = self.settings.research
        issues = []
        for issue, doi, _, _, _, _, facets in CASES:
            payload = json.dumps({"doi": doi, "rating": "irrelevant", "facets": facets})
            issues.append({"number": issue, "state": "closed", "user": {"login": config.feedback_owner},
                           "body": "<!-- zotwatch-feedback-v1 -->\n```json\n" + payload + "\n```"})
        with TemporaryDirectory() as temp:
            data = Path(temp) / "data"
            data.mkdir()
            (data / "feedback-issues.json").write_text(json.dumps(issues), encoding="utf-8")
            model = FeedbackModel(load_feedback(temp, config), config)
        self.assertEqual(len(model.entries), len(CASES))
        self.assertEqual(model.preferences, {})  # No general penalty for the facets of a rejected paper.
        works = [ranked(doi, title, 0.80, 1.0, 0.52) for _, doi, title, *_ in CASES]
        tagged = model.apply(works, self.settings.scoring.thresholds)
        self.assertTrue(all(w.extra["feedback_suppressed"] for w in tagged))
        self.assertEqual(feedback_delivery_candidates(tagged), [])
        self.assertEqual(author_news(tagged, self.settings.author_watch), [])

    def test_protect_core_and_transferable_mechanics(self):
        examples = (
            ("Thermoviscoplastic constitutive model of LPBF Ti-6Al-4V under dynamic compression", (), 1.0),
            ("Ductile fracture of LPBF Ti6Al4V under stress triaxiality and varying strain rate", (), 1.0),
            ("LS-OPT inverse identification of steel flow stress", (), 1.0),
            ("Damage regularization for post-necking ductile fracture of aluminum", (), 1.0),
            ("Constitutive modelling of high-entropy alloys under dynamic compression via martensitic transformation",
             ("高熵合金相变强化主导",), 1.0),
            ("Inverse identification of uniaxial creep and ratchetting parameters in TA2 pure titanium",
             ("工业纯钛单轴蠕变棘轮",), None),
            ("Parameter identification of a ductile fracture model for aluminum thin films after gigacycle fatigue",
             ("金属薄膜超高周疲劳",), 1.0),
        )
        for title, excluded_rules, expected in examples:
            with self.subTest(title=title):
                work = CandidateWork(title=title, source="fixture", identifier=title)
                name, multiplier = research_priority(work, self.settings.scoring)
                self.assertNotIn(name, excluded_rules)
                self.assertGreater(multiplier, 0.55)
                if expected is not None:
                    self.assertEqual(multiplier, expected)
