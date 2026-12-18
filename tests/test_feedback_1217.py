"""Owner feedback and author alias reported from the December 17 digest."""
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from src.author_watch import _select_polled_author_ids, author_news, mark_watched_authors
from src.models import CandidateWork, RankedWork
from src.research_features import FeedbackModel, feedback_delivery_candidates, load_feedback, propose_tracking
from src.settings import load_settings
from src.topic_matching import research_priority


CASES = (
    (55, "10.1177/10567895261516245",
     "Mesoscopic damage-based modeling of temperature- and rate-dependent mechanical behavior of HTPB propellant",
     0.62, 1.0, ["strain_rate", "calibration", "umat_implementation"]),
    (56, "10.1016/j.metadv.2026.11.002",
     "Engineering route-dependent microstructures for enhanced mechanical and tribological performance in CoCrNi-reinforced Ti6Al4V Alloy",
     0.61, 1.0, ["lpbf_tc4", "ductile_fracture"]),
    (57, "10.1016/j.jmrt.2026.12.093",
     "Role of primary α phase in governing stress-induced martensitic transformation and strain accommodation in metastable β-titanium alloys",
     0.60, 1.0, ["impact_validation"]),
    (58, "10.1016/j.actamat.2026.123031",
     "Shear-induced faulted ω phase and transformation-mediated oxygen redistribution in titanium",
     0.59, 1.0, ["ductile_fracture"]),
    (59, "10.1016/j.addma.2026.105473",
     "Towards sustainable 316L auxetic meta-biomaterials through micro selective laser melting (µSLM)",
     0.59, 0.9, ["calibration", "other_metals"]),
)


class December17FeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = load_settings(Path(__file__).resolve().parents[1])

    def test_title_demotions_and_author_channel_without_feedback(self):
        threshold = self.settings.scoring.thresholds.consider
        for issue, doi, title, previous, old_weight, _ in CASES:
            with self.subTest(issue=issue):
                work = CandidateWork(source="fixture", identifier=doi, doi=doi, title=title)
                _, weight = research_priority(work, self.settings.scoring)
                self.assertEqual(weight, 0.55)
                projected = previous * weight / old_weight
                self.assertLess(projected, threshold)
                ranked = self.ranked(doi, title, projected, weight)
                self.assertEqual(author_news([ranked], self.settings.author_watch), [])

    def ranked(self, doi, title, score, weight):
        return RankedWork(source="fixture", identifier=doi, doi=doi, title=title,
                          score=score, similarity=0.8, recency_score=1, metric_score=0,
                          author_bonus=0, venue_bonus=0,
                          label="consider" if score >= self.settings.scoring.thresholds.consider else "ignore",
                          extra={"watched_authors": [{"name": "Fixture"}], "priority_multiplier": weight})

    def test_closed_issues_even_at_high_scores_without_history(self):
        config = self.settings.research
        issues, works = [], []
        for number, doi, title, _, _, facets in CASES:
            payload = json.dumps({"doi": doi, "facets": facets, "rating": "irrelevant"})
            issues.append({"number": number, "user": {"login": config.feedback_owner}, "state": "closed",
                           "body": "<!-- zotwatch-feedback-v1 -->\n```json\n" + payload + "\n```"})
            works.append(self.ranked(doi, title, 0.85, 1.0))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data" / "feedback-issues.json"
            path.parent.mkdir()
            path.write_text(json.dumps(issues), encoding="utf-8")
            model = FeedbackModel(load_feedback(tmp, config), config)
        self.assertEqual(model.preferences, {})
        tagged = model.apply(works, self.settings.scoring.thresholds)
        self.assertEqual(feedback_delivery_candidates(tagged), [])
        self.assertEqual(author_news(tagged, self.settings.author_watch), [])

    def test_keep_material_mechanics_and_identification(self):
        for title in (
            "Ductile fracture of LPBF Ti-6Al-4V under multiaxial loading",
            "Stress triaxiality and strain-rate dependent plasticity of 316L steel",
            "Inverse identification of aluminum alloy flow stress with LS-OPT",
            "Damage regularization for post-necking ductile fracture of aluminum",
        ):
            with self.subTest(title=title):
                work = CandidateWork(source="fixture", identifier=title, title=title,
                                     abstract="Other studies address auxetic meta-biomaterials or HTPB propellants.")
                self.assertEqual(research_priority(work, self.settings.scoring)[1], 1.0)
        # This method title had the default weight before #57, not a TC4 bonus.
        method = CandidateWork(source="fixture", identifier="beta-Ti",
                               title="Constitutive modeling of martensitic transformation in "
                                     "metastable beta titanium with primary alpha phase")
        self.assertEqual(research_priority(method, self.settings.scoring)[1],
                         self.settings.scoring.default_priority_multiplier)

    def test_lou_is_one_core_watch_with_both_ids_and_no_repeat_suggestion(self):
        config = self.settings.author_watch
        ids = {"A5077106792", "A5160586110"}
        records = [a for a in config.authors if ids.intersection(a.openalex_ids)]
        self.assertEqual([a.name for a in records], ["Yanshan Lou"])
        core, _ = _select_polled_author_ids(config, datetime(2026, 12, 17, tzinfo=timezone.utc))
        self.assertTrue(ids.issubset(core))
        identities = [{"author_id": aid, "name": "Yanshan Lou"} for aid in sorted(ids)]
        for authors in ([identities[0]], [identities[1]], identities):
            work = CandidateWork(source="fixture", identifier="paper", title="Anisotropic hardening function",
                                 extra={"openalex_authorships": authors})
            matches = mark_watched_authors(work, config).extra["watched_authors"]
            self.assertEqual([m["name"] for m in matches], ["Yanshan Lou"])
        research = self.settings.research
        state = {"research_observations": {str(i): {"authors": identities, "title": str(i),
                 "openalex_id": "", "doi": "", "url": ""} for i in range(research.proposal_min_papers)}}
        self.assertEqual(propose_tracking([], research, self.settings, state, FeedbackModel([], research)), [])
