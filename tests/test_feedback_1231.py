"""Week 53: seven issues, plus the laminate paper displayed in #74."""
from pathlib import Path
import unittest

from src.author_watch import author_news
from src.models import CandidateWork, RankedWork
from src.research_features import FeedbackModel, feedback_delivery_candidates, load_feedback
from src.settings import load_settings
from src.topic_matching import research_priority

ROOT = Path(__file__).resolve().parents[1]
REJECTED = (
    ("10.1016/j.jmrt.2026.12.231",
     "Integrated simulation and multi-criteria optimization of laser powder bed fusion process for enhancing mechanical performance of Ti-6Al-4V alloy"),
    ("10.1016/j.matdes.2026.117895",
     "Localized microstructure tailoring via in-situ laser heat treatment assisted LPBF for orientation-selective strengthening of porous alloy"),
    ("10.1016/j.finel.2026.104709",
     "A phase-dependent process-resolved thermo-mechanical finite element framework for laser powder bed fusion"),
    ("10.1016/j.mtcomm.2026.117051",
     "Effect of low-temperature exposure configuration on the performance of AA6082-T6 aluminium alloy"),
    ("10.3390/met0004765944",
     "Effect of Annealing on the Microstructural Gradients and Tensile Properties of Hot-Roll-Bonded Al/Steel Composites"),
    ("10.1021/acs.chemrev.6c00614",
     "Eutectic High-Entropy Alloys in the Past Decade: Progress, Challenges, and Future Perspectives"),
    ("10.1016/j.ijhydene.2026.159270",
     "Modeling bubble growth induced by internal hydrogen pressure in metal"),
    ("10.3390/met16121411",
     "Anisotropic Plastic Accommodation in AZ31 Magnesium Alloy During Cryogenic Small Deformation: Unraveling the Role of Inter-Mode Relative Shear Resistance Ratios"),
)


class December31FeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = load_settings(ROOT)

    def test_narrow_title_penalty_before_feedback(self):
        for doi, title in REJECTED:
            with self.subTest(doi=doi):
                w = CandidateWork(source="fixture", identifier=doi, title=title,
                                  abstract="We used a GTN constitutive model to study ductile fracture of steel.")
                self.assertEqual(research_priority(w, self.settings.scoring)[1], 0.55)

    def test_preserve_mechanics_in_similar_titles(self):
        for title in (
            "Ductile fracture of LPBF Ti-6Al-4V after LPBF process optimization",
            "Constitutive modeling of LPBF process optimization in 316L steel",
            "Inverse identification of flow stress after low-temperature exposure of AA6082 aluminum alloy",
            "Ductile fracture of roll bonded steel with microstructural gradients after annealing",
            "Strain rate dependent plasticity of eutectic high entropy alloys in the past decade",
            "Yield criterion for plastic accommodation of AZ31 magnesium alloy during cryogenic small deformation",
            "Damage evolution and bubble growth under internal hydrogen pressure in steel",
            "Stress triaxiality and Lode dependence of GTN void growth in aluminum",
        ):
            with self.subTest(title=title):
                work = CandidateWork(source="fixture", identifier=title, title=title,
                                     abstract="Parameter identification for plasticity and ductile fracture.")
                self.assertEqual(research_priority(work, self.settings.scoring)[1], 1.0)

    def test_both_identities_for_74_and_all_other_votes_suppress_even_watched_papers(self):
        config = self.settings.research
        # Seven votes can be loaded from the saved issue history. The owner separately
        # confirmed the eighth DOI, which had no issue of its own.
        saved = [dict(doi=doi, rating="irrelevant") for doi, _ in REJECTED
                 if doi != "10.3390/met0004765944"]
        model = FeedbackModel(load_feedback(ROOT, config, saved), config)
        works = [RankedWork(source="fixture", identifier=doi, doi=doi, title=title,
                            score=0.96, label="must_read", similarity=1, recency_score=1,
                            metric_score=0, author_bonus=0, venue_bonus=0,
                            extra={"watched_authors": [{"name": "Fixture"}]})
                 for doi, title in REJECTED]
        self.assertTrue(author_news(works, self.settings.author_watch))
        tagged = model.apply(works, self.settings.scoring.thresholds)
        self.assertTrue(all(w.extra["feedback_suppressed"] for w in tagged))
        self.assertEqual(feedback_delivery_candidates(tagged), [])
        self.assertEqual(author_news(tagged, self.settings.author_watch), [])
