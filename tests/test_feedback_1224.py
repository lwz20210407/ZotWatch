"""Owner feedback reported from the December 24 digest (issues #63-#70)."""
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

# Unique DOIs reported in #63-#70 (#67 and #68 share 10.1016/j.jmrt.2026.12.147).
CASES = (
    (
        63,
        "10.1016/j.msea.2026.151591",
        "Shock-induced gradient hardening and defect closure in selective-laser-melted CrMnFeCoNi high-entropy alloys",
        "",
        0.70,
        1.0,
        "冲击诱导梯度硬化与缺陷闭合",
        ["other_metals"],
        "",
    ),
    (
        64,
        "10.1016/j.ijimpeng.2026.106022",
        "Surrogate-assisted Bayesian optimization for inverse identification of JH-2 constitutive parameters "
        "of single-crystal sapphire using FEM-SPH coupled penetration simulations",
        "",
        0.64,
        1.0,
        "蓝宝石脆性本构与侵彻",
        ["calibration", "impact_validation"],
        "wrong_material",
    ),
    (
        65,
        "10.1038/s41467-026-80716-0",
        "Metastability-enabled nanostructure design for superior strength and thermal stability "
        "in additively manufactured alloys",
        "Electron beam melting enables near-net-shape fabrication of titanium alloys, "
        "restoring ductility without sacrificing strength.",
        0.68,
        1.0,
        "工艺或组织设计主导",
        [],
        "",
    ),
    (
        66,
        "10.1016/j.jmrt.2026.12.137",
        "Effect of NiAl precipitates on the dynamic deformation behavior and deformation mechanisms "
        "of secondary-hardening steel",
        "AerMet100 steel and Al-steel strengthened by NiAl precipitates were tested under quasi-static "
        "and dynamic compression to study strain-rate-dependent strengthening.",
        0.63,
        1.0,
        "析出相主导变形机制",
        ["strain_rate", "calibration", "other_metals"],
        "",
    ),
    (
        67,
        "10.1016/j.jmrt.2026.12.147",
        "Data-driven Basquin constant prediction on additively manufactured laser powder bed fusion alloys "
        "using XGBoost",
        "The Basquin power law is an empirical model for high cycle fatigue trained on S-N datasets "
        "of Ti-6Al-4V, IN718, SS316L and AlSi10Mg.",
        0.62,
        1.0,
        "疲劳寿命预测",
        ["lpbf_tc4", "impact_validation"],
        "",
    ),
    (
        69,
        "10.1016/j.compstruct.2026.121204",
        "Effect of oblique impact on the ballistic limit and energy absorption of multifunctional FMLs",
        "",
        0.60,
        0.9,
        "纤维金属层合板抗冲击",
        ["impact_validation"],
        "wrong_material",
    ),
    (
        70,
        "10.1016/j.scriptamat.2026.117726",
        "The intrinsic contribution of dislocation slip to cryogenic hardening of face-centered cubic metals: "
        "Nickel at 15 K",
        "Pure nickel was studied at room temperature and 15 K using in situ neutron diffraction.",
        0.59,
        1.0,
        "低温位错滑移硬化机制",
        ["temperature"],
        "",
    ),
)


class December24FeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = load_settings(ROOT)

    def ranked(self, doi, title, score, weight, abstract=""):
        return RankedWork(
            source="fixture",
            identifier=doi,
            doi=doi,
            title=title,
            abstract=abstract,
            score=score,
            similarity=0.8,
            recency_score=1,
            metric_score=0,
            author_bonus=0,
            venue_bonus=0,
            label="consider" if score >= self.settings.scoring.thresholds.consider else "ignore",
            extra={"watched_authors": [{"name": "Pengwan Chen"}], "priority_multiplier": weight},
        )

    def test_title_demotions_exclude_both_main_and_author_lanes_without_feedback(self):
        threshold = self.settings.scoring.thresholds.consider
        for issue, doi, title, abstract, previous, old_weight, rule_name, _, _ in CASES:
            with self.subTest(issue=issue):
                work = CandidateWork(source="fixture", identifier=doi, doi=doi, title=title, abstract=abstract)
                name, weight = research_priority(work, self.settings.scoring)
                self.assertEqual((name, weight), (rule_name, 0.55))
                projected = previous * weight / old_weight
                self.assertLess(projected, threshold)
                ranked = self.ranked(doi, title, projected, weight, abstract=abstract)
                self.assertEqual(ranked.label, "ignore")
                self.assertEqual(author_news([ranked], self.settings.author_watch), [])

    def test_closed_issues_deduplicate_67_68_and_suppress_both_lanes_by_doi(self):
        config = self.settings.research
        issues, works = [], []
        for idx, (number, doi, title, abstract, _, _, _, facets, reason) in enumerate(CASES):
            payload = {"doi": doi, "facets": facets, "rating": "irrelevant"}
            marker = "v1"
            if reason:
                payload["reason"] = reason
                payload["applicability"] = "auto"
                marker = "v2"
            issues.append({
                "number": number,
                "user": {"login": config.feedback_owner},
                "state": "closed",
                "updated_at": f"2026-12-24T11:0{idx}:00Z",
                "body": f"<!-- zotwatch-feedback-{marker} -->\n```json\n{json.dumps(payload)}\n```",
            })
            # Duplicate feedback issue #68 shares the exact same DOI as #67.
            if number == 67:
                issues.append({
                    "number": 68,
                    "user": {"login": config.feedback_owner},
                    "state": "closed",
                    "updated_at": "2026-12-24T11:09:00Z",
                    "body": f"<!-- zotwatch-feedback-v1 -->\n```json\n{json.dumps(payload)}\n```",
                })
            works.append(self.ranked(doi, title, 0.85, 1.0, abstract=abstract))

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data" / "feedback-issues.json"
            path.parent.mkdir()
            path.write_text(json.dumps(issues), encoding="utf-8")
            entries = load_feedback(tmp, config)
            model = FeedbackModel(entries, config)

        self.assertEqual(len(entries), 7)
        self.assertEqual(len(model.entries), 7)
        self.assertEqual(model.preferences, {})
        self.assertEqual(model.reason_summary().get("impact_validation"), {"wrong_material": 2})

        tagged = model.apply(works, self.settings.scoring.thresholds)
        self.assertTrue(all(w.extra["feedback_suppressed"] for w in tagged))
        self.assertTrue(all(w.label == "ignore" for w in tagged))
        self.assertEqual(feedback_delivery_candidates(tagged), [])
        self.assertEqual(author_news(tagged, self.settings.author_watch), [])

        # Unrelated core paper by a watched author still passes both lanes.
        genuine = self.ranked(
            "10.1016/j.ijimpeng.2026.999999",
            "Inverse identification of Johnson-Cook constitutive parameters of Ti-6Al-4V under dynamic impact",
            0.78,
            1.0,
        )
        tagged_genuine = model.apply([genuine], self.settings.scoring.thresholds)
        self.assertEqual(len(feedback_delivery_candidates(tagged_genuine)), 1)
        self.assertEqual(len(author_news(tagged_genuine, self.settings.author_watch)), 1)

    def test_keep_cross_metal_mechanics_temperature_strain_rate_and_calibration(self):
        protected = (
            ("Thermoviscoplastic constitutive modeling of LPBF Ti-6Al-4V under high strain rate and cryogenic temperature", 1.0),
            ("Surrogate-assisted Bayesian optimization for inverse identification of Johnson-Cook constitutive parameters of Ti-6Al-4V", 1.0),
            ("Inverse identification of ductile fracture parameters of 6061 aluminum alloy using FEMU", 1.0),
            ("Dynamic deformation and constitutive modeling of high-strength steel across strain rates", 1.0),
            ("Cryogenic ductile fracture and strain hardening of 316L stainless steel", 1.0),
            ("Effect of oblique impact on the ballistic limit and ductile fracture of 2024 aluminum plates", 1.0),
            ("Effect of oblique impact on the ballistic limit and energy absorption of 2024 aluminum plates",
             self.settings.scoring.default_priority_multiplier),
            ("Data-driven constitutive modeling of LPBF Ti-6Al-4V using XGBoost", 1.0),
            ("Constitutive modeling of dislocation slip and cryogenic hardening in FCC nickel alloys", 1.0),
            ("Constitutive model for NiAl precipitate effects on dynamic deformation mechanisms of steel", 1.0),
            ("Constitutive modeling of shock-induced gradient hardening in CrMnFeCoNi high-entropy alloys", 1.0),
        )
        for title, expected in protected:
            with self.subTest(title=title):
                work = CandidateWork(
                    source="fixture",
                    identifier=title,
                    title=title,
                    abstract="Contrast with sapphire JH-2 armor, Basquin S-N fatigue, and FMLs.",
                )
                self.assertEqual(research_priority(work, self.settings.scoring)[1], expected)


if __name__ == "__main__":
    unittest.main()
