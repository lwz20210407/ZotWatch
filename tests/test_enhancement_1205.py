"""Tests for the 2026-12-05 ZotWatch research-coverage, profile, and ranking enhancements."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.aminer_shadow import trial_candidates
from src.author_watch import author_news, mark_watched_authors
from src.entity_tracking import ORG_MECHANICS_SEARCH, fetch_entities, valid_issn
from src.lineage import Lookup, build_lineage, resolve_week
from src.models import CandidateWork, RankedWork, ZoteroItem
from src.problem_ranking import build_problem_profiles
from src.research_features import FeedbackEntry, facet_ids, implicit_zotero_feedback
from src.score_rank import WorkRanker, _journal_quality_score, _venue_bonus
from src.settings import AuthorWatchConfig, TrackedAuthor, load_settings
from src.topic_matching import canonical_venue_name, matches_term, research_priority
from src.zotero_local import iter_local_items

ROOT = Path(__file__).resolve().parents[1]


class VenueMetricsAndWhitelistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = load_settings(ROOT)
        ranker = object.__new__(WorkRanker)
        ranker.base_dir = ROOT
        cls.metrics = ranker._load_journal_metrics()

    def test_previously_broken_tracked_journals_now_resolve_real_sjr(self) -> None:
        expected_high_sjr = [
            "Journal of Materials Science & Technology",
            "Materials & Design",
            "Computers & Structures",
            "Optics & Laser Technology",
            "Acta Mechanica Sinica",
            "Fatigue & Fracture of Engineering Materials & Structures",
            "The International Journal of Advanced Manufacturing Technology",
            "Journal of Engineering Mechanics",
            "Metallurgical and Materials Transactions A",
        ]
        for venue in expected_high_sjr:
            with self.subTest(venue=venue):
                quality, sjr = _journal_quality_score(venue, self.metrics, self.settings.scoring.scales)
                self.assertIsNotNone(sjr, f"{venue} fell back to journal_unknown")
                self.assertGreater(sjr, 0.6)
                self.assertGreater(quality, self.settings.scoring.scales.journal_unknown)

    def test_ambiguous_series_prefixes_do_not_collide(self) -> None:
        # Materials Science and Engineering has :A and :B in Scimago; :A must remain distinct.
        _, sjr_a = _journal_quality_score("Materials Science and Engineering: A", self.metrics, self.settings.scoring.scales)
        self.assertIsNotNone(sjr_a)
        self.assertEqual(canonical_venue_name("Materials & Design"), "materials and design")
        self.assertEqual(_venue_bonus("Materials and Design", self.settings.scoring.whitelist_venues), 1.0)
        self.assertEqual(_venue_bonus("Journal of Materials Science and Technology", self.settings.scoring.whitelist_venues), 1.0)
        # Bilingual Pinyin/English Scimago entries now resolve SJR and whitelist bonus.
        for cn_en in ("Acta Metallurgica Sinica", "Explosion and Shock Waves", "Acta Armamentarii"):
            _, sjr_cn = _journal_quality_score(cn_en, self.metrics, self.settings.scoring.scales)
            self.assertIsNotNone(sjr_cn, cn_en)
        self.assertEqual(_venue_bonus("Binggong Xuebao/Acta Armamentarii", self.settings.scoring.whitelist_venues), 1.0)

    def test_all_configured_issns_have_valid_check_digits(self) -> None:
        for venue, issn in self.settings.sources.tracked_venue_issns.items():
            with self.subTest(venue=venue, issn=issn):
                self.assertTrue(valid_issn(issn))


class ProfilePurificationAndFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = load_settings(ROOT)

    def test_recursive_collection_exclusion_preserves_shared_phd_items(self) -> None:
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "zotero.sqlite"
            conn = sqlite3.connect(db)
            conn.executescript("""
                CREATE TABLE itemTypes (itemTypeID INTEGER PRIMARY KEY, typeName TEXT);
                CREATE TABLE fields (fieldID INTEGER PRIMARY KEY, fieldName TEXT);
                CREATE TABLE itemDataValues (valueID INTEGER PRIMARY KEY, value TEXT);
                CREATE TABLE itemData (itemID INTEGER, fieldID INTEGER, valueID INTEGER);
                CREATE TABLE items (itemID INTEGER PRIMARY KEY, key TEXT, itemTypeID INTEGER, version INTEGER, dateAdded TEXT);
                CREATE TABLE creators (creatorID INTEGER PRIMARY KEY, firstName TEXT, lastName TEXT);
                CREATE TABLE itemCreators (itemID INTEGER, creatorID INTEGER, orderIndex INTEGER);
                CREATE TABLE tags (tagID INTEGER PRIMARY KEY, name TEXT);
                CREATE TABLE itemTags (itemID INTEGER, tagID INTEGER);
                CREATE TABLE collections (collectionID INTEGER PRIMARY KEY, parentCollectionID INTEGER, key TEXT);
                CREATE TABLE collectionItems (collectionID INTEGER, itemID INTEGER);
                CREATE TABLE deletedItems (itemID INTEGER PRIMARY KEY);
                CREATE TABLE deletedCollections (collectionID INTEGER PRIMARY KEY);
            """)
            conn.executemany("INSERT INTO itemTypes VALUES(?,?)", [(1, "journalArticle"), (2, "computerProgram")])
            conn.executemany("INSERT INTO fields VALUES(?,?)", [(1, "title"), (2, "DOI")])
            # Collection 10 (EXCL_ROOT) -> child 11 (EXCL_CHILD); Collection 20 (PHD_CORE)
            conn.executemany("INSERT INTO collections VALUES(?,?,?)", [
                (10, None, "EXCL_ROOT"), (11, 10, "EXCL_CHILD"), (20, None, "PHD_CORE"),
            ])
            # Item 1: only in EXCL_CHILD -> dropped
            # Item 2: in BOTH EXCL_CHILD and PHD_CORE -> kept!
            # Item 3: retracted DOI -> dropped
            # Item 4: computerProgram -> dropped
            rows = [
                (1, "K_CERAMIC", 1, "Ceramic ball armor target", "10.1/cer", [11]),
                (2, "K_SHARED", 1, "Johnson-Cook Ti-6Al-4V plate impact", "10.1/jc", [11, 20]),
                (3, "K_RETRACT", 1, "Retracted paper", "10.1016/j.jallcom.2024.177005", [20]),
                (4, "K_ADDON", 2, "Addon item", "", [20]),
            ]
            for iid, key, tid, title, doi, cols in rows:
                conn.execute("INSERT INTO items VALUES(?,?,?,0,'2026-11-24 12:00:00')", (iid, key, tid))
                conn.execute("INSERT INTO itemDataValues VALUES(?,?)", (iid * 10 + 1, title))
                conn.execute("INSERT INTO itemData VALUES(?,1,?)", (iid, iid * 10 + 1))
                if doi:
                    conn.execute("INSERT INTO itemDataValues VALUES(?,?)", (iid * 10 + 2, doi))
                    conn.execute("INSERT INTO itemData VALUES(?,2,?)", (iid, iid * 10 + 2))
                for cid in cols:
                    conn.execute("INSERT INTO collectionItems VALUES(?,?)", (cid, iid))
            conn.commit()
            conn.close()

            kept = {
                item.key: item
                for item, _ in iter_local_items(
                    tmp,
                    exclude_collection_keys=["EXCL_ROOT"],
                    exclude_dois=["10.1016/j.jallcom.2024.177005"],
                )
            }
            self.assertEqual(set(kept), {"K_SHARED"})
            self.assertEqual(kept["K_SHARED"].raw["data"]["dateAdded"], "2026-11-24 12:00:00")

    def test_recent_items_shift_facet_centroid_only_when_opted_in(self) -> None:
        now = datetime.now(timezone.utc)
        old_item = ZoteroItem(
            key="OLD", version=0, title="Ductile fracture criterion of steel",
            raw={"data": {"dateAdded": (now - timedelta(days=600)).isoformat()}},
        )
        new_item = ZoteroItem(
            key="NEW", version=0, title="Ductile fracture locus calibration",
            raw={"data": {"dateAdded": (now - timedelta(days=10)).isoformat()}},
        )
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        # Default shipped config keeps equal centroid weight to avoid batch-import feedback loops.
        default_profiles = build_problem_profiles([old_item, new_item], vectors, self.settings.research)
        default_c = default_profiles["ductile_fracture"]["centroid"]
        self.assertAlmostEqual(default_c[0], default_c[1], places=5)
        # Explicit opt-in shifts centroid toward recent items.
        opted_cfg = self.settings.research.model_copy(update={"recent_profile_days": 180, "recent_profile_weight": 2.0})
        profiles = build_problem_profiles([old_item, new_item], vectors, opted_cfg)
        centroid = profiles["ductile_fracture"]["centroid"]
        self.assertGreater(centroid[1], centroid[0])

    def test_implicit_zotero_feedback_infers_only_post_delivery_saves(self) -> None:
        sent = {
            "work:10.1016/j.ijplas.2026.104762": "2026-09-18T13:36:33+00:00",
            "work:10.1016/j.old.2020.1": "2026-09-18T13:36:33+00:00",
            "work:10.1016/j.rejected.2026.1": "2026-09-18T13:36:33+00:00",
        }
        items = [
            ZoteroItem(
                key="SAVED", version=0,
                title="An evolving non-associated Hill-Barlat yield criterion for anisotropic hardening",
                doi="https://doi.org/10.1016/j.ijplas.2026.104762",
                raw={"data": {"dateAdded": "2026-11-24 11:42:45"}},
            ),
            ZoteroItem(
                key="PREEXISTING", version=0,
                title="Ductile fracture of Ti-6Al-4V",
                doi="10.1016/j.old.2020.1",
                raw={"data": {"dateAdded": "2024-05-01 10:00:00"}},
            ),
            ZoteroItem(
                key="EXPLICIT_REJECT", version=0,
                title="Ductile fracture of steel",
                doi="10.1016/j.rejected.2026.1",
                raw={"data": {"dateAdded": "2026-11-25 10:00:00"}},
            ),
        ]
        explicit = [FeedbackEntry(doi="10.1016/j.rejected.2026.1", rating="irrelevant")]
        inferred = implicit_zotero_feedback(items, sent, self.settings.research, explicit)
        self.assertEqual([e.doi for e in inferred], ["10.1016/j.ijplas.2026.104762"])
        self.assertEqual(inferred[0].rating, "direct")
        self.assertIn("stress_state", inferred[0].facets)
        # Malformed dateAdded never crashes profile weighting or implicit feedback.
        bad_date_item = ZoteroItem(
            key="BAD", version=0, title="Ductile fracture locus", doi="10.1016/j.bad.1",
            raw={"data": {"dateAdded": "not-a-valid-date"}},
        )
        self.assertEqual(implicit_zotero_feedback([bad_date_item], {"work:10.1016/j.bad.1": "2026-09-18T00:00:00Z"}, self.settings.research), [])
        self.assertIn("ductile_fracture", build_problem_profiles([bad_date_item], np.array([[1.0, 0.0]], dtype=np.float32), self.settings.research))


class FacetAndLineageAndEntityEnhancementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = load_settings(ROOT)

    def test_ti2alnb_intermetallic_is_not_classified_as_lpbf_tc4(self) -> None:
        work = CandidateWork(
            source="test", identifier="ti2alnb",
            title="High-Temperature Ti2AlNb Alloy Processed by Laser Powder Bed Fusion",
            abstract="Additive manufacturing of Ti2AlNb, a titanium aluminide, with low porosity.",
        )
        self.assertNotIn("lpbf_tc4", facet_ids(work, self.settings.research))
        self.assertLessEqual(research_priority(work, self.settings.scoring)[1], 0.70)
        # Core ductile fracture mode transition papers must NOT be demoted to 0.55.
        fmt = CandidateWork(source="test", identifier="fmt", title="Numerical simulation of fracture mode transition in ductile plates")
        self.assertGreater(research_priority(fmt, self.settings.scoring)[1], 0.55)

    def test_dmls_and_new_chain_keywords_match(self) -> None:
        self.assertTrue(matches_term("Direct metal laser sintering of Ti64", "LPBF"))
        self.assertTrue(matches_term("DMLS Ti-6Al-4V fracture", "LPBF"))
        for title, facet in [
            ("Tabulated Johnson-Cook and CrachFEM failure modeling in LS-DYNA", "umat_implementation"),
            ("Discovering pressure-sensitive plasticity with EUCLID", "calibration"),
            ("Peirs specimen and in-plane torsion tests for Ti-6Al-4V", "stress_state"),
        ]:
            with self.subTest(title=title):
                w = CandidateWork(source="t", identifier=title, title=title)
                self.assertIn(facet, facet_ids(w, self.settings.research))

    def test_author_watch_rescues_missing_early_view_affiliation_only_with_watched_coauthor(self) -> None:
        cfg = AuthorWatchConfig(
            enabled=True,
            authors=[
                TrackedAuthor(name="Guarded", openalex_ids=["A1"], institution_ids=["I100"]),
                TrackedAuthor(name="KnownCoauthor", openalex_ids=["A2"], institution_ids=[]),
            ],
        )
        solo_unaffiliated = CandidateWork(
            source="openalex", identifier="w1", title="Plasticity",
            extra={"openalex_authorships": [{"author_id": "A1", "institution_ids": []}]},
        )
        coauthored_early_view = CandidateWork(
            source="openalex", identifier="w2", title="Plasticity",
            extra={"openalex_authorships": [
                {"author_id": "A1", "institution_ids": []},
                {"author_id": "A2", "institution_ids": []},
            ]},
        )
        self.assertNotIn("watched_authors", mark_watched_authors(solo_unaffiliated, cfg).extra)
        matched = mark_watched_authors(coauthored_early_view, cfg).extra.get("watched_authors", [])
        self.assertEqual({m["author_id"] for m in matched}, {"A1", "A2"})
        # Two unverified/rejected homonym buckets must never mutually rescue each other.
        cfg_homonyms = AuthorWatchConfig(
            enabled=True,
            authors=[
                TrackedAuthor(name="Homonym1", openalex_ids=["A10"], institution_ids=["I100"]),
                TrackedAuthor(name="Homonym2", openalex_ids=["A20"], institution_ids=["I200"]),
            ],
        )
        both_unaffiliated = CandidateWork(
            source="openalex", identifier="w3", title="Plasticity",
            extra={"openalex_authorships": [
                {"author_id": "A10", "institution_ids": []},
                {"author_id": "A20", "institution_ids": ["I999"]},
            ]},
        )
        self.assertNotIn("watched_authors", mark_watched_authors(both_unaffiliated, cfg_homonyms).extra)

        low_peripheral = RankedWork(
            source="t", identifier="p", title="Fatigue", score=0.38, similarity=0.5,
            recency_score=1, metric_score=0, author_bonus=0, venue_bonus=0, label="ignore",
            extra={"watched_authors": [{"name": "Guarded"}], "priority_multiplier": 0.70},
        )
        self.assertEqual(author_news([low_peripheral], cfg), [])

    def test_organization_entity_watch_applies_mechanics_search_filter(self) -> None:
        entries = [{
            "key": "organization:org1", "kind": "organization", "aminer_id": "org1",
            "name": "Test University", "enabled": True, "openalex_ids": ["I123"], "issns": [],
        }]
        with TemporaryDirectory() as tmp, patch("src.source_paging.iter_works", return_value=iter([])) as pages:
            fetch_entities(Mock(), self.settings, entries, datetime.now(timezone.utc), Path(tmp))
            params = pages.call_args.args[2]
            self.assertEqual(params["search"], ORG_MECHANICS_SEARCH)

    def test_lineage_links_doiless_technical_reports_by_specific_title(self) -> None:
        report_title = "Evaluation of Ti-6Al-4V Input Parameters for MAT_224 in LS-DYNA"
        library = [SimpleNamespace(title=report_title, doi=None, year=2020)]
        new_work = CandidateWork(
            source="openalex", identifier="W999", doi="10.1016/j.ijimpeng.2026.1",
            title="Ballistic impact of TC4 plates",
            extra={"referenced_works": ["https://openalex.org/W500"]},
        )

        class StubSession:
            def request(self, method, url, params=None, **kwargs):
                flt = params["filter"]
                if flt.startswith("doi:"):
                    rows = [{"id": "https://openalex.org/W999", "doi": "https://doi.org/10.1016/j.ijimpeng.2026.1",
                             "referenced_works": ["https://openalex.org/W500"]}]
                else:
                    rows = [{"id": "https://openalex.org/W500", "display_name": report_title,
                             "publication_year": 2020, "doi": None, "cited_by_count": 35}]
                resp = Mock(status_code=200)
                resp.json.return_value = {"results": rows}
                return resp

        lookup = Lookup(StubSession(), interval=0)
        lineage = build_lineage([new_work], library, resolve_week([new_work], lookup), lookup)
        self.assertEqual(len(lineage["papers"]), 1)
        self.assertEqual(lineage["papers"][0]["library"][0]["title"], report_title)
        # Differing DOIs must never match by title fallback.
        library_with_other_doi = [SimpleNamespace(title=report_title, doi="10.1016/j.other.1", year=2020)]
        class DiffDoiSession(StubSession):
            def request(self, method, url, params=None, **kwargs):
                resp = super().request(method, url, params=params, **kwargs)
                if not params["filter"].startswith("doi:"):
                    resp.json.return_value = {"results": [{"id": "https://openalex.org/W500", "display_name": report_title,
                                                           "publication_year": 2020, "doi": "https://doi.org/10.1016/j.diff.2", "cited_by_count": 35}]}
                return resp
        lookup2 = Lookup(DiffDoiSession(), interval=0)
        self.assertEqual(build_lineage([new_work], library_with_other_doi, resolve_week([new_work], lookup2), lookup2)["papers"], [])

    def test_aminer_trial_filters_archival_classics_while_keeping_recent_and_undated(self) -> None:
        now_year = datetime.now(timezone.utc).year
        kolsky_1963 = CandidateWork(source="aminer", identifier="a1", title="Kolsky 1963 SHPB",
                                    extra={"aminer_id": "1", "publication_year": 1963})
        recent = CandidateWork(source="aminer", identifier="a2", title="Recent TC4 plasticity",
                               extra={"aminer_id": "2", "publication_year": now_year})
        undated = CandidateWork(source="aminer", identifier="a3", title="Undated preprint",
                                extra={"aminer_id": "3"})
        got = trial_candidates({"baseline": [], "aminer": [kolsky_1963, recent, undated]},
                               keep_unseen=lambda ws: ws)
        self.assertEqual([w.title for w in got], ["Recent TC4 plasticity", "Undated preprint"])


if __name__ == "__main__":
    unittest.main()
