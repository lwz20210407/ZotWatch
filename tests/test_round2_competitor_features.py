from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.abstract_fill import _works_without_abstract
from src.aminer_source import query_plan
from src.author_watch import _select_polled_author_ids
from src.build_profile import _item_neighbor_meta
from src.citation_watch import CitationDiscovery, recommendation_reasons
from src.contrastive_feedback import ContrastiveFeedbackScorer, _harvest_local_report_texts
from src.entity_tracking import confirm, fetch_entities, load_registry, mark_entities
from src.lineage import Lookup, build_lineage, resolve_week
from src.mechanics_cards import attach_mechanics_cards, extract_mechanics_card
from src.metadata_enrich import recover_missing_abstracts
from src.models import CandidateWork, RankedWork, ZoteroItem
from src.push_to_zotero import ZoteroPusher, coins_query, work_to_ris, zotero_select_url
from src.report_html import render_html
from src.research_features import FeedbackEntry
from src.settings import load_settings

ROOT = Path(__file__).resolve().parents[1]


def _make_ranked(**kwargs) -> RankedWork:
    base = dict(
        source="openalex",
        identifier="W999",
        title="Anisotropic plasticity and ductile fracture of LPBF Ti-6Al-4V under dynamic loading",
        abstract=(
            "Laser powder bed fusion (LPBF) as-built and HIP Ti-6Al-4V specimens were tested "
            "at strain rates from 0.001 to 3500 s-1 and temperatures from 293 to 873 K using SHPB "
            "and stereo-DIC. Stress triaxiality and Lode angle parameter effects were calibrated "
            "via FEMU for GISSMO and MAT_224 in LS-DYNA and Abaqus VUMAT with nonlocal mesh "
            "regularization, validated against ballistic limit V50 tests. Source code is publicly "
            "available at https://github.com/example/tc4-vumat and https://zenodo.org/record/12345."
        ),
        authors=["Yanshan Lou", "Dirk Mohr"],
        doi="10.1016/j.ijplas.2026.109999",
        url="https://www.sciencedirect.com/science/article/pii/S0749641926009999",
        venue="International Journal of Plasticity",
        published=datetime(2026, 11, 20, tzinfo=timezone.utc),
        score=0.84,
        similarity=0.72,
        recency_score=0.90,
        metric_score=0.20,
        author_bonus=0.0,
        venue_bonus=1.0,
        journal_quality=0.92,
        journal_sjr=3.1,
        label="must_read",
        extra={
            "title_zh": "动态加载下LPBF Ti-6Al-4V各向异性塑性与延性断裂",
            "tldr_zh": "针对LPBF及HIP态TC4开展宽温宽率SHPB-DIC试验，建立考虑三轴度与Lode角的GISSMO/MAT_224模型并完成弹道V50验证。",
            "research_facets": ["lpbf_tc4", "ductile_fracture", "umat_implementation"],
            "nearest_library_work": {
                "key": "ABCD1234",
                "title": "Fracture of LPBF Ti-6Al-4V under multiaxial loading",
                "doi": "10.1016/j.msea.2019.05.097",
                "year": 2019,
            },
        },
    )
    base.update(kwargs)
    return RankedWork(**base)


class Round2CompetitorFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = load_settings(ROOT)

    def test_openalex_only_entity_confirmation_and_rotation_cap(self) -> None:
        reg = load_registry(ROOT)
        self.assertGreaterEqual(len(reg["entries"]), 19)
        oa_only = [e for e in reg["entries"] if e.get("aminer_id") == ""]
        self.assertGreaterEqual(len(oa_only), 7)
        # Ensure AMiner query_plan safely skips empty aminer_id entries
        fake_person = {
            "key": "person:openalex:A999",
            "kind": "person",
            "aminer_id": "",
            "name": "OA Person",
            "enabled": True,
            "openalex_ids": ["A999"],
        }
        plan = query_plan(self.settings, [fake_person])
        self.assertFalse(any(r[0].startswith("entity:person:openalex:") for r in plan))

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            rev = base / "oa_org.json"
            rev.write_text(
                json.dumps({
                    "provider": "openalex",
                    "kind": "organization",
                    "status": "needs_review",
                    "candidates": [{"id": "I70768539", "display_name": "Mines Paris"}],
                }),
                encoding="utf-8",
            )
            added = confirm(base, rev, "I70768539", reason="Verified ROR", openalex_ids=["I70768539"])
            self.assertEqual(added["key"], "organization:openalex:I70768539")
            self.assertEqual(added["aminer_id"], "")
            w = CandidateWork(
                source="openalex",
                identifier="W1",
                title="Nonlocal GTN ductile tearing",
                extra={"openalex_authorships": [{"author_id": "A1", "institution_ids": ["I70768539"]}]},
            )
            tagged = mark_entities(w, [added])
            self.assertEqual(tagged.extra["watched_entities"][0]["evidence"], "openalex_id")

            # Verify per_run=6 polls up to 6 entities in one pass
            entries = [
                {**added, "key": f"organization:openalex:I{i}", "openalex_ids": [f"I{i}"]}
                for i in range(1, 8)
            ]
            with patch("src.source_paging.iter_works", return_value=iter([])) as mocked_iter:
                fetch_entities(Mock(), self.settings, entries, datetime.now(timezone.utc), base / "cur", per_run=6)
                self.assertEqual(mocked_iter.call_count, 6)

    def test_authors_config_and_biweekly_extended_tier_coverage(self) -> None:
        authors = [a for a in self.settings.author_watch.authors if a.enabled]
        self.assertGreaterEqual(len(authors), 108)
        seen_ids: dict[str, str] = {}
        for a in authors:
            for aid in a.openalex_ids:
                self.assertNotIn(aid, seen_ids, f"Duplicate OpenAlex ID {aid}")
                seen_ids[aid] = a.name
        w1 = datetime(2026, 12, 3, tzinfo=timezone.utc)   # ISO week 49
        w2 = w1 + timedelta(days=7)                       # ISO week 50
        core1, ext1 = _select_polled_author_ids(self.settings.author_watch, w1)
        core2, ext2 = _select_polled_author_ids(self.settings.author_watch, w2)
        self.assertEqual(core1, core2)
        self.assertLess(len(ext1), 20)
        # Union of two consecutive weeks covers 100% of enabled OpenAlex author IDs
        self.assertEqual(set(core1) | set(ext1) | set(ext2), set(seen_ids.keys()))

    def test_pre_rank_multi_source_abstract_recovery_and_strict_doi_guard(self) -> None:
        bare = CandidateWork(
            source="crossref",
            identifier="10.1016/j.ijplas.2026.104555",
            doi="10.1016/j.ijplas.2026.104555",
            title="Ductile fracture of LPBF Ti-6Al-4V under biaxial loading",
            abstract="",
            venue="International Journal of Plasticity",
        )
        mismatched = CandidateWork(
            source="crossref",
            identifier="10.1016/j.ijplas.2026.104556",
            doi="10.1016/j.ijplas.2026.104556",
            title="Another mechanics paper",
            abstract="",
            venue="International Journal of Plasticity",
        )
        long_ab = (
            "Full experimental and numerical investigation of ductile fracture initiation and "
            "stress triaxiality sensitivity in additively manufactured Ti-6Al-4V alloy sheets."
        )
        fake_session = Mock()
        fake_session.headers = {}
        # Stage 1 OpenAlex returns empty; Stage 2 Semantic Scholar returns exact match for 1st, wrong DOI for 2nd
        oa_resp = Mock(status_code=200)
        oa_resp.json.return_value = {"results": []}
        epmc_resp = Mock(status_code=200)
        epmc_resp.json.return_value = {"resultList": {"result": []}}
        fake_session.get.side_effect = [oa_resp, epmc_resp]

        s2_resp = Mock(status_code=200)
        s2_resp.json.return_value = [
            {
                "externalIds": {"DOI": "10.1016/j.ijplas.2026.104555"},
                "abstract": f"<jats:p>{long_ab}</jats:p>",
                "openAccessPdf": {"url": "https://arxiv.org/pdf/2612.12345.pdf"},
            },
            {
                "externalIds": {"DOI": "10.1016/WRONG.DOI"},
                "abstract": long_ab,
            },
        ]
        fake_session.post.return_value = s2_resp

        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "free-abstracts.json"
            recovered, stats = recover_missing_abstracts(
                [bare, mismatched], self.settings, session=fake_session, cache_path=cpath
            )
            self.assertEqual(stats["filled"], 1)
            self.assertEqual(recovered[0].abstract, long_ab)
            self.assertEqual(recovered[0].extra["abstract_filled_from"], "Semantic Scholar")
            self.assertEqual(recovered[0].extra["oa_pdf_url"], "https://arxiv.org/pdf/2612.12345.pdf")
            self.assertEqual(recovered[1].abstract, "")

            # Second pass hits local cache with zero network calls
            fake_session.post.reset_mock()
            recovered2, stats2 = recover_missing_abstracts(
                [bare], self.settings, session=fake_session, cache_path=cpath
            )
            self.assertEqual(stats2["cache_hits"], 1)
            fake_session.post.assert_not_called()
            self.assertEqual(recovered2[0].abstract, long_ab)

    def test_neighbor_tier_and_completeness_metadata(self) -> None:
        core_item = ZoteroItem(
            key="CORE1234",
            version=1,
            title="Core PhD opening item",
            abstract="Detailed constitutive calibration abstract exceeding forty characters easily.",
            collections=["REEQQ45T"],
        )
        review_short = ZoteroItem(
            key="REVW5678",
            version=1,
            title="Short title-only review",
            abstract="",
            collections=["BCTC82LT"],
        )
        # The shipped config is neutral: these weights lowered the score scale the
        # thresholds were calibrated on (must_read 13 -> 3), see config/zotero.yaml.
        shipped = self.settings.zotero.local
        for item in (core_item, review_short):
            meta = _item_neighbor_meta(item, shipped)
            self.assertAlmostEqual(meta["tier_weight"], 1.0)
            self.assertAlmostEqual(meta["completeness"], 1.0)

        # The mechanism still works when explicitly opted in.
        opted_in = shipped.model_copy(update={
            "core_collection_weight": 1.25,
            "broad_collection_weight": 0.85,
            "missing_abstract_weight": 0.82,
        })
        m_core = _item_neighbor_meta(core_item, opted_in)
        m_rev = _item_neighbor_meta(review_short, opted_in)
        self.assertEqual(m_core["key"], "CORE1234")
        self.assertTrue(m_core["is_core"])
        self.assertAlmostEqual(m_core["tier_weight"], 1.25)
        self.assertAlmostEqual(m_core["completeness"], 1.0)
        self.assertFalse(m_rev["is_core"])
        self.assertAlmostEqual(m_rev["tier_weight"], 0.85)
        self.assertAlmostEqual(m_rev["completeness"], 0.82)

    def test_contrastive_rocchio_default_off_and_opt_in_guards(self) -> None:
        self.assertFalse(self.settings.research.contrastive_feedback_enabled)
        self.assertFalse(self.settings.research.implicit_zotero_feedback)

        pos_vec = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        neg_vec = np.array([[0.0, 1.0, 0.0, 0.0], [0.05, 0.99, 0.0, 0.0]], dtype=np.float32)
        neg_meta = [
            {"doi": "10.1000/neg1", "title": "Pure EBSD grain growth without mechanics"},
            {"doi": "10.1000/neg2", "title": "Biomedical Ti coating corrosion"},
        ]
        # Default shipped settings leave scores untouched (respecting e39648b single-paper rule).
        default_scorer = ContrastiveFeedbackScorer(pos_vec, neg_vec, neg_meta, self.settings)
        sample = _make_ranked(identifier="s1", score=0.68, label="consider")
        self.assertEqual(default_scorer.apply([sample], Mock(), self.settings.scoring.thresholds)[0].score, 0.68)

        # Opt-in mode: penalizes twins, protects authoritative titles, and never promotes consider -> must_read.
        opt_settings = self.settings.model_copy(deep=True)
        opt_settings.research.contrastive_feedback_enabled = True
        opt_settings.research.contrastive_neg_threshold = 0.58
        opt_settings.research.contrastive_max_penalty = 0.12
        opt_settings.research.contrastive_max_boost = 0.05
        scorer = ContrastiveFeedbackScorer(pos_vec, neg_vec, neg_meta, opt_settings)

        off_topic_twin = _make_ranked(
            identifier="off",
            title="Grain morphology evolution in heat-treated alloy",
            score=0.68,
            label="consider",
            extra={"nearest_similarity": 0.52, "research_priority": ""},
        )
        auth_core = _make_ranked(
            identifier="auth",
            title="Ductile fracture of Ti-6Al-4V under dynamic loading",
            score=0.75,
            label="must_read",
            extra={"nearest_similarity": 0.55, "research_priority": "TC4核心研究"},
        )
        pos_aligned = _make_ranked(
            identifier="pos",
            title="Saved-like VFM calibration paper",
            score=0.67,
            label="consider",
            extra={"nearest_similarity": 0.65, "research_priority": ""},
        )

        fake_vec = Mock(text_separator="\n")
        fake_vec.encode.return_value = np.array(
            [
                [0.02, 0.98, 0.0, 0.0],  # twin of rejected cluster
                [0.02, 0.98, 0.0, 0.0],  # protected by authoritative core rule
                [0.96, 0.05, 0.0, 0.0],  # aligned with positive prototype
            ],
            dtype=np.float32,
        )
        out = {w.identifier: w for w in scorer.apply([off_topic_twin, auth_core, pos_aligned], fake_vec, opt_settings.scoring.thresholds)}
        self.assertLess(out["off"].score, 0.62)
        self.assertIn("nearest_negative_work", out["off"].extra)
        self.assertEqual(out["auth"].score, 0.75)  # authoritative core rule untouched
        self.assertGreater(out["pos"].score, 0.70)
        self.assertEqual(out["pos"].label, "consider")  # never promotes label upward

    def test_centered_implicit_feedback_and_budget_session_s2_caching(self) -> None:
        from src.network_budget import BudgetSession
        from src.research_features import FeedbackModel

        imp_entries = [
            FeedbackEntry(doi=f"10.1016/imp.{i}", rating="direct", facets=["other_metals", "stress_state"], origin="implicit")
            for i in range(10)
        ] + [
            FeedbackEntry(doi="10.1016/imp.tc4", rating="direct", facets=["lpbf_tc4"], origin="implicit")
        ]
        fb = FeedbackModel(imp_entries, self.settings.research)
        # Mean across all facets is zero (relative centering)
        self.assertAlmostEqual(sum(fb.implicit_preferences.values()), 0.0, places=6)
        # Implicit preference never promotes consider -> must_read
        cand = _make_ranked(score=0.695, label="consider", extra={"primary_problem": "other_metals"})
        adjusted = fb.apply([cand], self.settings.scoring.thresholds)[0]
        self.assertGreater(adjusted.score, 0.70)
        self.assertEqual(adjusted.label, "consider")

        # BudgetSession caches and caps Semantic Scholar POST batch requests
        with tempfile.TemporaryDirectory() as td:
            net_cfg = self.settings.network.model_copy(update={"semanticscholar_max_requests": 1})
            bs = BudgetSession(td, net_cfg)
            mock_resp = Mock(status_code=200, headers={}, url="https://api.semanticscholar.org/graph/v1/paper/batch")
            mock_resp.json.return_value = [{"externalIds": {"DOI": "10.1/a"}, "abstract": "Cached S2 abstract"}]
            with patch("requests.Session.request", return_value=mock_resp) as super_req:
                r1 = bs.post("https://api.semanticscholar.org/graph/v1/paper/batch", json={"ids": ["DOI:10.1/a"]})
                self.assertEqual(r1.status_code, 200)
                # Identical batch hits cache even after cap=1 is reached
                r2 = bs.post("https://api.semanticscholar.org/graph/v1/paper/batch", json={"ids": ["DOI:10.1/a"]})
                self.assertEqual(r2.json()[0]["abstract"], "Cached S2 abstract")
                self.assertEqual(super_req.call_count, 1)
                self.assertEqual(bs.cache_hits, 1)

    def test_co_citation_bridge_discovers_shared_unowned_upstream_paper(self) -> None:
        now = datetime.now(timezone.utc)
        recent_str = (now - timedelta(days=20)).isoformat()
        lib_items = [
            ZoteroItem(
                key=f"LIB0000{i}",
                version=1,
                title=f"Recent PhD paper {i}",
                doi=f"10.1016/lib.{i}",
                collections=["REEQQ45T"],
                raw={"data": {"dateAdded": recent_str}},
            )
            for i in range(1, 5)
        ]
        discovery = CitationDiscovery(self.settings, session=Mock())

        def fake_query(filt, **kwargs):
            if filt.startswith("doi:"):
                return [
                    {
                        "id": f"https://openalex.org/W10{i}",
                        "doi": f"https://doi.org/10.1016/lib.{i}",
                        "display_name": f"Recent PhD paper {i}",
                        "referenced_works": ["https://openalex.org/W8888", "https://openalex.org/W101"],
                    }
                    for i in range(1, 5)
                ]
            if filt.startswith("openalex:"):
                return [
                    {
                        "id": "https://openalex.org/W8888",
                        "doi": "https://doi.org/10.1016/bridge.2021",
                        "display_name": "Unowned foundational nonlocal damage bridge paper",
                        "type": "article",
                        "is_retracted": False,
                        "publication_date": "2021-05-10",
                        "referenced_works": [],
                        "authorships": [{"author": {"id": "https://openalex.org/A1", "display_name": "J. Besson"}, "institutions": []}],
                        "primary_location": {"source": {"display_name": "International Journal of Plasticity"}},
                        "cited_by_count": 65,
                    }
                ]
            return []

        with patch.object(discovery, "query", side_effect=fake_query):
            bridges = discovery._discover_library_bridges(lib_items, now, now - timedelta(days=30))
        self.assertEqual(len(bridges), 1)
        self.assertEqual(bridges[0].extra["co_citation_count"], 4)
        ranked_bridge = _make_ranked(extra={**bridges[0].extra})
        reasons = recommendation_reasons(ranked_bridge)
        self.assertTrue(any("共被引桥梁" in r for r in reasons))
        self.assertFalse(any("被相关论文引用：Recent PhD paper 1" in r for r in reasons))

    def test_elicit_style_mechanics_cards_and_open_code_badge(self) -> None:
        w = _make_ranked()
        enriched = attach_mechanics_cards([w], enabled=True)[0]
        pills = enriched.extra["mechanics_pills"]
        kinds = {p["kind"]: p["label"] for p in pills}
        self.assertIn("Ti-6Al-4V / TC4", kinds.get("material", ""))
        self.assertIn("LPBF/SLM", kinds.get("material", ""))
        self.assertIn("0.001 to 3500 s-1", kinds.get("condition", ""))
        self.assertIn("293 to 873 K", kinds.get("condition", ""))
        self.assertIn("三轴度 η + Lode θ̄", kinds.get("stress", ""))
        self.assertIn("MAT_224", kinds.get("model", ""))
        self.assertIn("LS-DYNA", kinds.get("solver", ""))
        self.assertEqual(kinds.get("open"), "GitHub 开源代码")
        self.assertTrue(enriched.extra["has_open_artifacts"])

        # Bare irrelevant text and tricky false-positive traps must never hallucinate pills
        bare = _make_ranked(
            title="Following a 2024 study on Ti-6Al-4V hip implant and SiCp/Al metal matrix composite MMC plates",
            abstract="Tested from 20 to 600 ℃.",
            url="https://www.mdpi.com/2075-4701/16/4340",
            extra={},
        )
        tricky = {p["kind"]: p["label"] for p in extract_mechanics_card(bare)["pills"]}
        self.assertNotIn("铝合金", tricky.get("material", ""))
        self.assertNotIn("高强钢", tricky.get("material", ""))
        self.assertNotIn("HIP", tricky.get("material", ""))
        self.assertNotIn("MMC", tricky.get("model", ""))
        self.assertIn("20 to 600 ℃", tricky.get("condition", ""))

    def test_zotero_coins_ris_deep_links_and_pusher_journal_article(self) -> None:
        w = attach_mechanics_cards([_make_ranked()], enabled=True)[0]
        ris = work_to_ris(w)
        self.assertIn("TY  - JOUR", ris)
        self.assertIn("DO  - 10.1016/j.ijplas.2026.109999", ris)
        self.assertIn("【一句话结论】", ris)
        self.assertIn("【力学参数卡】", ris)
        self.assertIn("info%3Adoi%2F10.1016%2Fj.ijplas.2026.109999", coins_query(w))
        self.assertEqual(zotero_select_url("ABCD1234"), "zotero://select/library/items/ABCD1234")
        self.assertEqual(zotero_select_url("bad-key"), "")

        # Lineage deep links + HTML report rendering + abstract_fill compatibility
        lib = [SimpleNamespace(key="ZKEY9999", title="Bai & Wierzbicki 2010 MMC", doi="10.1016/lib.mmc", year=2010)]
        fake_api = Mock()
        fake_api.request.return_value = Mock(
            status_code=200,
            json=lambda: {"results": [{"id": "https://openalex.org/W2", "display_name": "Bai & Wierzbicki 2010 MMC", "publication_year": 2010, "doi": "https://doi.org/10.1016/lib.mmc", "cited_by_count": 500}]},
        )
        lookup = Lookup(fake_api, interval=0)
        w_with_ref = w.model_copy(update={"extra": {**w.extra, "referenced_works": ["https://openalex.org/W2"]}})
        lin = build_lineage([w_with_ref], lib, {}, lookup)
        self.assertEqual(lin["papers"][0]["library"][0]["key"], "ZKEY9999")

        bare_card = _make_ranked(identifier="W2", doi="10.1016/bare.1", title="Bare Elsevier Paper", abstract="", extra={})
        with tempfile.TemporaryDirectory() as td:
            out_html = Path(td) / "report-20261205.html"
            render_html(
                [w_with_ref, bare_card],
                out_html,
                watched_works=[w_with_ref],
                lineage=lin,
                problem_names={"lpbf_tc4": "增材 TC4 缺陷与力学响应"},
            )
            html_text = out_html.read_text(encoding="utf-8")
            self.assertIn('class="Z3988"', html_text)
            self.assertNotIn('id="p0"', html_text)
            self.assertNotIn("join('\r", html_text)
            self.assertNotIn("join('\n", html_text)
            self.assertIn("chunks.join('\\r\\n')", html_text)
            self.assertIn("zotero://select/library/items/ABCD1234", html_text)
            self.assertIn("zotero://select/library/items/ZKEY9999", html_text)
            self.assertIn("GitHub 开源代码", html_text)
            self.assertIn("导入 Zotero (.ris)", html_text)
            # Ensure abstract_fill parser still detects bare cards cleanly
            bare_found = _works_without_abstract(out_html)
            self.assertEqual(len(bare_found), 1)
            self.assertEqual(bare_found[0].doi, "10.1016/bare.1")
            # Ensure contrastive report harvester reads back titles/abstracts cleanly
            harvested = _harvest_local_report_texts(Path(td).parent if False else Path(td), {"10.1016/j.ijplas.2026.109999"})
            # reports/ subdirectory convention test:
            rdir = Path(td) / "reports"
            rdir.mkdir()
            (rdir / "report-20261205.html").write_text(html_text, encoding="utf-8")
            harvested = _harvest_local_report_texts(Path(td), {"10.1016/j.ijplas.2026.109999"})
            self.assertIn("10.1016/j.ijplas.2026.109999", harvested)
            self.assertIn("LPBF Ti-6Al-4V", harvested["10.1016/j.ijplas.2026.109999"][0])

        # Verify ZoteroPusher creates bibliographic journalArticle + child note
        with patch.dict("os.environ", {"ZOTERO_API_KEY": "dummy-key"}):
            pusher = ZoteroPusher(self.settings)
            pusher._collection_key = "COL12345"
            pusher.session = Mock()
            top_resp = Mock(status_code=200)
            top_resp.json.return_value = []
            pusher.session.get.return_value = top_resp
            post_item_resp = Mock(status_code=200, content=b"{}")
            post_item_resp.json.return_value = {"successful": {"0": {"data": {"key": "ITEM8888"}}}}
            post_note_resp = Mock(status_code=200, content=b"{}")
            post_note_resp.json.return_value = {"successful": {"0": {"key": "NOTE8888"}}}
            pusher.session.post.side_effect = [post_item_resp, post_note_resp]

            pusher.push([w])
            self.assertEqual(pusher.session.post.call_count, 2)
            first_payload = pusher.session.post.call_args_list[0].kwargs["json"]
            self.assertEqual(first_payload[0]["itemType"], "journalArticle")
            self.assertEqual(first_payload[0]["DOI"], "10.1016/j.ijplas.2026.109999")
            second_payload = pusher.session.post.call_args_list[1].kwargs["json"]
            self.assertEqual(second_payload[0]["itemType"], "note")
            self.assertEqual(second_payload[0]["parentItem"], "ITEM8888")


if __name__ == "__main__":
    unittest.main()
