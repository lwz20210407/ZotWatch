"""Replay the multi-route W52 failure with real HTTP policy, pagination and rendering."""
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import requests
import yaml

from src.http_utils import DeferredRequest
from src.network_budget import BudgetSession

from src import cli, weekly_delivery
from src.discovery_health import DiscoveryUnavailable, require_usable_digest
from src.fetch_new import CandidateFetcher
from src.models import CandidateWork, RankedWork
from src.provider_health import check
from src.settings import load_settings


def response(body, status=200):
    r = requests.Response()
    r.status_code = status
    r._content = json.dumps(body).encode()
    if status == 429:
        r.headers["Retry-After"] = "3600"
    return r


class Outages(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.s = load_settings(Path(__file__).resolve().parents[1])
        self.s.sources.queries = ["steel plasticity"]
        self.s.sources.tracked_venues = []
        self.s.sources.aminer.enabled = False
        self.s.sources.request_interval_seconds = 0
        self.s.research.pre_rank_abstract_recovery = False
        self.s.research.method_comparison = False
        self.s.research.lineage = False
        self.s.translation.enabled = False
        self.fetcher = CandidateFetcher(self.s, self.root)
        self.now = datetime.now(timezone.utc)
        self.paper = CandidateWork(source="crossref", identifier="10.1234/steel", doi="10.1234/steel",
                                   title="Ductile fracture of steel under high strain rate", published=self.now)
        self.cr = {"message": {"items": [{"DOI": self.paper.doi, "title": [self.paper.title],
                  "published": {"date-parts": [[self.now.year, self.now.month, self.now.day]]}}]}}

    def test_w52_cooldown_allows_crossref_to_reach_real_email_preview(self):
        calls = []

        def transport(method, url, **kwargs):
            calls.append(url)
            if "openalex" in url:
                return response({}, 429)
            self.assertIn("crossref", url)
            return response(self.cr)

        def rank(works):
            return [RankedWork(**w.model_dump(), score=.76, similarity=.8, recency_score=1,
                               metric_score=0, author_bonus=0, venue_bonus=0, label="must_read") for w in works]

        with patch("requests.Session.request", side_effect=transport), patch("time.sleep"), \
             patch.object(cli, "ProfileBuilder"), patch.object(cli, "WorkRanker") as ranker, \
             patch.object(cli, "DedupeEngine") as dedupe, patch.object(cli, "VersionMonitor") as monitor, \
             patch.object(cli, "enrich_ranked_works", side_effect=lambda works, *a, **kw: works), \
             patch.object(cli, "CandidateFetcher", return_value=self.fetcher):
            dedupe.return_value.filter.side_effect = list
            ranker.return_value.rank.side_effect = rank
            monitor.return_value.check.return_value = []
            monitor.return_value.warnings = []
            cli.run_watch(self.root, self.s, Mock(), rss=True, report=True, top=20, push=False,
                          defer_history=True, prebuilt_profile=True)
        self.assertEqual(sum("openalex" in url for url in calls), 1)
        self.assertTrue(any("crossref" in url for url in calls))
        self.assertEqual(self.fetcher.health["OpenAlex authors"]["state"], "deferred")
        self.assertEqual(self.fetcher.health["Crossref"]["count"], 1)
        report = next((self.root / "reports").glob("report-*.html")).read_text("utf8")
        digest = next((self.root / "reports").glob("digest-*.html")).read_text("utf8")
        self.assertIn(self.paper.title, report)
        self.assertIn(self.paper.title, digest)
        self.assertIn("OpenAlex authors", report)
        self.assertIn("检索覆盖不完整", digest)
        self.assertFalse((self.root / "data/watch-state/state.json").exists())
        self.assertTrue((self.root / "data/watch-state/pending.json").exists())

    def test_all_down_uses_only_bounded_matching_cache_and_preserves_it(self):
        self.fetcher._save_cache([self.paper])
        cache = self.fetcher.cache_path
        payload = json.loads(cache.read_text("utf8"))
        with patch("requests.Session.request", return_value=response({}, 429)), patch("time.sleep"):
            for days, expected in [(7, 1), (10, 0), (-1, 0)]:
                payload["fetched_at"] = (self.now - timedelta(days=days)).isoformat()
                cache.write_text(json.dumps(payload), "utf8")
                before = cache.read_bytes()
                works = self.fetcher.fetch_all()
                self.assertEqual(len(works), expected)
                self.assertEqual(before, cache.read_bytes())
                with self.assertRaises(DiscoveryUnavailable):
                    require_usable_digest(self.fetcher.health, [], [])
            cache.write_text("[]", "utf8")
            self.assertEqual(self.fetcher.fetch_all(), [])
            self.assertEqual(cache.read_text("utf8"), "[]")

    def test_partial_pages_and_venue_outage_survive(self):
        self.s.sources.openalex.enabled = False
        self.s.sources.tracked_venues = ["Mechanics of Materials"]

        def partial(*args, **kwargs):
            if "query" in kwargs["context"]:
                yield self.cr["message"]["items"][0]
            raise requests.Timeout("transport failure")

        with patch("src.fetch_new.iter_works", side_effect=partial):
            self.assertEqual(len(self.fetcher.fetch_all()), 1)
        self.assertEqual(self.fetcher.health["Crossref"]["state"], "partial")
        self.assertEqual(self.fetcher.health["Crossref tracked/top venues"]["state"], "failed")
        self.assertFalse(self.fetcher.cache_path.exists())

    def test_bad_response_cannot_masquerade_as_quiet_week(self):
        self.s.sources.openalex.enabled = False
        with patch("requests.Session.request", return_value=response({"error": "bad"})):
            self.assertEqual(self.fetcher.fetch_all(), [])
        with self.assertRaises(DiscoveryUnavailable):
            require_usable_digest(self.fetcher.health, [], [])
        require_usable_digest({"Crossref": {"state": "ok", "count": 0}}, [], [])

    def test_aminer_shadow_never_rescues_failed_delivery(self):
        self.s.sources.aminer.enabled = True
        with patch("requests.Session.request", return_value=response({}, 429)), patch("time.sleep"), \
             patch("src.fetch_new.AMinerSource") as source:
            source.return_value.fetch.return_value = [self.paper]
            source.return_value.stats = {}
            self.assertEqual(self.fetcher.fetch_all(), [])
            source.return_value.fetch.assert_called_once()
            self.assertEqual(self.fetcher.health["AMiner (shadow)"]["count"], 1)
            with self.assertRaises(DiscoveryUnavailable):
                require_usable_digest(self.fetcher.health, [], [])

    def test_independent_checks_and_redaction(self):
        self.s.translation.enabled = True
        with patch.dict(os.environ, {"EMBEDDING_API_KEY": "test"}), \
             patch("src.provider_health.build_vectorizer", side_effect=ValueError("SECRET")), \
             patch("src.provider_health.ChineseEnricher._post", return_value=[{"title_zh": "测试"}]):
            status = check(self.s)
        self.assertNotIn("SECRET", str(status))
        self.assertIn("failed", status["embedding"])
        self.assertEqual(status["translation"], "ok")

    def test_alert_does_not_consume_digest_slot(self):
        cfg = Mock(sender="test@example.invalid", recipients=["test@example.invalid"])
        with patch.object(weekly_delivery.SmtpConfig, "from_env", return_value=cfg), \
             patch.object(weekly_delivery, "reserve_delivery") as reserve, \
             patch.object(weekly_delivery, "send") as send:
            weekly_delivery.alert_failure("2026-W52")
            send.call_args.kwargs["before_submission"]()
            reserve.assert_called_once_with("alert-2026-W52")

    def test_error_envelope_not_replayed_from_http_cache(self):
        for host, good in (("api.crossref.org", self.cr), ("api.openalex.org", {"results": []})):
            with patch("requests.Session.request", side_effect=[response({"error": "temporary"}),
                                                               response(good)]) as net:
                url = "https://" + host + "/works"
                self.fetcher.session.get(url)
                self.assertEqual(self.fetcher.session.get(url).json(), good)
                self.assertEqual(self.fetcher.session.get(url).json(), good)
                self.assertEqual(net.call_count, 2)

    def test_bad_venue_does_not_starve_next_one(self):
        self.s.sources.tracked_venues = ["A", "B", "C"]
        def by_venue(*args, **kwargs):
            venue = kwargs["context"].split()[-1]
            if venue == "B":
                raise requests.HTTPError("bad query")
            yield {"title": [venue], "DOI": "10.1234/" + venue}
        with patch("src.fetch_new.iter_works", side_effect=by_venue):
            works = self.fetcher._fetch_crossref_top_venues(self.now)
        self.assertEqual([w.title for w in works], ["A", "C"])
        self.assertEqual(works.failure, "failed")

    def test_citation_error_envelope_is_reported(self):
        graph = cli.CitationDiscovery(self.s, self.fetcher.session)
        with patch("requests.Session.request", return_value=response({"error": "temporary"})):
            self.assertEqual(list(graph.query("cites:W1")), [])
        self.assertTrue(graph.incomplete)
        self.assertTrue(graph.warnings)

    def test_planned_venue_budget_can_cache_other_results(self):
        self.s.sources.openalex.enabled = False
        self.s.sources.tracked_venues = ["Journal"]
        self.fetcher.session.calls["api.crossref.org"] = self.s.network.crossref_max_requests - 25
        with patch.object(self.fetcher, "_fetch_crossref", return_value=[self.paper]):
            self.assertTrue(self.fetcher.fetch_all())
        self.assertEqual(self.fetcher.health["Crossref tracked/top venues"]["state"], "capped")
        self.assertTrue(self.fetcher._load_cache()[1])

    def test_no_data_outage_never_stages_or_renders(self):
        with patch("requests.Session.request", return_value=response({}, 429)), patch("time.sleep"), \
             patch.object(cli, "ProfileBuilder"), patch.object(cli, "WorkRanker") as ranker, \
             patch.object(cli, "DedupeEngine") as dedupe, patch.object(cli, "VersionMonitor") as monitor:
            dedupe.return_value.filter.side_effect = list
            ranker.return_value.rank.return_value = []
            monitor.return_value.check.return_value = []
            monitor.return_value.warnings = []
            with self.assertRaises(DiscoveryUnavailable):
                cli.run_watch(self.root, self.s, Mock(), rss=True, report=True, top=20, push=False,
                              defer_history=True, prebuilt_profile=True)
        self.assertFalse((self.root / "reports/feed.xml").exists())
        self.assertFalse((self.root / "data/watch-state/pending.json").exists())

    def test_capped_and_shadow_do_not_turn_a_quiet_week_into_an_outage(self):
        require_usable_digest({"Crossref": {"state": "capped"},
                               "AMiner (shadow)": {"state": "failed"}}, [], [])

    def test_sustained_host_outage_breaks_only_that_host(self):
        self.s.sources.queries = [f"query{i}" for i in range(20)]
        def transport(method, url, **kwargs):
            if "openalex" in url:
                raise requests.Timeout("down")
            return response(self.cr)
        with patch("requests.Session.request", side_effect=transport) as net, patch("time.sleep"):
            self.assertTrue(self.fetcher.fetch_all())
        self.assertEqual(sum("openalex" in c.args[1] for c in net.call_args_list), 4)
        self.assertEqual(self.fetcher.health["OpenAlex"]["state"], "deferred")
        self.assertEqual(self.fetcher.health["Crossref"]["state"], "ok")

    def test_corrupt_checkpoint_fails_closed_without_new_network_calls(self):
        session = self.fetcher.session
        session.path.write_text("[]", encoding="utf8")
        restored = BudgetSession(session.directory, self.s.network)
        with patch("requests.Session.request") as net, self.assertRaises(DeferredRequest):
            restored.get("https://api.openalex.org/works")
        net.assert_not_called()
        self.assertEqual(session.path.read_text("utf8"), "[]")

    def test_cache_survives_clean_empty_search(self):
        self.fetcher._save_cache([self.paper])
        path = self.fetcher.cache_path
        payload = json.loads(path.read_text("utf8"))
        payload["fetched_at"] = (self.now - timedelta(days=5)).isoformat()
        path.write_text(json.dumps(payload), "utf8")
        self.s.research.semantic_enabled = False
        with patch("requests.Session.request", side_effect=lambda m, url, **kw: response(
                {"results": []} if "openalex" in url else {"message": {"items": []}})), patch("time.sleep"):
            self.assertEqual(self.fetcher.fetch_all(), [])
        self.assertEqual(json.loads(path.read_text("utf8")), payload)

    def test_workflow_prevents_resend_and_alert_on_pages_failure(self):
        workflow = Path(__file__).resolve().parents[1] / ".github/workflows/daily_watch.yml"
        jobs = yaml.safe_load(workflow.read_text("utf8"))["jobs"]
        steps = {step.get("name"): step for step in jobs["watch"]["steps"]}
        self.assertIn("steps.email.outcome == 'success'", steps["Prepare Pages"]["if"])
        self.assertIn("needs.watch.outputs.mail_result != 'success'", jobs["alert"]["if"])
        self.assertIn("!inputs.dry_run", jobs["alert"]["if"])
        self.assertIn("needs.guard.result == 'failure'", jobs["alert"]["if"])
        self.assertIn('= 75', steps["Watch"]["run"])
        self.assertNotIn("weekly_delivery send", steps["Watch"]["run"])
        self.assertIn("env.DRY_RUN != 'true'", steps["Email digest"]["if"])
