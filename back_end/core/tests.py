"""Automated test suite for Authentication, User Profile, and IRT Calibration APIs."""

from typing import Any
from unittest.mock import patch

from django.urls import reverse
from rest_framework import status
from rest_framework.test import APITestCase

from core.models import LexiconWord, User, UserWord
from core.services.irt_math import calculate_standard_error, should_stop_test
from core.services.irt_seed_vocab import get_next_calibration_word, seed_user_vocabulary


class FakeRedis:
    """In-memory Redis stub so IRT tests run without a Redis daemon."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        """Retrieve a string value by key if present."""
        return self.store.get(key)

    def setex(self, key: str, _ttl: int, value: str) -> None:
        """Store a serialized JSON state string under `key`."""
        self.store[key] = value

    def delete(self, key: str) -> None:
        """Remove `key` from the in-memory store."""
        self.store.pop(key, None)


class AuthAPITests(APITestCase):
    """Integration tests for registration, JWT login/refresh, profile, and logout."""

    def setUp(self) -> None:
        self.register_url = reverse("auth_register")
        self.login_url = reverse("token_obtain_pair")
        self.refresh_url = reverse("token_refresh")
        self.logout_url = reverse("auth_logout")
        self.profile_url = reverse("user_profile")

        self.user_email = "student@example.com"
        self.user_pass = "TestPass123!"  # nosec B105
        self.user = User.objects.create_user(
            email=self.user_email,
            password=self.user_pass,
            native_language="uk",
        )

    def test_register_success(self) -> None:
        """Verify that valid registration creates a user with a hashed password."""
        payload = {
            "email": "newuser@example.com",
            "password": self.user_pass,
            "native_language": "pl",
        }
        response = self.client.post(self.register_url, payload, format="json")

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(response.data["email"], "newuser@example.com")
        self.assertEqual(response.data["native_language"], "pl")
        self.assertNotIn("password", response.data)

        created_user = User.objects.get(email="newuser@example.com")
        self.assertTrue(created_user.check_password(self.user_pass))

    def test_register_rejects_invalid_language_or_duplicate_email(self) -> None:
        """Verify 400 Bad Request on unsupported language codes or duplicate emails."""
        bad_lang_response = self.client.post(
            self.register_url,
            {
                "email": "another@example.com",
                "password": self.user_pass,
                "native_language": "xx",
            },
            format="json",
        )
        self.assertEqual(bad_lang_response.status_code, status.HTTP_400_BAD_REQUEST)

        dup_email_response = self.client.post(
            self.register_url,
            {
                "email": self.user_email,
                "password": self.user_pass,
                "native_language": "uk",
            },
            format="json",
        )
        self.assertEqual(dup_email_response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_login_and_token_refresh(self) -> None:
        """Verify JWT access/refresh token issuance and refresh flow."""
        login_res = self.client.post(
            self.login_url,
            {"email": self.user_email, "password": self.user_pass},
            format="json",
        )
        self.assertEqual(login_res.status_code, status.HTTP_200_OK)
        self.assertIn("access", login_res.data)
        self.assertIn("refresh", login_res.data)

        refresh_res = self.client.post(
            self.refresh_url,
            {"refresh": login_res.data["refresh"]},
            format="json",
        )
        self.assertEqual(refresh_res.status_code, status.HTTP_200_OK)
        self.assertIn("access", refresh_res.data)

    def test_login_invalid_credentials(self) -> None:
        """Verify 401 Unauthorized when logging in with an incorrect password."""
        response = self.client.post(
            self.login_url,
            {"email": self.user_email, "password": "WrongPassword999"},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_profile_requires_auth_and_allows_update(self) -> None:
        """Verify profile auth protection, PATCH updates, and read-only theta."""
        unauth_res = self.client.get(self.profile_url)
        self.assertEqual(unauth_res.status_code, status.HTTP_401_UNAUTHORIZED)

        self.client.force_authenticate(user=self.user)
        get_res = self.client.get(self.profile_url)
        self.assertEqual(get_res.status_code, status.HTTP_200_OK)
        self.assertEqual(get_res.data["email"], self.user_email)
        self.assertEqual(get_res.data["native_language"], "uk")

        patch_res = self.client.patch(
            self.profile_url,
            {
                "native_language": "pl",
                "selected_domains": ["it_cs", "mathematics"],
                "vocab_theta": 2.5,  # read-only; should be ignored
            },
            format="json",
        )
        self.assertEqual(patch_res.status_code, status.HTTP_200_OK)
        self.user.refresh_from_db()
        self.assertEqual(self.user.native_language, "pl")
        self.assertEqual(
            self.user.selected_domains,
            ["it_cs", "mathematics"],
        )
        self.assertEqual(self.user.vocab_theta, 0.0)

    def test_logout_blacklists_refresh_token(self) -> None:
        """Verify logout blacklists the refresh token and rejects subsequent reuse."""
        login_res = self.client.post(
            self.login_url,
            {"email": self.user_email, "password": self.user_pass},
            format="json",
        )
        access = login_res.data["access"]
        refresh = login_res.data["refresh"]

        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {access}")
        logout_res = self.client.post(
            self.logout_url,
            {"refresh": refresh},
            format="json",
        )
        self.assertEqual(logout_res.status_code, status.HTTP_205_RESET_CONTENT)

        # Using the same refresh token a second time should fail
        reuse_res = self.client.post(
            self.logout_url,
            {"refresh": refresh},
            format="json",
        )
        self.assertEqual(reuse_res.status_code, status.HTTP_400_BAD_REQUEST)


class IRTAPITests(APITestCase):
    """Integration and unit tests for the IRT test and LLTM vocabulary seeding."""

    def setUp(self) -> None:
        self.start_url = reverse("irt_start")
        self.answer_url = reverse("irt_answer")

        self.user = User.objects.create_user(
            email="learner@example.com",
            password="TestPass123!",  # nosec B106
            native_language="pl",
        )
        self.client.force_authenticate(user=self.user)

        self.fake_redis = FakeRedis()
        self.redis_patcher = patch(
            "core.services.irt_session.get_redis_client",
            return_value=self.fake_redis,
        )
        self.redis_patcher.start()

        # Seed 30 calibration-safe lexicon words spanning b_base in [-2.5, 2.5]
        self.words: list[LexiconWord] = []
        for i in range(30):
            b_val = -2.5 + (i * 5.0 / 29.0)
            self.words.append(
                LexiconWord.objects.create(
                    word=f"calibword{i}",
                    pos_clean="noun",
                    level=3.0,
                    zipf_freq=4.0,
                    b_base=b_val,
                    cog_pl=0.0,
                    dom_it_cs=0.0,
                )
            )

        # High-cognate/domain word excluded from calibration, boosted in seeding
        self.cognate_word = LexiconWord.objects.create(
            word="algorithm",
            pos_clean="noun",
            level=4.0,
            zipf_freq=3.8,
            b_base=0.1,
            cog_pl=0.95,
            dom_it_cs=0.90,
        )

    def tearDown(self) -> None:
        self.redis_patcher.stop()

    def test_start_vocab_test_saves_domains_and_returns_first_word(self) -> None:
        """Verify `/api/irt/start/` validates domains and picks a non-cognate word."""
        bad_res = self.client.post(
            self.start_url,
            {"domains": ["it_cs", "invalid_domain"]},
            format="json",
        )
        self.assertEqual(bad_res.status_code, status.HTTP_400_BAD_REQUEST)

        response = self.client.post(
            self.start_url,
            {"domains": ["it_cs"]},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["step"], 1)
        self.assertIn("id", response.data["word"])
        self.assertIn("text", response.data["word"])
        self.assertIn("pos", response.data["word"])

        # Cognate/domain word should not be selected for pure calibration
        self.assertNotEqual(response.data["word"]["id"], self.cognate_word.id)

        self.user.refresh_from_db()
        self.assertEqual(self.user.selected_domains, ["it_cs"])

    def test_answer_word_updates_theta_and_rejects_duplicates(self) -> None:
        """Verify answering a word updates theta and duplicate word_ids return 400."""
        start_res = self.client.post(
            self.start_url,
            {"domains": ["it_cs"]},
            format="json",
        )
        first_word_id = start_res.data["word"]["id"]

        ans_res = self.client.post(
            self.answer_url,
            {"word_id": first_word_id, "known": 1},
            format="json",
        )
        self.assertEqual(ans_res.status_code, status.HTTP_200_OK)
        self.assertFalse(ans_res.data["is_complete"])
        self.assertEqual(ans_res.data["step"], 2)
        self.assertGreater(ans_res.data["theta"], 0.0)

        # Answering the same word_id again in the same session must return 400
        dup_res = self.client.post(
            self.answer_url,
            {"word_id": first_word_id, "known": 1},
            format="json",
        )
        self.assertEqual(dup_res.status_code, status.HTTP_400_BAD_REQUEST)

    def test_answer_word_without_active_session_returns_400(self) -> None:
        """Verify answering without an active Redis session returns 400 Bad Request."""
        response = self.client.post(
            self.answer_url,
            {"word_id": self.words[0].id, "known": 1},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_full_irt_loop_completes_and_seeds_user_vocabulary(self) -> None:
        """Verify a complete CAT session saves final_theta and bulk-seeds UserWord."""
        start_res = self.client.post(
            self.start_url,
            {"domains": ["it_cs"]},
            format="json",
        )
        current_word_id = start_res.data["word"]["id"]

        final_data: dict[str, Any] = {}
        for _ in range(25):
            res = self.client.post(
                self.answer_url,
                {"word_id": current_word_id, "known": 1},
                format="json",
            )
            self.assertEqual(res.status_code, status.HTTP_200_OK)
            if res.data["is_complete"]:
                final_data = res.data
                break
            current_word_id = res.data["word"]["id"]

        self.assertTrue(final_data.get("is_complete"))
        self.assertGreaterEqual(final_data["steps_taken"], 10)
        self.assertLessEqual(final_data["steps_taken"], 25)
        self.assertGreater(final_data["final_theta"], 0.5)
        self.assertGreater(final_data["seeded_words"], 0)

        # Verify user's vocab_theta and UserWord rows were persisted in DB
        self.user.refresh_from_db()
        self.assertAlmostEqual(
            self.user.vocab_theta,
            final_data["final_theta"],
            places=2,
        )
        self.assertEqual(
            UserWord.objects.filter(user=self.user).count(),
            final_data["seeded_words"],
        )

    def test_irt_helper_functions_and_explicit_overrides(self) -> None:
        """Verify SE calculation, stopping rule, and explicit click overrides."""
        se_initial = calculate_standard_error(0.0, [])
        se_after_items = calculate_standard_error(0.0, [0.0, 0.1, -0.1, 0.0])
        self.assertLess(se_after_items, se_initial)

        self.assertFalse(should_stop_test(step=5, se=0.30))
        self.assertTrue(should_stop_test(step=10, se=0.40))
        self.assertTrue(should_stop_test(step=25, se=0.60))

        easy_word = self.words[0]  # b_base = -2.5 (P(known) > 0.70 at theta=0)
        hard_word = self.words[-1]  # b_base = +2.5 (P(known) < 0.70 at theta=0)

        get_next_calibration_word(
            theta=0.0,
            native_lang="pl",
            selected_domains=["it_cs"],
        )

        # Explicitly mark easy_word as unknown and hard_word as known
        seed_user_vocabulary(
            user=self.user,
            theta=0.0,
            explicit_known_ids={hard_word.id},
            explicit_unknown_ids={easy_word.id},
        )

        user_words = set(
            UserWord.objects.filter(user=self.user).values_list("word", flat=True)
        )
        self.assertIn(hard_word.word, user_words)
        self.assertNotIn(easy_word.word, user_words)
