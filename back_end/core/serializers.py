"""DRF serializers for user registration and profile management."""

import logging
from typing import Any

from rest_framework import serializers

from core.models import User

logger = logging.getLogger(__name__)

SUPPORTED_LANGUAGES = (
    ("pl", "Polish"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("nl", "Dutch"),
    ("sv", "Swedish"),
    ("uk", "Ukrainian"),
    ("ru", "Russian"),
    ("cs", "Czech"),
    ("tr", "Turkish"),
)

SUPPORTED_DOMAINS = (
    ("dom_it_cs", "IT & Computer Science"),
    ("dom_finance_econ", "Finance & Economics"),
    ("dom_business_mgmt", "Business & Management"),
    ("dom_medicine_health", "Medicine & Health"),
    ("dom_biology_nature", "Biology & Nature"),
    ("dom_physics_engineering", "Physics & Engineering"),
    ("dom_chemistry", "Chemistry"),
    ("dom_mathematics", "Mathematics"),
    ("dom_law_politics", "Law & Politics"),
    ("dom_history_war", "History & Warfare"),
    ("dom_psychology_soc", "Psychology & Sociology"),
    ("dom_philosophy_rel", "Philosophy & Religion"),
    ("dom_literature_arts", "Literature & Visual Arts"),
    ("dom_music_film", "Music, Film & Media"),
    ("dom_scifi_fantasy", "Sci-Fi & Fantasy"),
    ("dom_travel_geog", "Travel & Geography"),
    ("dom_food_culinary", "Food & Culinary Arts"),
    ("dom_sports_fitness", "Sports & Fitness"),
    ("dom_environment", "Environment & Climate"),
    ("dom_education_ling", "Education & Linguistics"),
)


class RegisterSerializer(serializers.ModelSerializer):
    """Validates new account registration payloads and hashes user passwords."""

    password = serializers.CharField(write_only=True, min_length=8)
    native_language = serializers.ChoiceField(
        choices=SUPPORTED_LANGUAGES,
        required=True,
    )

    class Meta:
        model = User
        fields = (
            "id",
            "email",
            "password",
            "native_language",
        )

    def create(self, validated_data: dict[str, Any]) -> User:
        """Delegate user creation to CustomUserManager.create_user for hashing."""
        user = User.objects.create_user(**validated_data)
        logger.debug("RegisterSerializer created user id=%s", user.id)
        return user


class UserProfileSerializer(serializers.ModelSerializer):
    """Serializes user profile details and validates preference updates."""

    native_language = serializers.ChoiceField(
        choices=SUPPORTED_LANGUAGES,
        required=False,
    )
    selected_domains = serializers.ListField(
        child=serializers.ChoiceField(choices=SUPPORTED_DOMAINS),
        required=False,
    )

    class Meta:
        model = User
        fields = (
            "id",
            "email",
            "native_language",
            "vocab_theta",
            "selected_domains",
        )
        read_only_fields = ("id", "email", "vocab_theta")
