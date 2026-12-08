"""DRF serializers for user registration and profile management."""

import logging
from typing import Any

from rest_framework import serializers

from core.constants import Domain, Language
from core.models import LexiconWord, User

logger = logging.getLogger(__name__)


class RegisterSerializer(serializers.ModelSerializer):
    """Validates new account registration payloads and hashes user passwords."""

    password = serializers.CharField(write_only=True, min_length=8)
    native_language = serializers.ChoiceField(
        choices=Language.choices,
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
        choices=Language.choices,
        required=False,
    )
    selected_domains = serializers.ListField(
        child=serializers.ChoiceField(choices=Domain.choices),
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


class StartVocabTestSerializer(serializers.Serializer):
    domains = serializers.ListField(
        child=serializers.ChoiceField(choices=Domain.choices),
        required=False,
    )


class AnswerWordSerializer(serializers.Serializer):
    word_id = serializers.IntegerField(min_value=1)
    known = serializers.BooleanField()  # DRF accepts True/False and 1/0


class CalibrationWordSerializer(serializers.ModelSerializer):
    text = serializers.CharField(source="word")
    pos = serializers.CharField(source="pos_clean")

    class Meta:
        model = LexiconWord
        fields = ["id", "text", "pos"]
