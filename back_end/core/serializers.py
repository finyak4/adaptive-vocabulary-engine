from typing import Any

from rest_framework import serializers

from core.models import User


class RegisterSerializer(serializers.ModelSerializer):
    password = serializers.CharField(write_only=True, min_length=8)

    class Meta:
        model = User
        fields = (
            "id",
            "email",
            "password",
            "native_language",
            "selected_domains",
        )

    def create(self, validated_data: dict[str, Any]) -> User:
        return User.objects.create_user(**validated_data)


class UserProfileSerializer(serializers.ModelSerializer):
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
