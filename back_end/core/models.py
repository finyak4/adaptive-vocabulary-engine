from typing import Any, ClassVar

from django.contrib.auth.base_user import BaseUserManager
from django.contrib.auth.models import AbstractUser
from django.db import models


class CustomUserManager(BaseUserManager["User"]):
    def create_user(
        self,
        email: str,
        password: str | None = None,
        **extra_fields: Any,
    ) -> "User":
        if not email:
            raise ValueError("The Email field must be set")
        email = self.normalize_email(email)
        user = self.model(email=email, **extra_fields)
        user.set_password(password)
        user.save(using=self._db)
        return user

    def create_superuser(
        self,
        email: str,
        password: str | None = None,
        **extra_fields: Any,
    ) -> "User":
        extra_fields.setdefault("is_staff", True)
        extra_fields.setdefault("is_superuser", True)

        if extra_fields.get("is_staff") is not True:
            raise ValueError("Superuser must have is_staff=True.")
        if extra_fields.get("is_superuser") is not True:
            raise ValueError("Superuser must have is_superuser=True.")

        return self.create_user(email, password, **extra_fields)


class User(AbstractUser):
    username = None  # type: ignore[assignment]
    email = models.EmailField("email address", unique=True)

    native_language = models.CharField(max_length=5, blank=True, null=True)
    vocab_theta = models.FloatField(default=0.0)
    selected_domains = models.JSONField(default=list, blank=True)

    USERNAME_FIELD = "email"
    REQUIRED_FIELDS: ClassVar[list[str]] = []

    objects: ClassVar[CustomUserManager] = CustomUserManager()  # type: ignore[assignment]

    def __str__(self) -> str:
        return self.email


class LexiconWord(models.Model):
    # Core Word Data
    word = models.CharField(max_length=100, db_index=True)
    pos_clean = models.CharField(max_length=20)
    level = models.FloatField()
    zipf_freq = models.FloatField()
    b_base = models.FloatField()

    # Domain Similarities (20 columns)
    dom_it_cs = models.FloatField(default=0.0)
    dom_finance_econ = models.FloatField(default=0.0)
    dom_business_mgmt = models.FloatField(default=0.0)
    dom_medicine_health = models.FloatField(default=0.0)
    dom_biology_nature = models.FloatField(default=0.0)
    dom_physics_engineering = models.FloatField(default=0.0)
    dom_chemistry = models.FloatField(default=0.0)
    dom_mathematics = models.FloatField(default=0.0)
    dom_law_politics = models.FloatField(default=0.0)
    dom_history_war = models.FloatField(default=0.0)
    dom_psychology_soc = models.FloatField(default=0.0)
    dom_philosophy_rel = models.FloatField(default=0.0)
    dom_literature_arts = models.FloatField(default=0.0)
    dom_music_film = models.FloatField(default=0.0)
    dom_scifi_fantasy = models.FloatField(default=0.0)
    dom_travel_geog = models.FloatField(default=0.0)
    dom_food_culinary = models.FloatField(default=0.0)
    dom_sports_fitness = models.FloatField(default=0.0)
    dom_environment = models.FloatField(default=0.0)
    dom_education_ling = models.FloatField(default=0.0)

    # Cognate Scores (12 columns)
    cog_pl = models.FloatField(default=0.0)
    cog_es = models.FloatField(default=0.0)
    cog_fr = models.FloatField(default=0.0)
    cog_de = models.FloatField(default=0.0)
    cog_it = models.FloatField(default=0.0)
    cog_pt = models.FloatField(default=0.0)
    cog_nl = models.FloatField(default=0.0)
    cog_sv = models.FloatField(default=0.0)
    cog_uk = models.FloatField(default=0.0)
    cog_ru = models.FloatField(default=0.0)
    cog_cs = models.FloatField(default=0.0)
    cog_tr = models.FloatField(default=0.0)

    def __str__(self) -> str:
        return f"{self.word} ({self.pos_clean})"

    def __repr__(self) -> str:
        return (
            f"{self.word} ({self.pos_clean}), "
            f"Level: {self.level}, "
            f"Freq: {self.zipf_freq}, "
            f"B_base: {self.b_base}"
        )


class UserWord(models.Model):
    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name="vocabulary",
    )

    word = models.CharField(max_length=100)
    pos_clean = models.CharField(max_length=20)

    date_added = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ("user", "word", "pos_clean")

        indexes = [models.Index(fields=["user", "word"])]

    def __str__(self) -> str:
        return f"{self.user.email} - ({self.word}), {self.pos_clean}, {self.date_added}"
