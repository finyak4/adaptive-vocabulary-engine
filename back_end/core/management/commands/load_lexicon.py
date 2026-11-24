"""Django management command to bulk-import the master lexicon CSV into LexiconWord."""

import csv
import logging
from pathlib import Path
from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError, CommandParser
from django.db import transaction

from core.models import LexiconWord

logger = logging.getLogger(__name__)

DEFAULT_CSV_PATH = (
    settings.BASE_DIR.parent / "nlp" / "data_ready" / "fin_master_complete.csv"
)

REQUIRED_FLOAT_FIELDS = (
    "level",
    "zipf_freq",
    "b_base",
)

OPTIONAL_FLOAT_FIELDS = (
    # Domains
    "dom_it_cs",
    "dom_finance_econ",
    "dom_business_mgmt",
    "dom_medicine_health",
    "dom_biology_nature",
    "dom_physics_engineering",
    "dom_chemistry",
    "dom_mathematics",
    "dom_law_politics",
    "dom_history_war",
    "dom_psychology_soc",
    "dom_philosophy_rel",
    "dom_literature_arts",
    "dom_music_film",
    "dom_scifi_fantasy",
    "dom_travel_geog",
    "dom_food_culinary",
    "dom_sports_fitness",
    "dom_environment",
    "dom_education_ling",
    # Cognates
    "cog_pl",
    "cog_es",
    "cog_fr",
    "cog_de",
    "cog_it",
    "cog_pt",
    "cog_nl",
    "cog_sv",
    "cog_uk",
    "cog_ru",
    "cog_cs",
    "cog_tr",
)


class Command(BaseCommand):
    """Management command (`python manage.py load_lexicon`) to populate LexiconWord."""

    help = "Load vocabulary lexicon from fin_master_complete.csv into LexiconWord."

    def add_arguments(self, parser: CommandParser) -> None:
        """Register CLI flags `--csv` and `--replace`."""
        parser.add_argument(
            "--csv",
            type=Path,
            default=DEFAULT_CSV_PATH,
            help="Path to the master lexicon CSV file.",
        )
        parser.add_argument(
            "--replace",
            action="store_true",
            help="Delete existing LexiconWord rows before importing.",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        """Read CSV rows, validate numeric columns, and bulk-insert LexiconWord rows."""
        csv_path: Path = options["csv"]
        if not csv_path.exists():
            logger.error("Lexicon CSV file not found at %s", csv_path)
            raise CommandError(f"CSV file not found: {csv_path}")

        logger.info("Reading lexicon CSV from %s", csv_path)
        words_to_create: list[LexiconWord] = []
        skipped_rows = 0

        with csv_path.open(mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                word = row["word"].strip()
                pos_clean = row["pos_clean"].strip()

                # Skip rows missing core required values (e.g. empty level or b_base)
                if (
                    not word
                    or not pos_clean
                    or any(not row[field].strip() for field in REQUIRED_FLOAT_FIELDS)
                ):
                    skipped_rows += 1
                    continue

                kwargs: dict[str, Any] = {
                    "word": word,
                    "pos_clean": pos_clean,
                }
                for field in REQUIRED_FLOAT_FIELDS:
                    kwargs[field] = float(row[field])

                for field in OPTIONAL_FLOAT_FIELDS:
                    val = row[field].strip()
                    kwargs[field] = float(val) if val else 0.0

                words_to_create.append(LexiconWord(**kwargs))

        with transaction.atomic():
            if options["replace"]:
                deleted_count, _ = LexiconWord.objects.all().delete()
                logger.info("Deleted %d existing LexiconWord rows", deleted_count)
                self.stdout.write(f"Deleted {deleted_count} existing rows.")

            LexiconWord.objects.bulk_create(words_to_create, batch_size=1000)

        if skipped_rows:
            logger.warning(
                "Skipped %d incomplete rows during lexicon import",
                skipped_rows,
            )
            self.stdout.write(
                self.style.WARNING(
                    f"Skipped {skipped_rows} incomplete rows with missing values."
                )
            )

        logger.info(
            "Successfully loaded %d LexiconWord rows from %s",
            len(words_to_create),
            csv_path.name,
        )
        self.stdout.write(
            self.style.SUCCESS(
                f"Successfully loaded {len(words_to_create)} words "
                f"from {csv_path.name}."
            )
        )
