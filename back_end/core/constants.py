from django.db import models


class Language(models.TextChoices):
    ES = "es", "Spanish"
    PL = "pl", "Polish"
    FR = "fr", "French"
    DE = "de", "German"
    IT = "it", "Italian"
    PT = "pt", "Portuguese"
    NL = "nl", "Dutch"
    SV = "sv", "Swedish"
    UK = "uk", "Ukrainian"
    RU = "ru", "Russian"
    CS = "cs", "Czech"
    TR = "tr", "Turkish"


class Domain(models.TextChoices):
    IT_CS = "it_cs", "IT & Computer Science"
    FINANCE_ECON = "finance_econ", "Finance & Economics"
    BUSINESS_MGMT = "business_mgmt", "Business & Management"
    MEDICINE_HEALTH = "medicine_health", "Medicine & Health"
    BIOLOGY_NATURE = "biology_nature", "Biology & Nature"
    PHYSICS_ENGINEERING = "physics_engineering", "Physics & Engineering"
    CHEMISTRY = "chemistry", "Chemistry"
    MATHEMATICS = "mathematics", "Mathematics"
    LAW_POLITICS = "law_politics", "Law & Politics"
    HISTORY_WAR = "history_war", "History & Warfare"
    PSYCHOLOGY_SOC = "psychology_soc", "Psychology & Sociology"
    PHILOSOPHY_REL = "philosophy_rel", "Philosophy & Religion"
    LITERATURE_ARTS = "literature_arts", "Literature & Visual Arts"
    MUSIC_FILM = "music_film", "Music, Film & Media"
    SCIFI_FANTASY = "scifi_fantasy", "Sci-Fi & Fantasy"
    TRAVEL_GEOG = "travel_geog", "Travel & Geography"
    FOOD_CULINARY = "food_culinary", "Food & Culinary Arts"
    SPORTS_FITNESS = "sports_fitness", "Sports & Fitness"
    ENVIRONMENT = "environment", "Environment & Climate"
    EDUCATION_LING = "education_ling", "Education & Linguistics"
