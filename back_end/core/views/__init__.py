from core.views.auth import LogoutView, RegisterView
from core.views.irt import answer_word, seed_user_vocabulary, start_vocab_test
from core.views.users import UserProfileView

__all__ = [
    "LogoutView",
    "RegisterView",
    "UserProfileView",
    "answer_word",
    "seed_user_vocabulary",
    "start_vocab_test",
]
