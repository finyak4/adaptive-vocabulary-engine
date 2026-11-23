from django.urls import path
from rest_framework_simplejwt.views import (
    TokenObtainPairView,
    TokenRefreshView,
)

from core.views import (
    LogoutView,
    RegisterView,
    UserProfileView,
    answer_word,
    start_vocab_test,
)

urlpatterns = [
    path("register/", RegisterView.as_view(), name="auth_register"),
    path("login/", TokenObtainPairView.as_view(), name="token_obtain_pair"),
    path("token/refresh/", TokenRefreshView.as_view(), name="token_refresh"),
    path("logout/", LogoutView.as_view(), name="auth_logout"),
    path("profile/", UserProfileView.as_view(), name="user_profile"),
    path("irt/start/", start_vocab_test, name="irt_start"),
    path("irt/answer/", answer_word, name="irt_answer"),
]
