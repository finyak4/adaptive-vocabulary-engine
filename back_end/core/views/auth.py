"""Authentication views for user registration and JWT refresh-token logout."""

import logging

from rest_framework import generics, status
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework_simplejwt.exceptions import TokenError
from rest_framework_simplejwt.tokens import RefreshToken

from core.models import User
from core.serializers import RegisterSerializer

logger = logging.getLogger(__name__)


class RegisterView(generics.CreateAPIView):
    """Public endpoint (`POST /api/register/`) to register a new user account."""

    queryset = User.objects.all()
    permission_classes = (AllowAny,)
    serializer_class = RegisterSerializer


class LogoutView(APIView):
    """
    Authenticated endpoint (`POST /api/logout/`) that blacklists the client's
    SimpleJWT refresh token so it can no longer issue new access tokens.
    """

    permission_classes = (IsAuthenticated,)

    def post(self, request: Request) -> Response:
        """Blacklist the refresh token provided in the request payload."""
        try:
            refresh_token = request.data["refresh"]
            token = RefreshToken(refresh_token)
            token.blacklist()
            logger.info(
                "User id=%s logged out and blacklisted refresh token", request.user.id
            )
            return Response(
                {"message": "Successfully logged out."},
                status=status.HTTP_205_RESET_CONTENT,
            )
        except (TokenError, KeyError) as exc:
            logger.warning(
                "Failed logout attempt for user id=%s: %s",
                request.user.id,
                exc,
            )
            return Response(
                {"error": "Invalid token or token not provided."},
                status=status.HTTP_400_BAD_REQUEST,
            )
