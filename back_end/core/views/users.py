"""User profile endpoints for viewing and updating learner preferences."""

import logging

from rest_framework import generics
from rest_framework.permissions import IsAuthenticated

from core.models import User
from core.serializers import UserProfileSerializer

logger = logging.getLogger(__name__)


class UserProfileView(generics.RetrieveUpdateAPIView):
    """
    Authenticated endpoint (`GET`, `PUT`, `PATCH /api/profile/`) returning
    or updating the current user's language and domain preferences.
    """

    permission_classes = (IsAuthenticated,)
    serializer_class = UserProfileSerializer

    def get_object(self) -> User:
        """Return the currently authenticated user instance from the JWT request."""
        user: User = self.request.user
        logger.debug("Fetched profile object for user id=%s", user.id)
        return user
