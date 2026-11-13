from rest_framework import generics
from rest_framework.permissions import IsAuthenticated

from core.models import User
from core.serializers import UserProfileSerializer


class UserProfileView(generics.RetrieveUpdateAPIView):
    permission_classes = (IsAuthenticated,)
    serializer_class = UserProfileSerializer

    def get_object(self) -> User:
        user: User = self.request.user
        return user
