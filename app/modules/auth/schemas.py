import uuid
from datetime import datetime
from typing import Literal

from pydantic import EmailStr, Field, field_validator

from app.core.schemas import ApiModel
from app.modules.workspaces.models import Role


class RegisterIn(ApiModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    name: str = Field(min_length=2, max_length=120)
    workspace_name: str | None = Field(default=None, max_length=120)

    @field_validator("password")
    @classmethod
    def strong_enough(cls, value: str) -> str:
        if not any(c.isdigit() for c in value) or not any(c.isalpha() for c in value):
            raise ValueError("Password needs at least one letter and one number")
        return value


class LoginIn(ApiModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class UserOut(ApiModel):
    id: uuid.UUID
    email: str
    name: str
    color: str
    created_at: datetime


class MembershipOut(ApiModel):
    workspace_id: uuid.UUID
    workspace_name: str
    role: Role


class MeOut(UserOut):
    workspaces: list[MembershipOut]


class AuthSession(ApiModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105 - not a secret
    expires_in: int = Field(description="Access token lifetime in seconds")
    user: UserOut


class WsTicketOut(ApiModel):
    ticket: str
    expires_at: datetime
    path: str = "/api/ws"
