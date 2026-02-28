"""Role-Based Access Control for deployment and admin operations."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps
from typing import Callable

logger = logging.getLogger(__name__)


class Permission(str, Enum):
    DEPLOY_STAGING = "deploy:staging"
    DEPLOY_PRODUCTION = "deploy:production"
    ROLLBACK = "rollback"
    VIEW_METRICS = "view:metrics"
    VIEW_INCIDENTS = "view:incidents"
    MANAGE_MODELS = "manage:models"
    ADMIN = "admin"


ROLE_PERMISSIONS: dict[str, set[Permission]] = {
    "viewer": {Permission.VIEW_METRICS, Permission.VIEW_INCIDENTS},
    "developer": {
        Permission.VIEW_METRICS,
        Permission.VIEW_INCIDENTS,
        Permission.DEPLOY_STAGING,
    },
    "operator": {
        Permission.VIEW_METRICS,
        Permission.VIEW_INCIDENTS,
        Permission.DEPLOY_STAGING,
        Permission.DEPLOY_PRODUCTION,
        Permission.ROLLBACK,
    },
    "ml_engineer": {
        Permission.VIEW_METRICS,
        Permission.VIEW_INCIDENTS,
        Permission.MANAGE_MODELS,
    },
    "admin": set(Permission),
}


@dataclass
class Principal:
    user_id: str
    username: str
    roles: list[str] = field(default_factory=list)
    extra_permissions: set[Permission] = field(default_factory=set)

    def has_permission(self, permission: Permission) -> bool:
        if Permission.ADMIN in self.extra_permissions:
            return True
        for role in self.roles:
            if permission in ROLE_PERMISSIONS.get(role, set()):
                return True
        return permission in self.extra_permissions


class RBACMiddleware:
    """FastAPI-compatible RBAC dependency."""

    def __init__(self, required_permission: Permission) -> None:
        self.required_permission = required_permission

    def __call__(self, principal: Principal) -> Principal:
        if not principal.has_permission(self.required_permission):
            from fastapi import HTTPException
            raise HTTPException(
                status_code=403,
                detail=f"Permission denied: {self.required_permission.value}",
            )
        return principal


def require_permission(permission: Permission) -> Callable:
    """Decorator for non-FastAPI functions."""
    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, principal: Principal, **kwargs):
            if not principal.has_permission(permission):
                raise PermissionError(
                    f"User '{principal.username}' lacks permission: {permission.value}"
                )
            return fn(*args, principal=principal, **kwargs)
        return wrapper
    return decorator
