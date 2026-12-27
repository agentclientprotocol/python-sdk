from __future__ import annotations

from typing import Any, ClassVar, Literal, get_args, get_origin

import pydantic
from pydantic import (
    ConfigDict,
    ModelWrapValidatorHandler,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic.alias_generators import to_snake

from ._deserialize import is_wire_validation, track_defaulted_fields, use_default_on_error

ElicitationContent = dict[str, str | int | float | bool | list[str]]


class BaseModel(pydantic.BaseModel):
    """Runtime behavior shared by generated ACP schema models."""

    _shared_preserved_null_fields: ClassVar[dict[str, tuple[str, ...]]] = {
        "McpResultResponse": ("result",),
        "McpError": ("data",),
        "SessionInfoUpdate": ("title", "updated_at"),
        "SessionInfoUpdateBase": ("title", "updated_at"),
        "UsageUpdate": ("cumulative_usage",),
        "UsageUpdateBase": ("cumulative_usage",),
    }
    _preserved_null_fields: ClassVar[dict[str, tuple[str, ...]]] = {
        **_shared_preserved_null_fields,
        **dict.fromkeys(
            ("SubagentUpdate", "SessionUpdateSubagentUpdate"),
            ("title", "description", "capabilities", "state", "cwd", "additional_directories", "field_meta"),
        ),
        **dict.fromkeys(
            ("SessionMessage", "SessionUpdateSessionMessage"),
            (
                "sender_session_id",
                "recipient_session_id",
                "sender_message_id",
                "recipient_message_id",
                "content",
                "field_meta",
            ),
        ),
        **dict.fromkeys(("CompactionUpdate", "SessionUpdateCompactionUpdate"), ("summary", "error", "field_meta")),
        **dict.fromkeys(("CursorUpdate", "SessionUpdateCursorUpdate"), ("capabilities", "field_meta")),
    }

    _reserved_tags: ClassVar[dict[str, tuple[str, frozenset[str]]]] = {
        "CreateOtherSessionElicitationRequest": ("mode", frozenset({"form", "url"})),
        "CreateOtherRequestElicitationRequest": ("mode", frozenset({"form", "url"})),
        "OtherElicitationResponse": ("action", frozenset({"accept", "cancel", "decline"})),
        "ElicitationOtherPropertySchema": (
            "type",
            frozenset({"array", "boolean", "integer", "number", "string"}),
        ),
        "OtherMultiSelectItems": ("type", frozenset({"string"})),
    }

    model_config = ConfigDict(
        populate_by_name=True,
        use_attribute_docstrings=True,
    )

    def __getattr__(self, item: str) -> Any:
        if item.lower() != item:
            return getattr(self, to_snake(item))
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {item!r}")

    @model_serializer(mode="wrap")
    def _include_literal_defaults(
        self,
        handler: SerializerFunctionWrapHandler,
        info: SerializationInfo,
    ) -> Any:
        data = handler(self)
        # Preserve explicit null fields for MCP carriers and null-clearing patch updates.
        for field_name in self._preserved_null_fields.get(type(self).__name__, ()):
            if (
                field_name in self.model_fields_set
                and getattr(self, field_name) is None
                and (info.include is None or field_name in info.include)
                and (info.exclude is None or field_name not in info.exclude)
            ):
                field = type(self).model_fields[field_name]
                key = (field.serialization_alias or field.alias or field_name) if info.by_alias else field_name
                data[key] = None
        if type(self).__name__ == "McpError":
            for name, value in (self.model_extra or {}).items():
                if (
                    value is None
                    and (info.include is None or name in info.include)
                    and (info.exclude is None or name not in info.exclude)
                ):
                    data[name] = None
        for name, field in type(self).model_fields.items():
            annotation = field.annotation
            if info.include is not None and name not in info.include:
                continue
            if info.exclude is not None and name in info.exclude:
                continue
            if get_origin(annotation) is not Literal or len(get_args(annotation)) != 1:
                continue
            key = (field.serialization_alias or field.alias or name) if info.by_alias else name
            data[key] = getattr(self, name)
        return data

    @field_validator("field_meta", mode="wrap", check_fields=False)
    @classmethod
    def _use_meta_default_on_error(cls, value: Any, handler: Any, info: ValidationInfo) -> Any:
        return use_default_on_error(value, handler, info)

    @model_validator(mode="wrap")
    @classmethod
    def _discard_defaulted_fields(
        cls,
        value: Any,
        handler: ModelWrapValidatorHandler[Any],
        info: ValidationInfo,
    ) -> Any:
        if not is_wire_validation(info):
            return handler(value)
        with track_defaulted_fields() as discarded:
            model = handler(value)
        if discarded:
            model.model_fields_set.difference_update(discarded)
        return model

    @model_validator(mode="before")
    @classmethod
    def _reject_malformed_known_variant(cls, value: Any) -> Any:
        rule = cls._reserved_tags.get(cls.__name__)
        if rule is None or not isinstance(value, dict):
            return value
        wire_field, reserved = rule
        tag = value.get(wire_field, value.get(to_snake(wire_field)))
        if isinstance(tag, str) and tag in reserved:
            raise ValueError(f"{wire_field} value is reserved by a known variant")
        return value
