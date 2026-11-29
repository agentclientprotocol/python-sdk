from pathlib import Path
from shutil import copytree

import pytest

from acp.schema import ReadTextFileRequest
from scripts.gen_all import ROOT, resolve_ref, schema_source_paths
from scripts.gen_meta import generate_meta
from scripts.gen_schema import generate_schema
from scripts.gen_signature import gen_signature


def test_generated_field_descriptions_are_introspectable() -> None:
    path_description = "Absolute path to the file to read."
    assert ReadTextFileRequest.model_fields["path"].description == path_description
    assert ReadTextFileRequest.model_json_schema()["properties"]["path"]["description"] == path_description


def test_resolve_ref_accepts_schema_release_tags() -> None:
    assert resolve_ref("schema-v1.16.0") == "refs/tags/schema-v1.16.0"
    assert resolve_ref("schema-v2.0.0-alpha.3") == "refs/tags/schema-v2.0.0-alpha.3"


def test_resolve_ref_keeps_legacy_version_tags() -> None:
    assert resolve_ref("0.13.6") == "refs/tags/v0.13.6"
    assert resolve_ref("v0.13.6") == "refs/tags/v0.13.6"


def test_schema_release_tags_prefer_v1_schema_layout() -> None:
    assert schema_source_paths("refs/tags/schema-v1.16.0")[0] == (
        "schema/v1/schema.unstable.json",
        "schema/v1/meta.unstable.json",
    )


def test_v2_generation_uses_v2_schema_layout() -> None:
    assert schema_source_paths("refs/tags/schema-v2.0.0-alpha.3", 2) == (
        ("schema/v2/schema.unstable.json", "schema/v2/meta.unstable.json"),
    )


def test_legacy_tags_keep_legacy_schema_layout_first() -> None:
    assert schema_source_paths("refs/tags/v0.13.6")[0] == (
        "schema/schema.unstable.json",
        "schema/meta.unstable.json",
    )


def test_parse_args_formats_output_by_default(monkeypatch) -> None:
    from scripts import gen_all

    monkeypatch.setattr("sys.argv", ["gen_all.py"])
    assert gen_all.parse_args().format_output is True


def test_parse_args_can_skip_format(monkeypatch) -> None:
    from scripts import gen_all

    monkeypatch.setattr("sys.argv", ["gen_all.py", "--no-format"])
    assert gen_all.parse_args().format_output is False


def test_codegen_check_is_clean_and_read_only() -> None:
    outputs = (
        Path("src/acp/meta.py"),
        Path("src/acp/schema.py"),
        Path("src/acp/experimental/v2/meta.py"),
        Path("src/acp/experimental/v2/schema.py"),
    )
    before = {output: output.read_bytes() for output in outputs}

    assert generate_schema(check=True)
    assert generate_meta(check=True)
    assert generate_schema(check=True, protocol_version=2)
    assert generate_meta(check=True, protocol_version=2)
    assert {output: output.read_bytes() for output in outputs} == before


@pytest.mark.parametrize("protocol_version", [1, 2])
def test_generated_signatures_are_in_sync(tmp_path: Path, protocol_version: int) -> None:
    source = ROOT / "src" / "acp"
    if protocol_version == 2:
        source = source / "experimental" / "v2"
    generated = copytree(source, tmp_path / source.name)

    gen_signature(generated, protocol_version=protocol_version)

    for output in generated.rglob("*.py"):
        relative_path = output.relative_to(generated)
        assert output.read_bytes() == (source / relative_path).read_bytes(), relative_path


def test_signature_generation_preserves_inline_literal_values() -> None:
    import ast
    from typing import Literal, get_type_hints

    from scripts.gen_signature import NodeTransformer

    tree = ast.parse(
        "from typing import Any\n"
        "from schema import SetProviderRequest, StringPropertySchema\n"
        "class Methods:\n"
        '    @param_model(SetProviderRequest, method="providers/set", unstable=True)\n'
        "    async def set_provider(self, **kwargs: Any): ...\n"
        "    @param_model(StringPropertySchema)\n"
        "    async def string_property(self, **kwargs: Any): ...\n"
    )
    NodeTransformer().visit(tree)
    ast.fix_missing_locations(tree)
    # Evaluate the annotation itself to catch unquoted literal values and ensure
    # generation adds the required typing import.
    typing_import = tree.body[0]
    assert isinstance(typing_import, ast.ImportFrom)
    assert "Literal" in {alias.name for alias in typing_import.names}
    methods = tree.body[-1]
    assert isinstance(methods, ast.ClassDef)
    provider = methods.body[0]
    assert isinstance(provider, ast.AsyncFunctionDef)
    decorator = provider.decorator_list[0]
    assert isinstance(decorator, ast.Call)
    assert {keyword.arg: ast.literal_eval(keyword.value) for keyword in decorator.keywords} == {
        "method": "providers/set",
        "unstable": True,
    }
    # Schema 1.33 removed SuggestNesRequest. StringPropertySchema.format is a multi-value Literal with no schema alias.
    choose = methods.body[-1]
    assert isinstance(choose, ast.AsyncFunctionDef)
    fmt = next(arg for arg in choose.args.args + choose.args.kwonlyargs if arg.arg == "format")
    annotation = ast.unparse(fmt.annotation)

    class Annotated:
        __annotations__ = {"format": annotation}

    assert (
        get_type_hints(Annotated, globalns={"Literal": Literal})["format"]
        == Literal["email", "uri", "date", "date-time"] | None
    )


@pytest.mark.parametrize(
    "expression",
    [
        "SetSessionConfigOptionBooleanRequest | SetSessionConfigOptionSelectRequest",
        "Union[SetSessionConfigOptionBooleanRequest, SetSessionConfigOptionSelectRequest]",
        "Annotated[SetSessionConfigOptionBooleanRequest | SetSessionConfigOptionSelectRequest, Field(discriminator='type')]",
        "RequestAlias",
        "CreateElicitationRequest",
    ],
)
def test_signature_generation_preserves_union_signatures(expression) -> None:
    import ast

    from scripts.gen_signature import NodeTransformer

    tree = ast.parse(
        "from typing import Annotated, Any, Union\n"
        "from schema import SetSessionConfigOptionBooleanRequest, SetSessionConfigOptionSelectRequest, CreateElicitationRequest\n"
        "RequestAlias = SetSessionConfigOptionBooleanRequest | SetSessionConfigOptionSelectRequest\n"
        "class Methods:\n"
        f"    @param_model({expression}, method='example/request')\n"
        "    async def request(self, config_id: str, session_id: str, value: str | bool, **kwargs: Any): ...\n"
    )
    before = ast.dump(tree)
    NodeTransformer().visit(tree)
    assert ast.dump(tree) == before


def test_signature_generation_reuses_named_union_aliases() -> None:
    import ast
    from types import SimpleNamespace
    from typing import Annotated

    from pydantic import BaseModel

    from scripts.gen_signature import NodeTransformer

    class Request(BaseModel):
        value: int | str
        optional_value: str | int | None = None

    schema = SimpleNamespace(Request=Request, Value=Annotated[str | int, "value"])
    tree = ast.parse("from .schema import Request\n@param_model(Request)\nasync def request(self): ...\n")
    NodeTransformer(schema).visit(tree)
    ast.fix_missing_locations(tree)
    assert ast.unparse(tree) == (
        "from .schema import Request, Value\n\n"
        "@param_model(Request)\n"
        "async def request(self, value: Value, optional_value: Value | None=None):\n"
        "    ..."
    )


@pytest.mark.parametrize(
    "expression",
    [
        "DeleteSessionRequest",
        "Annotated[DeleteSessionRequest, Field(title='Delete')]",
        "RequestAlias",
        "schema.DeleteSessionRequest",
    ],
)
def test_signature_generation_expands_single_model_types(expression) -> None:
    import ast

    from scripts.gen_signature import NodeTransformer

    tree = ast.parse(
        "from typing import Annotated, Any, TypeAlias\n"
        "from schema import DeleteSessionRequest\n"
        "RequestAlias: TypeAlias = Annotated[DeleteSessionRequest, Field(title='Delete')]\n"
        "class Methods:\n"
        f"    @param_model({expression}, method='session/delete')\n"
        "    async def delete_session(self, **kwargs: Any): ...\n"
    )
    NodeTransformer().visit(tree)
    methods = tree.body[-1]
    assert isinstance(methods, ast.ClassDef)
    method = methods.body[0]
    assert isinstance(method, ast.AsyncFunctionDef)
    assert [arg.arg for arg in method.args.args] == ["self", "session_id"]
    assert ast.unparse(method.decorator_list[0]) == f"param_model({expression}, method='session/delete')"


def test_v2_signature_generation_uses_v2_schema_and_qualified_types() -> None:
    import ast

    from acp.experimental import v2
    from scripts.gen_signature import NodeTransformer

    tree = ast.parse(
        "from typing import Any\n"
        "from . import schema\n"
        "class Methods:\n"
        "    @param_model(schema.InitializeRequest)\n"
        "    async def initialize(self, **kwargs: Any): ...\n"
    )
    NodeTransformer(v2.schema).visit(tree)
    ast.fix_missing_locations(tree)
    methods = tree.body[-1]
    assert isinstance(methods, ast.ClassDef)
    method = methods.body[0]
    assert isinstance(method, ast.AsyncFunctionDef)
    assert [arg.arg for arg in method.args.args] == ["self", "protocol_version", "info", "capabilities"]
    assert method.args.args[2].annotation is not None
    assert method.args.args[3].annotation is not None
    assert ast.unparse(method.args.args[2].annotation) == "schema.Implementation"
    assert ast.unparse(method.args.args[3].annotation) == "schema.ClientCapabilities | None"


def test_v1_signature_generation_does_not_rewrite_experimental_files(tmp_path) -> None:
    experimental = tmp_path / "experimental" / "v2"
    experimental.mkdir(parents=True)
    target = experimental / "interfaces.py"
    source = "from . import schema\n@param_model(schema.InitializeRequest)\nasync def initialize(self): ...\n"
    target.write_text(source)
    gen_signature(tmp_path)
    assert target.read_text() == source
