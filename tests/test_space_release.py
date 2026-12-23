"""Release-boundary tests for the self-contained Hugging Face Space."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import ModuleType

import pytest

from scripts.deploy_space import bundle_az


ROOT = Path(__file__).resolve().parents[1]


def test_space_and_ci_use_the_same_python_gradio_and_pillow():
    card = (ROOT / "space/README.md").read_text(encoding="utf-8").split("---", 2)[1]
    requirements = (ROOT / "space/requirements.txt").read_text(encoding="utf-8")
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    def only(pattern, text):
        found = re.findall(pattern, text, re.M)
        assert len(found) == 1, (pattern, found)
        return found[0]

    # Without python_version the Hub picks its own default, and Pillow 13
    # needs Python 3.11 or newer.
    python = only(r'^python_version: "([\d.]+)"\s*$', card)
    gradio = only(r"^sdk_version: ([\d.]+)\s*$", card)
    pillow = only(r"^pillow==([\d.]+)\s*$", requirements)
    assert python == only(r'python-version: "([\d.]+)"', ci)
    assert tuple(map(int, python.split("."))) >= (3, 11)
    assert gradio == only(r"\bgradio==([\d.]+)", ci)
    assert pillow == only(r"\bpillow==([\d.]+)", ci)


def load_model_assets_module():
    module_path = ROOT / "space" / "model_assets.py"
    spec = importlib.util.spec_from_file_location("space_model_assets", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_space_app_module(monkeypatch):
    import sys

    class StubModel:
        def load_state_dict(self, state):
            return None

        def eval(self):
            return self

    class StubEvaluator:
        def __init__(self, model, device):
            self.model = model
            self.device = device

    torch_stub = ModuleType("torch")
    torch_stub.load = lambda *args, **kwargs: {"config": {}, "model": {}}
    torch_stub.set_num_threads = lambda threads: None

    model_stub = ModuleType("az.model")
    model_stub.PolicyValueNet = StubModel
    model_stub.create_model = lambda config: StubModel()
    model_stub.NetEvaluator = StubEvaluator

    viz_stub = ModuleType("az.viz")
    viz_stub.render_board = lambda *args, **kwargs: None

    monkeypatch.setenv("AZ_LOCAL_WEIGHTS", "ui-test.pt")
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "az.model", model_stub)
    monkeypatch.setitem(sys.modules, "az.viz", viz_stub)
    monkeypatch.syspath_prepend(str(ROOT / "space"))

    module_path = ROOT / "space" / "app.py"
    spec = importlib.util.spec_from_file_location("space_app_for_ui_test", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_default_model_source_pins_one_immutable_revision_for_all_assets(tmp_path):
    model_assets = load_model_assets_module()
    calls = []

    def downloader(repo_id, filename, *, revision):
        calls.append((repo_id, filename, revision))
        return str(tmp_path / filename)

    assets = model_assets.download_model_assets(downloader=downloader, environ={})

    assert assets.repo_id == "steven0226/alphazero-connect4"
    assert assets.revision == "0ba2361fe4044af9f6bfadfa89997b46191077c7"
    assert assets.config_path == tmp_path / "config.json"
    assert assets.weights_path == tmp_path / "model.safetensors"
    assert calls == [
        (
            "steven0226/alphazero-connect4",
            "config.json",
            "0ba2361fe4044af9f6bfadfa89997b46191077c7",
        ),
        (
            "steven0226/alphazero-connect4",
            "model.safetensors",
            "0ba2361fe4044af9f6bfadfa89997b46191077c7",
        ),
    ]


def test_model_revision_override_must_also_be_immutable():
    model_assets = load_model_assets_module()

    with pytest.raises(ValueError, match="40-character commit SHA"):
        model_assets.resolve_model_source({"MODEL_REVISION": "main"})


def test_bundle_az_replaces_deployment_copy_from_canonical_source(tmp_path):
    source = tmp_path / "src" / "az"
    destination = tmp_path / "space" / "az"
    source.mkdir(parents=True)
    destination.mkdir(parents=True)
    (source / "__init__.py").write_text("SOURCE = 'canonical'\n", encoding="utf-8")
    (source / "game.py").write_text("ROWS = 6\n", encoding="utf-8")
    (source / "__pycache__").mkdir()
    (source / "__pycache__" / "game.pyc").write_bytes(b"cache")
    (destination / "stale.py").write_text("STALE = True\n", encoding="utf-8")

    bundled = bundle_az(source=source, destination=destination)

    assert bundled == destination
    assert (destination / "__init__.py").read_text(encoding="utf-8") == (
        "SOURCE = 'canonical'\n"
    )
    assert (destination / "game.py").read_text(encoding="utf-8") == "ROWS = 6\n"
    assert not (destination / "stale.py").exists()
    assert not (destination / "__pycache__").exists()


def test_space_ui_contract_is_large_type_compact_and_responsive(monkeypatch):
    app = load_space_app_module(monkeypatch)
    config = app.demo.get_config_file()
    props = [component["props"] for component in config["components"]]
    hooks = {item.get("elem_id") for item in props}
    classes = {
        name
        for item in props
        for name in item.get("elem_classes", [])
    }

    assert {
        "app-header",
        "game-layout",
        "board-panel",
        "column-actions",
        "control-panel",
        "turn-status",
        "position-evaluation",
        "thinking-note",
    } <= hooks
    assert {"column-button", "game-control"} <= classes

    launch_options = {}
    monkeypatch.setattr(app.demo, "launch", lambda **options: launch_options.update(options))
    app.launch_app()
    assert launch_options["max_file_size"] == 1
    css = launch_options["css"]
    for rule in (
        "font-size: 20px",
        "font-size: 22px",
        "font-size: 28px",
        "font-size: 30px",
        "font-size: 36px",
        "font-size: 31px",
        "border-radius: 4px",
        "@media (max-width: 900px)",
        "overflow-x: hidden",
    ):
        assert rule in css

    assert re.search(
        r"\.gradio-container\s*\{[^}]*max-width:\s*1660px[^}]*"
        r"margin-inline:\s*auto",
        css,
        re.DOTALL,
    )
    assert re.search(
        r"#game-layout\s*\{[^}]*align-items:\s*flex-start", css, re.DOTALL
    )
    assert re.search(r"#board-panel\s*\{[^}]*flex:\s*62 1 0", css, re.DOTALL)
    assert re.search(r"#control-panel\s*\{[^}]*flex:\s*38 1 0", css, re.DOTALL)
    assert re.search(
        r"#board \.image-frame\s*\{[^}]*width:\s*100% !important",
        css,
        re.DOTALL,
    )
    assert re.search(
        r"#board img\s*\{[^}]*width:\s*100% !important[^}]*"
        r"height:\s*auto !important",
        css,
        re.DOTALL,
    )


def test_space_board_omits_nonessential_image_toolbar(monkeypatch):
    app = load_space_app_module(monkeypatch)

    assert app.board.interactive is False
    assert app.board.buttons == []


def test_space_game_control_labels_are_48px_touch_targets(monkeypatch):
    app = load_space_app_module(monkeypatch)
    launch_options = {}
    monkeypatch.setattr(
        app.demo,
        "launch",
        lambda **options: launch_options.update(options),
    )

    app.launch_app()
    css = launch_options["css"]

    assert re.search(
        r"#side-control label,\s*#difficulty-control label\s*\{"
        r"[^}]*min-height:\s*48px !important"
        r"[^}]*touch-action:\s*manipulation",
        css,
        re.DOTALL,
    )


def test_space_turn_status_is_a_polite_atomic_live_region(monkeypatch):
    app = load_space_app_module(monkeypatch)
    status_config = app.status.get_config()

    assert status_config["name"] == "html"
    initial_value = str(status_config["value"])
    assert 'role="status"' in initial_value
    assert 'aria-live="polite"' in initial_value
    assert 'aria-atomic="true"' in initial_value
    assert "輪到你" in initial_value


def test_space_events_keep_outputs_visible_during_ai_compute(monkeypatch):
    app = load_space_app_module(monkeypatch)
    config = app.demo.get_config_file()
    click_events = [
        dependency
        for dependency in config["dependencies"]
        if any(event == "click" for _, event in dependency["targets"])
    ]

    assert len(click_events) == 8
    assert all(event["show_progress"] == "minimal" for event in click_events)
    assert all(len(event["show_progress_on"] or []) == 1 for event in click_events)
    assert all(len(event["outputs"]) == 4 for event in click_events)
    assert any(
        "AI 思考時會保留棋盤" in str(component["props"].get("value", ""))
        for component in config["components"]
    )


@pytest.mark.parametrize("failure", ["search", "render"])
@pytest.mark.parametrize("human_first", [True, False])
def test_interrupted_turn_can_be_retried_without_extra_stones(
    monkeypatch, failure, human_first
):
    app = load_space_app_module(monkeypatch)
    before = app.initial_state(human_first)
    opening = "" if human_first else "3"
    if opening:
        before["position"], before["mask"] = app.game.from_moves(opening)
        before["last_move"] = 3
    original = before.copy()

    def choose(_self, _state):
        if failure == "search":
            raise RuntimeError("interrupted")
        return 4

    def render(state, last_move):
        if failure == "render":
            raise RuntimeError("interrupted")
        return None

    monkeypatch.setattr(app.MCTS, "best_move", choose)
    monkeypatch.setattr(app, "ai_win_prob", lambda state: 0.5)
    monkeypatch.setattr(app, "render_board", render)
    with pytest.raises(RuntimeError, match="interrupted"):
        app.on_drop(2, before, 200)
    assert before == original

    monkeypatch.setattr(app.MCTS, "best_move", lambda self, state: 4)
    monkeypatch.setattr(app, "render_board", lambda state, last_move: None)
    _, after, _, status = app.on_drop(2, before, 200)
    assert app.board_state(after) == app.game.from_moves(opening + "24")
    assert "輪到你" in status
    assert before == original


def _contrast(first, second):
    def luminance(colour):
        channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    low, high = sorted((luminance(first), luminance(second)))
    return (high + 0.05) / (low + 0.05)


def _palettes(css):
    def read(selector):
        body = css.split(f"\n{selector} {{\n", 1)[1].split("\n}", 1)[0]
        return body, dict(re.findall(r"(--[\w-]+):\s*([^;]+);", body))

    return read(":root"), read(":root body.dark")


def test_space_text_is_readable_in_light_and_dark_mode(monkeypatch):
    css = load_space_app_module(monkeypatch).APP_CSS
    (_, light), (_, dark) = _palettes(css)

    # The primary button keeps its orange in both modes.
    assert set(light) - set(dark) == {"--az-orange"}
    for colours in (light, dark):
        for text, surface in (
            ("--az-ink", "--az-surface"),
            ("--az-ink", "--az-canvas"),
            ("--az-muted", "--az-surface"),
            ("--az-muted", "--az-canvas"),
            ("--az-blue", "--az-canvas"),
            ("--az-blue", "--az-blue-soft"),
            ("--az-orange-ink", "--az-orange-soft"),
        ):
            assert _contrast(colours[text], colours[surface]) >= 4.5, (text, surface)
        assert _contrast(colours["--az-focus"], colours["--az-surface"]) >= 3
    assert dark["--body-background-fill"] == dark["--az-canvas"]
    assert dark["--block-background-fill"] == dark["--az-surface"]
    for ring in ("--checkbox-border-color", "--checkbox-border-color-hover"):
        assert _contrast(dark[ring], dark["--az-surface"]) >= 3


def test_space_colours_live_in_the_two_palettes(monkeypatch):
    css = load_space_app_module(monkeypatch).APP_CSS
    for body, _ in _palettes(css):
        css = css.replace(body, "")

    # White on orange, its hover, and the yellow player's bar suit both modes.
    fixed = [
        value
        for value in re.findall(
            r"(?<![\w-])(?:color|background|border[\w-]*|outline):\s*([^;]+);", css
        )
        if re.search(r"(?i)#[0-9a-f]{3,8}\b|\b(?:rgb|hsl)a?\(|\b(?:white|black)\b", value)
    ]
    assert fixed == ["#f2c94c !important", "#ffffff !important", "#c95408 !important"]
    assert css.count(":root body.dark") == 1
