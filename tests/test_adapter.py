import pytest

from proxy.adapter import clamp_max_tokens, postprocess_response, rewrite_chat_request
from proxy.config import load_config


IMAGE = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}}


@pytest.mark.parametrize(("prompt", "mapped", "task", "max_tokens"), [
    ("OCR:", "Text Recognition:", "text", 4096),
    ("Table Recognition:", "Table Recognition:", "table", 8192),
    ("Formula Recognition:", "Formula Recognition:", "formula", 2048),
    ("Chart Recognition:", "Chart to Table:", "chart", 4096),
    ("Seal Recognition:", "Seal Recognition:", "seal", 256),
])
def test_paddle_prompts_map_to_minicpm_tasks(prompt, mapped, task, max_tokens):
    original_content = [{"type": "text", "text": f" {prompt} "}, IMAGE]
    body = {
        "model": "PaddleOCR-VL-0.9B",
        "messages": [{"role": "user", "content": original_content}],
        "max_completion_tokens": 8192,
        "mm_processor_kwargs": {"min_pixels": 112896, "max_pixels": 1003520},
        "temperature": 0,
        "skip_special_tokens": True,
    }
    adapted = rewrite_chat_request(body, load_config())
    assert adapted.task == task
    assert original_content[0]["text"] == f" {prompt} "
    assert adapted.payload == {
        "model": "minicpm-ocr",
        "messages": [{"role": "user", "content": [IMAGE, {"type": "text", "text": mapped}]}],
        "max_tokens": max_tokens,
        "mm_processor_kwargs": {"downsample_mode": "4x", "max_slice_nums": 9},
        "chat_template_kwargs": {"enable_thinking": False},
        "skip_special_tokens": True,
        "temperature": 0.01,
        "top_p": 0.001,
        "top_k": 1,
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 100,
        "stream": False,
    }


def test_user_history_and_unknown_prompt_are_kept_without_logging_input(caplog):
    config = load_config()
    prompt = "Spotting: private document identifier"
    history = [{"role": "user", "content": "OCR:"}, {"role": "assistant", "content": "answer"}]
    original = {"messages": [*history, {"role": "user", "content": prompt}]}
    adapted = rewrite_chat_request(original, config)

    assert adapted.task == "unknown"
    assert adapted.payload["messages"] == [*history, {"role": "user", "content": [{"type": "text", "text": prompt}]}]
    assert "No mapping" in caplog.text
    assert prompt not in caplog.text

    config.routing.unmapped_prompt_policy = "fallback_text"
    adapted = rewrite_chat_request(original, config)
    assert adapted.task == "text"
    assert adapted.payload["messages"][-1]["content"] == [{"type": "text", "text": "Text Recognition:"}]


def test_token_cap_respects_context_and_optional_client_limit():
    config = load_config()
    config.upstream.max_model_len = 1024
    config.routing.respect_client_max_tokens = True
    original = {"messages": [{"role": "user", "content": "Table Recognition:"}]}
    original.update(max_completion_tokens=900, max_tokens=120)

    assert clamp_max_tokens(8192, config.upstream) == 512
    assert rewrite_chat_request(original, config).payload["max_tokens"] == 120


def test_postprocessing_preserves_table_markup_and_prepares_chart_for_paddlex():
    opts = load_config().postprocess
    otsl = "<fcel>年<fcel>金额<nl><fcel>2026<fcel>10|20<nl><fcel>2027<ecel><nl>"
    body = {"id": "cmpl-1", "choices": [{"message": {"content": otsl}, "finish_reason": "stop"}]}
    assert postprocess_response(body, "table", opts) == []
    assert body["choices"][0]["message"]["content"] == otsl
    assert postprocess_response(body, "chart", opts) == ["convert_chart_otsl_to_paddlex_rows"]
    assert body == {
        "id": "cmpl-1",
        "choices": [{"message": {"content": "年|金额\n2026|10&#124;20\n2027|"}, "finish_reason": "stop"}],
    }


def test_formula_repair_keeps_delimiters_and_other_choices():
    body = {"choices": [{"message": {"content": r"$$\left(a+b$$"}}, {"message": {"content": "other"}}]}
    assert postprocess_response(body, "formula", load_config().postprocess) == ["repair_latex_formula"]
    assert body["choices"][0]["message"]["content"] == "$$(a+b$$"
    assert body["choices"][1]["message"]["content"] == "other"


def test_configuration_environment_overrides(monkeypatch):
    monkeypatch.setenv("MINICPM_PROXY_HOST", "0.0.0.0")
    monkeypatch.setenv("MINICPM_PROXY_UPSTREAM_URLS", "https://one.invalid, https://two.invalid/v1")
    monkeypatch.setenv("MINICPM_PROXY_UPSTREAM_MODEL", "deployed-model")
    monkeypatch.setenv("MINICPM_PROXY_UPSTREAM_API_KEY", "example-key")

    config = load_config()
    upstream = config.upstream
    assert config.server.host == "0.0.0.0"
    assert upstream.model_name == "deployed-model"
    assert upstream.api_key.get_secret_value() == "example-key"
    assert [upstream.endpoint(url, "models") for url in upstream.urls] == [
        "https://one.invalid/v1/models", "https://two.invalid/v1/models",
    ]
