from tau2.config import _default_course_model
from tau2.utils.llm_utils import _provider_compatible_kwargs


def test_previous_course_model_uses_openai_compatible_adapter(monkeypatch):
    monkeypatch.setenv("LLM_MODEL_NAME", "course-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://provider.example/v1")

    assert _default_course_model() == "openai/course-model"


def test_previous_course_provider_drops_unsupported_seed(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://provider.example/v1")

    compatible = _provider_compatible_kwargs(
        "openai/course-model",
        {"temperature": 0.0, "seed": 300, "num_retries": 3},
    )

    assert compatible == {"temperature": 0.0, "num_retries": 3}
