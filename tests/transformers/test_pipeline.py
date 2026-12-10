
import importlib.util
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODULE_PATH = (
    PROJECT_ROOT
    / "src"
    / "transformers"
    / "pipeline.py"
)

spec = importlib.util.spec_from_file_location(
    "appointment_pipeline",
    MODULE_PATH,
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

AppointmentTextGenerator = module.AppointmentTextGenerator


class FakeTokenizer:
    """Tokenizer substitute for offline unit tests."""

    def __call__(
        self,
        text,
        add_special_tokens=True,
        truncation=False,
    ):
        return {
            "input_ids": text.split()
        }


class FakeModel:
    """Mock model to avoid downloading weights during tests."""

    def __init__(self, response):
        self.response = response
        self.tokenizer = FakeTokenizer()

    def __call__(self, *args, **kwargs):
        return self.response


@pytest.fixture
def generator():
    return AppointmentTextGenerator()


def test_settings_load_successfully(generator):
    assert generator.settings["model_name"] == (
        "google/flan-t5-small"
    )

    assert generator.settings["pipeline_task"] == (
        "text2text-generation"
    )


def test_empty_appointment_details_are_rejected(generator):
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        generator.generate("   ")


def test_non_string_input_is_rejected(generator):
    with pytest.raises(TypeError):
        generator.generate(123)


def test_model_load_is_lazy(generator):
    assert generator.generator is None


def test_generation_returns_valid_draft(generator):
    generator.generator = FakeModel(
        [
            {
                "generated_text": (
                    "DRAFT ONLY - NOT A CONFIRMED BOOKING. "
                    "Department: Cardiology"
                )
            }
        ]
    )

    result = generator.generate(
        "Department: Cardiology"
    )

    assert result["generated_text"].startswith("DRAFT ONLY")
    assert result["is_draft"] is True
    assert result["booking_confirmed"] is False
    assert result["generation_time_seconds"] >= 0
    assert result["model_name"] == "google/flan-t5-small"
    assert result["generation_source"] == "model"


def test_empty_model_response_is_rejected(generator):
    generator.generator = FakeModel(
        [{"generated_text": "   "}]
    )

    with pytest.raises(
        RuntimeError,
        match="empty text",
    ):
        generator.generate("Department: Cardiology")


def test_invalid_model_response_is_rejected(generator):
    generator.generator = FakeModel([])

    with pytest.raises(
        RuntimeError,
        match="invalid response",
    ):
        generator.generate("Department: Cardiology")


def test_unreliable_model_output_uses_safe_fallback(generator):
    generator.generator = FakeModel(
        [
            {
                "generated_text": (
                    "- - - - - - - -"
                )
            }
        ]
    )

    result = generator.generate(
        "Department: Cardiology. Date: 15 December 2026."
    )

    assert result["generation_source"] == "template_fallback"
    assert result["booking_confirmed"] is False
    assert "Cardiology" in result["generated_text"]
    assert "15 December 2026" in result["generated_text"]


def test_excessively_long_input_is_rejected(generator):
    generator.generator = FakeModel(
        [{"generated_text": "unused"}]
    )

    generator.settings["max_input_length"] = 3

    with pytest.raises(
        ValueError,
        match="maximum input length",
    ):
        generator.generate(
            "Department Cardiology Appointment Date Tomorrow"
        )


def test_generation_failure_is_handled(generator):
    class BrokenModel:
        tokenizer = FakeTokenizer()

        def __call__(self, *args, **kwargs):
            raise OSError("Simulated generation failure")

    generator.generator = BrokenModel()

    with pytest.raises(
        RuntimeError,
        match="Text generation failed",
    ):
        generator.generate("Department: Cardiology")
