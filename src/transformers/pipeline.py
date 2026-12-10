
import json
import time
from pathlib import Path

from transformers import pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SETTINGS_PATH = (
    PROJECT_ROOT
    / "config"
    / "transformers"
    / "settings.json"
)


class AppointmentTextGenerator:
    """Generate safe draft hospital appointment reminders."""

    def __init__(self, settings_path=SETTINGS_PATH):
        self.settings_path = Path(settings_path)
        self.settings = self._load_settings()
        self.generator = None

    def _load_settings(self):
        """Load and validate JSON configuration."""

        if not self.settings_path.is_file():
            raise FileNotFoundError(
                f"Settings file not found: {self.settings_path}"
            )

        with self.settings_path.open(
            "r", encoding="utf-8"
        ) as file:
            settings = json.load(file)

        required = [
            "model_name",
            "pipeline_task",
            "max_input_length",
            "max_new_tokens",
            "do_sample",
            "device",
            "cache_dir",
        ]

        missing = [
            key for key in required
            if key not in settings
        ]

        if missing:
            raise ValueError(
                f"Missing settings: {missing}"
            )

        if not isinstance(settings["model_name"], str) or not settings["model_name"].strip():
            raise ValueError("model_name must be non-empty text.")

        if settings["pipeline_task"] != "text2text-generation":
            raise ValueError("Unsupported pipeline task.")

        for key in ("max_input_length", "max_new_tokens"):
            value = settings[key]

            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(
                    f"{key} must be a positive integer."
                )

        if not isinstance(settings["do_sample"], bool):
            raise ValueError("do_sample must be true or false.")

        if (
            not isinstance(settings["device"], int)
            or isinstance(settings["device"], bool)
        ):
            raise ValueError("device must be an integer.")

        if not isinstance(settings["cache_dir"], str):
            raise ValueError("cache_dir must be text.")

        return settings

    def load_model(self):
        """Load the Hugging Face model once."""

        if self.generator is None:
            try:
                self.generator = pipeline(
                    task=self.settings["pipeline_task"],
                    model=self.settings["model_name"],
                    device=self.settings["device"],
                    model_kwargs={
                        "cache_dir": self.settings["cache_dir"]
                    },
                )

            except Exception as error:
                raise RuntimeError(
                    f"Unable to load the language model: {error}"
                ) from error

        return self.generator

    def generate(self, appointment_details):
        """Generate and validate an appointment draft."""

        if not isinstance(appointment_details, str):
            raise TypeError(
                "Appointment details must be text."
            )

        details = appointment_details.strip()

        if not details:
            raise ValueError(
                "Appointment details cannot be empty."
            )

        # Load model and tokenizer.
        generator = self.load_model()

        # Validate input length before generation.
        try:
            input_tokens = generator.tokenizer(
                details,
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]

        except Exception as error:
            raise RuntimeError(
                f"Unable to tokenize appointment details: {error}"
            ) from error

        if len(input_tokens) > self.settings["max_input_length"]:
            raise ValueError(
                "Appointment details exceed the maximum input length."
            )

        prompt = (
            "Write a short, polite hospital appointment reminder. "
            "Include the supplied appointment information accurately. "
            "Do not invent missing details. "
            "Clearly state that this is a draft and not a confirmed booking. "
            f"Appointment information: {details}"
        )

        started = time.perf_counter()

        try:
            result = generator(
                prompt,
                max_new_tokens=self.settings["max_new_tokens"],
                do_sample=self.settings["do_sample"],
                truncation=True,
            )

        except Exception as error:
            raise RuntimeError(
                f"Text generation failed: {error}"
            ) from error

        elapsed = time.perf_counter() - started

        if not isinstance(result, list) or not result:
            raise RuntimeError(
                "The model returned an invalid response."
            )

        if not isinstance(result[0], dict):
            raise RuntimeError(
                "The model returned an invalid response."
            )

        raw_output = result[0].get(
            "generated_text", ""
        )

        if not isinstance(raw_output, str) or not raw_output.strip():
            raise RuntimeError(
                "The model returned empty text."
            )

        raw_output = raw_output.strip()
        output_lower = raw_output.casefold()

        # Check that the supplied details are preserved.
        required_parts = [
            part.strip()
            for part in details.split(".")
            if part.strip()
        ]

        details_preserved = all(
            part.casefold() in output_lower
            for part in required_parts
        )

        draft_label_present = "draft" in output_lower

        not_confirmed_present = (
            "not a confirmed booking" in output_lower
            or "not confirmed" in output_lower
        )

        if (
            details_preserved
            and draft_label_present
            and not_confirmed_present
        ):
            final_text = raw_output
            generation_source = "model"

        else:
            # Safe fallback: preserve original information.
            final_text = (
                "DRAFT ONLY - NOT A CONFIRMED BOOKING. "
                f"Appointment information provided: {details}. "
                "Please contact the hospital to verify availability "
                "and confirmation."
            )

            generation_source = "template_fallback"

        return {
            "generated_text": final_text,
            "raw_model_output": raw_output,
            "generation_source": generation_source,
            "is_draft": True,
            "booking_confirmed": False,
            "generation_time_seconds": round(elapsed, 4),
            "model_name": self.settings["model_name"],
        }
