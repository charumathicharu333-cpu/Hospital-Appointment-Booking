
import pytest
from src.booking import book_appointment, view_appointments


def test_successful_booking(tmp_path, monkeypatch):
    from src import booking
    monkeypatch.setattr(booking, "DATA_FILE", tmp_path / "appointments.csv")

    result = book_appointment(
        "Priya", 25, "Cardiology", "Dr. Kumar",
        "2099-05-20", "10:30"
    )

    assert result["patient_name"] == "Priya"
    assert result["status"] == "Booked"


def test_empty_patient_name():
    with pytest.raises(ValueError):
        book_appointment("", 25, "Cardiology", "Dr. Kumar",
                         "2099-05-20", "10:30")


def test_invalid_age():
    with pytest.raises(ValueError):
        book_appointment("Priya", 150, "Cardiology", "Dr. Kumar",
                         "2099-05-20", "10:30")


def test_past_appointment_date():
    with pytest.raises(ValueError):
        book_appointment("Priya", 25, "Cardiology", "Dr. Kumar",
                         "2000-01-01", "10:30")


def test_invalid_date_format():
    with pytest.raises(ValueError):
        book_appointment("Priya", 25, "Cardiology", "Dr. Kumar",
                         "20-05-2099", "10:30")


def test_view_empty_appointments(tmp_path, monkeypatch):
    from src import booking
    monkeypatch.setattr(booking, "DATA_FILE", tmp_path / "appointments.csv")

    result = view_appointments()
    assert result.empty


def test_duplicate_doctor_appointment(tmp_path, monkeypatch):
    from src import booking
    monkeypatch.setattr(booking, "DATA_FILE", tmp_path / "appointments.csv")

    book_appointment(
        "Priya", 25, "Cardiology", "Dr. Kumar",
        "2099-05-20", "10:30"
    )

    with pytest.raises(ValueError, match="already has an appointment"):
        book_appointment(
            "Arun", 30, "Cardiology", "Dr. Kumar",
            "2099-05-20", "10:30"
        )


def test_appointment_outside_working_hours():
    with pytest.raises(ValueError, match="outside hospital working hours"):
        book_appointment(
            "Priya", 25, "Cardiology", "Dr. Kumar",
            "2099-05-20", "18:00"
        )

def test_invalid_department():
    with pytest.raises(ValueError, match="Invalid hospital department"):
        book_appointment(
            "Priya", 25, "ENT", "Dr. Kumar",
            "2099-05-20", "10:30"
        )


def test_empty_doctor_name():
    with pytest.raises(ValueError, match="Doctor name cannot be empty"):
        book_appointment(
            "Priya", 25, "Cardiology", "",
            "2099-05-20", "10:30"
        )