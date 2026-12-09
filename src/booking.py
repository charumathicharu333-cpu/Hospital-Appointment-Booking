
import json
import pandas as pd
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "appointments.csv"
CONFIG_FILE = BASE_DIR / "config" / "settings.json"


def load_settings():
    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def book_appointment(patient_name, age, department, doctor,
                     appointment_date, appointment_time):

    settings = load_settings()

    if not isinstance(patient_name, str) or not patient_name.strip():
        raise ValueError("Patient name cannot be empty.")

    if type(age) is not int or not (
        settings["min_patient_age"] <= age <= settings["max_patient_age"]
    ):
        raise ValueError("Invalid patient age.")

    if not isinstance(department, str) or department not in settings["departments"]:
        raise ValueError("Invalid hospital department.")

    if not isinstance(doctor, str) or not doctor.strip():
        raise ValueError("Doctor name cannot be empty.")

    try:
        date_value = datetime.strptime(appointment_date, "%Y-%m-%d").date()
        time_value = datetime.strptime(appointment_time, "%H:%M").time()
        start = datetime.strptime(settings["working_hours"]["start"], "%H:%M").time()
        end = datetime.strptime(settings["working_hours"]["end"], "%H:%M").time()
    except (ValueError, TypeError):
        raise ValueError("Invalid date or time format.")

    if date_value < datetime.today().date():
        raise ValueError("Appointment date cannot be in the past.")

    if not start <= time_value < end:
        raise ValueError("Appointment is outside hospital working hours.")

    appointment = {
        "patient_name": patient_name.strip(),
        "age": age,
        "department": department,
        "doctor": doctor.strip(),
        "appointment_date": appointment_date,
        "appointment_time": appointment_time,
        "status": "Booked"
    }

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

    if DATA_FILE.exists():
        df = pd.read_csv(DATA_FILE)

        conflict = df[
            (df["doctor"] == doctor.strip()) &
            (df["appointment_date"] == appointment_date) &
            (df["appointment_time"] == appointment_time) &
            (df["status"] == "Booked")
        ]

        if not conflict.empty:
            raise ValueError("This doctor already has an appointment at this time.")

        df = pd.concat([df, pd.DataFrame([appointment])], ignore_index=True)
    else:
        df = pd.DataFrame([appointment])

    df.to_csv(DATA_FILE, index=False)

    return appointment


def view_appointments():
    if not DATA_FILE.exists():
        return pd.DataFrame()

    return pd.read_csv(DATA_FILE)
