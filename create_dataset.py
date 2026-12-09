import pandas as pd
from pathlib import Path

data = {
    "patient_name": ["Priya", "Arun", "Kavya", "Ravi", "Meena",
                     "Kiran", "Divya", "Rahul", "Anu", "Vijay"],
    "age": [25, 30, 42, 55, 36, 48, 28, 61, 33, 50],
    "department": ["Cardiology", "Neurology", "Orthopedics",
                   "Dermatology", "Cardiology", "Pediatrics",
                   "Neurology", "Orthopedics", "Cardiology",
                   "Dermatology"],
    "doctor": ["Dr. Kumar", "Dr. Ravi", "Dr. Priya", "Dr. Anu",
               "Dr. Kumar", "Dr. Meena", "Dr. Ravi", "Dr. Priya",
               "Dr. Kumar", "Dr. Anu"],
    "appointment_date": ["2099-05-20"] * 10,
    "appointment_time": ["09:00", "09:30", "10:00", "10:30",
                         "11:00", "11:30", "12:00", "12:30",
                         "13:00", "13:30"],
    "status": ["Booked", "Completed", "Booked", "Cancelled",
               "Completed", "Booked", "Booked", "Completed",
               "Booked", "Cancelled"]
}

df = pd.DataFrame(data)

Path("data").mkdir(exist_ok=True)
df.to_csv("data/appointments.csv", index=False)

print("Synthetic hospital dataset created!")
print("Total records:", len(df))
print(df.head())
