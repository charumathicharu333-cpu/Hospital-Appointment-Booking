
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data") / "sentiment"
OUTPUT_FILE = DATA_DIR / "appointment_feedback.csv"

feedback = {
    "Positive": [
        "The doctor was very kind and helpful.",
        "The appointment started on time.",
        "The booking process was simple and easy.",
        "The hospital staff were friendly.",
        "I received excellent service.",
        "The doctor explained everything clearly.",
        "The waiting time was very short.",
        "The appointment experience was wonderful.",
        "The reception staff were very supportive.",
        "Booking an appointment was quick.",
        "The doctor listened carefully to my concerns.",
        "The hospital service was excellent.",
        "I am happy with the appointment.",
        "The staff handled everything professionally.",
        "The appointment was smooth and comfortable.",
        "The doctor was patient and understanding.",
        "The booking confirmation arrived quickly.",
        "The consultation was very helpful.",
        "The hospital environment was clean.",
        "Overall I had a great experience."
    ],
    "Negative": [
        "The doctor arrived very late.",
        "I waited for a very long time.",
        "The booking process was confusing.",
        "The staff were rude and unhelpful.",
        "The appointment was cancelled without notice.",
        "The service was extremely poor.",
        "Nobody answered my booking questions.",
        "The waiting time was unacceptable.",
        "The reception staff were not helpful.",
        "My appointment details were incorrect.",
        "The doctor did not listen to my concerns.",
        "The hospital service was disappointing.",
        "I am unhappy with the appointment.",
        "The booking system was difficult to use.",
        "The consultation felt rushed.",
        "The staff provided incorrect information.",
        "My appointment confirmation was delayed.",
        "The overall experience was terrible.",
        "I had to reschedule because of poor communication.",
        "The appointment management was frustrating."
    ],
    "Neutral": [
        "My appointment is scheduled for Monday.",
        "The doctor works in the general department.",
        "I booked an appointment for tomorrow.",
        "The consultation lasted twenty minutes.",
        "My appointment details are available online.",
        "The hospital has several departments.",
        "The appointment was scheduled at ten AM.",
        "I received an appointment reference number.",
        "The doctor is available in the afternoon.",
        "My booking is currently confirmed.",
        "The consultation is scheduled for next week.",
        "The appointment date is unchanged.",
        "I checked the hospital appointment details.",
        "The booking contains the department information.",
        "The doctor has an available time slot.",
        "My appointment is listed in the system.",
        "The hospital sent an appointment reminder.",
        "The consultation is scheduled in room five.",
        "I updated my appointment date.",
        "The booking information is displayed online."
    ]
}

rows = [
    {"feedback": sentence, "sentiment": label}
    for label, sentences in feedback.items()
    for sentence in sentences
]

DATA_DIR.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

print("=" * 50)
print("SENTIMENT DATASET CREATED")
print("=" * 50)
print("Dataset path:", OUTPUT_FILE)
print("Total records:", len(df))
print("\nClass distribution:")
print(df["sentiment"].value_counts())
print("\nDataset shape:", df.shape)
print("\nFirst five records:")
print(df.head().to_string(index=False))
