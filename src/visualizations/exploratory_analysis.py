
import os
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# PROJECT SETTINGS
# ==========================================

DATA_PATH = "data/appointments.csv"
CHART_DIR = "charts"

os.makedirs(CHART_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


# ==========================================
# 1. LOAD AND VALIDATE DATA
# ==========================================

def load_data():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "patient_name",
        "age",
        "department",
        "doctor",
        "appointment_date",
        "appointment_time",
        "status"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    df["age"] = pd.to_numeric(
        df["age"], errors="coerce"
    )

    if df["age"].isna().any():
        raise ValueError(
            "Age contains missing or invalid values."
        )

    if not df["age"].between(1, 120).all():
        raise ValueError(
            "Age must be between 1 and 120."
        )

    df["appointment_date"] = pd.to_datetime(
        df["appointment_date"],
        errors="coerce"
    )

    df["appointment_time"] = pd.to_datetime(
        df["appointment_time"],
        format="%H:%M",
        errors="coerce"
    )

    if df["appointment_date"].isna().any():
        raise ValueError("Invalid appointment dates.")

    if df["appointment_time"].isna().any():
        raise ValueError("Invalid appointment times.")

    return df


# ==========================================
# 2. AGE DISTRIBUTION CURVE
# ==========================================

def plot_age_distribution(df):

    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="age",
        kde=True,
        bins=8
    )

    plt.title("Patient Age Distribution")
    plt.xlabel("Patient Age")
    plt.ylabel("Number of Patients")

    plt.tight_layout()

    plt.savefig(
        f"{CHART_DIR}/age_distribution.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 3. DEPARTMENT DISTRIBUTION
# ==========================================

def plot_department_distribution(df):

    plt.figure(figsize=(9, 5))

    order = df["department"].value_counts().index

    sns.countplot(
        data=df,
        x="department",
        hue="department",
        order=order,
        legend=False
    )

    plt.title("Appointments by Department")
    plt.xlabel("Department")
    plt.ylabel("Number of Appointments")

    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        f"{CHART_DIR}/department_distribution.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 4. APPOINTMENT STATUS DISTRIBUTION
# ==========================================

def plot_status_distribution(df):

    plt.figure(figsize=(8, 5))

    df["status"].value_counts().plot(
        kind="bar",
        rot=0
    )

    plt.title("Appointment Status Distribution")
    plt.xlabel("Appointment Status")
    plt.ylabel("Number of Appointments")

    plt.tight_layout()

    plt.savefig(
        f"{CHART_DIR}/status_distribution.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 5. FEATURE CORRELATION HEATMAP
# ==========================================

def plot_correlation_heatmap(df):

    correlation_data = pd.DataFrame({

        "age": df["age"],

        "appointment_hour":
            df["appointment_time"].dt.hour,

        "appointment_day":
            df["appointment_date"].dt.day,

        "appointment_weekday":
            df["appointment_date"].dt.day_of_week

    })

    correlation_data = correlation_data.dropna()

    if len(correlation_data) < 2:
        print("Not enough valid records for heatmap.")
        return

    correlation = correlation_data.corr()

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        vmin=-1,
        vmax=1
    )

    plt.title("Hospital Appointment Feature Correlation")

    plt.tight_layout()

    plt.savefig(
        f"{CHART_DIR}/correlation_heatmap.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 6. AGE BY DEPARTMENT
# ==========================================

def plot_age_vs_department(df):

    plt.figure(figsize=(10, 5))

    sns.boxplot(
        data=df,
        x="department",
        y="age",
        hue="department",
        legend=False
    )

    plt.title("Patient Age by Department")
    plt.xlabel("Department")
    plt.ylabel("Patient Age")

    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        f"{CHART_DIR}/age_department_comparison.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 7. MAIN PROGRAM
# ==========================================

def main():

    start_time = time.perf_counter()

    print("=" * 55)
    print("HOSPITAL APPOINTMENT - EXPLORATORY DATA ANALYSIS")
    print("=" * 55)

    try:

        df = load_data()

        print("\nDATASET INFORMATION")
        print("-" * 40)

        print("Dataset shape:", df.shape)
        print("Rows:", len(df))

        print("\nGENERATING CHARTS...")
        print("-" * 40)

        plot_age_distribution(df)
        print("1. Age distribution saved.")

        plot_department_distribution(df)
        print("2. Department distribution saved.")

        plot_status_distribution(df)
        print("3. Appointment status saved.")

        plot_correlation_heatmap(df)
        print("4. Correlation heatmap generated.")

        plot_age_vs_department(df)
        print("5. Age by department saved.")

        execution_time = (
            time.perf_counter() - start_time
        )

        print("\n" + "=" * 55)
        print("VISUALIZATION COMPLETED SUCCESSFULLY!")
        print("=" * 55)

        print("Charts folder:", CHART_DIR)

        print(
            "Execution time:",
            round(execution_time, 6),
            "seconds"
        )

    except Exception as error:

        print("\nERROR:", error)
        raise


if __name__ == "__main__":
    main()
