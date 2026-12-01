"""Make the three fake sample datasets in data/samples/ (requirements section 8).

The data is invented, so we can build and demo without anyone's private data.
Each file has some built-in "traps" to test the agent.

Run:  python scripts/make_samples.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)  # same "random" data every time
OUT = Path(__file__).resolve().parent.parent / "data" / "samples"
OUT.mkdir(parents=True, exist_ok=True)

GEORGIAN_FIRST = ["ნინო", "გიორგი", "თამარ", "დავით", "ანა", "ლევან", "მარიამ", "ირაკლი", "ეკა", "ზურაბ", "სოფო", "ნიკა"]
GEORGIAN_LAST = ["ბერიძე", "მაისურაძე", "კაპანაძე", "ლომიძე", "ჯავახიშვილი", "გელაშვილი", "ხარაიშვილი", "წიკლაური"]


def random_dates(start, end, n):
    days = pd.date_range(start, end, freq="D")
    return pd.Series(rng.choice(days, n)).sort_values().reset_index(drop=True)


def random_phone():
    return f"+995 5{rng.integers(10, 99)} {rng.integers(10, 99)} {rng.integers(10, 99)} {rng.integers(10, 99)}"


def random_person():
    return f"{rng.choice(GEORGIAN_FIRST)} {rng.choice(GEORGIAN_LAST)}"


# ---------------------------------------------------------------------------
# 1. Shop sales: ~10,000 rows over 12 months
#    Traps: one product spelled two ways, some negative quantities (returns), phones
# ---------------------------------------------------------------------------
def make_shop():
    products = [
        # name, category, price in GEL
        ("Coca-Cola 0.5L", "Drinks", 2.0), ("Borjomi 0.5L", "Drinks", 1.8), ("Nabeghlavi 1L", "Drinks", 1.5),
        ("Orange Juice 1L", "Drinks", 4.5), ("Black Tea", "Drinks", 6.0), ("Coffee 250g", "Drinks", 14.0),
        ("Shoti Bread", "Bakery", 1.0), ("Khachapuri", "Bakery", 5.5), ("Croissant", "Bakery", 2.5),
        ("Sulguni Cheese 1kg", "Dairy", 17.0), ("Matsoni", "Dairy", 2.2), ("Milk 1L", "Dairy", 3.6),
        ("Butter 200g", "Dairy", 6.5), ("Eggs x10", "Dairy", 4.8), ("Churchkhela", "Sweets", 3.0),
        ("Chocolate Bar", "Sweets", 2.8), ("Honey 500g", "Sweets", 15.0), ("Rice 1kg", "Groceries", 4.2),
        ("Sunflower Oil 1L", "Groceries", 6.9), ("Pasta 500g", "Groceries", 2.9),
    ]
    n = 10_000
    picks = rng.integers(0, len(products), n)
    df = pd.DataFrame({
        "date": random_dates("2025-11-01", "2026-10-31", n).dt.strftime("%Y-%m-%d"),
        "product": [products[i][0] for i in picks],
        "category": [products[i][1] for i in picks],
        "quantity": rng.integers(1, 6, n),
        "unit_price": [products[i][2] for i in picks],
        "city": rng.choice(["Tbilisi", "Kutaisi", "Batumi", "Rustavi", "Gori"], n, p=[0.45, 0.2, 0.2, 0.1, 0.05]),
        "customer_phone": [random_phone() for _ in range(n)],
    })
    # Trap: the same product written a second way in about 15% of its rows
    coke = df.index[df["product"] == "Coca-Cola 0.5L"]
    df.loc[rng.choice(coke, len(coke) // 7, replace=False), "product"] = "Coca Cola 0.5L"
    # Trap: about 1% of rows are returns with a negative quantity
    df.loc[rng.choice(n, 100, replace=False), "quantity"] *= -1

    df.to_csv(OUT / "shop_sales.csv", index=False, encoding="utf-8")
    print("shop_sales.csv", len(df), "rows")


# ---------------------------------------------------------------------------
# 2. Clinic appointments: ~5,000 rows over 6 months
#    Traps: Georgian doctor names, mixed date formats, patient names and IDs
# ---------------------------------------------------------------------------
def make_clinic():
    doctors = ["ნინო ბერიძე", "გიორგი მაისურაძე", "თამარ კაპანაძე", "დავით ლომიძე", "ანა ჯავახიშვილი"]
    doctor_noshow = [0.10, 0.18, 0.12, 0.22, 0.15]
    n = 5_000
    dates = random_dates("2026-05-01", "2026-10-31", n)
    doctor_ids = rng.integers(0, len(doctors), n)
    reminder = rng.random(n) < 0.55

    statuses = []
    for d, r, day in zip(doctor_ids, reminder, dates):
        noshow = doctor_noshow[d] + (0.06 if day.weekday() == 0 else 0)  # Mondays are worse
        noshow = noshow * (0.5 if r else 1.0)                             # reminders help
        roll = rng.random()
        statuses.append("no-show" if roll < noshow else "cancelled" if roll < noshow + 0.08 else "attended")

    patients = {pid: random_person() for pid in rng.integers(10**10, 10**11 - 1, 1500)}
    patient_ids = rng.choice(list(patients), n)

    # Trap: most dates as 2026-05-03, some as 03/05/2026 (day first)
    date_text = [d.strftime("%d/%m/%Y") if rng.random() < 0.3 else d.strftime("%Y-%m-%d") for d in dates]

    df = pd.DataFrame({
        "date": date_text,
        "weekday": dates.dt.day_name(),
        "doctor": [doctors[i] for i in doctor_ids],
        "patient_name": [patients[p] for p in patient_ids],
        "patient_id": [str(p) for p in patient_ids],
        "status": statuses,
        "reminder_sent": np.where(reminder, "yes", "no"),
    })
    df.to_excel(OUT / "clinic_appointments.xlsx", index=False, sheet_name="appointments")
    print("clinic_appointments.xlsx", len(df), "rows")


# ---------------------------------------------------------------------------
# 3. NGO events and donations: two sheets
#    Traps: two sheets to join, empty rows, donor names
# ---------------------------------------------------------------------------
def make_ngo():
    programs = ["Youth Football", "Digital Skills", "Senior Care", "Clean Parks"]
    districts = ["Vake", "Saburtalo", "Gldani", "Isani", "Didube", "Nadzaladevi"]

    n_events = 300
    events = pd.DataFrame({
        "event": [f"Event {i + 1}" for i in range(n_events)],
        "date": random_dates("2025-11-01", "2026-10-31", n_events).dt.strftime("%Y-%m-%d"),
        "district": rng.choice(districts, n_events),
        "program": rng.choice(programs, n_events, p=[0.35, 0.3, 0.2, 0.15]),
        "attendees": rng.integers(8, 120, n_events),
    })
    for i, program in enumerate(events["program"]):
        events.loc[i, "event"] = f"{program} #{i + 1}"

    n_donations = 2_000
    donors = [random_person() for _ in range(400)]
    donations = pd.DataFrame({
        "donor_name": rng.choice(donors, n_donations),
        "date": random_dates("2025-11-01", "2026-10-31", n_donations).dt.strftime("%Y-%m-%d"),
        "amount_gel": rng.choice([10, 20, 25, 50, 100, 200, 500], n_donations, p=[0.2, 0.25, 0.15, 0.2, 0.12, 0.06, 0.02]),
        "program": rng.choice(programs, n_donations),
    })

    # Trap: empty rows in the middle of both sheets
    def add_empty_rows(df, count):
        empty = pd.DataFrame([[None] * len(df.columns)] * count, columns=df.columns)
        positions = sorted(rng.choice(len(df), count, replace=False))
        parts, last = [], 0
        for p in positions:
            parts += [df.iloc[last:p], empty.iloc[:1]]
            last = p
        parts.append(df.iloc[last:])
        return pd.concat(parts, ignore_index=True)

    with pd.ExcelWriter(OUT / "ngo_events.xlsx") as writer:
        add_empty_rows(events, 5).to_excel(writer, sheet_name="events", index=False)
        add_empty_rows(donations, 10).to_excel(writer, sheet_name="donations", index=False)
    print("ngo_events.xlsx", n_events, "events,", n_donations, "donations")


if __name__ == "__main__":
    make_shop()
    make_clinic()
    make_ngo()
