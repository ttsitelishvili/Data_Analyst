"""Build tests/questions.json: 30 test questions with answers worked out in plain pandas.

15 questions, each in English and Georgian (5 per sample file). The correct answer
is computed here directly from the sample files, without the agent, so we can
check the agent against it.

Run:  python tests/make_questions.py   (after scripts/make_samples.py)
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "data" / "samples"

shop = pd.read_csv(SAMPLES / "shop_sales.csv", parse_dates=["date"])
shop["revenue"] = shop["quantity"] * shop["unit_price"]

clinic = pd.read_excel(SAMPLES / "clinic_appointments.xlsx")
# Dates come in two formats. Parse each one explicitly: with dayfirst=True alone,
# pandas would read 2026-05-01 as 5 January.
iso_dates = pd.to_datetime(clinic["date"], format="ISO8601", errors="coerce")
clinic["date"] = iso_dates.fillna(pd.to_datetime(clinic["date"][iso_dates.isna()], format="%d/%m/%Y"))
clinic["no_show"] = clinic["status"] == "no-show"

events = pd.read_excel(SAMPLES / "ngo_events.xlsx", sheet_name="events").dropna(how="all")
events["date"] = pd.to_datetime(events["date"])
donations = pd.read_excel(SAMPLES / "ngo_events.xlsx", sheet_name="donations").dropna(how="all")

oct_2026 = shop[(shop["date"].dt.year == 2026) & (shop["date"].dt.month == 10)]
by_weekday = clinic.groupby("weekday")["no_show"].mean()

# (file, English question, Georgian question, correct answer)
QUESTIONS = [
    ("shop_sales.csv",
     "What was the total revenue (quantity times unit price) in October 2026?",
     "რა იყო ჯამური შემოსავალი (რაოდენობა გამრავლებული ერთეულის ფასზე) 2026 წლის ოქტომბერში?",
     round(oct_2026["revenue"].sum(), 2)),
    ("shop_sales.csv",
     "How many units were sold in Kutaisi in total?",
     "ჯამში რამდენი ერთეული გაიყიდა ქუთაისში?",
     int(shop.loc[shop["city"] == "Kutaisi", "quantity"].sum())),
    ("shop_sales.csv",
     "Which city had the highest total revenue?",
     "რომელ ქალაქში იყო ყველაზე მაღალი ჯამური შემოსავალი?",
     shop.groupby("city")["revenue"].sum().idxmax()),
    ("shop_sales.csv",
     "How many sales rows have a negative quantity?",
     "რამდენ გაყიდვის სტრიქონს აქვს უარყოფითი რაოდენობა?",
     int((shop["quantity"] < 0).sum())),
    ("shop_sales.csv",
     "How many units of Coca-Cola 0.5L were sold in total?",
     "ჯამში რამდენი Coca-Cola 0.5L გაიყიდა?",
     int(shop.loc[shop["product"].isin(["Coca-Cola 0.5L", "Coca Cola 0.5L"]), "quantity"].sum())),

    ("clinic_appointments.xlsx",
     "What is the overall no-show rate in percent?",
     "რა არის საერთო გამოუცხადებლობის (no-show) მაჩვენებელი პროცენტებში?",
     round(clinic["no_show"].mean() * 100, 1)),
    ("clinic_appointments.xlsx",
     "How many appointments did doctor Nino Beridze have?",
     "რამდენი ვიზიტი ჰქონდა ექიმ ნინო ბერიძეს?",
     int((clinic["doctor"] == "ნინო ბერიძე").sum())),
    ("clinic_appointments.xlsx",
     "Which weekday has the highest no-show rate?",
     "კვირის რომელ დღეს არის გამოუცხადებლობის ყველაზე მაღალი მაჩვენებელი?",
     by_weekday.idxmax()),
    ("clinic_appointments.xlsx",
     "What is the no-show rate in percent for appointments where a reminder was sent?",
     "რა არის გამოუცხადებლობის მაჩვენებელი პროცენტებში იმ ვიზიტებზე, სადაც შეხსენება გაიგზავნა?",
     round(clinic.loc[clinic["reminder_sent"] == "yes", "no_show"].mean() * 100, 1)),
    ("clinic_appointments.xlsx",
     "How many appointments were cancelled in August 2026?",
     "რამდენი ვიზიტი გაუქმდა 2026 წლის აგვისტოში?",
     int(((clinic["status"] == "cancelled") & (clinic["date"].dt.month == 8) & (clinic["date"].dt.year == 2026)).sum())),

    ("ngo_events.xlsx",
     "How many people attended events in Saburtalo in total?",
     "ჯამში რამდენი ადამიანი დაესწრო ღონისძიებებს საბურთალოზე?",
     int(events.loc[events["district"] == "Saburtalo", "attendees"].sum())),
    ("ngo_events.xlsx",
     "Which program reached the most attendees?",
     "რომელმა პროგრამამ მოიცვა ყველაზე მეტი დამსწრე?",
     events.groupby("program")["attendees"].sum().idxmax()),
    ("ngo_events.xlsx",
     "What is the total amount of all donations in GEL?",
     "რა არის ყველა შემოწირულობის ჯამური თანხა ლარში?",
     int(donations["amount_gel"].sum())),
    ("ngo_events.xlsx",
     "How many events were held in 2026?",
     "რამდენი ღონისძიება ჩატარდა 2026 წელს?",
     int((events["date"].dt.year == 2026).sum())),
    ("ngo_events.xlsx",
     "What is the total donation amount for the Digital Skills program?",
     "რა არის შემოწირულობების ჯამური თანხა Digital Skills პროგრამისთვის?",
     int(donations.loc[donations["program"] == "Digital Skills", "amount_gel"].sum())),
]


def main():
    items = []
    for number, (file, english, georgian, expected) in enumerate(QUESTIONS, start=1):
        expected = expected.item() if hasattr(expected, "item") else expected  # numpy -> plain Python
        items.append({"id": f"q{number:02d}_en", "file": file, "language": "en", "question": english, "expected": expected})
        items.append({"id": f"q{number:02d}_ka", "file": file, "language": "ka", "question": georgian, "expected": expected})

    out = ROOT / "tests" / "questions.json"
    out.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(items)} questions to {out}")


if __name__ == "__main__":
    main()
