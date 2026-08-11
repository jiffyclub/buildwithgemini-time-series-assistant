import datetime
import random
from google.cloud import firestore

# Hardcoded project ID as required
PROJECT_ID = "qwiklabs-gcp-04-38feea184628"

def seed_oakland_parking():
    db = firestore.Client(project=PROJECT_ID)

    locations = [
        {"location_id": "OAK01", "location_name": "Downtown Garage", "total_parking_spaces": 400, "base_rate_cents": 350},
        {"location_id": "OAK02", "location_name": "1500 Broadway Lot", "total_parking_spaces": 150, "base_rate_cents": 275},
        {"location_id": "OAK03", "location_name": "Jack London Square Garage", "total_parking_spaces": 500, "base_rate_cents": 400},
        {"location_id": "OAK04", "location_name": "Grand Ave Lot", "total_parking_spaces": 80, "base_rate_cents": 200},
        {"location_id": "OAK05", "location_name": "Telegraph Ave Garage", "total_parking_spaces": 250, "base_rate_cents": 300},
    ]

    start_date = datetime.date(2025, 1, 1)
    end_date = datetime.date(2025, 12, 31)

    random.seed(42) # Deterministic generation

    collection_ref = db.collection("oakland_parking")
    batch = db.batch()
    batch_count = 0
    total_written = 0

    curr_date = start_date
    while curr_date <= end_date:
        date_str = curr_date.isoformat()
        is_weekend = curr_date.weekday() >= 5
        day_of_year = curr_date.timetuple().tm_yday

        for loc in locations:
            total_spaces = loc["total_parking_spaces"]
            base_rate = loc["base_rate_cents"]

            # Occupancy variation: higher on weekdays, seasonal bump in summer
            base_occupancy_pct = 0.65 if not is_weekend else 0.45
            season_factor = 1.0 + 0.15 * math_sin_season(day_of_year)
            noise = random.uniform(-0.08, 0.08)

            daytime_pct = min(0.95, max(0.10, (base_occupancy_pct + 0.15) * season_factor + noise))
            overall_pct = min(daytime_pct, max(0.05, daytime_pct * random.uniform(0.70, 0.85)))

            avg_filled_daytime = round(total_spaces * daytime_pct, 2)
            avg_filled_overall = round(total_spaces * overall_pct, 2)

            # Revenue in cents: occupied daytime spaces * 10 hours * base rate + noise
            est_revenue = int(avg_filled_daytime * 10 * (base_rate / 100.0) * 100 * random.uniform(0.90, 1.10))

            doc_id = f"{loc['location_id']}_{date_str}"
            doc_ref = collection_ref.document(doc_id)

            data = {
                "location_id": loc["location_id"],
                "location_name": loc["location_name"],
                "date": date_str,
                "revenue": est_revenue,
                "total_parking_spaces": total_spaces,
                "average_filled_spaces": avg_filled_overall,
                "average_filled_spaces_daytime": avg_filled_daytime,
            }

            batch.set(doc_ref, data)
            batch_count += 1

            if batch_count >= 400:
                batch.commit()
                total_written += batch_count
                batch = db.batch()
                batch_count = 0

        curr_date += datetime.timedelta(days=1)

    if batch_count > 0:
        batch.commit()
        total_written += batch_count

    print(f"Successfully seeded {total_written} documents into 'oakland_parking' collection in Firestore project '{PROJECT_ID}'.")

def math_sin_season(day_of_year: int) -> float:
    import math
    return math.sin(2 * math.pi * (day_of_year - 80) / 365)

if __name__ == "__main__":
    seed_oakland_parking()
