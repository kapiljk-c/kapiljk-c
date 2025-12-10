import requests
import pandas as pd
import time

# --------------------------------------------------
# 1.To fetch USGS earthquake data 
# --------------------------------------------------
def fetch_usgs_data(radius_km, lat=36.5, lon=-89.6,
                    start="1970-01-01", end="2025-12-01",
                    minmag=2.0):

    url = (
        "https://earthquake.usgs.gov/fdsnws/event/1/query?"
        f"format=geojson&latitude={lat}&longitude={lon}"
        f"&maxradiuskm={radius_km}&starttime={start}"
        f"&endtime={end}&minmagnitude={minmag}"
    )

    print(f"\nFetching radius = {radius_km} km ...")
    response = requests.get(url)

    if response.status_code != 200:
        print("Error fetching data:", response.status_code)
        return None

    data = response.json()
    features = data["features"]

    records = []

    # Extract clean values
    for eq in features:
        prop = eq["properties"]
        geom = eq["geometry"]["coordinates"]

        timestamp = pd.to_datetime(prop.get("time"), unit="ms", errors="coerce")

        records.append({
            "DateTime": timestamp,
            "Latitude": geom[1],
            "Longitude": geom[0],
            "Depth_km": geom[2],
            "Magnitude": prop.get("mag"),
                   })

    df = pd.DataFrame(records)
    return df


# --------------------------------------------------
# 2. DOWNLOAD DATA FOR MULTIPLE RADII
# --------------------------------------------------
radius_list = [20, 40, 60, 120, 150]
datasets = {}

for r in radius_list:
    df = fetch_usgs_data(r)
    datasets[r] = df

    # Save CSV
    filename = f"nmsz_radius_{r}km_clean.csv"
    df.to_csv(filename, index=False)
    print(f"Saved → {filename}")

    time.sleep(1)

print("\nDownload completed for all radii!")