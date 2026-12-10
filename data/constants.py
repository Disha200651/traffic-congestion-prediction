"""Shared constants for the traffic dataset, model and API.

The road network is a simulated metro network. Its demand shape and weather mix
are calibrated from the real UCI Metro Interstate Traffic Volume dataset.
"""
from __future__ import annotations

from datetime import datetime

SEED = 42

# The simulated timeline ends at the "current" hour of the demo (Dec 2026).
DATASET_END = "2026-12-09 12:00:00"
DATASET_HOURS = 30 * 7 * 24  # 30 weeks of hourly observations

WEATHER_CATEGORIES = [
    "Clear",
    "Clouds",
    "Mist",
    "Haze",
    "Fog",
    "Drizzle",
    "Rain",
    "Snow",
    "Thunderstorm",
    "Smoke",
    "Squall",
]

# Default weather inputs used by the API when the caller only sends a category.
WEATHER_DEFAULTS = {
    "Clear": {"temp_c": 18.0, "rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 10.0},
    "Clouds": {"temp_c": 16.0, "rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 75.0},
    "Mist": {"temp_c": 12.0, "rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 80.0},
    "Haze": {"temp_c": 20.0, "rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 35.0},
    "Fog": {"temp_c": 10.0, "rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 90.0},
    "Drizzle": {"temp_c": 15.0, "rain_1h": 0.4, "snow_1h": 0.0, "clouds_all": 85.0},
    "Rain": {"temp_c": 14.0, "rain_1h": 2.5, "snow_1h": 0.0, "clouds_all": 90.0},
    "Snow": {"temp_c": -2.0, "rain_1h": 0.0, "snow_1h": 1.2, "clouds_all": 95.0},
    "Thunderstorm": {"temp_c": 22.0, "rain_1h": 8.0, "snow_1h": 0.0, "clouds_all": 95.0},
    "Smoke": {"temp_c": 21.0, "rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 30.0},
    "Squall": {"temp_c": 12.0, "rain_1h": 6.0, "snow_1h": 0.0, "clouds_all": 95.0},
}

# Transparent assumptions used by the simulator. The model learns the effect
# from the generated observations; these factors are not used at inference.
WEATHER_SPEED_FACTOR = {
    "Clear": 1.00,
    "Clouds": 0.98,
    "Mist": 0.93,
    "Haze": 0.95,
    "Fog": 0.88,
    "Drizzle": 0.92,
    "Rain": 0.87,
    "Snow": 0.76,
    "Thunderstorm": 0.82,
    "Smoke": 0.90,
    "Squall": 0.78,
}

WEATHER_SEVERITY = {
    "Clear": 0,
    "Clouds": 0,
    "Mist": 1,
    "Haze": 1,
    "Smoke": 1,
    "Fog": 2,
    "Drizzle": 2,
    "Rain": 3,
    "Thunderstorm": 3,
    "Squall": 3,
    "Snow": 4,
}

ADVERSE_WEATHER = {"Mist", "Haze", "Smoke", "Fog", "Drizzle", "Rain", "Thunderstorm", "Squall", "Snow"}
PRECIP_WEATHER = {"Drizzle", "Rain", "Thunderstorm", "Squall", "Snow"}

# Congestion tiers are defined on absolute speed in km/h. They are saved in
# every artifact so the UI and the API use exactly the same definition.
CONGESTION_THRESHOLDS = {"free_flow": 35.0, "moderate": 25.0, "heavy": 18.0}
CLASS_NAMES = ["Free Flow", "Moderate", "Heavy", "Severe"]
CLASS_TO_INT = {name: i for i, name in enumerate(CLASS_NAMES)}
INT_TO_CLASS = {i: name for i, name in enumerate(CLASS_NAMES)}

ROAD_TYPES = ["Interstate", "Expressway", "Arterial", "Sub-Arterial", "Collector", "Local"]
CORRIDORS = ["North", "South", "East", "West", "Central", "Ring"]

# 14-corridor simulated network. x1/y1/x2/y2 are schematic map coordinates.
ROADS = [
    {
        "road_id": "R01", "name": "PB Road (Pune–Bengaluru Highway)", "road_type": "Arterial",
        "corridor": "North", "lanes": 3, "speed_limit": 45, "free_flow_speed": 45.0,
        "capacity": 2600, "length_km": 14.2, "alpha": 0.40, "beta": 3.5,
        "demand_factor": 0.94, "x1": 20, "y1": 8, "x2": 45, "y2": 38,
        "lat": 15.39, "lon": 75.115,
    },
    {
        "road_id": "R02", "name": "Gokul Road", "road_type": "Arterial",
        "corridor": "Central", "lanes": 2, "speed_limit": 50, "free_flow_speed": 50.0,
        "capacity": 2400, "length_km": 8.6, "alpha": 0.38, "beta": 3.4,
        "demand_factor": 0.98, "x1": 10, "y1": 50, "x2": 60, "y2": 55,
        "lat": 15.36, "lon": 75.11,
    },
    {
        "road_id": "R03", "name": "Vidyanagar Main Road", "road_type": "Arterial",
        "corridor": "East", "lanes": 2, "speed_limit": 50, "free_flow_speed": 50.0,
        "capacity": 2200, "length_km": 5.4, "alpha": 0.42, "beta": 3.6,
        "demand_factor": 1.02, "x1": 60, "y1": 55, "x2": 92, "y2": 45,
        "lat": 15.34, "lon": 75.17,
    },
    {
        "road_id": "R04", "name": "Station Road", "road_type": "Sub-Arterial",
        "corridor": "West", "lanes": 2, "speed_limit": 40, "free_flow_speed": 42.0,
        "capacity": 2000, "length_km": 18.4, "alpha": 0.40, "beta": 3.5,
        "demand_factor": 0.90, "x1": 8, "y1": 30, "x2": 55, "y2": 30,
        "lat": 15.38, "lon": 75.09,
    },
    {
        "road_id": "R05", "name": "Lamington Road", "road_type": "Collector",
        "corridor": "Central", "lanes": 2, "speed_limit": 40, "free_flow_speed": 40.0,
        "capacity": 1600, "length_km": 4.2, "alpha": 0.45, "beta": 3.8,
        "demand_factor": 1.00, "x1": 35, "y1": 35, "x2": 65, "y2": 65,
        "lat": 15.36, "lon": 75.12,
    },
    {
        "road_id": "R06", "name": "Navanagar BRTS Corridor", "road_type": "Arterial",
        "corridor": "South", "lanes": 3, "speed_limit": 60, "free_flow_speed": 60.0,
        "capacity": 3600, "length_km": 16.8, "alpha": 0.28, "beta": 3.1,
        "demand_factor": 0.88, "x1": 55, "y1": 30, "x2": 80, "y2": 85,
        "lat": 15.32, "lon": 75.13,
    },
    {
        "road_id": "R07", "name": "Unkal Cross / Lake Road", "road_type": "Arterial",
        "corridor": "North", "lanes": 2, "speed_limit": 45, "free_flow_speed": 45.0,
        "capacity": 2100, "length_km": 6.1, "alpha": 0.40, "beta": 3.5,
        "demand_factor": 0.96, "x1": 30, "y1": 10, "x2": 35, "y2": 45,
        "lat": 15.385, "lon": 75.12,
    },
    {
        "road_id": "R08", "name": "Kusugal Road", "road_type": "Sub-Arterial",
        "corridor": "South", "lanes": 2, "speed_limit": 50, "free_flow_speed": 52.0,
        "capacity": 2400, "length_km": 12.3, "alpha": 0.32, "beta": 3.3,
        "demand_factor": 0.91, "x1": 50, "y1": 70, "x2": 85, "y2": 75,
        "lat": 15.32, "lon": 75.14,
    },
    {
        "road_id": "R09", "name": "Shirur Park / Vidyanagar Inner Road", "road_type": "Collector",
        "corridor": "Central", "lanes": 1, "speed_limit": 35, "free_flow_speed": 35.0,
        "capacity": 1100, "length_km": 3.1, "alpha": 0.48, "beta": 4.0,
        "demand_factor": 1.04, "x1": 40, "y1": 50, "x2": 50, "y2": 62,
        "lat": 15.365, "lon": 75.12,
    },
    {
        "road_id": "R10", "name": "Keshwapur Road", "road_type": "Arterial",
        "corridor": "East", "lanes": 2, "speed_limit": 50, "free_flow_speed": 52.0,
        "capacity": 2500, "length_km": 9.7, "alpha": 0.36, "beta": 3.3,
        "demand_factor": 0.93, "x1": 65, "y1": 45, "x2": 90, "y2": 60,
        "lat": 15.34, "lon": 75.17,
    },
    {
        "road_id": "R11", "name": "Deshpande Nagar Road", "road_type": "Collector",
        "corridor": "Ring", "lanes": 2, "speed_limit": 40, "free_flow_speed": 40.0,
        "capacity": 2000, "length_km": 22.5, "alpha": 0.40, "beta": 3.4,
        "demand_factor": 0.86, "x1": 15, "y1": 75, "x2": 75, "y2": 90,
        "lat": 15.36, "lon": 75.12,
    },
    {
        "road_id": "R12", "name": "Tarihal Industrial Corridor", "road_type": "Expressway",
        "corridor": "North", "lanes": 3, "speed_limit": 80, "free_flow_speed": 85.0,
        "capacity": 5400, "length_km": 15.6, "alpha": 0.26, "beta": 3.1,
        "demand_factor": 0.95, "x1": 45, "y1": 38, "x2": 70, "y2": 20,
        "lat": 15.39, "lon": 75.155,
    },
    {
        "road_id": "R13", "name": "Hubballi Airport Approach Road", "road_type": "Arterial",
        "corridor": "West", "lanes": 2, "speed_limit": 60, "free_flow_speed": 60.0,
        "capacity": 2400, "length_km": 3.8, "alpha": 0.35, "beta": 3.2,
        "demand_factor": 1.03, "x1": 20, "y1": 60, "x2": 40, "y2": 70,
        "lat": 15.35, "lon": 75.09,
    },
    {
        "road_id": "R14", "name": "Old Hubballi Main Road", "road_type": "Arterial",
        "corridor": "West", "lanes": 2, "speed_limit": 50, "free_flow_speed": 50.0,
        "capacity": 2300, "length_km": 7.2, "alpha": 0.39, "beta": 3.4,
        "demand_factor": 0.97, "x1": 70, "y1": 70, "x2": 90, "y2": 80,
        "lat": 15.32, "lon": 75.09,
    },
]

ROAD_BY_ID = {r["road_id"]: r for r in ROADS}

# Geographic display paths for the interactive map. The point in each ROADS row
# is the representative sensor location. These paths are for display only and
# do not change the model features.
#
# Every path is checked against OpenStreetMap. The builder in
# scripts/build_route_geometry.py sends these points to OSRM, which snaps them
# to the street network and caches the result. Comment shows the real OSM road:
#   R01 PB Road / Hubli-Dharwad Road, Unkal Cross northwards
#   R02 Gokul Road / Airport Road, eastern stretch
#   R03 Pune Bangalore Road (Chhatrapati Shivaji Maharaj Road alt name
#       "Hubballi - Pune Road") from Hosur Cross past KLE Technological
#       University to Unkal Cross (Vidyanagar)
#   R04 Station Road, Ganeshpeth
#   R05 Sir Siddappa Kambli Road (alt name Lamington Road)
#   R06 Navanagar Main Road
#   R07 Unkal Cross to Lingaraj Nagar Road along Unkal Lake
#   R08 Gadag Road (the Kusugal road) east of Keshwapur Circle
#   R09 G M Navale Road (Vidyanagar inner road, by Sirur Park)
#   R10 Gadag Road at Keshwapur Circle
#   R11 unnamed OSM streets through Deshpande Nagar, by the Deshpande Nagar park
#   R12 Hubli-Dharwad Bypass at Tarihal
#   R13 Gokul Road / Airport Road, airport stretch
#   R14 Pune Bangalore Road through Old Hubli
ROAD_PATHS = {
    "R01": [[15.37281, 75.11724], [15.37345, 75.11666], [15.37420, 75.11583], [15.37449, 75.11481], [15.37527, 75.11425], [15.37622, 75.11369], [15.37708, 75.11340], [15.37856, 75.11313], [15.37946, 75.11325], [15.38025, 75.11330], [15.38175, 75.11291], [15.38216, 75.11218], [15.38261, 75.11028], [15.38293, 75.10929], [15.38342, 75.10874], [15.38503, 75.10759], [15.38586, 75.10673], [15.38734, 75.10477], [15.38768, 75.10432], [15.38846, 75.10339], [15.38933, 75.10226], [15.39039, 75.10007]],
    "R02": [[15.35114, 75.12751], [15.35115, 75.12722], [15.35123, 75.12533], [15.35126, 75.12376], [15.35107, 75.12091], [15.35086, 75.11870], [15.35075, 75.11726], [15.35072, 75.11657], [15.35065, 75.11543], [15.35064, 75.11521], [15.35060, 75.11493], [15.35055, 75.11394], [15.35043, 75.11188], [15.35039, 75.11086], [15.35056, 75.10931], [15.35061, 75.10889], [15.35073, 75.10799], [15.35089, 75.10687], [15.35124, 75.10417], [15.35138, 75.10314], [15.35160, 75.10154], [15.35170, 75.10086]],
    "R03": [[15.35389, 75.13117], [15.36115, 75.12652], [15.36490, 75.12414], [15.37260, 75.11760], [15.37281, 75.11724]],
    "R04": [[15.34628, 75.14553], [15.34598, 75.14556], [15.34513, 75.14563], [15.34503, 75.14565], [15.34455, 75.14572], [15.34449, 75.14574], [15.34431, 75.14578], [15.34361, 75.14597], [15.34336, 75.14614], [15.34331, 75.14622], [15.34329, 75.14626], [15.34328, 75.14628], [15.34310, 75.14658], [15.34302, 75.14674], [15.34300, 75.14679], [15.34292, 75.14698], [15.34287, 75.14707], [15.34283, 75.14712], [15.34275, 75.14718], [15.34268, 75.14723], [15.34242, 75.14736]],
    "R05": [[15.35013, 75.13778], [15.35040, 75.13927], [15.35270, 75.14465], [15.35293, 75.14573]],
    "R06": [[15.390353, 75.079439], [15.392529, 75.081555], [15.395658, 75.084849]],
    "R07": [[15.37281, 75.11724], [15.37601, 75.11379], [15.37100, 75.11320], [15.36781, 75.11284]],
    "R08": [[15.35501, 75.17396], [15.35627, 75.17899], [15.36446, 75.23390]],
    "R09": [[15.351769, 75.129038], [15.356656, 75.125592], [15.360986, 75.122843], [15.365993, 75.12014], [15.372043, 75.117856]],
    "R10": [[15.35501, 75.17396], [15.35490, 75.17356], [15.35443, 75.17169], [15.35437, 75.17148], [15.35380, 75.16924], [15.35376, 75.16910], [15.35329, 75.16724], [15.35326, 75.16713], [15.35324, 75.16706], [15.35254, 75.16433], [15.35251, 75.16416], [15.35246, 75.16339], [15.35250, 75.16265], [15.35264, 75.15963], [15.35273, 75.15774], [15.35276, 75.15708], [15.35283, 75.15519], [15.35286, 75.15451], [15.35298, 75.15183], [15.35300, 75.15159], [15.35314, 75.14753], [15.35318, 75.14711]],
    "R11": [[15.36336, 75.13473], [15.35857, 75.13601], [15.35491, 75.13615]],
    "R12": [[15.35974, 75.051261], [15.35656, 75.055789], [15.351096, 75.063847], [15.346996, 75.071091]],
    "R13": [[15.35165, 75.101839], [15.352356, 75.097081], [15.354249, 75.080734], [15.35975, 75.051987]],
    "R14": [[15.33043, 75.14333], [15.33086, 75.14324], [15.33119, 75.14320], [15.33185, 75.14319], [15.33230, 75.14315], [15.33255, 75.14310], [15.33315, 75.14297], [15.33361, 75.14271], [15.33400, 75.14250], [15.33443, 75.14222], [15.33475, 75.14202], [15.33497, 75.14189], [15.33534, 75.14169], [15.33551, 75.14148], [15.33569, 75.14118], [15.33594, 75.14076], [15.33662, 75.13985], [15.33749, 75.13873], [15.33795, 75.13817], [15.33853, 75.13752], [15.33907, 75.13720], [15.33934, 75.13709]],
}

# Sample city routes. Each route is a sequence of monitored corridors. The map
# draws the route legs and the predictor averages the leg predictions.
ROUTE_DEFINITIONS = [
    {
        "route_id": "vidyanagar-airport",
        "name": "Vidyanagar – Hubballi Airport",
        "description": "A trip from Vidyanagar Main Road through Shirur Park / Vidyanagar Inner Road to the Hubballi Airport Approach Road.",
        "corridor_ids": ["R03", "R09", "R13"],
        "color": "#7c3aed",
    },
    {
        "route_id": "station-navanagar",
        "name": "Hubballi Railway Station – Navanagar",
        "description": "A trip from Station Road through Lamington Road to the Navanagar BRTS Corridor.",
        "corridor_ids": ["R04", "R05", "R06"],
        "color": "#2563eb",
    },
    {
        "route_id": "gokul-lamington",
        "name": "Gokul Road – Lamington Road",
        "description": "A cross-city trip from Gokul Road through the city centre to Lamington Road.",
        "corridor_ids": ["R02", "R05"],
        "color": "#059669",
    },
    {
        "route_id": "unkal-deshpande",
        "name": "Unkal Cross – Deshpande Nagar",
        "description": "A trip from Unkal Cross / Lake Road to the Deshpande Nagar Road corridor.",
        "corridor_ids": ["R07", "R11"],
        "color": "#d97706",
    },
    {
        "route_id": "keshwapur-kusugal",
        "name": "Keshwapur – Kusugal",
        "description": "A trip from Keshwapur Road to the Kusugal Road corridor.",
        "corridor_ids": ["R10", "R08"],
        "color": "#0891b2",
    },
    {
        "route_id": "oldhubballi-station",
        "name": "Old Hubballi – Station Road",
        "description": "A trip from Old Hubballi Main Road to Station Road.",
        "corridor_ids": ["R14", "R04"],
        "color": "#dc2626",
    },
]

# 2026 US holidays inside the simulated window. Factor < 1 reduces demand.
HOLIDAYS_2026 = {
    "2026-05-25": ("Memorial Day", 0.78),
    "2026-06-19": ("Juneteenth", 0.90),
    "2026-07-03": ("Independence Day (observed)", 0.74),
    "2026-07-04": ("Independence Day", 0.74),
    "2026-09-07": ("Labor Day", 0.78),
    "2026-10-12": ("Columbus Day", 0.92),
    "2026-11-11": ("Veterans Day", 0.92),
    "2026-11-26": ("Thanksgiving", 0.70),
    "2026-11-27": ("Day after Thanksgiving", 0.86),
    "2026-12-24": ("Christmas Eve", 0.82),
    "2026-12-25": ("Christmas Day", 0.68),
}

HOLIDAY_DATES = {datetime.strptime(d, "%Y-%m-%d").date() for d in HOLIDAYS_2026}

# Default calibration used when the real dataset cannot be downloaded.
DEFAULT_CALIBRATION = {
    "source": "built-in defaults",
    "rows": 0,
    "date_range": None,
    "hourly_weekday": [
        0.12, 0.09, 0.08, 0.08, 0.10, 0.18, 0.38, 0.72, 0.95, 0.78, 0.62, 0.58,
        0.60, 0.62, 0.66, 0.78, 0.92, 1.00, 0.88, 0.68, 0.52, 0.40, 0.30, 0.20,
    ],
    "hourly_weekend": [
        0.18, 0.14, 0.11, 0.09, 0.09, 0.12, 0.18, 0.28, 0.42, 0.55, 0.66, 0.72,
        0.75, 0.74, 0.72, 0.70, 0.68, 0.66, 0.62, 0.55, 0.46, 0.38, 0.30, 0.24,
    ],
    "dow_profile": [1.00, 0.98, 0.97, 0.99, 1.00, 0.82, 0.72],
    "month_profile": [0.85, 0.85, 0.90, 0.95, 1.00, 1.02, 1.00, 0.98, 0.98, 0.97, 0.92, 0.88],
    "weather_share": {
        "Clear": 0.28, "Clouds": 0.31, "Mist": 0.12, "Haze": 0.03, "Fog": 0.02,
        "Drizzle": 0.04, "Rain": 0.12, "Snow": 0.06, "Thunderstorm": 0.02,
        "Smoke": 0.0, "Squall": 0.0,
    },
    "weather_volume_multiplier": {
        "Clear": 1.00, "Clouds": 1.00, "Mist": 0.98, "Haze": 0.98, "Fog": 0.95,
        "Drizzle": 0.96, "Rain": 0.94, "Snow": 0.85, "Thunderstorm": 0.90,
        "Smoke": 0.95, "Squall": 0.85,
    },
    "temp_by_month": {
        "1": {"mean": -3.0, "std": 5.0}, "2": {"mean": -1.0, "std": 5.0},
        "3": {"mean": 5.0, "std": 5.0}, "4": {"mean": 12.0, "std": 5.0},
        "5": {"mean": 18.0, "std": 4.5}, "6": {"mean": 23.0, "std": 4.0},
        "7": {"mean": 26.0, "std": 3.5}, "8": {"mean": 25.0, "std": 4.0},
        "9": {"mean": 20.0, "std": 4.5}, "10": {"mean": 13.0, "std": 5.0},
        "11": {"mean": 6.0, "std": 5.0}, "12": {"mean": 0.0, "std": 5.0},
    },
    "rain_prob_by_weather": {
        "Clear": 0.02, "Clouds": 0.08, "Mist": 0.10, "Haze": 0.02, "Fog": 0.05,
        "Drizzle": 0.90, "Rain": 0.95, "Snow": 0.0, "Thunderstorm": 0.95,
        "Smoke": 0.0, "Squall": 0.90,
    },
    "clouds_by_weather": {
        "Clear": 5.0, "Clouds": 75.0, "Mist": 80.0, "Haze": 35.0, "Fog": 90.0,
        "Drizzle": 85.0, "Rain": 90.0, "Snow": 95.0, "Thunderstorm": 95.0,
        "Smoke": 25.0, "Squall": 95.0,
    },
    "rain_intensity": {
        "Drizzle": 0.3, "Rain": 2.0, "Thunderstorm": 6.0, "Squall": 5.0,
    },
    "snow_intensity": {"Snow": 1.0},
    "holiday_factor": 0.82,
    "notes": "Built-in defaults. Run data.download_real to calibrate on real I-94 data.",
}
