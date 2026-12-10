from __future__ import annotations

import json
import math
import os
import re

from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
)

from pathlib import Path
from typing import Any

import httpx
import joblib
import numpy as np
import pandas as pd


# -------------------------------------------------------------------
# PATHS
# -------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data" / "raw"

PROCESSED = ROOT / "data" / "processed"

MODEL_DIR = ROOT / "models"

CACHE_FILE = (
    PROCESSED / "ods_hospital_cache.json"
)


# -------------------------------------------------------------------
# SPECIALTY CODES
# -------------------------------------------------------------------

SPECIALTIES = {
    "100": "General Surgery",
    "101": "Urology",
    "110": "Trauma & Orthopaedics",
    "120": "Ear, Nose & Throat",
    "130": "Ophthalmology",
    "150": "Neurosurgery",
    "160": "Plastic Surgery",
    "170": "Cardiothoracic Surgery",
    "171": "Paediatric Surgery",
    "180": "Emergency Medicine",
    "192": "Intensive Care Medicine",
    "300": "General Medicine",
    "301": "Gastroenterology",
    "302": "Endocrinology & Diabetes",
    "303": "Clinical Haematology",
    "314": "Rehabilitation Medicine",
    "320": "Cardiology",
    "321": "Paediatric Cardiology",
    "326": "Acute Internal Medicine",
    "330": "Dermatology",
    "340": "Respiratory Medicine",
    "350": "Infectious Diseases",
    "361": "Renal Medicine",
    "370": "Medical Oncology",
    "400": "Neurology",
    "401": "Clinical Neurophysiology",
    "410": "Rheumatology",
    "420": "Paediatrics",
    "430": "Geriatric Medicine",
    "500": "Obstetrics & Gynaecology",
    "502": "Gynaecology",
}


# -------------------------------------------------------------------
# POSTCODE
# -------------------------------------------------------------------

POSTCODE_RE = re.compile(
    r"[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}",
    re.I,
)


# -------------------------------------------------------------------
# HELPERS
# -------------------------------------------------------------------

def _clean_num(series):

    return pd.to_numeric(
        series
        .astype(str)
        .str.replace(
            ",",
            "",
            regex=False,
        ),
        errors="coerce",
    )


# -------------------------------------------------------------------
# LOAD RAW DATA
# -------------------------------------------------------------------

def _load_raw():

    available = pd.read_csv(
        RAW / "KH03-Available-Overnight-only.csv"
    )

    occupied = pd.read_csv(
        RAW / "KH03-Occupied-Overnight-only.csv"
    )

    specs = pd.read_csv(
        RAW / "KH03-Occupied-by-Spec-Overnight-only.csv"
    )

    for dataframe in (
        available,
        occupied,
        specs,
    ):

        dataframe["date"] = pd.to_datetime(
            dataframe[
                "Effective_Snapshot_Date"
            ],
            errors="coerce",
            format="mixed",
            dayfirst=True,
        )

    available["Number_Of_Beds"] = (
        _clean_num(
            available["Number_Of_Beds"]
        )
        .fillna(0)
    )

    occupied["Number_Of_Beds"] = (
        _clean_num(
            occupied["Number_Of_Beds"]
        )
        .fillna(0)
    )

    specs["Number_Of_Beds"] = (
        _clean_num(
            specs["Number_Of_Beds"]
        )
        .fillna(0)
    )

    specs["Specialty"] = (
        specs["Specialty"]
        .astype(str)
        .str.replace(
            r"\.0$",
            "",
            regex=True,
        )
    )

    specs["specialty_num"] = pd.to_numeric(
        specs["Specialty"],
        errors="coerce",
    )

    specs = specs[
        specs["specialty_num"].between(
            100,
            499,
            inclusive="both",
        )
    ]

    return (
        available,
        occupied,
        specs,
    )


# -------------------------------------------------------------------
# ODS CACHE
# -------------------------------------------------------------------

def _load_ods_cache():

    if CACHE_FILE.exists():

        try:
            return json.loads(
                CACHE_FILE.read_text()
            )

        except Exception:
            pass

    return {}


def _save_ods_cache(cache):

    try:

        PROCESSED.mkdir(
            parents=True,
            exist_ok=True,
        )

        CACHE_FILE.write_text(
            json.dumps(
                cache,
                indent=2,
            )
        )

    except Exception:
        pass


# -------------------------------------------------------------------
# ODS HELPERS
# -------------------------------------------------------------------

def _walk_find(
    obj: Any,
    keys: set[str],
):

    if isinstance(obj, dict):

        for key, value in obj.items():

            normalized = (
                key.lower()
                .replace("_", "")
            )

            if (
                normalized in keys
                and isinstance(
                    value,
                    (
                        str,
                        int,
                        float,
                    ),
                )
            ):

                return value

            found = _walk_find(
                value,
                keys,
            )

            if found not in (
                None,
                "",
            ):
                return found

    elif isinstance(obj, list):

        for value in obj:

            found = _walk_find(
                value,
                keys,
            )

            if found not in (
                None,
                "",
            ):
                return found

    return None


def _extract_postcode(obj):

    value = _walk_find(
        obj,
        {
            "postcode",
            "postalcode",
            "post_code",
        },
    )

    if value:

        match = POSTCODE_RE.search(
            str(value)
        )

        if match:
            return match.group(0).upper()

    return None


def _extract_name(
    obj,
    fallback,
):

    value = _walk_find(
        obj,
        {
            "name",
            "organisationname",
            "organizationname",
        },
    )

    return (
        str(value).strip()
        if value
        else
        f"NHS Multispecialty Hospital ({fallback})"
    )


def _ods_details(
    code: str,
    cache: dict,
):

    code = str(code).upper()

    if code in cache:
        return cache[code]

    result = {
        "name":
            f"NHS Multispecialty Hospital ({code})",

        "postcode":
            None,

        "latitude":
            None,

        "longitude":
            None,

        "source":
            "NHS ODS enrichment optional",
    }

    if (
        os.getenv(
            "ENABLE_ODS_LOOKUP",
            "1",
        )
        != "1"
    ):

        cache[code] = result

        return result

    url = (
        "https://directory.spineservices.nhs.uk/"
        f"ORD/2-0-0/organisations/{code}"
        "?_format=json"
    )

    try:

        with httpx.Client(
            timeout=1.5,
            follow_redirects=True,
        ) as client:

            response = client.get(url)

            response.raise_for_status()

            data = response.json()

        result["name"] = _extract_name(
            data,
            code,
        )

        result["postcode"] = (
            _extract_postcode(data)
        )

        latitude = _walk_find(
            data,
            {"latitude"},
        )

        longitude = _walk_find(
            data,
            {
                "longitude",
                "long",
            },
        )

        result["latitude"] = (
            float(latitude)
            if latitude is not None
            else None
        )

        result["longitude"] = (
            float(longitude)
            if longitude is not None
            else None
        )

    except Exception:

        result["source"] = (
            "NHS ODS enrichment unavailable; "
            "organisation code retained"
        )

    cache[code] = result

    return result


# -------------------------------------------------------------------
# POSTCODE GEOLOCATION
# -------------------------------------------------------------------

def _geocode_postcode(postcode: str):

    if not postcode:
        return None

    try:

        with httpx.Client(
            timeout=1.5
        ) as client:

            response = client.get(
                "https://api.postcodes.io/postcodes/"
                f"{postcode.replace(' ', '')}"
            )

            if response.status_code != 200:
                return None

            data = (
                response
                .json()
                .get("result")
                or {}
            )

            return {
                "latitude":
                    data.get("latitude"),

                "longitude":
                    data.get("longitude"),

                "postcode":
                    data.get("postcode"),
            }

    except Exception:
        return None


# -------------------------------------------------------------------
# DISTANCE
# -------------------------------------------------------------------

def _haversine_km(
    lat1,
    lon1,
    lat2,
    lon2,
):

    if None in (
        lat1,
        lon1,
        lat2,
        lon2,
    ):
        return None

    radius = 6371.0

    p1 = math.radians(
        float(lat1)
    )

    p2 = math.radians(
        float(lat2)
    )

    dp = math.radians(
        float(lat2) - float(lat1)
    )

    dl = math.radians(
        float(lon2) - float(lon1)
    )

    a = (
        math.sin(dp / 2) ** 2
        +
        math.cos(p1)
        * math.cos(p2)
        * math.sin(dl / 2) ** 2
    )

    return (
        radius
        * 2
        * math.atan2(
            math.sqrt(a),
            math.sqrt(1 - a),
        )
    )


# -------------------------------------------------------------------
# HOSPITAL RECOMMENDER
# -------------------------------------------------------------------

class HospitalRecommender:

    def __init__(self):

        self.cache = (
            _load_ods_cache()
        )

        self._refresh()

    # ---------------------------------------------------------------
    # REFRESH DATA
    # ---------------------------------------------------------------

    def _refresh(self):

        (
            self.available,
            self.occupied,
            self.specs,
        ) = _load_raw()

        self.available = (
            self.available
            .dropna(
                subset=[
                    "date",
                    "Organisation_Code",
                ]
            )
        )

        self.occupied = (
            self.occupied
            .dropna(
                subset=[
                    "date",
                    "Organisation_Code",
                ]
            )
        )

        self.specs = (
            self.specs
            .dropna(
                subset=[
                    "date",
                    "Organisation_Code",
                ]
            )
        )

        self.latest_date = min(
            self.available["date"].max(),
            self.occupied["date"].max(),
            self.specs["date"].max(),
        )

        # -----------------------------------------------------------
        # OVERALL HOSPITAL CAPACITY
        # -----------------------------------------------------------

        available = (
            self.available[
                self.available.date.eq(
                    self.latest_date
                )
            ]
            .groupby(
                "Organisation_Code"
            )["Number_Of_Beds"]
            .sum()
        )

        occupied = (
            self.occupied[
                self.occupied.date.eq(
                    self.latest_date
                )
            ]
            .groupby(
                "Organisation_Code"
            )["Number_Of_Beds"]
            .sum()
        )

        base = pd.concat(
            [
                available.rename(
                    "available_beds"
                ),
                occupied.rename(
                    "occupied_beds"
                ),
            ],
            axis=1,
        ).fillna(0)

        base = (
            base
            .reset_index()
        )

        base[
            "available_to_patient"
        ] = (
            base["available_beds"]
            - base["occupied_beds"]
        ).clip(
            lower=0
        )

        base["occupancy_rate"] = np.where(
            base["available_beds"] > 0,
            base["occupied_beds"]
            / base["available_beds"],
            1.0,
        )

        # -----------------------------------------------------------
        # MULTISPECIALTY FILTER
        # -----------------------------------------------------------

        latest_specialties = (
            self.specs[
                self.specs.date.eq(
                    self.latest_date
                )
                &
                (
                    self.specs[
                        "Number_Of_Beds"
                    ] > 0
                )
            ]
        )

        latest_specialties = (
            latest_specialties[
                latest_specialties[
                    "specialty_num"
                ].between(
                    100,
                    499,
                    inclusive="both",
                )
            ]
        )

        specialty_count = (
            latest_specialties
            .groupby(
                "Organisation_Code"
            )["Specialty"]
            .nunique()
            .rename(
                "active_specialties"
            )
        )

        base = base.merge(
            specialty_count,
            on="Organisation_Code",
            how="left",
        )

        base["active_specialties"] = (
            base["active_specialties"]
            .fillna(0)
        )

        # Keep your project-specific
        # multispecialty criterion.
        self.base = base[
            base["active_specialties"] >= 5
        ].copy()

        self.base[
            "is_multispecialty"
        ] = True

        # -----------------------------------------------------------
        # SPECIALTY COVERAGE
        # -----------------------------------------------------------

        recent_dates = sorted(
            self.specs[
                "date"
            ]
            .dropna()
            .unique()
        )[-8:]

        recent = self.specs[
            self.specs["date"].isin(
                recent_dates
            )
            &
            (
                self.specs[
                    "Number_Of_Beds"
                ] > 0
            )
        ]

        self.coverage = (
            recent
            .groupby(
                "Organisation_Code"
            )["Specialty"]
            .agg(
                lambda values:
                set(
                    values
                    .astype(str)
                )
            )
            .to_dict()
        )

        # -----------------------------------------------------------
        # SPECIALTY OCCUPIED-BED ACTIVITY
        # -----------------------------------------------------------

        latest_specialty_rows = (
            self.specs[
                self.specs.date.eq(
                    self.latest_date
                )
                &
                (
                    self.specs[
                        "Number_Of_Beds"
                    ] > 0
                )
            ]
        )

        self.specialty_activity = (
            latest_specialty_rows
            .groupby(
                [
                    "Organisation_Code",
                    "Specialty",
                ]
            )["Number_Of_Beds"]
            .sum()
            .to_dict()
        )

        # -----------------------------------------------------------
        # HISTORICAL OCCUPANCY
        # -----------------------------------------------------------

        history = self.available.merge(
            self.occupied,
            on=[
                "Organisation_Code",
                "date",
            ],
            suffixes=(
                "_a",
                "_o",
            ),
        )

        history[
            "available_beds"
        ] = history[
            "Number_Of_Beds_a"
        ]

        history[
            "occupied_beds"
        ] = history[
            "Number_Of_Beds_o"
        ]

        history[
            "occupancy_rate"
        ] = np.where(
            history[
                "available_beds"
            ] > 0,
            history[
                "occupied_beds"
            ]
            /
            history[
                "available_beds"
            ],
            np.nan,
        )

        self.history = (
            history
            .dropna(
                subset=[
                    "occupancy_rate"
                ]
            )
            .sort_values(
                [
                    "Organisation_Code",
                    "date",
                ]
            )
        )

        # -----------------------------------------------------------
        # ML MODEL
        # -----------------------------------------------------------

        self.model = None

        self.code_map = {}

        model_path = (
            MODEL_DIR
            / "hospital_occupancy.joblib"
        )

        map_path = (
            PROCESSED
            / "hospital_org_codes.json"
        )

        if (
            model_path.exists()
            and map_path.exists()
        ):

            try:

                self.model = (
                    joblib.load(
                        model_path
                    )
                )

                self.code_map = {
                    str(key):
                        float(value)
                    for key, value
                    in json.loads(
                        map_path.read_text()
                    ).items()
                }

            except Exception:

                self.model = None

    # ---------------------------------------------------------------
    # SPECIALTY LIST
    # ---------------------------------------------------------------

    def specialties(self):

        return [
            {
                "code": code,
                "name": name,
            }
            for code, name
            in SPECIALTIES.items()
        ]

    # ---------------------------------------------------------------
    # NORMALIZE SPECIALTY
    # ---------------------------------------------------------------

    def _specialty_code(
        self,
        specialty,
    ):

        specialty = (
            str(specialty or "")
            .strip()
        )

        if not specialty:
            return ""

        # Code
        if specialty in SPECIALTIES:
            return specialty

        # Exact name
        for code, name in SPECIALTIES.items():

            if (
                specialty.lower()
                == name.lower()
            ):
                return code

        # Partial name
        matches = [
            code
            for code, name
            in SPECIALTIES.items()
            if specialty.lower()
            in name.lower()
        ]

        return (
            matches[0]
            if matches
            else ""
        )

    # ---------------------------------------------------------------
    # PREDICTION
    # ---------------------------------------------------------------

    def _predict(
        self,
        code,
        current,
    ):

        if (
            self.model is None
            or code not in self.code_map
        ):

            return float(
                np.clip(
                    current,
                    0,
                    1,
                )
            )

        history = (
            self.history[
                self.history[
                    "Organisation_Code"
                ]
                .astype(str)
                .eq(code)
            ]
            .sort_values("date")
        )

        if len(history) < 5:

            return float(
                np.clip(
                    current,
                    0,
                    1,
                )
            )

        rates = (
            history[
                "occupancy_rate"
            ]
            .tail(4)
            .to_numpy(
                dtype=float
            )
        )

        if len(rates) < 4:

            return float(
                np.clip(
                    current,
                    0,
                    1,
                )
            )

        latest = history.iloc[-1]

        features = pd.DataFrame(
            [
                {
                    "lag_1":
                        rates[-1],

                    "lag_2":
                        rates[-2],

                    "lag_4":
                        rates[-4],

                    "rolling_4":
                        float(
                            np.mean(rates)
                        ),

                    "available_beds":
                        float(
                            latest[
                                "available_beds"
                            ]
                        ),

                    "quarter":
                        int(
                            pd.Timestamp(
                                latest["date"]
                            ).quarter
                        ),

                    "org_code_id":
                        self.code_map[
                            code
                        ],
                }
            ]
        )

        return float(
            np.clip(
                self.model.predict(
                    features
                )[0],
                0,
                1,
            )
        )

    # ---------------------------------------------------------------
    # SCORE
    # ---------------------------------------------------------------

    def _score(
        self,
        availability_rate,
        predicted_rate,
        distance,
        specialty_match,
        specialty_activity,
        preferred_full=False,
    ):

        capacity_score = (
            1
            - min(
                max(
                    predicted_rate,
                    0,
                ),
                1,
            )
        )

        current_score = min(
            max(
                availability_rate,
                0,
            ),
            1,
        )

        distance_score = (
            0.5
            if distance is None
            else math.exp(
                -distance / 10
            )
        )

        # Specialty activity is normalized
        # before entering the score.
        activity_score = min(
            max(
                specialty_activity,
                0,
            ),
            1,
        )

        preferred_bonus = (
            0.05
            if preferred_full
            else 0
        )

        score = 100 * (
            0.35 * current_score
            +
            0.25 * capacity_score
            +
            0.20 * specialty_match
            +
            0.10 * activity_score
            +
            0.10 * distance_score
            +
            preferred_bonus
        )

        return round(
            min(
                score,
                100,
            ),
            1,
        )

    # ---------------------------------------------------------------
    # RECOMMEND
    # ---------------------------------------------------------------

    def recommend(
        self,
        specialty: str = "",
        postcode: str = "",
        preferred_hospital: str = "",
        limit: int = 5,
    ):

        requested_code = (
            self._specialty_code(
                specialty
            )
        )

        # -----------------------------------------------------------
        # POSTCODE
        # -----------------------------------------------------------

        user_geo = None

        if (
            postcode
            and os.getenv(
                "ENABLE_ODS_LOOKUP",
                "1",
            ) == "1"
        ):

            user_geo = (
                _geocode_postcode(
                    postcode
                    .strip()
                    .upper()
                )
            )

        # -----------------------------------------------------------
        # CANDIDATES
        # -----------------------------------------------------------

        dataframe = (
            self.base.copy()
        )

        if requested_code:

            eligible_codes = [
                str(code)
                for code, coverage
                in self.coverage.items()
                if requested_code
                in coverage
            ]

            dataframe = dataframe[
                dataframe[
                    "Organisation_Code"
                ]
                .astype(str)
                .isin(
                    eligible_codes
                )
            ]

        if dataframe.empty:

            return {
                "requested_specialty":
                    specialty,

                "requested_postcode":
                    postcode,

                "latest_snapshot":
                    self.latest_date.strftime(
                        "%Y-%m-%d"
                    ),

                "preferred_hospital_full":
                    False,

                "recommendations":
                    [],

                "message":
                    (
                        "No eligible "
                        "multispecialty hospital "
                        "in the supplied public "
                        "dataset matches that "
                        "specialty."
                    ),
            }

        # -----------------------------------------------------------
        # SPECIALTY ACTIVITY
        # -----------------------------------------------------------

        specialty_values = []

        for _, row in dataframe.iterrows():

            code = str(
                row[
                    "Organisation_Code"
                ]
            )

            if requested_code:

                value = float(
                    self.specialty_activity.get(
                        (
                            code,
                            requested_code,
                        ),
                        0,
                    )
                )

            else:

                value = 0.0

            specialty_values.append(
                value
            )

        dataframe[
            "specialty_occupied_beds"
        ] = specialty_values

        # Normalize specialty activity.
        max_activity = max(
            specialty_values
        ) if specialty_values else 0

        if max_activity > 0:

            dataframe[
                "specialty_activity_rate"
            ] = (
                dataframe[
                    "specialty_occupied_beds"
                ]
                / max_activity
            )

        else:

            dataframe[
                "specialty_activity_rate"
            ] = 0.0

        # -----------------------------------------------------------
        # KEEP MORE CANDIDATES
        # -----------------------------------------------------------

        dataframe = dataframe.sort_values(
            [
                "available_to_patient",
                "specialty_occupied_beds",
                "occupancy_rate",
            ],
            ascending=[
                False,
                False,
                True,
            ],
        ).head(20)

        # -----------------------------------------------------------
        # ODS DETAILS
        # -----------------------------------------------------------

        details = {}

        with ThreadPoolExecutor(
            max_workers=8
        ) as pool:

            futures = {
                pool.submit(
                    _ods_details,
                    code,
                    self.cache,
                ):
                    str(code)

                for code
                in dataframe[
                    "Organisation_Code"
                ]
            }

            for future in as_completed(
                futures
            ):

                code = futures[
                    future
                ]

                try:

                    details[
                        code
                    ] = future.result()

                except Exception:

                    details[
                        code
                    ] = {
                        "name":
                            f"NHS Multispecialty Hospital ({code})",

                        "postcode":
                            None,

                        "latitude":
                            None,

                        "longitude":
                            None,

                        "source":
                            "NHS ODS enrichment unavailable",
                    }

        _save_ods_cache(
            self.cache
        )

        # -----------------------------------------------------------
        # PREFERRED HOSPITAL
        # -----------------------------------------------------------

        preferred = (
            preferred_hospital
            .strip()
            .lower()
        )

        preferred_row = None

        if preferred:

            for code, info in details.items():

                if (
                    preferred
                    == code.lower()
                    or
                    preferred
                    in info.get(
                        "name",
                        "",
                    ).lower()
                ):

                    preferred_row = code

                    break

        # -----------------------------------------------------------
        # BUILD OUTPUT
        # -----------------------------------------------------------

        output = []

        for _, row in dataframe.iterrows():

            code = str(
                row[
                    "Organisation_Code"
                ]
            )

            info = details.get(
                code,
                {
                    "name":
                        f"NHS Multispecialty Hospital ({code})",

                    "postcode":
                        None,
                },
            )

            # -------------------------------------------------------
            # DISTANCE
            # -------------------------------------------------------

            distance = _haversine_km(
                (
                    user_geo.get(
                        "latitude"
                    )
                    if user_geo
                    else None
                ),
                (
                    user_geo.get(
                        "longitude"
                    )
                    if user_geo
                    else None
                ),
                info.get(
                    "latitude"
                ),
                info.get(
                    "longitude"
                ),
            )

            # -------------------------------------------------------
            # FALLBACK POSTCODE DISTANCE
            # -------------------------------------------------------

            if (
                distance is None
                and user_geo
                and info.get(
                    "postcode"
                )
                and
                os.getenv(
                    "ENABLE_ODS_LOOKUP",
                    "1",
                ) == "1"
            ):

                geo = _geocode_postcode(
                    info[
                        "postcode"
                    ]
                )

                if geo:

                    distance = (
                        _haversine_km(
                            user_geo[
                                "latitude"
                            ],
                            user_geo[
                                "longitude"
                            ],
                            geo[
                                "latitude"
                            ],
                            geo[
                                "longitude"
                            ],
                        )
                    )

                    info[
                        "latitude"
                    ] = geo[
                        "latitude"
                    ]

                    info[
                        "longitude"
                    ] = geo[
                        "longitude"
                    ]

            # -------------------------------------------------------
            # CURRENT OCCUPANCY
            # -------------------------------------------------------

            current = float(
                np.clip(
                    row[
                        "occupancy_rate"
                    ],
                    0,
                    1,
                )
            )

            # -------------------------------------------------------
            # PREDICTED OCCUPANCY
            # -------------------------------------------------------

            predicted = self._predict(
                code,
                current,
            )

            # -------------------------------------------------------
            # AVAILABILITY
            # -------------------------------------------------------

            available_beds = float(
                row[
                    "available_to_patient"
                ]
            )

            # -------------------------------------------------------
            # SPECIALTY
            # -------------------------------------------------------

            specialty_match = (
                1.0
                if (
                    not requested_code
                    or
                    requested_code
                    in self.coverage.get(
                        code,
                        set(),
                    )
                )
                else 0.0
            )

            specialty_activity = float(
                row[
                    "specialty_activity_rate"
                ]
            )

            # -------------------------------------------------------
            # PREFERRED
            # -------------------------------------------------------

            is_preferred = (
                preferred_row
                == code
            )

            full = (
                available_beds <= 0
            )

            # -------------------------------------------------------
            # SCORE
            # -------------------------------------------------------

            score = self._score(
                availability_rate=(
                    1 - current
                ),
                predicted_rate=predicted,
                distance=distance,
                specialty_match=(
                    specialty_match
                ),
                specialty_activity=(
                    specialty_activity
                ),
                preferred_full=(
                    is_preferred
                    and full
                ),
            )

            # -------------------------------------------------------
            # RESULT
            # -------------------------------------------------------

            output.append(
                {
                    "organisation_code":
                        code,

                    "hospital_name":
                        info.get(
                            "name",
                            f"NHS Multispecialty Hospital ({code})",
                        ),

                    "postcode":
                        info.get(
                            "postcode"
                        ),

                    "distance_km":
                        (
                            round(
                                distance,
                                1,
                            )
                            if distance
                            is not None
                            else None
                        ),

                    "multispecialty":
                        True,

                    "active_specialties":
                        int(
                            row[
                                "active_specialties"
                            ]
                        ),

                    "available_beds":
                        round(
                            available_beds,
                            1,
                        ),

                    "occupied_beds":
                        round(
                            float(
                                row[
                                    "occupied_beds"
                                ]
                            ),
                            1,
                        ),

                    "bed_capacity":
                        round(
                            float(
                                row[
                                    "available_beds"
                                ]
                            ),
                            1,
                        ),

                    "occupancy_rate":
                        round(
                            current * 100,
                            1,
                        ),

                    "predicted_occupancy_rate":
                        round(
                            predicted * 100,
                            1,
                        ),

                    "specialty":
                        SPECIALTIES.get(
                            requested_code,
                            "Any multispecialty care",
                        ),

                    "specialty_code":
                        requested_code,

                    "specialty_match":
                        bool(
                            specialty_match
                        ),

                    "specialty_occupied_beds":
                        round(
                            float(
                                row[
                                    "specialty_occupied_beds"
                                ]
                            ),
                            1,
                        ),

                    "specialty_activity_rate":
                        round(
                            specialty_activity
                            * 100,
                            1,
                        ),

                    "status":
                        (
                            "AVAILABLE"
                            if available_beds > 0
                            else "FULL"
                        ),

                    "recommendation_score":
                        score,

                    "preferred":
                        is_preferred,

                    "recommendation_reasons":
                        [
                            (
                                f"{SPECIALTIES.get(requested_code, specialty)} "
                                "activity reported"
                            )
                            if requested_code
                            else
                            "Multispecialty hospital",

                            (
                                f"{round(available_beds, 1)} "
                                "beds currently available"
                            )
                            if available_beds > 0
                            else
                            "No beds currently available",

                            (
                                f"Predicted occupancy "
                                f"{round(predicted * 100, 1)}%"
                            ),

                            (
                                f"{round(float(row['specialty_occupied_beds']), 1)} "
                                f"{SPECIALTIES.get(requested_code, 'specialty')} "
                                "beds reported occupied"
                            )
                            if requested_code
                            and float(
                                row[
                                    "specialty_occupied_beds"
                                ]
                            ) > 0
                            else None,
                        ],

                    "data_source":
                        (
                            "NHS England KH03; "
                            "NHS ODS organisation "
                            "enrichment when available"
                        ),
                }
            )

        # -----------------------------------------------------------
        # REMOVE EMPTY REASONS
        # -----------------------------------------------------------

        for hospital in output:

            hospital[
                "recommendation_reasons"
            ] = [
                reason
                for reason
                in hospital[
                    "recommendation_reasons"
                ]
                if reason
            ]

        # -----------------------------------------------------------
        # SORT
        # -----------------------------------------------------------

        output.sort(
            key=lambda item: (
                -item[
                    "recommendation_score"
                ],
                (
                    item[
                        "distance_km"
                    ]
                    if item[
                        "distance_km"
                    ]
                    is not None
                    else 9999
                ),
            )
        )

        # -----------------------------------------------------------
        # PREFERRED FULL
        # -----------------------------------------------------------

        preferred_full = any(
            item["preferred"]
            and item["status"] == "FULL"
            for item in output
        )

        # -----------------------------------------------------------
        # PREFERRED FULL → ALTERNATIVES
        # -----------------------------------------------------------

        if preferred_full:

            alternatives = [
                item
                for item in output
                if (
                    not item["preferred"]
                    and
                    item["status"]
                    == "AVAILABLE"
                )
            ]

            output = (
                alternatives[:limit]
                +
                [
                    item
                    for item in output
                    if item["preferred"]
                ][:1]
            )

        else:

            output = output[
                :limit
            ]

        # -----------------------------------------------------------
        # FINAL RESPONSE
        # -----------------------------------------------------------

        specialty_name = (
            SPECIALTIES.get(
                requested_code,
                specialty
                or "Any",
            )
        )

        if requested_code:

            message = (
                f"Hospitals reporting "
                f"{specialty_name} activity "
                f"were filtered first. They "
                f"were then ranked using current "
                f"bed availability, predicted "
                f"occupancy, specialty activity "
                f"and distance where public "
                f"postcode data was available."
            )

        else:

            message = (
                "Hospitals are ranked using "
                "current bed availability, "
                "predicted occupancy, "
                "specialty activity and "
                "distance where public "
                "postcode data was available."
            )

        if preferred_full:

            message = (
                "The preferred hospital is "
                "currently full. "
                +
                message
            )

        return {
            "requested_specialty":
                specialty_name,

            "requested_specialty_code":
                requested_code,

            "requested_postcode":
                postcode or None,

            "latest_snapshot":
                self.latest_date.strftime(
                    "%Y-%m-%d"
                ),

            "preferred_hospital_full":
                preferred_full,

            "recommendations":
                output,

            "message":
                message,
        }