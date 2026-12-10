from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy.orm import Session

from .db import ResourceState


class DigitalTwin:

    # ---------------------------------------------------------------
    # PATHS
    # ---------------------------------------------------------------

    ROOT = Path(__file__).resolve().parents[2]

    RAW = ROOT / "data" / "raw"

    AVAILABLE_FILE = (
        RAW / "KH03-Available-Overnight-only.csv"
    )

    OCCUPIED_FILE = (
        RAW / "KH03-Occupied-Overnight-only.csv"
    )

    SPECIALTY_FILE = (
        RAW / "KH03-Occupied-by-Spec-Overnight-only.csv"
    )

    # ---------------------------------------------------------------
    # SPECIALTY CODES
    # ---------------------------------------------------------------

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

    # ---------------------------------------------------------------
    # EVENTS
    # ---------------------------------------------------------------

    KNOWN_EVENTS = {
        "icu_admission",
        "icu_discharge",
        "patient_admitted",
        "patient_discharged",
        "medicine_used",
        "medicine_restock",
        "lab_order",
        "lab_completed",
        "staff_absence",
    }

    # ---------------------------------------------------------------
    # CONSTRUCTOR
    # ---------------------------------------------------------------

    def __init__(self):

        self.available = None
        self.occupied = None
        self.specialty_data = None

        self.latest_date = None

        self._load_hospital_data()

    # ---------------------------------------------------------------
    # NUMBER CLEANING
    # ---------------------------------------------------------------

    @staticmethod
    def _clean_number(series):

        return pd.to_numeric(
            series
            .astype(str)
            .str.replace(",", "", regex=False),
            errors="coerce",
        )

    # ---------------------------------------------------------------
    # LOAD HOSPITAL DATA
    # ---------------------------------------------------------------

    def _load_hospital_data(self):

        try:

            available = pd.read_csv(
                self.AVAILABLE_FILE
            )

            occupied = pd.read_csv(
                self.OCCUPIED_FILE
            )

            specialty = pd.read_csv(
                self.SPECIALTY_FILE
            )

        except Exception:

            self.available = pd.DataFrame()
            self.occupied = pd.DataFrame()
            self.specialty_data = pd.DataFrame()

            return

        # -----------------------------------------------------------
        # DATES
        # -----------------------------------------------------------

        for dataframe in (
            available,
            occupied,
            specialty,
        ):

            dataframe["date"] = pd.to_datetime(
                dataframe[
                    "Effective_Snapshot_Date"
                ],
                errors="coerce",
                format="mixed",
                dayfirst=True,
            )

        # -----------------------------------------------------------
        # NUMERIC VALUES
        # -----------------------------------------------------------

        available["Number_Of_Beds"] = (
            self._clean_number(
                available["Number_Of_Beds"]
            )
            .fillna(0)
        )

        occupied["Number_Of_Beds"] = (
            self._clean_number(
                occupied["Number_Of_Beds"]
            )
            .fillna(0)
        )

        specialty["Number_Of_Beds"] = (
            self._clean_number(
                specialty["Number_Of_Beds"]
            )
            .fillna(0)
        )

        # -----------------------------------------------------------
        # SPECIALTY NORMALIZATION
        # -----------------------------------------------------------

        specialty["Specialty"] = (
            specialty["Specialty"]
            .astype(str)
            .str.replace(
                r"\.0$",
                "",
                regex=True,
            )
        )

        specialty["specialty_num"] = pd.to_numeric(
            specialty["Specialty"],
            errors="coerce",
        )

        specialty = specialty[
            specialty["specialty_num"].between(
                100,
                499,
                inclusive="both",
            )
        ]

        # -----------------------------------------------------------
        # REMOVE INVALID ROWS
        # -----------------------------------------------------------

        available = available.dropna(
            subset=[
                "date",
                "Organisation_Code",
            ]
        )

        occupied = occupied.dropna(
            subset=[
                "date",
                "Organisation_Code",
            ]
        )

        specialty = specialty.dropna(
            subset=[
                "date",
                "Organisation_Code",
            ]
        )

        self.available = available
        self.occupied = occupied
        self.specialty_data = specialty

        # -----------------------------------------------------------
        # COMMON LATEST SNAPSHOT
        # -----------------------------------------------------------

        dates = [
            available["date"].max(),
            occupied["date"].max(),
            specialty["date"].max(),
        ]

        dates = [
            d for d in dates
            if pd.notna(d)
        ]

        if dates:
            self.latest_date = min(dates)

    # ---------------------------------------------------------------
    # NORMALIZE SPECIALTY INPUT
    # ---------------------------------------------------------------

    def _specialty_code(self, specialty):

        specialty = (
            str(specialty or "")
            .strip()
        )

        if not specialty:
            return ""

        # Exact code
        if specialty in self.SPECIALTIES:
            return specialty

        # Exact name
        for code, name in self.SPECIALTIES.items():

            if specialty.lower() == name.lower():
                return code

        # Partial name
        matches = [
            code
            for code, name
            in self.SPECIALTIES.items()
            if specialty.lower() in name.lower()
        ]

        return (
            matches[0]
            if matches
            else ""
        )

    # ---------------------------------------------------------------
    # GET HOSPITALS WITH SPECIALTY
    # ---------------------------------------------------------------

    def _specialty_hospitals(
        self,
        specialty,
    ):

        code = self._specialty_code(
            specialty
        )

        if not code:
            return None

        if (
            self.specialty_data is None
            or self.specialty_data.empty
        ):
            return set()

        # Use recent supplied observations,
        # not just one single date.
        recent_dates = sorted(
            self.specialty_data["date"]
            .dropna()
            .unique()
        )[-8:]

        recent = self.specialty_data[
            self.specialty_data["date"].isin(
                recent_dates
            )
        ]

        recent = recent[
            recent["Number_Of_Beds"] > 0
        ]

        matching = recent[
            recent["Specialty"].astype(str).eq(
                code
            )
        ]

        return set(
            matching[
                "Organisation_Code"
            ]
            .astype(str)
            .tolist()
        )

    # ---------------------------------------------------------------
    # SPECIALTY SNAPSHOT
    # ---------------------------------------------------------------

    def _specialty_snapshot(
        self,
        specialty,
    ):

        hospital_codes = (
            self._specialty_hospitals(
                specialty
            )
        )

        if hospital_codes is None:
            return None

        if not hospital_codes:
            return {
                "value": 0,
                "capacity": 0,
                "utilization": 0,
                "available": False,
                "specialty": specialty,
                "hospital_count": 0,
            }

        available = self.available[
            self.available["date"].eq(
                self.latest_date
            )
            & self.available[
                "Organisation_Code"
            ]
            .astype(str)
            .isin(hospital_codes)
        ]

        occupied = self.occupied[
            self.occupied["date"].eq(
                self.latest_date
            )
            & self.occupied[
                "Organisation_Code"
            ]
            .astype(str)
            .isin(hospital_codes)
        ]

        available_beds = float(
            available["Number_Of_Beds"]
            .sum()
        )

        occupied_beds = float(
            occupied["Number_Of_Beds"]
            .sum()
        )

        utilization = (
            occupied_beds
            / available_beds
            * 100
            if available_beds > 0
            else 0
        )

        return {
            "value": round(
                occupied_beds,
                1,
            ),
            "capacity": round(
                available_beds,
                1,
            ),
            "utilization": round(
                utilization,
                2,
            ),
            "available": bool(
                available_beds
            ),
            "specialty": specialty,
            "hospital_count": len(
                hospital_codes
            ),
        }

    # ---------------------------------------------------------------
    # DIGITAL TWIN SNAPSHOT
    # ---------------------------------------------------------------

    def snapshot(
        self,
        db: Session,
        specialty: str = "",
    ):

        # -----------------------------------------------------------
        # Start with operational ResourceState
        # -----------------------------------------------------------

        rows = (
            db.query(ResourceState)
            .order_by(
                ResourceState.id
            )
            .all()
        )

        result = {
            row.resource: {
                "value": row.value,
                "capacity": row.capacity,
                "utilization": round(
                    (
                        row.value
                        / row.capacity
                        * 100
                    )
                    if row.capacity
                    else 0,
                    2,
                ),
                "available": bool(
                    row.capacity
                ),
            }
            for row in rows
        }

        # -----------------------------------------------------------
        # SPECIALTY-SPECIFIC BED VIEW
        # -----------------------------------------------------------

        specialty = (
            str(specialty or "")
            .strip()
        )

        if specialty:

            specialty_beds = (
                self._specialty_snapshot(
                    specialty
                )
            )

            if specialty_beds is not None:

                # Replace generic beds with
                # capacity for hospitals
                # serving the selected specialty.
                result["beds"] = (
                    specialty_beds
                )

                result["beds"][
                    "label"
                ] = (
                    "Bed capacity for "
                    "selected specialty hospitals"
                )

                result["beds"][
                    "latest_snapshot"
                ] = (
                    self.latest_date.strftime(
                        "%Y-%m-%d"
                    )
                    if self.latest_date
                    else None
                )

        return result

    # ---------------------------------------------------------------
    # APPLY EVENT
    # ---------------------------------------------------------------

    def apply_event(
        self,
        db: Session,
        event_type: str,
        payload: dict,
    ):

        if event_type not in self.KNOWN_EVENTS:

            raise ValueError(
                f"Unknown event_type "
                f"'{event_type}'. "
                f"Expected one of: "
                f"{sorted(self.KNOWN_EVENTS)}"
            )

        state = {
            row.resource: row
            for row in
            db.query(ResourceState).all()
        }

        # -----------------------------------------------------------
        # ICU
        # -----------------------------------------------------------

        if (
            event_type == "icu_admission"
            and state["icu"].capacity
        ):

            state["icu"].value = min(
                state["icu"].capacity,
                state["icu"].value + 1,
            )

        elif event_type == "icu_discharge":

            state["icu"].value = max(
                0,
                state["icu"].value - 1,
            )

        # -----------------------------------------------------------
        # PATIENTS
        # -----------------------------------------------------------

        elif (
            event_type == "patient_admitted"
            and state["patients"].capacity
        ):

            state["patients"].value = min(
                state["patients"].capacity,
                state["patients"].value + 1,
            )

        elif event_type == "patient_discharged":

            state["patients"].value = max(
                0,
                state["patients"].value - 1,
            )

        # -----------------------------------------------------------
        # MEDICINE
        # -----------------------------------------------------------

        elif (
            event_type == "medicine_used"
            and state["medicine_stock"].capacity
        ):

            quantity = float(
                payload.get(
                    "quantity",
                    1,
                )
            )

            state[
                "medicine_stock"
            ].value = max(
                0,
                state[
                    "medicine_stock"
                ].value - quantity,
            )

        elif (
            event_type == "medicine_restock"
            and state["medicine_stock"].capacity
        ):

            quantity = float(
                payload.get(
                    "quantity",
                    100,
                )
            )

            state[
                "medicine_stock"
            ].value = min(
                state[
                    "medicine_stock"
                ].capacity,
                state[
                    "medicine_stock"
                ].value + quantity,
            )

        # -----------------------------------------------------------
        # LAB
        # -----------------------------------------------------------

        elif (
            event_type == "lab_order"
            and state["lab_queue"].capacity
        ):

            state[
                "lab_queue"
            ].value = min(
                state[
                    "lab_queue"
                ].capacity,
                state[
                    "lab_queue"
                ].value + 1,
            )

        elif event_type == "lab_completed":

            state[
                "lab_queue"
            ].value = max(
                0,
                state[
                    "lab_queue"
                ].value - 1,
            )

        # -----------------------------------------------------------
        # STAFF
        # -----------------------------------------------------------

        elif (
            event_type == "staff_absence"
            and state["staff_available"].capacity
        ):

            count = float(
                payload.get(
                    "count",
                    1,
                )
            )

            state[
                "staff_available"
            ].value = max(
                0,
                state[
                    "staff_available"
                ].value - count,
            )

        # -----------------------------------------------------------
        # UPDATE TIMESTAMP
        # -----------------------------------------------------------

        for row in state.values():

            row.updated_at = (
                datetime.utcnow()
            )

        db.commit()

        return self.snapshot(db)