from datetime import datetime
from pathlib import Path
from sqlalchemy import create_engine, String, Integer, Float, DateTime, Boolean, Text
from sqlalchemy.orm import DeclarativeBase, sessionmaker, Mapped, mapped_column
from .config import DATABASE_URL

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

class Base(DeclarativeBase):
    pass

class Patient(Base):
    __tablename__ = "patients"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    department: Mapped[str] = mapped_column(String(80))
    acuity: Mapped[int] = mapped_column(Integer, default=2)
    admitted_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

class Bed(Base):
    __tablename__ = "beds"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ward: Mapped[str] = mapped_column(String(80))
    occupied: Mapped[bool] = mapped_column(Boolean, default=False)
    patient_id: Mapped[int | None] = mapped_column(Integer, nullable=True)

class ResourceState(Base):
    __tablename__ = "resource_state"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    resource: Mapped[str] = mapped_column(String(80), unique=True)
    value: Mapped[float] = mapped_column(Float, default=0)
    capacity: Mapped[float] = mapped_column(Float, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(120))
    action: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    details: Mapped[str] = mapped_column(Text, default="")


def _latest_real_state():
    """Build the initial Digital Twin state from the supplied public CSVs only."""
    raw = Path(__file__).resolve().parents[2] / "data" / "raw"
    available = raw / "KH03-Available-Overnight-only.csv"
    occupied = raw / "KH03-Occupied-Overnight-only.csv"
    icu = raw / "hhs_estimated_icu_beds.csv"

    state = {}
    try:
        import pandas as pd
        if available.exists() and occupied.exists():
            a = pd.read_csv(available)
            o = pd.read_csv(occupied)
            a["date"] = pd.to_datetime(a["Effective_Snapshot_Date"], errors="coerce", dayfirst=True)
            o["date"] = pd.to_datetime(o["Effective_Snapshot_Date"], errors="coerce", dayfirst=True)
            a["Number_Of_Beds"] = pd.to_numeric(a["Number_Of_Beds"], errors="coerce")
            o["Number_Of_Beds"] = pd.to_numeric(o["Number_Of_Beds"], errors="coerce")
            ad = a.dropna(subset=["date"]).groupby("date")["Number_Of_Beds"].sum()
            od = o.dropna(subset=["date"]).groupby("date")["Number_Of_Beds"].sum()
            common = ad.index.intersection(od.index)
            if len(common):
                d = common.max()
                state["beds"] = (float(od.loc[d]), float(ad.loc[d]), d.strftime("%Y-%m-%d"))

        if icu.exists():
            d = pd.read_csv(icu)
            d["date"] = pd.to_datetime(d["collection_date"], errors="coerce")
            d["icu"] = pd.to_numeric(d["Staffed Adult ICU Beds Occupied Estimated"], errors="coerce")
            d["icu_capacity"] = pd.to_numeric(d.get("Total Staffed Adult ICU Beds"), errors="coerce")
            d = d.dropna(subset=["date", "icu"])
            if len(d):
                latest = d["date"].max()
                latest_rows = d[d["date"] == latest]
                capacity = latest_rows["icu_capacity"].sum(min_count=1) if "icu_capacity" in latest_rows else None
                state["icu"] = (float(latest_rows["icu"].sum()), float(capacity) if pd.notna(capacity) else None, latest.strftime("%Y-%m-%d"))
    except Exception:
        pass
    return state


def init_db():
    Base.metadata.create_all(engine)
    db = SessionLocal()
    try:
        real = _latest_real_state()
        defaults = []
        if "beds" in real:
            occupied, capacity, _ = real["beds"]
            defaults.append(("beds", occupied, capacity))
        if "icu" in real:
            occupied, icu_capacity, _ = real["icu"]
            defaults.append(("icu", occupied, icu_capacity if icu_capacity and icu_capacity > 0 else 0))

        # These resources are intentionally marked unavailable because no supplied original
        # medicine/staff/lab datasets were provided. They are not fabricated measurements.
        defaults.extend([
            ("medicine_stock", 0, 0),
            ("staff_available", 0, 0),
            ("lab_queue", 0, 0),
            ("patients", 0, 0),
        ])
        for resource, value, capacity in defaults:
            row = db.query(ResourceState).filter_by(resource=resource).first()
            if not row:
                db.add(ResourceState(resource=resource, value=value, capacity=capacity))
            else:
                # Preserve user-triggered events after first initialization.
                pass
        db.commit()
    finally:
        db.close()
