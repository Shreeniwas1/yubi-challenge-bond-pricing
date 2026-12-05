"""Input/output schemas (validated at the boundary, never inside the hot path).

Term sheets and market data arrive as JSON or CSV. Pydantic validates and
normalises them, then converts to the immutable :class:`~bondengine.instrument.Bond`.
Invalid rows are reported individually; one bad bond never aborts a batch.
"""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .calendar import BusinessDayConvention
from .daycount import DayCount
from .instrument import Bond

# Market presets: common conventions so a term sheet can say "IN_GSEC" instead of
# spelling out every field. Explicit fields always override the preset.
PRESETS: dict[str, dict] = {
    "IN_GSEC": dict(frequency=2, day_count="30/360", settlement_days=1),
    "IN_CORP": dict(frequency=1, day_count="ACT/ACT-ISDA", settlement_days=1),
    "IN_TBILL": dict(frequency=0, day_count="ACT/365F", settlement_days=1, yield_frequency=1),
    "US_TSY": dict(frequency=2, day_count="ACT/ACT-ICMA", settlement_days=1),
    "US_CORP": dict(frequency=2, day_count="30/360-US", settlement_days=2),
    "EUR_GOVT": dict(frequency=1, day_count="ACT/ACT-ICMA", settlement_days=2),
    "UK_GILT": dict(frequency=2, day_count="ACT/ACT-ICMA", settlement_days=1,
                    ex_coupon_days=7, ex_coupon_business=True),
}


class StepCoupon(BaseModel):
    model_config = ConfigDict(extra="forbid")
    effective_from: date
    rate: float


class Amortization(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    percent_of_face: float = Field(gt=0, lt=100)


class Call(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    price: float = Field(gt=0, lt=1000, allow_inf_nan=False)


class TermSheet(BaseModel):
    """External representation of a fixed-rate bond term sheet."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    bond_id: str = Field(min_length=1)
    issue_date: date
    maturity_date: date
    coupon_rate: float = Field(allow_inf_nan=False,
                               description="annual coupon, decimal (0.0725 = 7.25%)")
    preset: str | None = None
    frequency: int | None = None
    day_count: DayCount | None = None
    calendar: str = "WEEKENDS"
    accrual_convention: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    payment_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    end_of_month: bool = False
    first_coupon_date: date | None = None
    settlement_days: int | None = None
    face: float = Field(100.0, allow_inf_nan=False)
    redemption: float = Field(100.0, allow_inf_nan=False)
    yield_frequency: int | None = None
    step_coupons: list[StepCoupon] = Field(default_factory=list)
    amortization: list[Amortization] = Field(default_factory=list)
    call_schedule: list[Call] = Field(default_factory=list)
    ex_coupon_days: int | None = None
    ex_coupon_business: bool | None = None

    @field_validator("day_count", mode="before")
    @classmethod
    def _dc(cls, v):
        if v is None or v == "":
            return None
        if not isinstance(v, str):     # DayCount is a str enum, so members pass
            raise ValueError(f"day_count must be a string, got {type(v).__name__}")
        return DayCount.parse(v)

    @field_validator("accrual_convention", "payment_convention", mode="before")
    @classmethod
    def _bdc(cls, v):
        return v.strip().upper().replace(" ", "_") if isinstance(v, str) else v

    @field_validator("first_coupon_date", "preset", "frequency", "settlement_days",
                     "yield_frequency", "ex_coupon_days", "ex_coupon_business", mode="before")
    @classmethod
    def _blank_is_none(cls, v):
        return None if v == "" else v

    @model_validator(mode="after")
    def _apply_preset(self) -> TermSheet:
        if self.preset:
            key = self.preset.upper()
            if key not in PRESETS:
                raise ValueError(f"unknown preset {self.preset!r}; known: {sorted(PRESETS)}")
            for k, v in PRESETS[key].items():
                if getattr(self, k) is None:
                    setattr(self, k, DayCount.parse(v) if k == "day_count" else v)
        if self.frequency is None:
            self.frequency = 2
        if self.day_count is None:
            self.day_count = DayCount.ACT_ACT_ICMA
        if self.settlement_days is None:
            self.settlement_days = 1
        if self.ex_coupon_days is None:
            self.ex_coupon_days = 0
        if self.ex_coupon_business is None:
            self.ex_coupon_business = False
        return self

    def to_bond(self) -> Bond:
        return Bond(
            bond_id=self.bond_id,
            issue_date=self.issue_date,
            maturity_date=self.maturity_date,
            coupon_rate=self.coupon_rate,
            frequency=self.frequency,               # type: ignore[arg-type]
            day_count=self.day_count,               # type: ignore[arg-type]
            calendar=self.calendar.upper(),
            accrual_convention=self.accrual_convention,
            payment_convention=self.payment_convention,
            end_of_month=self.end_of_month,
            first_coupon_date=self.first_coupon_date,
            settlement_days=self.settlement_days,   # type: ignore[arg-type]
            face=self.face,
            redemption=self.redemption,
            yield_frequency=self.yield_frequency,
            step_coupons=tuple(sorted((s.effective_from, s.rate) for s in self.step_coupons)),
            amortization=tuple(sorted((a.date, a.percent_of_face) for a in self.amortization)),
            call_schedule=tuple(sorted((c.date, c.price) for c in self.call_schedule)),
            ex_coupon_days=self.ex_coupon_days,           # type: ignore[arg-type]
            ex_coupon_business=self.ex_coupon_business,   # type: ignore[arg-type]
        )


class QuoteType(str, Enum):
    CLEAN = "clean"
    DIRTY = "dirty"
    YIELD = "yield"
    Z_SPREAD = "z_spread"       # decimal spread over the named curve


class Quote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bond_id: str
    type: QuoteType
    value: float = Field(allow_inf_nan=False)
    curve: str | None = None  # required for z_spread; optional otherwise (adds z-spread output)
    settlement_date: date | None = None


class CurvePoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenor_years: float = Field(gt=0)
    zero_rate: float = Field(allow_inf_nan=False,
                             description="continuously compounded zero rate, decimal")


class MarketData(BaseModel):
    model_config = ConfigDict(extra="forbid")
    valuation_date: date
    quotes: list[Quote] = Field(default_factory=list)
    curves: dict[str, list[CurvePoint]] = Field(default_factory=dict)
    holidays: dict[str, list[date]] = Field(default_factory=dict)  # calendar name -> dates
