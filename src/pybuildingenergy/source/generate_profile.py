"""Hourly use profiles and the national holiday calendar.

Profiles
--------
Each category (ventilation, heating, cooling, occupancy, lighting, appliances) takes a
24-hour profile for working days and one for weekends and holidays, optionally different
in some periods of the year, or a full hourly series:

    {"weekday": [24 values], "weekend": [24 values],          # rest of the year
     "periods": [
         {"months": [6, 7, 8], "weekday": [...], "weekend": [...]},
         {"from": "12-20", "to": "01-06", "weekday": [...], "weekend": [...]},
     ]}

    {"hourly": [8760 or 8784 values]}                          # one value per hour, Jan 1 00:00 on

``"holiday"`` is accepted instead of ``"weekend"``. Periods may not overlap; dates are
"MM-DD", both ends included, and a range may wrap over the new year. Weekend and national
holidays both use the weekend profile.

Holiday calendar
----------------
:func:`resolve_holiday_calendar` picks the country (and optional region) of the national
holidays from the building data, without any API key:

1. ``building["country"]``: ISO 3166 code ("AT", "AUT") or English name ("Austria");
   ``building["region"]`` (or ``"holiday_region"``): subdivision code of the ``holidays``
   package, e.g. "BZ" for Bolzano, "BY" for Bavaria.
2. Otherwise the coordinates, offline, with the optional package ``reverse_geocode``
   (``pip install pybuildingenergy[geo]``).
3. ``building["country_lookup"] = "nominatim"`` uses the OpenStreetMap Nominatim service
   instead (internet, no key; public server limited to one request per second, so the
   result is cached per location). ``"none"`` skips the coordinate lookup.
4. Otherwise Italy, with a warning.
"""

import functools
import re
import warnings
from datetime import datetime
from typing import NamedTuple, Optional

import holidays
import numpy as np
import pandas as pd

DEFAULT_COUNTRY = "IT"
_COUNTRY_LOOKUPS = ("offline", "nominatim", "none")
_NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"


class HolidayCalendar(NamedTuple):
    """Country and region of the national holidays, and where they came from."""

    country: str
    region: Optional[str]
    source: str  # "building", "reverse_geocode", "nominatim" or "default"


# ----------------------------------------------------------------------------------------
# country / region
# ----------------------------------------------------------------------------------------
def _norm_name(text) -> str:
    return re.sub(r"[^a-z]", "", str(text).lower())


@functools.lru_cache(maxsize=1)
def _country_codes() -> dict:
    """Map alpha-2, alpha-3 and normalised English names to the alpha-2 code."""
    from holidays.registry import COUNTRIES

    codes = {}
    for key, entry in COUNTRIES.items():
        class_name, alpha2 = entry[0], entry[1]
        alpha3 = entry[2] if len(entry) > 2 and len(entry[2]) == 3 else None
        codes[alpha2.upper()] = alpha2
        if alpha3:
            codes[alpha3.upper()] = alpha2
        codes[_norm_name(key)] = alpha2
        codes[_norm_name(class_name)] = alpha2
    # common names that differ from the class names of the registry
    for name, alpha2 in {
        "uk": "GB", "greatbritain": "GB", "england": "GB", "usa": "US",
        "unitedstatesofamerica": "US", "czechia": "CZ", "holland": "NL",
    }.items():
        codes.setdefault(name, alpha2)
    return codes


def normalize_country(value) -> Optional[str]:
    """Alpha-2 code supported by ``holidays`` for a code or English name, else None."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    codes = _country_codes()
    if text.upper() in codes:
        return codes[text.upper()]
    return codes.get(_norm_name(text))


def _supported_regions(country: str) -> tuple:
    return tuple(holidays.list_supported_countries().get(country, ()))


def _check_region(country: str, region) -> Optional[str]:
    if region is None or str(region).strip() == "":
        return None
    region = str(region).strip()
    supported = _supported_regions(country)
    for code in supported:
        if code.upper() == region.upper():
            return code
    raise ValueError(
        f"Holiday region {region!r} is not available for {country}; "
        f"available: {list(supported) or 'none'}."
    )


def _offline_country(lat, lon) -> Optional[str]:
    try:
        import reverse_geocode  # optional dependency
    except ImportError:
        return None
    try:
        loc = reverse_geocode.get((float(lat), float(lon)))
    except Exception:
        return None
    return normalize_country(loc.get("country_code"))


@functools.lru_cache(maxsize=256)
def _nominatim_lookup(lat: float, lon: float) -> tuple:
    """(country, region) from Nominatim; cached so a location is asked only once."""
    import requests

    try:
        from importlib.metadata import version

        ua_version = version("pybuildingenergy")
    except Exception:
        ua_version = "unknown"
    resp = requests.get(
        _NOMINATIM_URL,
        params={"lat": lat, "lon": lon, "format": "jsonv2", "zoom": 10, "addressdetails": 1},
        headers={
            "User-Agent": f"pybuildingenergy/{ua_version} "
                          "(+https://github.com/EURAC-EEBgroup/pyBuildingEnergy)"
        },
        timeout=10,
    )
    resp.raise_for_status()
    address = resp.json().get("address", {})
    country = normalize_country(address.get("country_code"))
    region = None
    if country:
        supported = {c.upper(): c for c in _supported_regions(country)}
        for key in ("ISO3166-2-lvl6", "ISO3166-2-lvl5", "ISO3166-2-lvl4", "ISO3166-2-lvl3"):
            code = str(address.get(key, "")).split("-")[-1].upper()
            if code and code in supported:
                region = supported[code]
                break
    return country, region


def get_country_code_from_latlon(lat, lon, default=DEFAULT_COUNTRY, lookup="offline"):
    """ISO 3166-1 alpha-2 code for a location, without API keys.

    ``lookup="offline"`` uses the optional package ``reverse_geocode``; ``"nominatim"``
    asks the OpenStreetMap Nominatim service. Returns *default* when the lookup is not
    possible.
    """
    if lookup == "nominatim":
        try:
            country, _ = _nominatim_lookup(round(float(lat), 4), round(float(lon), 4))
        except Exception:
            country = None
    elif lookup == "offline":
        country = _offline_country(lat, lon)
    else:
        country = None
    return country or default


def resolve_holiday_calendar(building: Optional[dict], default=DEFAULT_COUNTRY) -> HolidayCalendar:
    """Country and region of the national holidays for a building (see module docstring)."""
    building = building or {}
    region_raw = building.get("region", building.get("holiday_region"))
    lookup = str(building.get("country_lookup", "offline")).strip().lower()
    if lookup not in _COUNTRY_LOOKUPS:
        raise ValueError(f"country_lookup must be one of {_COUNTRY_LOOKUPS}, got {lookup!r}.")

    country_raw = building.get("country", building.get("holiday_country"))
    if country_raw not in (None, ""):
        country = normalize_country(country_raw)
        if country is not None:
            return HolidayCalendar(country, _check_region(country, region_raw), "building")
        warnings.warn(
            f"building country {country_raw!r} is not a country known to the holidays "
            "package; the country is taken from the coordinates.",
            RuntimeWarning,
            stacklevel=2,
        )

    lat, lon = building.get("latitude"), building.get("longitude")
    have_coords = lat is not None and lon is not None
    if have_coords and lookup == "nominatim":
        try:
            country, region = _nominatim_lookup(round(float(lat), 4), round(float(lon), 4))
        except Exception as exc:
            country, region = None, None
            warnings.warn(f"Nominatim lookup failed ({exc}).", RuntimeWarning, stacklevel=2)
        if country:
            if region_raw not in (None, ""):
                region = _check_region(country, region_raw)
            return HolidayCalendar(country, region, "nominatim")
    elif have_coords and lookup == "offline":
        country = _offline_country(lat, lon)
        if country:
            return HolidayCalendar(country, _check_region(country, region_raw), "reverse_geocode")

    hint = (
        "set building['country'] (e.g. 'AT') or install reverse_geocode "
        "(pip install pybuildingenergy[geo])"
    )
    warnings.warn(
        f"Holiday calendar: country not given and not found from the coordinates; "
        f"{default} holidays are used ({hint}).",
        RuntimeWarning,
        stacklevel=2,
    )
    return HolidayCalendar(default, _check_region(default, region_raw), "default")


# ----------------------------------------------------------------------------------------
# profiles
# ----------------------------------------------------------------------------------------
_PROFILE_KEYS = ("weekday", "weekend", "holiday", "periods", "hourly")
_PERIOD_KEYS = {"name", "months", "from", "to", "weekday", "weekend", "holiday"}
_MONTH_DAYS = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _day24(values, name) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.shape != (24,):
        raise ValueError(f"{name}: must have exactly 24 values (shape {arr.shape}).")
    if not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError(f"{name}: values must be finite and not negative.")
    return arr


def _month_day(text, name) -> tuple:
    m = re.fullmatch(r"\s*(\d{1,2})-(\d{1,2})\s*", str(text))
    if not m:
        raise ValueError(f"{name}: dates are 'MM-DD', got {text!r}.")
    month, day = int(m.group(1)), int(m.group(2))
    if not 1 <= month <= 12 or not 1 <= day <= _MONTH_DAYS[month - 1]:
        raise ValueError(f"{name}: {text!r} is not a valid date.")
    return month, day


def has_profile(value) -> bool:
    """True when *value* (a dict) carries any profile key."""
    return isinstance(value, dict) and any(k in value for k in _PROFILE_KEYS)


def normalize_profile(value, name) -> dict:
    """Validated profile: {'weekday', 'holiday', 'periods', 'hourly'}.

    Accepts a 24-value array (same every day), a (weekday, weekend) pair, or a dict as in
    the module docstring. Raises ValueError on malformed input.
    """
    if isinstance(value, dict) and value.get("_normalized"):
        return value
    if isinstance(value, dict):
        hourly = value.get("hourly")
        if hourly is not None:
            if any(k in value for k in ("weekday", "weekend", "holiday", "periods")):
                raise ValueError(f"{name}: 'hourly' cannot be combined with daily profiles.")
            arr = np.asarray(hourly, dtype=float).reshape(-1)
            if arr.size not in (8760, 8784):
                raise ValueError(f"{name}.hourly: 8760 or 8784 values expected, got {arr.size}.")
            if not np.isfinite(arr).all() or (arr < 0).any():
                raise ValueError(f"{name}.hourly: values must be finite and not negative.")
            return {"weekday": None, "holiday": None, "periods": [], "hourly": arr, "_normalized": True}
        if "weekday" not in value:
            raise ValueError(f"{name}: 'weekday' profile missing.")
        hd = value.get("weekend", value.get("holiday"))
        if hd is None:
            raise ValueError(f"{name}: 'weekend' (or 'holiday') profile missing.")
        out = {
            "weekday": _day24(value["weekday"], f"{name}.weekday"),
            "holiday": _day24(hd, f"{name}.weekend"),
            "periods": [],
            "hourly": None,
            "_normalized": True,
        }
        periods = value.get("periods") or []
        if not isinstance(periods, (list, tuple)):
            raise ValueError(f"{name}.periods: a list of periods is expected.")
        for i, p in enumerate(periods):
            out["periods"].append(_normalize_period(p, f"{name}.periods[{i}]"))
        return out

    if isinstance(value, (list, tuple)) and len(value) == 2 and np.asarray(value[0]).shape == (24,):
        return {
            "weekday": _day24(value[0], f"{name}[0]"),
            "holiday": _day24(value[1], f"{name}[1]"),
            "periods": [],
            "hourly": None,
            "_normalized": True,
        }
    arr = _day24(value, name)
    return {"weekday": arr, "holiday": arr.copy(), "periods": [], "hourly": None, "_normalized": True}


def _normalize_period(p, name) -> dict:
    if not isinstance(p, dict):
        raise ValueError(f"{name}: a dict is expected.")
    unknown = set(p) - _PERIOD_KEYS
    if unknown:
        raise ValueError(f"{name}: unknown keys {sorted(unknown)}; allowed {sorted(_PERIOD_KEYS)}.")
    label = str(p.get("name", name))
    has_months = "months" in p
    has_dates = "from" in p or "to" in p
    if has_months == has_dates:
        raise ValueError(f"{name}: give either 'months' or 'from'/'to'.")
    months, start, end = None, None, None
    if has_months:
        raw = p["months"]
        raw = [raw] if isinstance(raw, (int, np.integer)) else list(raw)
        months = sorted({int(m) for m in raw})
        if not months or any(m < 1 or m > 12 for m in months):
            raise ValueError(f"{name}.months: values 1-12 expected.")
    else:
        if "from" not in p or "to" not in p:
            raise ValueError(f"{name}: both 'from' and 'to' are needed.")
        start = _month_day(p["from"], f"{name}.from")
        end = _month_day(p["to"], f"{name}.to")
    if "weekday" not in p:
        raise ValueError(f"{name}: 'weekday' profile missing.")
    hd = p.get("weekend", p.get("holiday"))
    if hd is None:
        raise ValueError(f"{name}: 'weekend' (or 'holiday') profile missing.")
    return {
        "name": label,
        "months": months,
        "from": start,
        "to": end,
        "weekday": _day24(p["weekday"], f"{name}.weekday"),
        "holiday": _day24(hd, f"{name}.weekend"),
    }


def _period_mask(period, month: np.ndarray, day: np.ndarray) -> np.ndarray:
    if period["months"] is not None:
        return np.isin(month, period["months"])
    md = month * 100 + day
    lo = period["from"][0] * 100 + period["from"][1]
    hi = period["to"][0] * 100 + period["to"][1]
    if lo <= hi:
        return (md >= lo) & (md <= hi)
    return (md >= lo) | (md <= hi)  # wraps over the new year


def _hourly_values(series: np.ndarray, ts: pd.Series) -> np.ndarray:
    """Pick the value of each timestamp from a Jan-to-Dec hourly series (by date, not by position)."""
    leap_series = series.size == 8784
    month = ts.dt.month.to_numpy()
    day = ts.dt.day.to_numpy()
    hour = ts.dt.hour.to_numpy()
    if not leap_series:
        day = np.where((month == 2) & (day == 29), 28, day)  # Feb 29 uses Feb 28
    lengths = np.array(_MONTH_DAYS if leap_series else (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31))
    first_day = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    idx = (first_day[month - 1] + day - 1) * 24 + hour
    return series[idx]


def profile_values(spec: dict, ts: pd.Series, working: np.ndarray, name="profile") -> np.ndarray:
    """Hourly values of a normalised profile for timestamps *ts*."""
    if spec["hourly"] is not None:
        return _hourly_values(spec["hourly"], ts)
    hour = ts.dt.hour.to_numpy()
    month = ts.dt.month.to_numpy()
    day = ts.dt.day.to_numpy()
    out = np.where(working, spec["weekday"][hour], spec["holiday"][hour])
    taken = np.zeros(len(ts), dtype=bool)
    owner = np.full(len(ts), -1)
    for i, p in enumerate(spec["periods"]):
        mask = _period_mask(p, month, day)
        clash = mask & taken
        if clash.any():
            other = spec["periods"][int(owner[clash][0])]["name"]
            when = pd.Timestamp(ts.to_numpy()[clash][0]).strftime("%m-%d")
            raise ValueError(f"{name}: periods {other!r} and {p['name']!r} overlap (e.g. on {when}).")
        out = np.where(mask, np.where(working, p["weekday"][hour], p["holiday"][hour]), out)
        taken |= mask
        owner[mask] = i
    return out


class HourlyProfileGenerator:
    """
    Generate an hourly DataFrame (13 months by default) with working day and holiday flags
    and profile columns for each category: ventilation, heating, cooling,
    occupancy, lighting, appliances.

    Parameters
    ----------
    country : str
        Country code for national holidays (e.g., 'IT', 'US', 'GB', 'FR', 'DE'); English
        names are accepted.
    num_months : int
        Number of months to generate (default: 13).
    start_year : int | None
        Starting year; if None, starts from December of the previous year to the current year.
    working_day_profile, holiday_profile : array(24) | None
        Default 24-hour profiles for categories not given in ``category_profiles``.
    category_profiles : dict | None
        Keys among {'ventilation','heating','cooling','occupancy','lighting','appliances'}.
        Each value can be an array of 24 values (every day), a (weekday, holiday) pair, or a
        dict with 'weekday' and 'weekend'/'holiday', optional 'periods', or 'hourly'
        (see the module docstring).
    region : str | None
        Subdivision of the holiday calendar (``holidays`` code, e.g. 'BZ', 'BY').
    """

    CATEGORIES = ("ventilation", "heating", "cooling", "occupancy", "lighting", "appliances")

    def __init__(self,
                 country=DEFAULT_COUNTRY,
                 num_months=13,
                 start_year=None,
                 working_day_profile=None,
                 holiday_profile=None,
                 category_profiles=None,
                 region=None):
        code = normalize_country(country)
        if code is None:
            raise ValueError(f"Country {country!r} is not available in the holidays package.")
        self.country = code
        self.region = _check_region(code, region)
        self.num_months = num_months

        # Start year
        current_date = datetime.now()
        self.current_year = current_date.year
        self.start_year = start_year if start_year else self.current_year - 1
        self.start_date = f"{self.start_year}-12-01"

        default_working = np.array(
            [1,1,1,1,1,1,0.5,0.5,0.5,0.1,0.1,0.1,0.2,0.2,0.2,0.2,0.5,0.5,0.5,0.8,0.8,0.8,1,1],
            dtype=float
        )
        default_holiday = np.array(
            [1,1,1,1,1,1,0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8,1,1],
            dtype=float
        )
        if working_day_profile is not None:
            default_working = _day24(working_day_profile, "working_day_profile")
        if holiday_profile is not None:
            default_holiday = _day24(holiday_profile, "holiday_profile")

        self.profiles = self._build_category_profiles(category_profiles, default_working, default_holiday)

        self.df = None
        self.country_holidays = None

    # ------------------------- helpers -------------------------
    @staticmethod
    def _validate_24(arr, name):
        arr = np.asarray(arr)
        if arr.shape != (24,):
            raise ValueError(f"{name}: must have exactly 24 values (shape {arr.shape})")

    def _coerce_pair(self, value, cat_name):
        """(weekday, holiday) arrays of a profile without periods (kept for compatibility)."""
        spec = normalize_profile(value, cat_name)
        if spec["hourly"] is not None:
            raise ValueError(f"{cat_name}: hourly profile has no weekday/holiday pair.")
        return spec["weekday"], spec["holiday"]

    def _build_category_profiles(self, category_profiles, default_working, default_holiday):
        """cat -> normalised profile {'weekday', 'holiday', 'periods', 'hourly'}."""
        profiles = {}
        category_profiles = category_profiles or {}
        for c in self.CATEGORIES:
            if c in category_profiles and category_profiles[c] is not None:
                profiles[c] = normalize_profile(category_profiles[c], c)
            else:
                profiles[c] = {
                    "weekday": default_working.copy(),
                    "holiday": default_holiday.copy(),
                    "periods": [],
                    "hourly": None,
                    "_normalized": True,
                }
        return profiles

    # ------------------------- public API -------------------------
    def generate(self):
        """Hourly DataFrame with the profile column of each category."""
        end_date = pd.Timestamp(self.start_date) + pd.DateOffset(months=self.num_months)
        date_range = pd.date_range(start=self.start_date, end=end_date, freq="h", inclusive="left")

        df = pd.DataFrame({"datetime": date_range}).copy()
        df.loc[:, "date"] = df["datetime"].dt.date
        df.loc[:, "hour"] = df["datetime"].dt.hour
        df.loc[:, "day_of_week"] = df["datetime"].dt.dayofweek  # 0=Mon ... 6=Sun
        df.loc[:, "day_name"] = df["datetime"].dt.day_name()

        # National holidays (including two years of margin)
        years_needed = list(range(self.start_year, self.start_year + 3))
        self.country_holidays = holidays.country_holidays(
            self.country, subdiv=self.region, years=years_needed
        )

        df.loc[:, "is_holiday"] = df["date"].apply(lambda x: x in self.country_holidays)
        df.loc[:, "is_weekend"] = df["day_of_week"].isin([5, 6])
        df.loc[:, "is_working_day"] = ~(df["is_holiday"] | df["is_weekend"])
        df.loc[:, "holiday_name"] = df["date"].apply(
            lambda x: self.country_holidays.get(x, "")
        )

        working = df["is_working_day"].to_numpy(dtype=bool)
        for cat, spec in self.profiles.items():
            df.loc[:, f"{cat}_profile"] = profile_values(spec, df["datetime"], working, cat)

        # Historical 'profile_value' column for retro-compatibility (uses occupancy)
        df.loc[:, "profile_value"] = df["occupancy_profile"]
        df.loc[:, "day_type"] = df["is_working_day"].apply(
            lambda x: "Working Day" if x else "Holiday/Weekend"
        )

        self.df = df
        return self.df

    def get_summary(self):
        """Print a brief summary."""
        if self.df is None:
            raise ValueError("DataFrame not generated yet. Call generate() first.")
        print(f"Current date: {datetime.now().strftime('%Y-%m-%d')}")
        print(f"Start year: {self.start_year} (previous year)")
        print(f"Country: {self.country}" + (f" ({self.region})" if self.region else ""))
        print(f"Date range: {self.df['datetime'].min()} to {self.df['datetime'].max()}")
        print(f"\nTotal hours: {len(self.df)}")
        print(f"Working day hours: {int(self.df['is_working_day'].sum())}")
        print(f"Holiday/Weekend hours: {int((~self.df['is_working_day']).sum())}")
        print("\nAvailable profiles per category:")
        for c in self.CATEGORIES:
            print(f"  - {c}: column '{c}_profile'")


    def plot_annual_profiles(self,
                             categories=None,
                             freq="H",                 # "H" per orario, "D" per media giornaliera
                             include_weekend_shading=True,
                             title="Annual Profiles (Hourly/ Daily)"):
        """
        Crea un grafico Plotly interattivo dei profili sull'intero periodo generato.

        Parametri
        ---------
        categories : list[str] | None
            Quali categorie plottare. Se None, usa tutte quelle disponibili tra:
            ventilation, heating, cooling, occupancy, lighting, appliances,
            e 'internal_gains' se presente come colonna.
        freq : {"H","D"}
            "H" = profilo orario; "D" = media giornaliera (resample).
        include_weekend_shading : bool
            Se True, aggiunge bande verticali per weekend/festivi.
        title : str
            Titolo del grafico.

        Ritorna
        -------
        fig : plotly.graph_objects.Figure
        """
        if self.df is None:
            raise ValueError("DataFrame non generato. Chiama generate() prima di plottare.")

        # Categorie disponibili in base alle colonne presenti
        available = []
        for c in ["ventilation", "heating", "cooling", "occupancy", "lighting", "appliances", "internal_gains"]:
            col = f"{c}_profile"
            if col in self.df.columns:
                available.append(c)

        if categories is None:
            categories = available
        else:
            # tieni solo quelle davvero presenti
            categories = [c for c in categories if c in available]
            if not categories:
                raise ValueError("Nessuna delle categorie richieste è presente nel DataFrame.")

        # Costruisci dataframe lungo per plotly
        cols = [f"{c}_profile" for c in categories]
        plot_df = self.df[["datetime", "is_working_day", "is_weekend", "is_holiday"] + cols].copy()

        if freq.upper() == "D":
            # media giornaliera
            plot_df = (
                plot_df
                .set_index("datetime")
                .resample("D")
                .mean(numeric_only=True)
                .reset_index()
            )
            # dopo il resample le colonne boolean possono diventare float: rigeneriamo flag semplici (weekend/holiday se media>0.5)
            for flag in ["is_working_day", "is_weekend", "is_holiday"]:
                if flag in plot_df.columns:
                    plot_df[flag] = (plot_df[flag] > 0.5).astype(bool)

        # melt
        long_df = plot_df.melt(id_vars=["datetime"], value_vars=cols, var_name="category", value_name="value")
        long_df["category"] = long_df["category"].str.replace("_profile", "", regex=False)

        # line plot
        import plotly.express as px

        fig = px.line(
            long_df,
            x="datetime", y="value",
            color="category",
            title=title,
            labels={"value": "profile value (0..1)", "datetime": "Date/Time", "category": "Category"}
        )

        # Opzionale: bande weekend/festivi
        if include_weekend_shading:
            # Usa il df (già orario o giornaliero) per recuperare giorni weekend/festivi
            base = plot_df[["datetime"]].copy()
            # ricava giorno data-only
            base["date"] = base["datetime"].dt.floor("D")
            # prendi un solo record per giorno con le etichette
            day_flags = (self.df[["datetime", "is_weekend", "is_holiday"]]
                         .assign(date=lambda d: d["datetime"].dt.floor("D"))
                         .groupby("date")[["is_weekend", "is_holiday"]].max().reset_index())

            # helper per aggiungere bande
            def _add_bands(mask_col, color_rgba):
                m = day_flags[mask_col].values
                dates = day_flags["date"].values
                for i, is_mask in enumerate(m):
                    if bool(is_mask):
                        start = pd.Timestamp(dates[i])
                        end = start + pd.Timedelta(days=1)
                        fig.add_vrect(x0=start, x1=end,
                                      fillcolor=color_rgba, opacity=0.08, line_width=0)

            # weekend (leggermente grigio), festivi (arancione chiaro)
            _add_bands("is_weekend", "rgba(128,128,128,1)")
            _add_bands("is_holiday", "rgba(255,165,0,1)")

        # layout pulito
        fig.update_layout(
            hovermode="x unified",
            legend_title_text="Category",
            margin=dict(l=40, r=20, t=60, b=40),
        )
        fig.update_yaxes(range=[0, 1], title="Profile value")

        return fig
