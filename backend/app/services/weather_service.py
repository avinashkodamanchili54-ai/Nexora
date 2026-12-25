"""Live weather from Open-Meteo, or from MET Norway when Open-Meteo does not answer (its free limit is per day).

Rule for this file: never invent a value. If the place is unknown or the weather
cannot be fetched, return available=False with a message instead of numbers.
"""

from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import json
import logging
import time
from typing import Dict, List, NamedTuple, Optional
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

from app.models.schemas import SprayWindowDay, WeatherAlert

LOCATION_UNKNOWN = "location_unknown"
WEATHER_UNAVAILABLE = "weather_unavailable"
MESSAGES = {
    LOCATION_UNKNOWN: "We could not find this place. Please set your village or town and state on the farm page.",
    WEATHER_UNAVAILABLE: "Weather is not available right now. Please try again later.",
}
SOURCE = "Open-Meteo"
BACKUP_SOURCE = "MET Norway"
KEEP_SECONDS = 1200   # the same address is not asked again within 20 minutes
PAUSE_SECONDS = 900   # after "limit exceeded", that server is left alone for a while
INDIA = timezone(timedelta(hours=5, minutes=30))
log = logging.getLogger("weather")
SCOUTING_ADVICE = (
    "We do not estimate disease risk from weather yet. "
    "Check your plants regularly and scan any spotted leaves."
)


class Place(NamedTuple):
    lat: float
    lon: float
    label: str


class WeatherError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(MESSAGES[reason])
        self.reason = reason


def _norm(text: Optional[str]) -> str:
    """Lower case without accents, so 'Guntūr' matches 'Guntur'."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in decomposed if not unicodedata.combining(c)).strip().lower()


def _at(values: Optional[list], i: int) -> Optional[float]:
    """Value at position i, or None when the service did not send one."""
    if not values or i >= len(values) or values[i] is None:
        return None
    return float(values[i])


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 1)


def _from_met_norway(data: Optional[dict]) -> Optional[dict]:
    """MET Norway's answer in Open-Meteo's shape. It gives no chance of rain, so that stays empty."""
    series = ((data or {}).get("properties") or {}).get("timeseries") or []
    if not series:
        return None
    days: Dict[str, dict] = defaultdict(lambda: {"temp": [], "wind": [], "rain": [], "hours": 0})
    hourly: Dict[str, list] = {"time": [], "precipitation": []}
    for step in series:
        when = datetime.fromisoformat(step["time"].replace("Z", "+00:00")).astimezone(INDIA)
        now, day = step["data"]["instant"]["details"], days[when.date().isoformat()]
        day["temp"].append(now.get("air_temperature"))
        day["wind"].append(None if now.get("wind_speed") is None else now["wind_speed"] * 3.6)   # m/s to km/h
        hours = 1 if "next_1_hours" in step["data"] else 6 if "next_6_hours" in step["data"] else 0   # never both, or rain counts twice
        if hours:
            rain = step["data"][f"next_{hours}_hours"].get("details", {}).get("precipitation_amount")
            day["rain"].append(rain)
            day["hours"] += hours
            if hours == 1:
                hourly["time"].append(when.strftime("%Y-%m-%dT%H:%M"))
                hourly["precipitation"].append(rain)
    today = datetime.now(INDIA).date().isoformat()
    # A later day counts only when nearly all of it is covered. Today is the rest of today.
    kept = [(d, v) for d, v in sorted(days.items()) if d == today or (d > today and v["hours"] >= 18)]

    def of(values: list, how):
        return None if not values or None in values else how(values)

    first = series[0]["data"]["instant"]["details"]
    wind = first.get("wind_speed")
    return {
        "source": BACKUP_SOURCE,
        "current": {"temperature_2m": first.get("air_temperature"), "relative_humidity_2m": first.get("relative_humidity"),
                    "precipitation": None, "wind_speed_10m": None if wind is None else round(wind * 3.6, 1)},
        "daily": {"time": [d for d, _ in kept],
                  "temperature_2m_max": [of(v["temp"], max) for _, v in kept], "temperature_2m_min": [of(v["temp"], min) for _, v in kept],
                  "precipitation_sum": [of(v["rain"], sum) for _, v in kept], "wind_speed_10m_max": [of(v["wind"], max) for _, v in kept]},
        "hourly": hourly,
    }


class WeatherService:
    def __init__(self) -> None:
        self._kept: Dict[str, tuple] = {}
        self._paused: Dict[str, float] = {}

    def _forecast(self, place: "Place", query: str) -> Optional[dict]:
        data = self._fetch_json(f"https://api.open-meteo.com/v1/forecast?latitude={place.lat}&longitude={place.lon}{query}")
        if data:
            return data
        # MET Norway asks for at most four decimals. Two (about a kilometre) is enough, and does not give away the farm.
        return _from_met_norway(self._fetch_json(
            f"https://api.met.no/weatherapi/locationforecast/2.0/compact?lat={place.lat:.2f}&lon={place.lon:.2f}"))

    def _fetch_json(self, url: str, timeout: float = 5.0) -> Optional[dict]:
        host, now = urllib.parse.urlsplit(url).netloc, time.monotonic()
        kept = self._kept.get(url)
        if kept and now - kept[0] < KEEP_SECONDS:
            return kept[1]
        if now < self._paused.get(host, 0):
            return None
        data = self._ask(url, timeout, host)
        if data is not None:
            if len(self._kept) > 200:
                self._kept.clear()
            self._kept[url] = (now, data)
        return data

    def _ask(self, url: str, timeout: float, host: str) -> Optional[dict]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "KrishiSakhiAI/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            log.warning("weather source refused host=%s status=%s", host, exc.code)
            if exc.code == 429:
                self._paused[host] = time.monotonic() + PAUSE_SECONDS
            return None
        except Exception as exc:
            log.warning("weather source failed host=%s error=%s", host, type(exc).__name__)
            return None

    def _geocode(self, location: str) -> Place:
        """Find an Indian town or village. Raises WeatherError when there is no sure match."""
        parts = [_norm(p) for p in location.split(",")]
        parts = [p for p in parts if p and p != "india"]
        if not parts:
            raise WeatherError(LOCATION_UNKNOWN)
        name, qualifiers = parts[0], parts[1:]

        data = self._fetch_json(
            "https://geocoding-api.open-meteo.com/v1/search?"
            + urllib.parse.urlencode(
                {"name": name, "count": 10, "language": "en", "format": "json", "countryCode": "IN"}
            )
        )
        if data is None:
            raise WeatherError(WEATHER_UNAVAILABLE)

        for hit in data.get("results") or []:
            if not str(hit.get("feature_code", "")).startswith("PPL"):
                continue
            areas = [_norm(hit.get(k)) for k in ("admin1", "admin2", "admin3")]
            # Accept alternative spellings (Tenali/Thenali) only if the sub-district confirms them.
            if _norm(hit.get("name")) != name and areas[2] != name:
                continue
            if not all(any(q in a for a in areas if a) for q in qualifiers):
                continue
            label = ", ".join(x for x in (hit.get("name"), hit.get("admin1")) if x)
            return Place(float(hit["latitude"]), float(hit["longitude"]), label)
        raise WeatherError(LOCATION_UNKNOWN)

    def _resolve(self, location: Optional[str], lat: Optional[float], lon: Optional[float]) -> Place:
        if lat is not None and lon is not None:
            return Place(lat, lon, location or f"{lat:.3f}, {lon:.3f}")
        return self._geocode(location or "")

    def _build_spray_windows(self, daily: dict) -> List[SprayWindowDay]:
        """Rule of thumb from forecast rain and wind only. A missing value is never 'Safe'."""
        windows: List[SprayWindowDay] = []
        for i, day in enumerate((daily.get("time") or [])[:5]):
            rain = _at(daily.get("precipitation_sum"), i)
            wind = _at(daily.get("wind_speed_10m_max"), i)
            if (rain is not None and rain >= 2.0) or (wind is not None and wind >= 20.0):
                status, reason = "Avoid", "Rain or strong wind forecast"
            elif rain is None or wind is None:
                status, reason = "Unknown", "Forecast incomplete"
            elif rain >= 0.5 or wind >= 14.0:
                status, reason = "Caution", "Some rain or wind forecast"
            else:
                status, reason = "Safe", "Little rain or wind forecast"
            windows.append(
                SprayWindowDay(
                    date=day,
                    max_temp_c=_round(_at(daily.get("temperature_2m_max"), i)),
                    rain_mm=_round(rain),
                    wind_kmh=_round(wind),
                    status=status,
                    reason=reason,
                )
            )
        return windows

    def get_alert(
        self,
        location: Optional[str] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        crop: str = "Paddy (Rice)",
        growth_stage: str = "Vegetative / Tillering",
    ) -> WeatherAlert:
        try:
            place = self._resolve(location, lat, lon)
            data = self._forecast(
                place,
                "&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m"
                "&daily=temperature_2m_max,precipitation_sum,wind_speed_10m_max&forecast_days=5&timezone=auto"
            )
            current = (data or {}).get("current") or {}
            temp, humidity = current.get("temperature_2m"), current.get("relative_humidity_2m")
            if temp is None or humidity is None:
                raise WeatherError(WEATHER_UNAVAILABLE)
        except WeatherError as exc:
            return WeatherAlert(
                available=False, reason=exc.reason, message=str(exc), location=location or ""
            )

        rain, wind = current.get("precipitation"), current.get("wind_speed_10m")
        advisory = f"Now in {place.label}: {temp}°C, humidity {round(humidity)}%"
        advisory += f", rain {rain} mm" if rain is not None else ""
        advisory += f", wind {wind} km/h" if wind is not None else ""
        return WeatherAlert(
            available=True,
            location=place.label,
            lat=round(place.lat, 4),
            lon=round(place.lon, 4),
            source=data.get("source", SOURCE),
            humidity_percent=round(humidity),
            temperature_c=temp,
            precipitation_mm=rain,
            wind_kmh=wind,
            advisory=advisory + ".",
            recommended_action=SCOUTING_ADVICE,
            spray_windows=self._build_spray_windows(data.get("daily") or {}),
        )

    def _rain_outlook(self, hourly: dict) -> str:
        times = (hourly.get("time") or [])[:48]
        seen = False
        for i, when in enumerate(times):
            prob = _at(hourly.get("precipitation_probability"), i)
            rain = _at(hourly.get("precipitation"), i)
            seen = seen or prob is not None or rain is not None
            if (rain or 0) >= 0.3 or (prob or 0) >= 55:
                details = [f"{int(prob)}% chance"] if prob is not None else []
                details += [f"about {rain:.1f} mm/h"] if rain is not None else []
                return f"Rain likely around {str(when).replace('T', ' ')} ({', '.join(details)})"
        return "No significant rain in the 48-hour forecast." if seen else "Rain forecast not available."

    @staticmethod
    def _day_condition(tmax, rain, rain_prob, wind) -> str:
        """Plain description of the forecast. Not a disease estimate."""
        if (rain or 0) >= 5 or (rain_prob or 0) >= 65:
            return "Rain likely"
        if (tmax or 0) >= 36:
            return "Hot"
        if (wind or 0) >= 20:
            return "Windy"
        if (rain or 0) >= 1 or (rain_prob or 0) >= 40:
            return "Some rain possible"
        return "Forecast incomplete" if None in (tmax, rain, wind) else "Mostly dry"

    def get_forecasting(
        self,
        location: Optional[str] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        crop: str = "Paddy (Rice)",
        growth_stage: str = "Vegetative / Tillering",
    ) -> dict:
        try:
            place = self._resolve(location, lat, lon)
            data = self._forecast(
                place,
                "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,"
                "precipitation_probability_max,wind_speed_10m_max"
                "&hourly=precipitation,precipitation_probability&forecast_days=7&timezone=auto"
            )
            daily = (data or {}).get("daily") or {}
            if not daily.get("time"):
                raise WeatherError(WEATHER_UNAVAILABLE)
        except WeatherError as exc:
            return {
                "available": False,
                "reason": exc.reason,
                "message": str(exc),
                "location": location or "",
                "weekly_forecast": [],
            }

        week = []
        for i, day in enumerate(daily["time"][:7]):
            tmax, tmin = _at(daily.get("temperature_2m_max"), i), _at(daily.get("temperature_2m_min"), i)
            rain, wind = _at(daily.get("precipitation_sum"), i), _at(daily.get("wind_speed_10m_max"), i)
            prob = _at(daily.get("precipitation_probability_max"), i)
            week.append(
                {
                    "date": day,
                    "temp_max_c": _round(tmax),
                    "temp_min_c": _round(tmin),
                    "rain_mm": _round(rain),
                    "rain_prob_pct": None if prob is None else int(prob),
                    "wind_kmh": _round(wind),
                    "condition": self._day_condition(tmax, rain, prob, wind),
                }
            )

        # The previous 30 days are recent weather, not a long-term climate normal.
        start, end = date.today() - timedelta(days=30), date.today() - timedelta(days=1)
        past = (
            self._fetch_json(
                f"https://archive-api.open-meteo.com/v1/archive?latitude={place.lat}&longitude={place.lon}"
                f"&start_date={start.isoformat()}&end_date={end.isoformat()}"
                "&daily=temperature_2m_max,precipitation_sum&timezone=auto"
            )
            or {}
        ).get("daily") or {}
        past_temps = [x for x in past.get("temperature_2m_max") or [] if x is not None]
        past_rain = [x for x in past.get("precipitation_sum") or [] if x is not None]
        past_avg = round(sum(past_temps) / len(past_temps), 1) if past_temps else None
        past_total = round(sum(past_rain), 1) if past_rain else None

        temps = [d["temp_max_c"] for d in week if d["temp_max_c"] is not None]
        rains = [d["rain_mm"] for d in week if d["rain_mm"] is not None]
        week_avg = round(sum(temps) / len(temps), 1) if temps else None
        week_rain = round(sum(rains), 1) if rains else None
        change = round(week_avg - past_avg, 1) if None not in (week_avg, past_avg) else None

        notes = []
        if week_rain is not None and week_rain >= 15:
            notes.append(f"{week_rain} mm of rain is forecast this week. Check field drainage and plan spraying around it.")
        if change is not None and abs(change) >= 2:
            word = "warmer" if change > 0 else "cooler"
            notes.append(f"This week is forecast to be {abs(change)}°C {word} than the previous 30 days.")

        outlook = self._rain_outlook(data.get("hourly") or {})
        summary = f"Forecast for {place.label}."
        summary += f" Average high {week_avg}°C over {len(temps)} days." if week_avg is not None else ""
        summary += f" Total rain {week_rain} mm." if week_rain is not None else ""
        summary += f" {outlook.rstrip('.')}."

        return {
            "available": True,
            "location": place.label,
            "crop": crop,
            "growth_stage": growth_stage,
            "rainfall_outlook": outlook,
            "notes": notes,
            "recent": {
                "days": 30,
                "avg_max_temp_c": past_avg,
                "total_rain_mm": past_total,
                "temp_change_c": change,
                "week_total_rain_mm": week_rain,
            },
            "weekly_forecast": week,
            "summary": summary,
            "source": data.get("source", SOURCE),
        }


weather_service = WeatherService()
