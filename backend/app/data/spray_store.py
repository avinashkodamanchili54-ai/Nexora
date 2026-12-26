"""The spray diary, the crop buyers, and which farmer agreed to show the diary to which buyer."""
import json
import secrets
import uuid
from datetime import date
from typing import Dict, List, Optional

import psycopg2

from app.data import store

SHOWN_DAYS = 365   # one crop year


def _run(work):
    try:
        with store.database() as run:
            return work(run)
    except psycopg2.Error as exc:   # for example, 014_spray_diary.sql has not been run yet
        raise store.DatabaseUnavailable(type(exc).__name__) from exc


def save(user_id: str, crop: str, product: str, sprayed_on: date, acres: Optional[float], source: str) -> str:
    key = uuid.uuid4().hex
    _run(lambda run: run("""INSERT INTO public.sprays (spray_id, user_id, crop, product, sprayed_on, acres, source)
                            VALUES (%s, %s, %s, %s, %s, %s, %s)""", key, user_id, crop, product, sprayed_on, acres, source))
    return key


def of_farmer(user_id: str, limit: int = 100) -> List[Dict]:
    return _run(lambda run: run("""SELECT spray_id, crop, product, sprayed_on, acres::float, source, created_at FROM public.sprays
                                   WHERE user_id = %s AND removed_at IS NULL ORDER BY sprayed_on DESC, created_at DESC LIMIT %s""", user_id, limit))


def remove(user_id: str, spray_id: str) -> bool:
    return bool(_run(lambda run: run("""UPDATE public.sprays SET removed_at = now() WHERE spray_id = %s AND user_id = %s
                                        AND removed_at IS NULL RETURNING spray_id""", spray_id, user_id)))


# --- buyers ---------------------------------------------------------------------------------

def buyer_of(user_id: str) -> Optional[Dict]:
    rows = _run(lambda run: run("SELECT buyer_id, name, code, avoid FROM public.buyers WHERE user_id = %s", user_id))
    return rows[0] if rows else None


def buyer_by_code(code: str) -> Optional[Dict]:
    rows = _run(lambda run: run("SELECT buyer_id, name FROM public.buyers WHERE code = %s", code))
    return rows[0] if rows else None


def save_buyer(user_id: str, name: str, avoid: List[str]) -> Dict:
    def work(run):
        # A code already taken is very unlikely, and would only ask the buyer to press save again.
        return run("""INSERT INTO public.buyers (buyer_id, user_id, name, code, avoid) VALUES (%s, %s, %s, %s, %s)
                      ON CONFLICT (user_id) DO UPDATE SET name = EXCLUDED.name, avoid = EXCLUDED.avoid
                      RETURNING buyer_id, name, code, avoid""",
                   uuid.uuid4().hex, user_id, name, str(secrets.randbelow(900000) + 100000), json.dumps(avoid))[0]
    return _run(work)


def share(user_id: str, buyer_id: str) -> None:
    _run(lambda run: run("INSERT INTO public.buyer_farmers (buyer_id, user_id) VALUES (%s, %s) ON CONFLICT DO NOTHING", buyer_id, user_id))


def stop_sharing(user_id: str, buyer_id: str = "") -> int:
    """With no buyer_id, stops for every buyer."""
    return len(_run(lambda run: run("DELETE FROM public.buyer_farmers WHERE user_id = %s AND (%s = '' OR buyer_id = %s) RETURNING buyer_id",
                                    user_id, buyer_id, buyer_id)))


def shared_with(user_id: str) -> List[Dict]:
    return _run(lambda run: run("""SELECT b.buyer_id, b.name, b.avoid, f.agreed_at FROM public.buyer_farmers f JOIN public.buyers b USING (buyer_id)
                                   WHERE f.user_id = %s ORDER BY f.agreed_at""", user_id))


def farmers_of(buyer_id: str) -> List[Dict]:
    """Only farmers who agreed, only their name and diary: no phone number, place or farm outline."""
    return _run(lambda run: run(
        """SELECT u.user_id AS farmer_id, u.name, f.agreed_at,
                  COALESCE(jsonb_agg(jsonb_build_object('crop', s.crop, 'product', s.product, 'sprayed_on', s.sprayed_on, 'acres', s.acres,
                      'told_on', s.created_at::date) ORDER BY s.sprayed_on DESC) FILTER (WHERE s.spray_id IS NOT NULL AND s.removed_at IS NULL), '[]') AS sprays,
                  COUNT(s.removed_at) AS removed
           FROM public.buyer_farmers f JOIN public.users u USING (user_id)
           LEFT JOIN public.sprays s ON s.user_id = u.user_id AND s.sprayed_on > current_date - %s
           WHERE f.buyer_id = %s GROUP BY u.user_id, u.name, f.agreed_at ORDER BY u.name""", SHOWN_DAYS, buyer_id))
