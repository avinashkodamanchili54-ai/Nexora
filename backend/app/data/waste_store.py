"""Crop waste for sale, the offers on it, and the commission a buyer owes. Every change names whose row it may touch."""
import uuid
from datetime import date
from typing import Dict, List, Optional

from app.data.spray_store import _run

OPEN_DAYS = 120   # an older lot has rotted or been burnt


def add(user_id: str, crop: str, kind: str, acres: Optional[float], tonnes: Optional[float], place: str, ready_on: Optional[date]) -> str:
    key = uuid.uuid4().hex
    _run(lambda run: run("""INSERT INTO public.waste_lots (lot_id, user_id, crop, kind, acres, tonnes, place, ready_on)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""", key, user_id, crop, kind, acres, tonnes, place, ready_on))
    return key


def of_farmer(user_id: str) -> List[Dict]:
    """The farmer's lots, each with its offers, the best price first. After one is accepted, only that one."""
    return _run(lambda run: run(
        """SELECT l.lot_id, l.crop, l.kind, l.acres::float, l.tonnes::float, l.place, l.ready_on, l.status, l.created_at,
                  COALESCE(jsonb_agg(jsonb_build_object('offer_id', o.offer_id, 'buyer', b.name, 'price', o.price, 'accepted', o.accepted_at IS NOT NULL,
                      'weighed_tonnes', o.weighed_tonnes, 'amount', round(o.price * o.weighed_tonnes)) ORDER BY o.price DESC, o.created_at)
                      FILTER (WHERE o.offer_id IS NOT NULL AND (l.status = 'open' OR o.accepted_at IS NOT NULL)), '[]') AS offers
           FROM public.waste_lots l LEFT JOIN public.waste_offers o USING (lot_id) LEFT JOIN public.buyers b USING (buyer_id)
           WHERE l.user_id = %s AND l.status <> 'cancelled' GROUP BY l.lot_id ORDER BY l.created_at DESC LIMIT 30""", user_id))


def cancel(user_id: str, lot_id: str) -> bool:
    return bool(_run(lambda run: run("UPDATE public.waste_lots SET status = 'cancelled' WHERE lot_id = %s AND user_id = %s AND status = 'open' RETURNING lot_id", lot_id, user_id)))


def accept(user_id: str, offer_id: str, price: float) -> bool:
    """`price` is the one the farmer saw or heard. If the buyer changed it meanwhile, nothing is accepted."""
    def work(run):
        # The lot row is locked first, so two answers cannot both win and a price cannot change under the farmer.
        lot = run("""SELECT l.lot_id FROM public.waste_lots l JOIN public.waste_offers o USING (lot_id)
                     WHERE o.offer_id = %s AND l.user_id = %s AND l.status = 'open' FOR UPDATE OF l""", offer_id, user_id)
        if not lot or not run("UPDATE public.waste_offers SET accepted_at = now() WHERE offer_id = %s AND price = %s RETURNING offer_id", offer_id, price):
            return False
        run("UPDATE public.waste_lots SET status = 'agreed' WHERE lot_id = %s", lot[0]["lot_id"])
        return True
    return _run(work)


def paid(user_id: str, lot_id: str) -> bool:
    return bool(_run(lambda run: run("UPDATE public.waste_lots SET status = 'paid' WHERE lot_id = %s AND user_id = %s AND status = 'collected' RETURNING lot_id", lot_id, user_id)))


# --- for a buyer ----------------------------------------------------------------------------

def open_lots(buyer_id: str) -> List[Dict]:
    """No name and no phone number until the farmer accepts."""
    return _run(lambda run: run(
        """SELECT l.lot_id, l.crop, l.kind, l.acres::float, l.tonnes::float, l.place, l.ready_on, o.price::float AS my_price
           FROM public.waste_lots l LEFT JOIN public.waste_offers o ON o.lot_id = l.lot_id AND o.buyer_id = %s
           WHERE l.status = 'open' AND l.created_at > now() - %s * interval '1 day' ORDER BY l.created_at DESC LIMIT 200""", buyer_id, OPEN_DAYS))


def deals(buyer_id: str) -> List[Dict]:
    return _run(lambda run: run(
        """SELECT l.lot_id, l.crop, l.kind, l.acres::float, l.tonnes::float, l.place, l.ready_on, l.status, u.name, u.phone,
                  o.price::float, o.weighed_tonnes::float, round(o.price * o.weighed_tonnes)::float AS amount, o.commission::float
           FROM public.waste_offers o JOIN public.waste_lots l USING (lot_id) JOIN public.users u ON u.user_id = l.user_id
           WHERE o.buyer_id = %s AND o.accepted_at IS NOT NULL ORDER BY o.accepted_at DESC LIMIT 200""", buyer_id))


def offer(buyer_id: str, lot_id: str, price: float) -> bool:
    def work(run):
        if not run("SELECT 1 FROM public.waste_lots WHERE lot_id = %s AND status = 'open' FOR UPDATE", lot_id):
            return False
        run("""INSERT INTO public.waste_offers (offer_id, lot_id, buyer_id, price) VALUES (%s, %s, %s, %s)
               ON CONFLICT (lot_id, buyer_id) DO UPDATE SET price = EXCLUDED.price""", uuid.uuid4().hex, lot_id, buyer_id, price)
        return True
    return _run(work)


def collected(buyer_id: str, lot_id: str, tonnes: float, rate: float) -> bool:
    """The weight is entered once. The commission is worked out here, from the price the farmer accepted."""
    def work(run):
        if not run("""UPDATE public.waste_lots l SET status = 'collected' FROM public.waste_offers o
                      WHERE l.lot_id = %s AND o.lot_id = l.lot_id AND o.buyer_id = %s AND o.accepted_at IS NOT NULL AND l.status = 'agreed'
                      RETURNING l.lot_id""", lot_id, buyer_id):
            return False
        run("UPDATE public.waste_offers SET weighed_tonnes = %s, commission = round(price * %s * %s) WHERE lot_id = %s AND buyer_id = %s",
            tonnes, tonnes, rate, lot_id, buyer_id)
        return True
    return _run(work)
