# -*- coding: utf-8 -*-
"""The answer comes in the language of the question, whatever was spoken before."""
import asyncio
from types import SimpleNamespace as NS

import pytest

from app.services import call_safety
from app.services.sarvam_service import SarvamService
from app.services.spoken_language import follow

ALL = ("te", "hi", "en", "ta", "kn")


@pytest.mark.parametrize("text, current, spoken", [
    ("How much urea should I use for paddy?", "te", "en"),
    ("హౌ మచ్ యూరియా షుడ్ ఐ యూజ్ ఫర్ ప్యాడీ", "te", "en"),          # Chrome listening for Telugu
    ("వాట్ ఈజ్ ద వెదర్ టుడే", "te", "en"),
    ("व्हाट इज द वेदर टुडे", "hi", "en"),
    ("వరికి ఎకరానికి ఎంత యూరియా వేయాలి", "en", "te"), ("मेरी फसल में कीड़ा लगा है", "te", "hi"), ("என் பயிரில் பூச்சி உள்ளது", "te", "ta"),
    ("నా పొలంలో వరి పంటకు ఏ మందు వాడాలి", "te", "te"), ("మీ పేరు ఏమిటి చెప్పండి", "te", "te"),
    ("ఇంగ్లీష్ లో మాట్లాడు", "te", "en"), ("speak in Telugu", "en", "te"),
    ("yes", "te", "te"), ("ok save", "te", "te"), ("79", "te", "te"), ("అవును", "en", "en"), ("Mancozeb 75 WP", "te", "te"),
])
def test_the_language_follows_the_farmer(text, current, spoken):
    assert follow(text, current, ALL) == spoken


def test_a_telugu_answer_to_an_english_question_is_caught():
    assert call_safety.problem_with("మీ పంటకు నీరు పెట్టండి.", "en", set()) == "language"
    assert call_safety.problem_with("Water your crop in the morning.", "en", set()) is None


@pytest.mark.parametrize("said, code, spoken, asks", [
    ("how much water for paddy", "en-IN", "en", ["unknown"]),
    ("వరికి ఎంత నీరు కావాలి", "te-IN", "te", ["unknown"]),
    ("yes", "en-IN", "", ["unknown", "te-IN"]),                    # too short to tell: heard again in the language of the call
    ("koi bhi baat hai yeh", "mr-IN", "", ["unknown", "te-IN"]),
])
def test_the_phone_finds_the_language(monkeypatch, said, code, spoken, asks):
    service, sent = SarvamService(), []

    async def call(name, make_request):
        make_request(NS(speech_to_text=NS(transcribe=lambda **k: sent.append(k["language_code"]))))
        return NS(transcript=said, language_code=code)
    monkeypatch.setattr(service, "_call", call)
    heard = asyncio.run(service.transcribe(b"x", "audio/wav", "te"))
    assert heard == said and heard.language == spoken and sent == asks
