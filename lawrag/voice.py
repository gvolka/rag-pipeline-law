"""The phone line. Twilio turns speech into text and reads the answers out loud."""
import logging
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from urllib.parse import parse_qsl

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from twilio.request_validator import RequestValidator
from twilio.twiml.voice_response import VoiceResponse

from . import answer, config, search

GREETING = "Hello, you've reached the automated document assistant. I can't give legal advice."
WAIT = 8  # seconds per request, since Twilio hangs up after 15
VOICE = "Polly.Joanna"
MAX_WAITS = 6
MAX_QUESTIONS = 10  # per call, since every answer costs money
KEEP_CALLS = 3600  # seconds
DONE = re.compile(r"(no|nope|no thanks|no thank you|nothing else|that's all|that is all|goodbye|bye)( thanks| thank you| bye| goodbye)?")

log = logging.getLogger("uvicorn.error")
workers = ThreadPoolExecutor(4)
calls = {}  # call ID -> Call


@dataclass
class Call:
    job: Future | None = None
    waits: int = 0
    questions: int = 0
    started: float = field(default_factory=time.monotonic)


def twiml(reply):
    return Response(str(reply), media_type="text/xml")


def listen(reply, prompt):
    """Ask something and send what the caller says to /voice/question."""
    names = ", ".join(doc["title"].replace(" / ", " ") for doc in config.sources())
    for text in (prompt, "Sorry, I didn't hear anything. What would you like to know?"):
        reply.gather(input="speech", action="/voice/question", speech_timeout="auto", language="en-US",
                     hints=names).say(text, voice=VOICE)
    return goodbye(reply)


def goodbye(reply):
    reply.say("Goodbye.", voice=VOICE)
    reply.hangup()
    return twiml(reply)


def find_answer(client, asked):
    with search.one_at_a_time:
        hits = search.search(client, asked)
    *_, (_, result) = answer.stream(asked, hits, spoken=True)
    return result


def source(cited):
    return f"That is from {cited['title'].replace(' / ', ' and ')}, page {cited['page']}."


async def from_twilio(request: Request):
    """The form Twilio sent. Its signature is checked first, so nobody else can use the line."""
    phone = config.phone()
    if not phone:
        raise HTTPException(404)
    url, token = phone
    form = dict(parse_qsl((await request.body()).decode(errors="replace"), keep_blank_values=True))
    signature = request.headers.get("X-Twilio-Signature", "")
    if not RequestValidator(token).validate(url + request.url.path, form, signature):
        raise HTTPException(403)
    return form


router = APIRouter(dependencies=[Depends(from_twilio)])


@router.post("/voice")
def start():
    for sid in [sid for sid, call in calls.copy().items() if time.monotonic() - call.started > KEEP_CALLS]:
        calls.pop(sid, None)
    reply = VoiceResponse()
    reply.say(GREETING, voice=VOICE)
    return listen(reply, "What would you like to know?")


@router.post("/voice/question")
def question(request: Request, form: dict = Depends(from_twilio)):
    """Look for the answer in the background, so a slow one doesn't end the call."""
    reply = VoiceResponse()
    asked = form.get("SpeechResult", "").strip()
    if not asked:
        return listen(reply, "Sorry, I didn't catch that. Could you say it again?")
    if DONE.fullmatch(" ".join(re.sub(r"[^a-z' ]", " ", asked.lower()).split())):
        return goodbye(reply)
    call = calls.setdefault(form.get("CallSid"), Call())
    if call.questions >= MAX_QUESTIONS:
        reply.say("That was the last question for this call. You can call again to ask more.", voice=VOICE)
        return goodbye(reply)
    call.questions += 1
    call.job, call.waits = workers.submit(find_answer, request.app.state.index, asked), 0
    reply.say("One moment, I'm checking the documents.", voice=VOICE)
    reply.redirect("/voice/answer")
    return twiml(reply)


@router.post("/voice/answer")
def give_answer(form: dict = Depends(from_twilio)):
    reply = VoiceResponse()
    call = calls.get(form.get("CallSid"))
    if not call or not call.job:  # the app was restarted during the call
        return listen(reply, "Sorry, I lost your question. Could you say it again?")
    wait([call.job], timeout=WAIT)
    if not call.job.done():
        call.waits += 1
        if call.waits >= MAX_WAITS:
            return listen(reply, "Sorry, that is taking too long. You can try another question.")
        reply.say("Still looking.", voice=VOICE)
        reply.redirect("/voice/answer")
        return twiml(reply)
    try:
        result = call.job.result()
    except Exception as e:  # the caller hears an apology, the reason goes to the log
        log.error("phone question failed: %s", e)
        return listen(reply, "Sorry, something went wrong. You can try another question.")
    reply.say(result.text, voice=VOICE)
    if result.citations:
        reply.say(source(result.citations[0]), voice=VOICE)
    return listen(reply, "Is there anything else?")
