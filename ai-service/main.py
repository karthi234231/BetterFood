import asyncio
import json
import os
import re
import base64
from decimal import Decimal
from typing import Literal
from uuid import UUID, uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartParser
from starlette.requests import ClientDisconnect
import httpx

from analysis import analyze_label
from ingredients.parser import MAX_TEXT_LENGTH
from nutrition import ConsumptionQuantity
from nutrition.consumption import MAX_MASS_OR_VOLUME, MAX_PACKET_OR_SERVING_COUNT
from recommendations import suggest_alternatives
from schemas import (
    Envelope, ErrorDetail, ErrorEnvelope, ExtractedField, FieldError,
    Health, Page, Readiness, ScanMetadata, ScanResult, Warning,
)

load_dotenv()  # Reads ai-service/.env (GEMINI_API_KEY) when present.

MAX_IMAGE = 5 * 1024 * 1024
MAX_REQUEST = 16 * 1024 * 1024
MAX_METADATA = 4096
MAX_TEXT_BODY = 128 * 1024
MAX_TEXT_RESPONSE = 4 * 1024 * 1024
TEXT_MEDIA = re.compile(r'application/json(?:\s*;\s*charset\s*=\s*(?:utf-8|"utf-8"))?', re.I)
AMOUNT_PATTERN = r"^(0|[1-9][0-9]{0,6})(\.[0-9]{1,6})?$"
text_admission = asyncio.Semaphore(2)
# Keep this bounded fixture endpoint entirely in memory.
MultiPartParser.spool_max_size = MAX_REQUEST
MEDIA_SIGNATURES = {"image/webp": b"RIFF", "image/jpeg": b"\xff\xd8\xff", "image/png": b"\x89PNG\r\n\x1a\n"}

# Gemini AI configuration. The key stays in ai-service/.env (GEMINI_API_KEY=...).
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)
GEMINI_TIMEOUT = float(os.environ.get("GEMINI_TIMEOUT", "20"))

app = FastAPI(title="FoodWise AI private service", version="1.0.0")


class ApiError(Exception):
    def __init__(self, status, code, key, fields=(), *, retryable=False):
        self.status = status
        self.detail = ErrorDetail(code=code, messageKey=key, fieldErrors=list(fields), retryable=retryable)


def locale_for(header):
    supported = []
    for entry in header.split(","):
        tag, _, parameter = entry.strip().partition(";")
        language = tag.lower().split("-", 1)[0]
        try:
            weight = float(parameter.strip().removeprefix("q=")) if parameter else 1.0
        except ValueError:
            continue
        if language in {"en", "te", "hi"} and 0 < weight <= 1:
            supported.append((weight, language))
    return max(supported, key=lambda item: item[0])[1] if supported else "en"


def context(request):
    try:
        request_id = str(UUID(request.headers.get("x-request-id", "")))
    except ValueError:
        request_id = str(uuid4())
    return request_id, locale_for(request.headers.get("accept-language", ""))


@app.middleware("http")
async def response_headers(request, call_next):
    request.state.request_id, request.state.locale = context(request)
    response = await call_next(request)
    response.headers["X-Request-Id"] = request.state.request_id
    response.headers["Content-Language"] = request.state.locale
    response.headers["Vary"] = "Accept-Language"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(ApiError)
async def api_error(request, exc):
    body = ErrorEnvelope(requestId=request.state.request_id, locale=request.state.locale,
                         error=exc.detail)
    return JSONResponse(body.model_dump(), status_code=exc.status)


def envelope(request, data, warnings=()):
    return {
        "requestId": request.state.request_id, "locale": request.state.locale,
        "warnings": list(warnings), "data": data,
    }


class TextConsumption(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    amount: str = Field(pattern=AMOUNT_PATTERN, max_length=14)
    unit: Literal["packets", "servings", "g", "mL"]


class TextAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)
    consumption: TextConsumption | None = None


def unique_json_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def reject_json_constant(_value):
    raise ValueError("Nonfinite JSON constant")


async def read_text_request(request):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_TEXT_BODY:
            raise ApiError(413, "REQUEST_TOO_LARGE", "errors.invalidInput")
        body.extend(chunk)
    raw = json.loads(body.decode("utf-8"), object_pairs_hook=unique_json_fields,
                     parse_constant=reject_json_constant)
    if isinstance(raw, dict) and isinstance(raw.get("text"), str):
        raw["text"].encode("utf-8")  # JSON escapes can encode lone surrogates.
    return TextAnalysisRequest.model_validate(raw)


@app.post(
    "/internal/v1/text-analysis", response_model=Envelope[dict],
    responses={code: {"model": ErrorEnvelope} for code in (400, 413, 415, 422, 429, 503)},
    openapi_extra={"requestBody": {"required": True, "content": {
        "application/json": {"schema": {
            "type": "object", "required": ["text"], "additionalProperties": False,
            "properties": {
                "text": {"type": "string", "minLength": 1, "maxLength": MAX_TEXT_LENGTH},
                "consumption": {"anyOf": [TextConsumption.model_json_schema(), {"type": "null"}]},
            },
        }},
    }}},
)
async def text_analysis(request: Request):
    media = request.headers.get("content-type", "").strip()
    encoding = request.headers.get("content-encoding", "identity").strip().lower()
    if not TEXT_MEDIA.fullmatch(media) or encoding != "identity":
        raise ApiError(415, "UNSUPPORTED_MEDIA_TYPE", "errors.invalidInput")
    length = request.headers.get("content-length")
    if length is not None and (not length.isascii() or not length.isdecimal()):
        raise ApiError(400, "MALFORMED_REQUEST", "errors.invalidInput")
    if length is not None and (len(length) > 18 or int(length) > MAX_TEXT_BODY):
        raise ApiError(413, "REQUEST_TOO_LARGE", "errors.invalidInput")
    if text_admission.locked():
        raise ApiError(429, "TOO_MANY_REQUESTS", "errors.tryAgain", retryable=True)
    async with text_admission:
        try:
            payload = await read_text_request(request)
        except ValidationError:
            raise ApiError(422, "INVALID_INPUT", "errors.invalidInput") from None
        except (ValueError, RecursionError, ClientDisconnect):
            raise ApiError(400, "MALFORMED_REQUEST", "errors.invalidInput") from None
        if not payload.text.strip():
            raise ApiError(422, "INVALID_INPUT", "errors.invalidInput")
        quantity = None
        if payload.consumption is not None:
            amount = Decimal(payload.consumption.amount)
            unit = payload.consumption.unit
            maximum = MAX_PACKET_OR_SERVING_COUNT if unit in {"packets", "servings"} else MAX_MASS_OR_VOLUME
            if amount > maximum:
                raise ApiError(422, "INVALID_INPUT", "errors.invalidInput")
            quantity = ConsumptionQuantity(amount, unit)
        try:
            result = await run_in_threadpool(analyze_label, payload.text, source="manual", consumption=quantity)
            response = JSONResponse(envelope(request, result.to_dict()))
        except Exception:
            # Do not send or log errors that might contain caller text.
            raise ApiError(503, "ANALYSIS_UNAVAILABLE", "errors.analysisUnavailable", retryable=True) from None
        if len(response.body) > MAX_TEXT_RESPONSE:
            raise ApiError(422, "ANALYSIS_RESULT_TOO_LARGE", "errors.invalidInput")
        return response


@app.get("/health/live", response_model=Envelope[Health])
async def live(request: Request):
    return envelope(request, Health(status="up"))


@app.get("/health/ready", response_model=Envelope[Readiness])
async def ready(request: Request):
    return envelope(request, Readiness(status="ready", capabilities={
        "ocr": "ready", "realOcr": "gemini" if GEMINI_API_KEY else "disabled",
        "freshness": "disabled", "weather": "disabled",
    }))


def too_large():
    return ApiError(413, "IMAGE_TOO_LARGE", "ocr.imageTooLarge")


async def read_parts(request):
    if request.headers.get("content-type", "").split(";", 1)[0].lower() != "multipart/form-data":
        raise ApiError(415, "UNSUPPORTED_IMAGE_TYPE", "ocr.unsupportedImage")

    async def bounded_stream():
        received = 0
        async for chunk in request.stream():
            received += len(chunk)
            if received > MAX_REQUEST:
                raise too_large()
            yield chunk

    parser = MultiPartParser(request.headers, bounded_stream(), max_files=4, max_fields=1,
                             max_part_size=MAX_METADATA)
    try:
        return await parser.parse()
    except Exception as exc:
        # Abort paths can occur before FormData exists. Close any partial uploads.
        for upload in parser.items:
            if isinstance(upload[1], UploadFile):
                await upload[1].close()
        if isinstance(exc, ApiError):
            raise
        raise ApiError(400, "MALFORMED_REQUEST", "errors.invalidInput") from None


async def validate_parts(form):
    metadata = form.getlist("metadata")
    images = form.getlist("images")
    if set(form) != {"metadata", "images"} or len(metadata) != 1:
        raise ApiError(400, "MALFORMED_REQUEST", "errors.invalidInput")
    if not 1 <= len(images) <= 3:
        raise ApiError(422, "INVALID_IMAGE_COUNT", "ocr.invalidImageCount")

    value = metadata[0]
    if isinstance(value, UploadFile):
        if value.content_type != "application/json":
            raise ApiError(400, "MALFORMED_REQUEST", "errors.invalidInput")
        value = await value.read(MAX_METADATA + 1)
    if len(value) > MAX_METADATA:
        raise ApiError(400, "MALFORMED_REQUEST", "errors.invalidInput")
    try:
        ScanMetadata.model_validate(json.loads(value))
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise ApiError(400, "MALFORMED_REQUEST", "errors.invalidInput") from None
    except ValidationError as exc:
        fields = [
            FieldError(path="/metadata/" + "/".join(map(str, item["loc"])),
                       code="INVALID_VALUE", messageKey="errors.invalidInput")
            for item in exc.errors(include_input=False)
        ]
        raise ApiError(422, "INVALID_INPUT", "errors.invalidInput", fields) from None

    for image in images:
        if not isinstance(image, UploadFile) or image.content_type not in MEDIA_SIGNATURES:
            raise ApiError(415, "UNSUPPORTED_IMAGE_TYPE", "ocr.unsupportedImage")
        if image.size is not None and image.size > MAX_IMAGE:
            raise too_large()
        signature = MEDIA_SIGNATURES[image.content_type]
        prefix = await image.read(12)
        if not prefix.startswith(signature) or (image.content_type == "image/webp" and prefix[8:12] != b"WEBP"):
            raise ApiError(415, "UNSUPPORTED_IMAGE_TYPE", "ocr.unsupportedImage")
    return images


GEMINI_PROMPT = (
    "You read packaged food labels. Extract from this label photo and answer with ONLY a JSON "
    "object, no markdown fences, using these keys: "
    '"productName" (string or null), "rawText" (all printed text you can read, as one string), '
    '"ingredientsText" (the ingredients list verbatim, or null), '
    '"allergensText" (allergen declarations verbatim, or null). '
    "Keep original language and spelling. If the image is not a readable food label, return "
    '{"productName": null, "rawText": "", "ingredientsText": null, "allergensText": null}.'
)


def gemini_extract_sync(image_bytes: bytes, mime_type: str) -> dict | None:
    """Call Gemini Vision to read a label image. Returns None when unavailable."""
    if not GEMINI_API_KEY:
        return None
    payload = {
        "contents": [{
            "parts": [
                {"text": GEMINI_PROMPT},
                {"inline_data": {"mime_type": mime_type, "data": base64.b64encode(image_bytes).decode("ascii")}},
            ],
        }],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 2048, "responseMimeType": "application/json"},
    }
    try:
        response = httpx.post(GEMINI_URL, params={"key": GEMINI_API_KEY}, json=payload,
                              timeout=GEMINI_TIMEOUT,
                              headers={"Accept": "application/json", "Content-Type": "application/json"})
        if response.status_code != 200:
            return None
        body = response.json()
        parts = body.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts).strip()
        if not text:
            return None
        # Tolerate accidental markdown fences around the JSON.
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            return None
    except (httpx.HTTPError, ValueError, KeyError, IndexError):
        return None
    return {
        "productName": _clean_text(parsed.get("productName")),
        "rawText": _clean_text(parsed.get("rawText")) or "",
        "ingredientsText": _clean_text(parsed.get("ingredientsText")),
        "allergensText": _clean_text(parsed.get("allergensText")),
    }


def _clean_text(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


@app.post(
    "/internal/v1/ocr", response_model=Envelope[ScanResult],
    responses={code: {"model": ErrorEnvelope} for code in (400, 413, 415, 422)},
    openapi_extra={"requestBody": {"required": True, "content": {"multipart/form-data": {
        "schema": {"type": "object", "required": ["images", "metadata"], "properties": {
            "images": {"type": "array", "minItems": 1, "maxItems": 3,
                       "items": {"type": "string", "format": "binary"}},
            "metadata": ScanMetadata.model_json_schema(),
        }},
        "encoding": {"metadata": {"contentType": "application/json"}},
    }}}},
)
async def scan(request: Request):
    form = await read_parts(request)
    try:
        uploads = await validate_parts(form)
    finally:
        await form.close()

    pages = []
    fields = []
    gemini_used = False
    if GEMINI_API_KEY:
        for index, image in enumerate(uploads):
            image_bytes = await image.read()
            await image.close()
            extraction = await run_in_threadpool(gemini_extract_sync, image_bytes, image.content_type)
            if extraction is None:
                continue
            gemini_used = True
            pages.append(Page(imageIndex=index, rawText=extraction["rawText"], qualityIssues=[]))
            if extraction["productName"]:
                fields.append(ExtractedField(path="/label/productName", rawText=extraction["productName"],
                                             value=extraction["productName"], confidence=None,
                                             imageIndex=index, bounds=None, requiresConfirmation=True))
            if extraction["ingredientsText"]:
                fields.append(ExtractedField(path="/label/ingredients", rawText=extraction["ingredientsText"],
                                             value=extraction["ingredientsText"], confidence=None,
                                             imageIndex=index, bounds=None, requiresConfirmation=True))
            if extraction["allergensText"]:
                fields.append(ExtractedField(path="/label/allergens", rawText=extraction["allergensText"],
                                             value=extraction["allergensText"], confidence=None,
                                             imageIndex=index, bounds=None, requiresConfirmation=True))

    if not gemini_used:
        # Explicit mock fixture, independent of uploaded image content. Clearly labeled.
        count = len(uploads)
        pages = [Page(imageIndex=index, rawText="MOCK FIXTURE · Example snack", qualityIssues=[])
                 for index in range(count)]
        fields = [ExtractedField(path="/label/productName", rawText="Example snack",
                                 value="Example snack", confidence=None, imageIndex=0, bounds=None,
                                 requiresConfirmation=True)]

    warnings = ([Warning(code="GEMINI_OCR", messageKey="ocr.geminiResult")] if gemini_used
                else [Warning(code="MOCK_OCR", messageKey="ocr.mockResult")])
    result = ScanResult(status="review_required", mock=not gemini_used,
                        messageKey="ocr.geminiResult" if gemini_used else "ocr.mockResult",
                        pages=pages, fields=fields)
    return envelope(request, result, warnings)


@app.get("/internal/v1/alternatives", response_model=Envelope[dict])
async def alternatives(request: Request, category: str | None = None, query: str | None = None):
    if (category and len(category) > 80) or (query and len(query) > 120):
        raise ApiError(422, "INVALID_INPUT", "errors.invalidInput")
    result = suggest_alternatives(category=category, query=query)
    return envelope(request, result, [Warning(code="GENERAL_GUIDANCE", messageKey="food.alternatives.guidance")])
