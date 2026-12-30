"""Single-model OpenAI text endpoints. Serialize access to one mutable KV."""
import asyncio
import json
from pathlib import Path
import time
from typing import Literal
from uuid import uuid4
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ConfigDict
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    max_tokens: int = Field(64, ge=1)
    temperature: float = Field(.7, ge=0, le=2)
    top_p: float = Field(.95, gt=0, le=1)
    stream: bool = False
    seed: int | None = Field(None, ge=0, le=4294967295)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class Chat(Options):
    messages: list[Message] = Field(min_length=1)


class Completion(Options):
    prompt: str = Field(min_length=1)


def create(engine):
    app = FastAPI(title="ForgeLLM")
    lock = asyncio.Lock()
    name = Path(engine.meta["path"]).stem
    created = int(time.time())

    @app.get("/v1/models")
    def models():
        return dict(object="list", data=[dict(id=name, object="model", created=created,
                                               owned_by="local")])

    async def respond(req, chat):
        if req.model != name:
            raise HTTPException(404, "Model is not loaded")
        uid = ("chatcmpl-" if chat else "cmpl-")+uuid4().hex
        now = int(time.time())

        def packet(text, reason=None, streaming=False, role=False):
            choice = dict(index=0, finish_reason=reason)
            kind = "text_completion"
            if chat:
                kind = "chat.completion.chunk" if streaming else "chat.completion"
                message = {} if reason and streaming else dict(content=text)
                if role or not streaming:
                    message["role"] = "assistant"
                choice["delta" if streaming else "message"] = message
            else:
                choice["text"] = text
            return dict(id=uid, object=kind, created=now, model=name, choices=[choice])

        def generate():
            # Tokenize under the same lock as inference. Each request supplies
            # its own full history; only matching token IDs may be reused.
            prompt = engine.prompt([m.model_dump() for m in req.messages]) if chat else req.prompt
            yield from engine.stream(prompt, req.max_tokens, req.temperature, req.top_p, req.seed)

        async def events():
            async with lock:
                gen = generate()
                try:
                    if chat:
                        yield "data: "+json.dumps(packet("", streaming=True, role=True))+"\n\n"
                    async for text in iterate_in_threadpool(gen):
                        if text:
                            yield "data: "+json.dumps(packet(text, streaming=True))+"\n\n"
                    yield "data: "+json.dumps(packet("", engine.stats["finish_reason"], True))+"\n\n"
                except (MemoryError, ValueError, RuntimeError) as exc:
                    yield "data: "+json.dumps({"error": {"message": str(exc)}})+"\n\n"
                finally:
                    gen.close()
            yield "data: [DONE]\n\n"

        if req.stream:
            return StreamingResponse(events(), media_type="text/event-stream")
        async with lock:
            try:
                text = await run_in_threadpool(lambda: "".join(generate()))
            except (ValueError, MemoryError, RuntimeError) as exc:
                raise HTTPException(400 if isinstance(exc, ValueError) else 503, str(exc))
            stats = engine.stats
            result = packet(text, stats["finish_reason"])
            p, c = stats["prompt_tokens"], stats["completion_tokens"]
            result["usage"] = dict(prompt_tokens=p, completion_tokens=c, total_tokens=p+c)
            return result

    @app.post("/v1/chat/completions")
    async def chat_completion(request: Chat):
        return await respond(request, True)

    @app.post("/v1/completions")
    async def completion(request: Completion):
        return await respond(request, False)

    return app
