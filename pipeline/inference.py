"""
Pipelined Streaming Inference — VLM component (Phase 3).

Uses Groq's ultra-fast inference API with Llama Vision
for multimodal reasoning. Groq's custom LPU hardware
delivers first-token latency of 200-400ms — critical for
hitting the sub-500ms TTFAB target.

Falls back to Gemini Flash if Groq is not configured.

Conversation history is maintained for multi-turn context.
"""

import asyncio
import base64
import threading
import time
from profiling.metrics import tracker
from config import (
    GROQ_API_KEY, GEMINI_API_KEY,
    GROQ_MODEL, GEMINI_MODEL,
    MAX_OUTPUT_TOKENS, TEMPERATURE,
    VLM_BACKEND
)


SYSTEM_PROMPT = (
    "Real-time voice+vision assistant. "
    "You see the user's camera and hear them. "
    "Reply in 1-2 short spoken sentences. "
    "No markdown, no ellipsis, no trailing dots. "
    "End sentences with a period, question mark, or exclamation."
)


class StreamingVLM:

    def __init__(self):
        self._cancel_flag = asyncio.Event()
        self._conversation_history = []
        self._backend = VLM_BACKEND

        if self._backend == "groq" and GROQ_API_KEY:
            self._init_groq()
        elif GEMINI_API_KEY:
            self._backend = "gemini"
            self._init_gemini()
        else:
            raise RuntimeError(
                "No VLM API key found. Set GROQ_API_KEY or "
                "GEMINI_API_KEY in your .env file."
            )

        print(f"[VLM] using backend: {self._backend}")

    def _init_groq(self):
        from openai import OpenAI
        self._client = OpenAI(
            api_key=GROQ_API_KEY,
            base_url="https://api.groq.com/openai/v1"
        )
        self._model = GROQ_MODEL

    def _init_gemini(self):
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        try:
            self._gemini_model = genai.GenerativeModel(
                GEMINI_MODEL,
                system_instruction=SYSTEM_PROMPT
            )
        except TypeError:
            self._gemini_model = genai.GenerativeModel(GEMINI_MODEL)
            self._conversation_history = [
                {"role": "user", "parts": [SYSTEM_PROMPT]},
                {"role": "model", "parts": [
                    "Understood. I'll keep my responses concise and "
                    "conversational, describe what I see, and avoid "
                    "any formatting."
                ]},
            ]
        self._genai = genai

    def cancel(self):
        self._cancel_flag.set()

    def reset_cancel(self):
        self._cancel_flag.clear()

    async def generate_streaming(
        self,
        transcript: str,
        keyframes_b64: list,
        token_callback=None
    ) -> str:
        self.reset_cancel()
        tracker.start("vlm_inference")
        tracker.start("vlm_ttfab")

        if self._backend == "groq":
            return await self._generate_groq(
                transcript, keyframes_b64, token_callback
            )
        else:
            return await self._generate_gemini(
                transcript, keyframes_b64, token_callback
            )

    async def _generate_groq(
        self, transcript, keyframes_b64, token_callback
    ):
        """Stream response from Groq's LPU inference."""
        content_parts = []

        for img_b64 in keyframes_b64:
            content_parts.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{img_b64}"
                }
            })

        content_parts.append({
            "type": "text",
            "text": transcript
        })

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        for turn in self._conversation_history[-6:]:
            messages.append(turn)

        messages.append({"role": "user", "content": content_parts})

        full_response = []
        first_token = True
        loop = asyncio.get_event_loop()

        try:
            chunk_queue = asyncio.Queue()

            def _call_groq():
                try:
                    stream = self._client.chat.completions.create(
                        model=self._model,
                        messages=messages,
                        max_tokens=MAX_OUTPUT_TOKENS,
                        temperature=TEMPERATURE,
                        stream=True
                    )
                    for chunk in stream:
                        delta = chunk.choices[0].delta
                        if delta and delta.content:
                            loop.call_soon_threadsafe(
                                chunk_queue.put_nowait,
                                delta.content
                            )
                except Exception as exc:
                    loop.call_soon_threadsafe(
                        chunk_queue.put_nowait, exc
                    )
                finally:
                    loop.call_soon_threadsafe(
                        chunk_queue.put_nowait, None
                    )

            threading.Thread(target=_call_groq, daemon=True).start()

            while True:
                if self._cancel_flag.is_set():
                    print("[VLM] generation cancelled by barge-in")
                    break

                text_chunk = await chunk_queue.get()

                if text_chunk is None:
                    break
                if isinstance(text_chunk, Exception):
                    raise text_chunk
                if self._cancel_flag.is_set():
                    break

                if first_token:
                    ttfab = tracker.stop("vlm_ttfab")
                    print(f"[VLM] first token in {ttfab:.0f}ms")
                    first_token = False

                full_response.append(text_chunk)
                if token_callback:
                    await token_callback(text_chunk)

        except Exception as e:
            print(f"[VLM] error during generation: {e}")
            error_msg = (
                "Sorry, I had trouble processing that. "
                "Could you try again?"
            )
            if token_callback:
                await token_callback(error_msg)
            return error_msg

        response_text = "".join(full_response)
        elapsed = tracker.stop("vlm_inference")
        print(
            f"[VLM] full response in {elapsed:.0f}ms: "
            f"'{response_text[:80]}...'"
        )

        self._conversation_history.append({
            "role": "user",
            "content": transcript
        })
        self._conversation_history.append({
            "role": "assistant",
            "content": response_text
        })

        if len(self._conversation_history) > 12:
            self._conversation_history = \
                self._conversation_history[-12:]

        return response_text

    async def _generate_gemini(
        self, transcript, keyframes_b64, token_callback
    ):
        """Stream response from Gemini (fallback)."""
        import google.generativeai as genai

        content_parts = []
        for img_b64 in keyframes_b64:
            content_parts.append({
                "mime_type": "image/jpeg",
                "data": base64.b64decode(img_b64)
            })
        content_parts.append(transcript)

        self._conversation_history.append({
            "role": "user",
            "parts": content_parts
        })

        if len(self._conversation_history) > 12:
            self._conversation_history = \
                self._conversation_history[-12:]

        full_response = []
        first_token = True
        loop = asyncio.get_event_loop()

        try:
            response = await loop.run_in_executor(
                None,
                lambda: self._gemini_model.generate_content(
                    self._conversation_history,
                    generation_config=genai.types.GenerationConfig(
                        max_output_tokens=MAX_OUTPUT_TOKENS,
                        temperature=TEMPERATURE,
                    ),
                    stream=True
                )
            )

            chunk_queue = asyncio.Queue()

            def _read_stream():
                try:
                    for c in response:
                        loop.call_soon_threadsafe(
                            chunk_queue.put_nowait, c
                        )
                except Exception as exc:
                    loop.call_soon_threadsafe(
                        chunk_queue.put_nowait, exc
                    )
                finally:
                    loop.call_soon_threadsafe(
                        chunk_queue.put_nowait, None
                    )

            threading.Thread(
                target=_read_stream, daemon=True
            ).start()

            while True:
                if self._cancel_flag.is_set():
                    print("[VLM] generation cancelled by barge-in")
                    break

                chunk = await chunk_queue.get()
                if chunk is None:
                    break
                if isinstance(chunk, Exception):
                    raise chunk
                if self._cancel_flag.is_set():
                    break

                if chunk.text:
                    if first_token:
                        ttfab = tracker.stop("vlm_ttfab")
                        print(f"[VLM] first token in {ttfab:.0f}ms")
                        first_token = False

                    full_response.append(chunk.text)
                    if token_callback:
                        await token_callback(chunk.text)

        except Exception as e:
            print(f"[VLM] error during generation: {e}")
            error_msg = (
                "Sorry, I had trouble processing that. "
                "Could you try again?"
            )
            if token_callback:
                await token_callback(error_msg)
            return error_msg

        response_text = "".join(full_response)
        elapsed = tracker.stop("vlm_inference")
        print(
            f"[VLM] full response in {elapsed:.0f}ms: "
            f"'{response_text[:80]}...'"
        )

        self._conversation_history.append({
            "role": "model",
            "parts": [response_text]
        })

        return response_text

    def clear_history(self):
        self._conversation_history.clear()