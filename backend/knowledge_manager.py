import json
import os
import asyncio
import logging
import re
import difflib
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from models import Message

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

_MIN_FACT_LENGTH = 10
_MIN_MESSAGE_LENGTH = 20
_SIMILARITY_THRESHOLD = 0.85

# Facts whose text (lowercased) starts with any of these are discarded as
# transient, speculative, or non-personal.
_SKIP_PREFIXES = (
    "user is interested in news about",
    "user is not ",
    "user is unknown",
    "user might",
    "user could",
    "user may ",
    "user is likely",
    "user is aware of",
    "user is probably",
    "user is familiar with",
    "user is interested in current",
    "user is interested in breaking",
    "user is interested in top",
    "user is interested in latest",
    "user is interested in sports",
    "user is interested in entertainment",
    "user is interested in finance",
    "user is interested in politics",
    "user is interested in technology",
    "user is interested in health",
    "user is interested in climate",
    "user might want",
)

# Extraction is only attempted when the message contains personal language
_PERSONAL_INDICATORS = frozenset([
    "i ", "i'm", "im ", "i am", "my ", "mine", "we ", "our ",
    "i've", "i'll", "i was", "i have", "i work", "i study",
    "i use", "i like", "i need", "i want", "i built", "i created",
    "i'm working", "my name", "my project", "my team", "i'm building",
    "i'm developing", "i'm learning", "i'm studying", "i'm a ",
])


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


# ─────────────────────────────────────────────────────────────────────────────
# KnowledgeManager
# ─────────────────────────────────────────────────────────────────────────────

class KnowledgeManager:
    """
    Stores and retrieves permanent facts about the user across conversations.

    Fact schema (each entry in self.facts):
    {
        "text":       "User's name is Farheen Patel",
        "added_at":   "2026-01-15T10:30:00",
        "source":     "conversation_extract" | "migrated",
        "confidence": "high" | "medium" | "low"
    }
    """

    def __init__(self, file_path: str = "knowledge_vault.json"):
        self.file_path = file_path
        self.facts: List[Dict[str, Any]] = self._load_facts()
        self._lock = asyncio.Lock()
        self._facts_dirty = False

        # One-time startup cleanup
        self._migrate_facts_if_needed()
        self._deduplicate_facts()

    # ─────────────────────────────────────────────
    # I/O
    # ─────────────────────────────────────────────

    def _load_facts(self) -> List[Dict[str, Any]]:
        """Synchronous load at startup — not in the async path."""
        if not os.path.exists(self.file_path):
            return []
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("facts", [])
        except Exception as e:
            logger.error(f"Error loading knowledge vault: {e}")
            return []

    def _write_facts_sync(self) -> None:
        """Pure synchronous write, intended to run inside asyncio.to_thread()."""
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump({"facts": self.facts}, f, indent=2, ensure_ascii=False)

    async def _save_facts(self) -> None:
        """
        Async-safe write. Uses asyncio.to_thread() so the event loop is never
        blocked. No-ops when nothing has changed (_facts_dirty == False).
        """
        async with self._lock:
            if not self._facts_dirty:
                return
            try:
                await asyncio.to_thread(self._write_facts_sync)
                self._facts_dirty = False
                logger.debug("Knowledge vault saved to disk.")
            except Exception as e:
                logger.error(f"Error saving knowledge vault: {e}")

    # ─────────────────────────────────────────────
    # Migration (run once at startup)
    # ─────────────────────────────────────────────

    def _migrate_facts_if_needed(self) -> None:
        """
        Upgrades legacy flat-string facts to the structured dict schema.
        Safe to call on an already-migrated vault (no-op for dict entries).
        """
        migrated = False
        for i, fact in enumerate(self.facts):
            if isinstance(fact, str):
                self.facts[i] = {
                    "text": fact,
                    "added_at": "2026-01-01T00:00:00",
                    "source": "migrated",
                    "confidence": "medium",
                }
                migrated = True

        if migrated:
            self._facts_dirty = True
            logger.info("Knowledge vault: migrated legacy string facts to structured format.")

    # ─────────────────────────────────────────────
    # Quality Filtering
    # ─────────────────────────────────────────────

    def _is_low_quality_fact(self, text: str) -> bool:
        """
        Returns True for transient, speculative, negative, or non-personal facts.
        These should never be written to permanent storage.
        """
        normalized = text.lower().strip()
        return any(normalized.startswith(prefix) for prefix in _SKIP_PREFIXES)

    def _is_near_duplicate(self, text: str) -> bool:
        """
        Returns True if this fact is semantically near-identical to an
        already-stored fact. Uses difflib SequenceMatcher (ratio >= 0.85).
        """
        text_lower = text.lower().strip()
        for existing in self.facts:
            existing_text = existing.get("text", "").lower().strip()
            ratio = difflib.SequenceMatcher(None, text_lower, existing_text).ratio()
            if ratio >= _SIMILARITY_THRESHOLD:
                return True
        return False

    # ─────────────────────────────────────────────
    # Deduplication (runs only when facts change)
    # ─────────────────────────────────────────────

    def _deduplicate_facts(self) -> None:
        """
        Removes near-duplicate facts using a single index-based pass.
        Rebuilds the list exactly once at the end (avoids O(n²) removals).
        Should only be called after fact additions, never on every prompt.
        """
        seen_texts: List[str] = []
        keep_indexes: List[int] = []

        for i, fact in enumerate(self.facts):
            text = fact.get("text", "").lower().strip()
            if not text:
                continue

            is_dup = any(
                difflib.SequenceMatcher(None, text, seen).ratio() >= _SIMILARITY_THRESHOLD
                for seen in seen_texts
            )
            if not is_dup:
                seen_texts.append(text)
                keep_indexes.append(i)

        before = len(self.facts)
        self.facts = [self.facts[i] for i in keep_indexes]
        removed = before - len(self.facts)

        if removed > 0:
            self._facts_dirty = True
            logger.info(
                f"Deduplication: removed {removed} redundant facts. "
                f"Remaining: {len(self.facts)}"
            )

    # ─────────────────────────────────────────────
    # Extraction Guard
    # ─────────────────────────────────────────────

    def _should_extract_facts(self, content: str) -> bool:
        """
        Returns True only when the message is long enough AND contains
        personal language that suggests there may be extractable facts.
        Prevents wasting LLM API calls on short or impersonal messages.
        """
        stripped = content.strip()
        if len(stripped) < _MIN_MESSAGE_LENGTH:
            return False
        content_lower = stripped.lower()
        return any(indicator in content_lower for indicator in _PERSONAL_INDICATORS)

    # ─────────────────────────────────────────────
    # Context Injection
    # ─────────────────────────────────────────────

    def get_knowledge_context(self) -> str:
        """
        Returns a formatted string of the Knowledge Vault for injection into
        LLM system prompts. Does NOT run deduplication — that only runs on writes.
        """
        if not self.facts:
            return ""

        context = (
            "[[SYSTEM METADATA: USER PROFILE REFERENCE]]\n"
            "Below is a JSON object containing established facts about the user. "
            "You may reference these facts ONLY if strictly necessary to answer the "
            "user's specific questions about themselves.\n"
            "DO NOT assume these traits for yourself. You are the AI Assistant. "
            "The user is the human described below.\n\n"
            "```json\n{\n"
            '  "user": {\n'
            '    "known_facts": [\n'
        )

        json_facts = []
        for entry in self.facts:
            text = entry.get("text", "")
            # Strip common redundant prefixes for cleaner injection
            safe = (
                text
                .replace("User is ", "")
                .replace("User has ", "")
                .replace("User ", "")
                .strip()
            )
            safe = safe.replace('"', '\\"')
            json_facts.append(f'      "{safe}"')

        context += ",\n".join(json_facts)
        context += (
            "\n    ]\n"
            "  }\n"
            "}\n```\n"
            "[[END SYSTEM METADATA]]\n"
        )
        return context

    # ─────────────────────────────────────────────
    # Fact Extraction
    # ─────────────────────────────────────────────

    async def extract_and_store_facts(self, messages: List[Message], registry) -> None:
        """
        Extracts permanent user facts from the most recent conversation turn
        and stores them in the vault.

        Guards applied (in order):
        1. Skip if last message is not from the user.
        2. Skip if message is too short or contains no personal language.
        3. Call lightweight LLM (Groq Llama → Gemini Flash → any available).
        4. Discard low-quality / transient / speculative extracted facts.
        5. Discard near-duplicates before appending.
        6. Run deduplication pass after batch insert.
        7. Save to disk only if facts actually changed (dirty flag).
        """
        if not messages or messages[-1].role != "user":
            return

        last_content = messages[-1].content

        # Guard: skip short / impersonal messages
        if not self._should_extract_facts(last_content):
            logger.debug("Skipping fact extraction: message too short or impersonal.")
            return

        # Build recent exchange block for the extractor prompt
        recent_text = f"USER: {last_content}"
        if len(messages) > 1 and messages[-2].role == "assistant":
            recent_text = f"ASSISTANT: {messages[-2].content}\n" + recent_text

        prompt = (
            "You are a background Knowledge Extractor. Analyze the following conversational "
            "exchange and extract ONLY permanent, concrete facts about the user.\n\n"
            "GOOD examples:\n"
            "  - \"User's name is Farheen Patel\"\n"
            "  - \"User is in their 3rd semester of a Bachelor's in AI/ML\"\n"
            "  - \"User is building a project called SmartQuery\"\n"
            "  - \"User prefers dark mode\"\n\n"
            "BAD examples (DO NOT extract these):\n"
            "  - \"User is interested in news about flight tickets\" (transient search topic)\n"
            "  - \"User is not directly connected to a news feed\" (negative/speculative)\n"
            "  - \"User is likely a student\" (speculative)\n"
            "  - \"User is familiar with linear algebra\" (too vague)\n"
            "  - \"User might want news updates\" (speculative)\n\n"
            "STRICT RULES:\n"
            "- Only extract facts that are explicitly stated by the user.\n"
            "- Do NOT infer, speculate, or assume.\n"
            "- Do NOT extract transient topics, search queries, or news interests.\n"
            "- Do NOT extract negative statements.\n"
            "- Return a raw JSON array of strings. Example: [\"Fact 1\", \"Fact 2\"]\n"
            "- If no permanent facts are present, return an empty array: []\n"
            "- Do NOT wrap output in markdown code blocks.\n\n"
            f"EXCHANGE:\n{recent_text}"
        )

        try:
            # Provider priority: Groq (fast/cheap) → Google Gemini → any available
            adapter = registry.get_adapter("groq")
            model_id = "llama-3.1-8b-instant"

            if not adapter:
                adapter = registry.get_adapter("google")
                model_id = "gemini-flash-latest"

            if not adapter:
                available = registry.list_providers()
                if not available:
                    logger.warning("Fact extraction skipped: no providers configured.")
                    return
                provider_id = available[0]
                adapter = registry.get_adapter(provider_id)
                model_id = "llama-3.1-8b-instant"

            summary_messages = [Message(role="user", content=prompt)]
            output = ""

            async for event in adapter.stream(
                summary_messages, model_id, "extractor",
                temperature=0.1, max_tokens=400
            ):
                if event.type == "token":
                    output += event.data.token
                elif event.type == "final":
                    output = event.data.content
                    break

            # Parse JSON array from response
            match = re.search(r'\[.*?\]', output, re.DOTALL)
            if not match:
                logger.debug("Fact extractor returned no JSON array.")
                return

            new_facts: List[Any] = json.loads(match.group(0))
            if not isinstance(new_facts, list) or not new_facts:
                return

            added_any = False
            for fact in new_facts:
                if not isinstance(fact, str):
                    continue
                fact = fact.strip()
                if len(fact) < _MIN_FACT_LENGTH:
                    continue
                if self._is_low_quality_fact(fact):
                    logger.debug(f"Discarded low-quality fact: {fact!r}")
                    continue
                if self._is_near_duplicate(fact):
                    logger.debug(f"Discarded near-duplicate fact: {fact!r}")
                    continue

                self.facts.append({
                    "text": fact,
                    "added_at": _utcnow(),
                    "source": "conversation_extract",
                    "confidence": "high",
                })
                self._facts_dirty = True
                added_any = True

            if added_any:
                # Run deduplication only when new facts were added
                self._deduplicate_facts()
                await self._save_facts()
                logger.info(
                    f"Knowledge Vault updated. Total facts: {len(self.facts)}"
                )

        except Exception as e:
            logger.warning(f"Fact extraction failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Global singleton
# ─────────────────────────────────────────────────────────────────────────────

knowledge_manager = KnowledgeManager()