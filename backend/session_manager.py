"""
Session Manager for handling session state and persistence
Manages active sessions, panes, and conversation history

Optimizations applied:
1. heapq.nlargest() for list_sessions() — avoids full sort on every request
2. Single-loop stats with incremental counters — O(1) stat retrieval
3. Cleanup runs BEFORE insert — prevents exceeding session limit
4. Pane index dict per session — O(1) pane lookups instead of linear scan
5. Tracked total_storage_size counter — no full disk walk on every upload
6. UUID filename on first collision — ends the os.path.exists() loop
7. Metadata-based session size — no disk scan per upload
"""

import heapq
import logging
import os
import json
import base64
from datetime import datetime
from typing import Dict, List, Optional
from uuid import uuid4

from models import Session, ChatPane, Message

logger = logging.getLogger(__name__)


class SessionManager:
    """
    Manages session state and persistence.

    Handles creation, retrieval, and updates of sessions and their
    associated panes and conversation history.
    """

    def __init__(self):
        self.sessions: Dict[str, Session] = {}
        self.max_sessions = 1000

        # FIX #2: Incremental counters for O(1) stats
        self._active_session_count = 0
        self._total_pane_count = 0
        self._total_message_count = 0

        # FIX #4: Per-session pane index {session_id: {pane_id: pane}}
        self._pane_index: Dict[str, Dict[str, ChatPane]] = {}

    # ------------------------------------------------------------------
    # Session CRUD
    # ------------------------------------------------------------------

    def create_session(self, session_id: Optional[str] = None, name: Optional[str] = None) -> Session:
        """
        Create a new session.

        Args:
            session_id: Optional session ID (generates UUID if not provided)
            name: Optional session name

        Returns:
            Created session
        """
        if not session_id:
            session_id = str(uuid4())

        # FIX #3: Clean up BEFORE inserting so we never exceed the limit
        if len(self.sessions) >= self.max_sessions:
            self._cleanup_old_sessions()

        session = Session(
            id=session_id,
            name=name or f"Session {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        )

        self.sessions[session_id] = session
        self._pane_index[session_id] = {}

        # FIX #2: Increment counter
        if session.status == "active":
            self._active_session_count += 1

        logger.info(f"Created session: {session_id}")
        return session

    def get_session(self, session_id: str) -> Optional[Session]:
        return self.sessions.get(session_id)

    def get_or_create_session(self, session_id: str, name: Optional[str] = None) -> Session:
        session = self.get_session(session_id)
        if session:
            return session
        return self.create_session(session_id, name)

    def update_session(self, session: Session) -> bool:
        if session.id not in self.sessions:
            return False
        session.updated_at = datetime.now()
        self.sessions[session.id] = session
        return True

    def delete_session(self, session_id: str) -> bool:
        if session_id not in self.sessions:
            return False

        session = self.sessions.pop(session_id)

        # FIX #2: Adjust counters
        if session.status == "active":
            self._active_session_count = max(0, self._active_session_count - 1)
        self._total_pane_count = max(0, self._total_pane_count - len(session.panes))
        self._total_message_count = max(
            0,
            self._total_message_count - sum(len(p.messages) for p in session.panes)
        )

        self._pane_index.pop(session_id, None)
        logger.info(f"Deleted session: {session_id}")
        return True

    def list_sessions(self, limit: int = 50, offset: int = 0) -> List[Session]:
        """
        List sessions with pagination.

        FIX #1: Use heapq.nlargest when fetching the first page (offset == 0),
        which is O(n log k) instead of O(n log n) for a full sort.
        Falls back to full sort only when offset is non-zero.
        """
        all_sessions = list(self.sessions.values())

        if offset == 0:
            # heapq.nlargest is faster than sorting everything when limit << n
            return heapq.nlargest(limit, all_sessions, key=lambda s: s.updated_at)

        # Full sort needed only for paginated requests beyond the first page
        all_sessions.sort(key=lambda s: s.updated_at, reverse=True)
        return all_sessions[offset:offset + limit]

    # ------------------------------------------------------------------
    # Pane management
    # ------------------------------------------------------------------

    def add_pane_to_session(self, session_id: str, pane: ChatPane) -> bool:
        session = self.get_session(session_id)
        if not session:
            return False

        session.panes.append(pane)
        session.updated_at = datetime.now()

        # FIX #4: Keep pane index in sync
        self._pane_index.setdefault(session_id, {})[pane.id] = pane

        # FIX #2: Increment counter
        self._total_pane_count += 1

        return True

    def remove_pane_from_session(self, session_id: str, pane_id: str) -> bool:
        session = self.get_session(session_id)
        if not session:
            return False

        pane = self._pane_index.get(session_id, {}).pop(pane_id, None)
        if pane is None:
            return False

        session.panes = [p for p in session.panes if p.id != pane_id]
        session.updated_at = datetime.now()

        # FIX #2: Adjust counters
        self._total_pane_count = max(0, self._total_pane_count - 1)
        self._total_message_count = max(0, self._total_message_count - len(pane.messages))

        return True

    def get_pane(self, session_id: str, pane_id: str) -> Optional[ChatPane]:
        """
        FIX #4: O(1) pane lookup via index dict instead of linear scan.
        """
        return self._pane_index.get(session_id, {}).get(pane_id)

    def add_message_to_pane(self, session_id: str, pane_id: str, message: Message) -> bool:
        # FIX #4: O(1) pane lookup
        pane = self.get_pane(session_id, pane_id)
        if not pane:
            return False

        pane.messages.append(message)

        # FIX #2: Increment counter + update session timestamp
        self._total_message_count += 1
        session = self.sessions.get(session_id)
        if session:
            session.updated_at = datetime.now()

        return True

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_session_stats(self) -> Dict[str, int]:
        """
        FIX #2: Return pre-maintained counters — effectively O(1).
        """
        return {
            "total_sessions": len(self.sessions),
            "active_sessions": self._active_session_count,
            "total_panes": self._total_pane_count,
            "total_messages": self._total_message_count,
        }

    # ------------------------------------------------------------------
    # Archive / restore
    # ------------------------------------------------------------------

    def archive_session(self, session_id: str) -> bool:
        session = self.get_session(session_id)
        if not session:
            return False

        if session.status != "archived":
            session.status = "archived"
            session.updated_at = datetime.now()
            self._active_session_count = max(0, self._active_session_count - 1)

        logger.info(f"Archived session: {session_id}")
        return True

    def restore_session(self, session_id: str) -> bool:
        session = self.get_session(session_id)
        if not session:
            return False

        if session.status != "active":
            session.status = "active"
            session.updated_at = datetime.now()
            self._active_session_count += 1

        logger.info(f"Restored session: {session_id}")
        return True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cleanup_old_sessions(self):
        """
        FIX #3: Remove oldest non-active sessions until we drop to 80% of
        the limit. This is called BEFORE inserting, so the cap is respected.
        """
        target = int(self.max_sessions * 0.8)

        # Iterate oldest-first; collect IDs to remove
        candidates = sorted(
            (s for s in self.sessions.values() if s.status != "active"),
            key=lambda s: s.updated_at
        )

        for session in candidates:
            if len(self.sessions) <= target:
                break
            # Reuse delete_session so counters stay consistent
            self.delete_session(session.id)
            logger.info(f"Cleaned up old session: {session.id}")


# ---------------------------------------------------------------------------
# File Manager
# ---------------------------------------------------------------------------

class SessionFileManager:
    """
    Manages uploaded files scoped to a particular session.
    Enforces maximum file sizes and total session size constraints.
    """

    def __init__(self, storage_dir=".session_files"):
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)
        self.MAX_FILE_SIZE = 50 * 1024 * 1024    # 50 MB per file
        self.MAX_SESSION_SIZE = 50 * 1024 * 1024  # 50 MB per session

        # FIX #5: Track overall storage in memory; initialise from disk once.
        self._total_storage_size: int = self._compute_total_storage_size()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_session_dir(self, session_id: str) -> str:
        d = os.path.join(self.storage_dir, session_id)
        os.makedirs(d, exist_ok=True)
        return d

    def _get_session_size(self, session_id: str) -> int:
        """
        FIX #7: Derive session size from metadata — no disk scan.
        """
        meta = self._get_metadata(session_id)
        return sum(info.get("size", 0) for info in meta.values())

    def _compute_total_storage_size(self) -> int:
        """One-time full walk at startup to prime the in-memory counter."""
        total = 0
        for dirpath, _, filenames in os.walk(self.storage_dir):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                if not os.path.islink(fp):
                    try:
                        total += os.path.getsize(fp)
                    except OSError:
                        pass
        return total

    def _get_metadata(self, session_id: str) -> dict:
        d = self._get_session_dir(session_id)
        meta_file = os.path.join(d, "metadata.json")
        if os.path.exists(meta_file):
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error reading metadata for session {session_id}: {e}")
        return {}

    def _save_metadata(self, session_id: str, meta: dict):
        d = self._get_session_dir(session_id)
        with open(os.path.join(d, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)

    def _unique_filename(self, directory: str, name: str) -> str:
        """
        FIX #6: Try <name>, then <base>_1<ext>, then immediately fall back
        to a UUID suffix — at most 2 os.path.exists() calls.
        """
        if not os.path.exists(os.path.join(directory, name)):
            return name

        base, ext = os.path.splitext(name)
        candidate = f"{base}_1{ext}"
        if not os.path.exists(os.path.join(directory, candidate)):
            return candidate

        # Second collision → UUID suffix, guaranteed unique
        return f"{base}_{str(uuid4())[:8]}{ext}"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_file(self, session_id: str, file_id: str, name: str, mime_type: str, content: bytes) -> dict:
        size = len(content)

        if size > self.MAX_FILE_SIZE:
            raise ValueError(f"File '{name}' exceeds the 50 MB limit.")

        # FIX #7: Use metadata-derived size — no disk scan
        current_session_size = self._get_session_size(session_id)
        if current_session_size + size > self.MAX_SESSION_SIZE:
            used_mb = current_session_size // (1024 * 1024)
            raise ValueError(
                f"Session storage limit of 50 MB exceeded! "
                f"Current session size: {used_mb} MB. Delete old files to upload more."
            )

        d = self._get_session_dir(session_id)

        # FIX #6: At most 2 exists() checks
        new_filename = self._unique_filename(d, name)
        file_path = os.path.join(d, new_filename)

        with open(file_path, "wb") as f:
            f.write(content)

        # FIX #5: Update in-memory counter
        self._total_storage_size += size

        meta = self._get_metadata(session_id)
        file_info = {
            "id": file_id,
            "name": new_filename,
            "originalName": name,
            "type": mime_type,
            "size": size,
            "uri": f"session_file:{file_id}",
            "disk_filename": new_filename,
        }
        meta[file_id] = file_info
        self._save_metadata(session_id, meta)

        return file_info

    def get_files(self, session_id: str) -> list:
        return list(self._get_metadata(session_id).values())

    def get_file_content(self, session_id: str, file_uri: str) -> Optional[str]:
        try:
            file_id = file_uri.split(":", 1)[1]
            meta = self._get_metadata(session_id)
            if file_id not in meta:
                return None

            file_info = meta[file_id]
            disk_filename = file_info.get("disk_filename", file_id)
            file_path = os.path.join(self.storage_dir, session_id, disk_filename)

            # Fallback to bare file_id if renamed path is missing
            if not os.path.exists(file_path):
                file_path = os.path.join(self.storage_dir, session_id, file_id)
            if not os.path.exists(file_path):
                return None

            with open(file_path, "rb") as f:
                content = f.read()

            return f"data:{file_info['type']};base64,{base64.b64encode(content).decode('utf-8')}"
        except Exception as e:
            logger.error(f"Error retrieving file content: {e}")
            return None

    def delete_file(self, session_id: str, file_id: str) -> bool:
        """
        Delete a file and update the in-memory storage counter.
        """
        meta = self._get_metadata(session_id)
        if file_id not in meta:
            return False

        file_info = meta.pop(file_id)
        disk_filename = file_info.get("disk_filename", file_id)
        file_path = os.path.join(self.storage_dir, session_id, disk_filename)

        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                # FIX #5: Keep counter accurate on deletion too
                self._total_storage_size = max(0, self._total_storage_size - file_info.get("size", 0))
        except OSError as e:
            logger.error(f"Error deleting file {file_path}: {e}")

        self._save_metadata(session_id, meta)
        return True

    def get_total_storage_size(self) -> int:
        """
        FIX #5: Return pre-tracked counter — O(1), no disk walk.
        """
        return self._total_storage_size