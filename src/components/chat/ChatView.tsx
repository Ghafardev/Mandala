import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ModelRuntimePanel } from './ModelRuntimePanel';
import { SessionRail } from './SessionRail';
import { ThreadPanel } from './ThreadPanel';
import {
  createChatSession,
  deleteChatSession,
  listChatSessions,
  updateChatSession,
  type ChatSession,
  type KernelRunRef,
} from '../../lib/chat';
import type { ModelRecord } from '../../lib/models';

interface ChatViewProps {
  onLogMessage: (message: string) => void;
  attachedRun?: KernelRunRef | null;
  onClearAttachedRun?: () => void;
}

export const ChatView: React.FC<ChatViewProps> = ({
  onLogMessage,
  attachedRun = null,
  onClearAttachedRun,
}) => {
  const [readyModel, setReadyModel] = useState<ModelRecord | null>(null);
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [loadingSessions, setLoadingSessions] = useState(false);
  const [sessionError, setSessionError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Keyed on the id, not the record: refreshing the model list hands back a new
  // object for the same model, and that must not replace the open thread.
  const readyModelId = readyModel?.id ?? null;
  const readyModelRef = useRef<ModelRecord | null>(readyModel);
  readyModelRef.current = readyModel;

  const openThread = useCallback(
    async (model: ModelRecord) => {
      const list = await listChatSessions(model.id);
      if (list.length > 0) return list;
      const created = await createChatSession(model.id);
      onLogMessage(
        `[CHAT] Thread ${created.id.slice(0, 8)} bound to ${model.display_name}.`
      );
      return [{ ...created, message_count: 0 }];
    },
    [onLogMessage]
  );

  useEffect(() => {
    setSessions([]);
    setSessionId(null);
    setSessionError(null);
    const model = readyModelRef.current;
    if (!model) return;

    let active = true;
    setLoadingSessions(true);
    openThread(model)
      .then((list) => {
        if (!active) return;
        setSessions(list);
        setSessionId(list[0]?.id ?? null);
      })
      .catch((cause) => {
        if (!active) return;
        setSessionError(
          cause instanceof Error ? cause.message : 'Could not open a chat session.'
        );
      })
      .finally(() => {
        if (active) setLoadingSessions(false);
      });

    return () => {
      active = false;
    };
  }, [readyModelId, openThread]);

  const refreshSessions = useCallback(async () => {
    const model = readyModelRef.current;
    if (!model) return;
    try {
      setSessions(await listChatSessions(model.id));
    } catch {
      // The thread itself stays usable; the rail is just stale until reload.
    }
  }, []);

  const createSession = useCallback(async () => {
    const model = readyModelRef.current;
    if (!model) return;
    setSessionError(null);
    try {
      const created = await createChatSession(model.id);
      setSessions((previous) => [{ ...created, message_count: 0 }, ...previous]);
      setSessionId(created.id);
    } catch (cause) {
      setSessionError(
        cause instanceof Error ? cause.message : 'Could not open a chat session.'
      );
    }
  }, []);

  const removeSession = useCallback(
    async (id: string) => {
      if (!window.confirm('Delete this thread and its messages?')) return;
      setSessionError(null);
      try {
        await deleteChatSession(id);
        const remaining = sessions.filter((session) => session.id !== id);
        setSessions(remaining);
        if (sessionId === id) setSessionId(remaining[0]?.id ?? null);
      } catch (cause) {
        setSessionError(
          cause instanceof Error ? cause.message : 'Could not delete the thread.'
        );
      }
    },
    [sessions, sessionId]
  );

  const renameSession = useCallback(async (id: string, title: string) => {
    try {
      const updated = await updateChatSession(id, { title });
      setSessions((previous) =>
        previous.map((session) => (session.id === id ? { ...session, ...updated } : session))
      );
    } catch (cause) {
      setSessionError(
        cause instanceof Error ? cause.message : 'Could not rename the thread.'
      );
    }
  }, []);

  const applySessionUpdate = useCallback((updated: ChatSession) => {
    setSessions((previous) =>
      previous.map((session) => (session.id === updated.id ? { ...session, ...updated } : session))
    );
  }, []);

  const activeSession =
    sessions.find((session) => session.id === sessionId) ?? null;

  return (
    <div className="flex h-full w-full overflow-hidden">
      <ModelRuntimePanel onReadyModelChange={setReadyModel} />
      <SessionRail
        sessions={sessions}
        activeId={sessionId}
        loading={loadingSessions}
        busy={busy}
        error={sessionError}
        onSelect={setSessionId}
        onCreate={() => void createSession()}
        onDelete={(id) => void removeSession(id)}
        onRename={(id, title) => void renameSession(id, title)}
      />
      <ThreadPanel
        session={activeSession}
        modelName={readyModel?.display_name ?? null}
        attachedRun={attachedRun}
        onClearAttachedRun={onClearAttachedRun}
        onSessionUpdated={applySessionUpdate}
        onTurnComplete={() => void refreshSessions()}
        onBusyChange={setBusy}
      />
    </div>
  );
};
