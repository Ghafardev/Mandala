import React, { useEffect, useState } from 'react';
import { ModelRuntimePanel } from './ModelRuntimePanel';
import { ThreadPanel } from './ThreadPanel';
import { createChatSession } from '../../lib/chat';
import type { ModelRecord } from '../../lib/models';

interface ChatViewProps {
  onLogMessage: (message: string) => void;
}

export const ChatView: React.FC<ChatViewProps> = ({ onLogMessage }) => {
  const [readyModel, setReadyModel] = useState<ModelRecord | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [sessionError, setSessionError] = useState<string | null>(null);

  // Keyed on the id, not the record: refreshing the model list hands back a new
  // object for the same model, and that must not replace the open thread.
  const readyModelId = readyModel?.id ?? null;
  useEffect(() => {
    setSessionId(null);
    setSessionError(null);
    if (!readyModel) return;

    let active = true;
    createChatSession(readyModel.id)
      .then((session) => {
        if (!active) return;
        setSessionId(session.id);
        onLogMessage(
          `[CHAT] Thread ${session.id.slice(0, 8)} bound to ${readyModel.display_name}.`
        );
      })
      .catch((cause) => {
        if (!active) return;
        setSessionError(
          cause instanceof Error ? cause.message : 'Could not open a chat session.'
        );
      });
    return () => {
      active = false;
    };
  }, [readyModelId, onLogMessage]);

  return (
    <div className="flex h-full w-full overflow-hidden">
      <ModelRuntimePanel onReadyModelChange={setReadyModel} />
      <ThreadPanel
        sessionId={sessionId}
        modelName={readyModel?.display_name ?? null}
        sessionError={sessionError}
      />
    </div>
  );
};
