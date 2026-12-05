import asyncio

from fastapi import APIRouter, Depends

from backend import task_history
from backend.security import DB_PATH, get_current_user

task_router = APIRouter(prefix="/api/tasks", tags=["Task History"])


@task_router.get("/history")
async def get_task_history(current_user: str = Depends(get_current_user)):
    """The caller's task rows plus system events (model loads, registrations).

    Another account's kernel runs and chats are not included: their
    ``input_source`` and artifacts are that user's work.
    """
    return await asyncio.to_thread(task_history.list_tasks, DB_PATH, current_user)
