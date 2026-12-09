'''Service container shared by all handlers via application.bot_data.'''

from dataclasses import dataclass

from sirchatalot.chat_manager import ChatManager
from sirchatalot.config import AppConfig
from sirchatalot.db import Database
from sirchatalot.model_registry import ModelRegistry


@dataclass
class Services:
    cfg: AppConfig
    db: Database
    registry: ModelRegistry
    chat: ChatManager
    files_proc: object | None = None   # files.extract.FilesProcessor
    files_rag: object | None = None    # files.rag.FilesRAG
    persona: object | None = None      # persona.PersonaStore
    groups: object | None = None       # groups.GroupStore
    commands: object | None = None     # commands.CommandCenter
    web_search: object | None = None   # tools.web search engine
    url_opener: object | None = None   # tools.web.UrlOpener
    learning: object | None = None     # learning_loop.LearningService


def get_services(context) -> Services:
    return context.application.bot_data['services']
