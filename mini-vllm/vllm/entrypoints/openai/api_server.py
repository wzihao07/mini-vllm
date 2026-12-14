'''对应真实文件：vllm/entrypoints/openai/api_server.py（v0.34.0 仅 59 行）'''
"""OpenAI 入口的重导出门面：真实实现已迁往 launchers。

真实文件只做 from ... import 并加进 __all__：
  build_and_serve / build_async_engine_client /
  build_async_engine_client_from_engine_args / build_app
  ← 来自 launchers.api_server.entry 和 launchers.app
路由注册在 launchers/api_server/routers.py :: register_api_routers；
各协议实现在 openai/chat_completion/、openai/completion/ 等子目录。
"""

from vllm.entrypoints.launchers.api_server.entry import (
    build_and_serve,
    build_async_engine_client,
    build_async_engine_client_from_engine_args,
)
from vllm.entrypoints.launchers.app import build_app

__all__ = [
    "build_and_serve",
    "build_async_engine_client",
    "build_async_engine_client_from_engine_args",
    "build_app",
]

# 路由注册（真实在 launchers/api_server/routers.py :: register_api_routers）：
# app.post("/v1/chat/completions")(serving_chat.create_chat_completion)
