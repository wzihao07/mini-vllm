'''对应真实文件：vllm/entrypoints/launchers/api_server/entry.py（:84/:115/:164）'''
"""api_server 入口：建 AsyncLLM 并起 HTTP 服务。"""


async def build_async_engine_client_from_engine_args(args):
    '''真实 :69-110：从 EngineArgs 建异步引擎客户端
    （单进程或多进程两种形态），内部 :84 起 from vllm.v1.engine.async_llm
    import AsyncLLM → :94 AsyncLLM.from_vllm_config(...)'''
    '''→ vllm/v1/engine/async_llm.py :: AsyncLLM.from_vllm_config'''
    from vllm.v1.engine.async_llm import AsyncLLM

    async_llm = AsyncLLM.from_vllm_config(vllm_config=..., usage_context=...)
    return async_llm


async def build_and_serve(args):
    '''真实 :115：建引擎 → 挂 OpenAI 路由 → serve_http 进入事件循环'''
    engine = await build_async_engine_client_from_engine_args(args)
    '''真实：build_app 来自 launchers/app.py；路由注册在
    launchers/api_server/routers.py :: register_api_routers
    （openai/ 下是 chat_completion/ completion/ 等协议子目录）'''
    from vllm.entrypoints.launchers.app import build_app

    app = build_app(engine)
    uvicorn.run(app)


async def run_server(args, **uvicorn_kwargs) -> None:
    '''真实 :164：总入口——解析监听地址/socket → run_server_worker。
    此处直接链到 build_and_serve（点符号可跳转）'''
    await build_and_serve(args)
