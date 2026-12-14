'''对应真实文件：vllm/v1/engine/llm_engine.py'''
"""LLMEngine：离线路径的同步壳（:54）。LLM.generate 走这里——
同一套客户端接口，同步模式，一个 step() 拿一次输出。"""


class LLMEngine:
    def __init__(self, vllm_config, executor_class, log_stats, multiprocess_mode: bool = False):
        from vllm.v1.engine.core_client import EngineCoreClient
        '''→ 本行下面 make_client 的三选一：SyncMPClient / InprocClient
        （AsyncMPClient 家族见 core_client.py :: make_async_mp_client）'''

        ''':116 引擎核心（gets EngineCoreRequests, gives EngineCoreOutputs）：
        走模式矩阵工厂，恒 asyncio_mode=False → SyncMPClient 或 InprocClient'''
        self.engine_core = EngineCoreClient.make_client(
            multiprocess_mode=multiprocess_mode,
            asyncio_mode=False,
            vllm_config=vllm_config,
            executor_class=executor_class,
            log_stats=log_stats,
        )

    def add_request(self, request):
        return self.engine_core.add_request(request)

    def step(self):
        '''一次 step＝一次调度＋一次前向，和在线服务的每步完全同构'''
        return self.engine_core.get_output()

    def has_unfinished_requests(self) -> bool:
        ...

    def shutdown(self):
        '''关停：客户端发 ShutdownRequest，子进程 run_busy_loop 退出'''
        self.engine_core.shutdown()
