'''对应真实文件：vllm/v1/engine/async_llm.py'''
"""AsyncLLM：前台异步门面（:94，继承 EngineClient 接口）。

只认 EngineCoreClient 接口；输出增量由 output_handler 协程泵出分发。
"""


class AsyncLLM(EngineClient):
    def __init__(self, *, vllm_config, executor_class, log_stats, **kwargs):
        ''':194 直接要异步跨进程客户端——不经 make_client 的模式矩阵
        （AsyncLLM 恒为 multiprocess＋asyncio 形态）'''
        '''→ vllm/v1/engine/core_client.py :: EngineCoreClient.make_async_mp_client
        （DP 三分支：DPAsyncMPClient / DPLBAsyncMPClient / AsyncMPClient）'''
        from vllm.v1.engine.core_client import EngineCoreClient

        self.engine_core = EngineCoreClient.make_async_mp_client(
            vllm_config, executor_class, log_stats
        )

    async def add_request(self, request, **kwargs):
        '''送请求：经客户端的 add_request_async（序列化后进输入队列，
        消息送到子进程里的 EngineCoreProc）'''
        await self.engine_core.add_request_async(request)

    async def generate(self, prompt, sampling_params=None, **kwargs):
        ''':740 生成入口；:890 内部起 output_handler 协程——:894 真实调用
        engine_core.get_output_async() 泵输出、按 request_id 分发等待者'''
        rid = await self.add_request(self._make_request(prompt, sampling_params))
        async for output in self._output_handler(rid):
            yield output

    async def _output_handler(self, request_ids):
        '''真实 :890：循环 await engine_core.get_output_async()，把输出
        按 request_id 路由给对应请求的等待者，完成即收尾'''
        outputs = await self.engine_core.get_output_async()
        return outputs

    async def abort(self, request_id):
        '''真实 :962/:970：撤回请求——:934/:970 调 abort_requests_async'''
        await self.engine_core.abort_requests_async([request_id])
