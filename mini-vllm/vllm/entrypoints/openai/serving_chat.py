'''对应真实文件：vllm/entrypoints/openai/serving_chat.py'''
"""OpenAI 协议层：chat 格式 ⇄ 引擎请求的互译站。

一条在线请求的完整旅程（正向）：
uvicorn 收字节 → FastAPI 路由 → 这里做协议翻译 → AsyncLLM → EngineCoreClient
→ 输入队列 → EngineCoreProc（子进程）→ EngineCore.step()
反向：输出队列 → AsyncLLM 输出协程（按 request_id 路由）→ 这里拼回
OpenAI 格式的 delta → SSE 流式/最终 JSON → HTTP 响应
"""


class OpenAIServingChat:
    def __init__(self, engine):
        '''AsyncLLM（引擎门面，不是 HTTP 的一部分）'''
        self.engine = engine

    async def create_chat_completion(self, request: "ChatCompletionRequest"):
        '''
        ① 协议翻译（OpenAI → 引擎内部）：chat messages → prompt 文本 →
        tokenize 成 token ids；采样参数（temperature/top_p/...）→ SamplingParams
        '''
        prompt_ids = tokenize(request.messages)
        sampling_params = SamplingParams(temperature=request.temperature)

        '''② 送进引擎（AsyncLLM 的异步接口；输出增量经输出协程路由回来）'''
        generator = await self.engine.generate(prompt=prompt_ids)

        '''
        ③ 反向翻译（引擎 → OpenAI）：token 增量拼成 delta；
        流式请求 → SSE 逐条吐；非流式 → 攒齐一次返回
        '''
        '''客户端断连时：serving 层调 engine.abort(request_id)（真实 :962）'''
        if request.stream:
            async for delta in generator:
                data: {"choices":[{"delta":...}]}
                yield sse_chunk(delta)
        else:
            result = await generator
            return chat_completion_response(result)


# 协议字段类在 openai/chat_completion/protocol.py（ChatCompletionRequest）；
# 采样参数 SamplingParams 在 vllm/config/sampling.py
