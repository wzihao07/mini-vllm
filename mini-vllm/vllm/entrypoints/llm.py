'''对应真实文件：vllm/entrypoints/llm.py（:62/:186/:352/:427）'''
"""LLM：离线同步接口——同一条引擎，不开 HTTP。"""


class LLM:
    def __init__(self, model: str, **kwargs):
        ''':186 kwargs 打包成 EngineArgs（与 serve 的 flags 同一个编译来源）；
        :352 内部走 LLMEngine（同步壳）→ 同样落到 EngineCore'''
        from vllm.engine.arg_utils import EngineArgs
        '''→ vllm/v1/engine/llm_engine.py :: LLMEngine.from_engine_args'''
        from vllm.v1.engine.llm_engine import LLMEngine

        engine_args = EngineArgs(model=model, **kwargs)
        self.llm_engine = LLMEngine.from_engine_args(engine_args)

    @classmethod
    def from_engine_args(cls, engine_args) -> "LLM":
        ''':391'''
        ...

    def generate(self, prompts, sampling_params=None, **kwargs):
        ''':427 逐请求 add_request → 逐 step 取增量 → 拼完整输出。
        step()＝一次调度＋一次前向，和在线服务的每步完全同构'''
        request_ids = [self.llm_engine.add_request(prompt=p) for p in prompts]
        outputs = {}
        while self.llm_engine.has_unfinished_requests():
            for out in self.llm_engine.step():
                outputs.setdefault(out.request_id, []).append(out)
        return [self._join(outputs[rid]) for rid in request_ids]

    def chat(self, messages, **kwargs):
        ''':626 chat 版：消息套模板→ tokenize → 复用 self.generate'''
        prompts = [apply_chat_template(m) for m in messages]
        return self.generate(prompts, **kwargs)
