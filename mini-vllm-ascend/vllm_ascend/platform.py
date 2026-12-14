'''对应真实文件：vllm_ascend/platform.py（2469 行，只取 HiSparse 挂载点）'''
"""NPUPlatform：插件被 Core 发现的总开关。

Core 侧没有任何 if ascen d 判断——平台插件的发现机制是
Platform.get_hisparse_backend_cls()（Core platform.py 的挂载点），
本类覆写它、返回**类名字符串**（不是类对象），Core 反射导入。
"""

from vllm.platforms import Platform


class NPUPlatform(Platform):
    '''真实 :179 起（类名 NPUPlatform）——Core 启动期经注册表找到它'''

    @classmethod
    def get_hisparse_backend_cls(cls) -> str:
        '''真实 :307-313：HiSparse 后端的类名字符串。两个变体按部署形态选：
        · 共享 host 池（MemFabric 多卡同池）→ AscendSharedHostHiSparseBackend
        · 默认（每 rank 各自 host 池）→ AscendHiSparseBackend
        返回字符串而不是类：与 worker_cls 同一套"字符串＋反射"注入哲学'''
        from vllm_ascend.hisparse.host_pool import share_host_pool_for_planning

        if share_host_pool_for_planning():
            '''→ vllm_ascend/hisparse/backend.py :: AscendSharedHostHiSparseBackend'''
            return "vllm_ascend.hisparse.backend.AscendSharedHostHiSparseBackend"
        '''→ vllm_ascend/hisparse/backend.py :: AscendHiSparseBackend'''
        return "vllm_ascend.hisparse.backend.AscendHiSparseBackend"

    # 真实 :1373-1376：互斥校验——sparse KV offload（另一种 offload 方案）
    # 与 HiSparse 不能同开，配置期就 raise，不等到运行期炸：
    #   if getattr(attention_config, "hisparse_config", None) is not None:
    #       raise ValueError("Sparse KV offload cannot be combined with HiSparse")
