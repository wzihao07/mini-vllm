'''对应真实文件：vllm_ascend/attention/sfa_hisparse.py（913 行）'''
"""SFA 注意力桥：KV 写＋注意力执行（AscendHiSparseImpl 是 NPU 侧主角）。

贯穿例的收口：top-k 行经 resolver 解析、Copy-SFA 搬上热区后，
本文件的 forward 把它们与 T 的 query 做注意力，产出 T 的输出。
"""


def finish_hisparse_kv_update(cache, metadata) -> None:
    '''真实 :38：一步 KV 写的收尾（flush 写缓冲、热表记账）'''


class _PrefillSourceSelection(TorchFunctionMode):
    '''真实 :62：prefill 期的源选择（首算没有热状态，选驻留源的模式）'''


class AscendHiSparsePrefillStagingPlan(HiSparsePrefillStagingPlan):
    '''真实 :99：prefill 登台计划——首算行怎么上 device'''

    def ensure_gpu_sources(self, resident_state_rows, state_indices,
                           resident_block_size) -> None:
        '''真实 :100：确保 prefill 需要的源行在 GPU 上'''


def build_hisparse_prefill_staging_plan(*args, **kwargs):
    '''真实 :107：登台计划工厂'''


class AscendHiSparseMetadata(AscendSFAMetadata):
    '''真实 :129：HiSparse 注意力元数据（批形状＋热区状态引用）'''


class AscendHiSparseMetadataBuilder(AscendSFAMetadataBuilder):
    '''真实 :137：元数据构建器——每步重建（动态段，留在图外）'''

    def build_for_cudagraph_capture(self, common_attn_metadata, **kwargs):
        '''真实 :138：为图捕获构建确定性元数据（静态缓冲口径）——
        piecewise 的"图内段"吃的就是这份'''


class AscendHiSparseImpl(AscendSFAImpl):
    '''真实 :212：NPU 注意力实现本体（get_impl_cls 的落点）'''

    def __init__(self, *args, **kwargs):
        '''真实 :212 起：分配 workspace（:346/:372/:384/:391 四个
        allocate() 闭包——按 dtype/批形状惰性配 scratch）'''

    def forward(self, layer_name, hidden_states, kv_cache, attn_metadata,
                output=None):
        '''真实 :484：注意力总入口——query 投影 → 行引用 → 热区/驻留行
        → 注意力 → 输出。kv_cache 参数就是绑定期的池视图'''

    def exec_kv(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata,
                *, defer_wait=False) -> None:
        '''真实 :512：KV 写执行——新 K 写进 packed 池（scatter_packed_kv
        的调用位）；defer_wait=True 时挂异步（拷贝流上不等）'''
