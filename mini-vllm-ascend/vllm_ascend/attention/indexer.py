'''对应真实文件：vllm_ascend/attention/indexer.py（1939 行）'''
"""top-k 的诞生地：sparse MLA 的 indexer 在 NPU 上的实现。

贯穿例（请求 R 的第 30001 个 token T）：T 进 indexer forward，
与 indexer K 池全部行算分 → top-k 选出 host 行引用——
这份引用就是后面 resolver 三级查找的输入。
"""

from vllm.v1.attention import AttentionBackend


class QLIMetadataConfig:
    '''真实 :96：QLI（Query-Length-Index 元数据）的构建配置'''


class QLIMetadata:
    '''真实 :124：一步批的 QLI 快照（query_start_loc / seq_lens 派生物）'''


class QLIMetadataBuffers:
    '''真实 :131：QLI 的常驻缓冲（pinned，供图捕获复用——地址固定）'''

    def build(self, *args, **kwargs) -> "QLIMetadata":
        '''真实 :144：从 query_start_loc/seq_lens 装缓冲'''


class AscendSFAIndexerMetadata:
    '''真实 :196：indexer 的注意力元数据（批形状、QLI 引用）'''


class AscendSFAIndexerCache(DeepseekV32IndexerCache):
    '''真实 :246：indexer 的 cache 层（KV 写＋打分权重存取）'''

    def get_kv_cache_spec(self, vllm_config) -> "AscendSFAIndexerCacheSpec | None":
        '''真实 :265：向 Core 报规格
        → vllm_ascend/core/kv_cache_interface.py :: AscendSFAIndexerCacheSpec'''

    def get_attn_backend(self):
        '''真实 :271：返回本层的注意力后端（self）——indexer 自成 backend'''


class AscendSFAIndexerBackend(nn.Module, AttentionBackend):
    '''真实 :275：indexer 后端——top-k 就在它的 forward 里诞生'''

    @property
    def topk_output_width(self) -> int:
        '''真实 :315：top-k 输出宽度（选中行引用的缓冲宽度，
        与 fused_ops 的 scratch 口径对齐）'''

    def get_topk_lengths(self, positions) -> torch.Tensor:
        '''真实 :318：每个 query 的 top-k 长度（滑窗内行数）'''

    @classmethod
    def get_impl_cls(cls):
        '''真实 :322：返回实现类
        → vllm_ascend/attention/sfa_hisparse.py :: AscendHiSparseImpl'''

    @classmethod
    def supports_pcp(cls) -> bool:
        '''真实 :326：PCP（投机解码的 draft 路径）支持开关
        ——与 hisparse/pcp.py 呼应'''

    def prepare_layerwise_cache_view(self, *args, **kwargs):
        '''真实 :340：逐层 cache 视图准备（绑定期绑定.py 会用到）'''

    # forward（真实文件内）：与 K 池打分 → topk_weights / topk_indices
    # topk_indices 即"host 行引用"——喂给 resolver 三级查找
