'''对应真实文件：vllm_ascend/core/kv_cache_interface.py（557 行）'''
"""Ascend 侧的 KV 规格：Core 问"每层要什么"，这里回答。

三个 spec 是 HiSparse 四组布局在 Ascend 侧的规格源头——
indexer 池（AscendSFAIndexerCacheSpec）、MLA 本体（AscendMLAAttentionSpec）、
tail 池（AscendIndexerKPoolTailSpec）。hot/resident 派生组由 Core 的
layout 派生（见 mini-vllm 的 vllm/v1/hisparse/layout.py）。
"""

from vllm.v1.kv_cache_interface import (
    KVCacheSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
)


class AscendMLAAttentionSpec(MLAAttentionSpec):
    '''真实 :203：MLA 本体在 Ascend 的规格（dataclass）——决定 hot/resident
    池每页多大、什么 dtype。字段摘录（行号为真实文件内偏移）：'''

    max_tp_shards: int | None = 1
    num_heads: int = 1
    scale_dim: int = 0
    scale_dtype: torch.dtype = torch.int8
    '''量化刻度的存放（C8 路线：int8 刻度）'''
    cache_sparse_sfa_turboquant: bool = False
    store_on_host: bool = False
    '''★ HiSparse 相关：MLA 本体是否直接落 host（source 母本池的规格依据）'''
    indexes_kv_by_block_stride: bool = False
    '''★ 稀疏索引路线：KV 行按块步长寻址（sparse MLA 的行粒度池）'''
    block_table_block_size: int | None = None


class AscendSFAIndexerCacheSpec(MLAAttentionSpec):
    '''真实 :335：indexer 池规格——top-k 打分权重的存放池。
    HiSparse 读路径第一步（indexer 选行）读的就是这个池'''

    max_tp_shards: int | None = 1
    scale_dim: int = 0
    scale_dtype: torch.dtype = torch.int8
    cache_dtype_str: str | None = None
    sfa_dcp_replicated_indexer_size: int = 1
    '''DCP（数据并行注意力）时 indexer 副本的尺寸因子'''
    block_table_block_size: int | None = None


class AscendIndexerKPoolTailSpec(SlidingWindowSpec):
    '''真实 :449：tail 池规格——indexer K 池的滑窗尾部（老 token 的
    打分权重滑出窗口后进 tail 池，按 sliding window 语义回收）'''


def is_prefix_cacheable(kv_cache_spec: KVCacheSpec) -> bool:
    '''真实 :50：该规格的池可否参与前缀缓存——host 母本（source 池）
    是前缀命中的账本，其规格必须可缓存'''
    ...


def resolve_bounded_replay(vllm_config, cache_config) -> bool:
    '''真实 :99：有界重放（bounded replay）——ACLGraph 场景下 KV 池
    尺寸可否在图内外有界变化的裁决，影响图捕获的尺寸口径'''
    ...
