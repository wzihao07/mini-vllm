'''对应真实文件：vllm_ascend/attention/indexer.py（:196/:246/:275 起）'''
"""SFA 打分与 top-k 选择的 Ascend 实现。

真实类清单：AscendSFAIndexerMetadata:196（每步元数据，:232 有
topk_selector 钩子字段）/ AscendSFAIndexerCache:246（打分缓存的
设备容器，继承 Core 的 DeepseekV32IndexerCache）/
AscendSFAIndexerBackend:275（打分＋选择的 nn.Module 后端）。
"""

# 打分缓存的槽位（indexer 组的 kv_cache 里按槽拆开）
INDEXER_K_CACHE_SLOT = 0
INDEXER_SCALE_CACHE_SLOT = 1


class AscendSFAIndexerMetadata:
    '''每步元数据：请求布局、块表、以及 topk_selector 钩子字段（:232，
    后端可注入"怎么选 top-k"——KV-offload 路径用它挂融合 LIM）'''
    topk_selector: Any | None = None


class AscendSFAIndexerCache(DeepseekV32IndexerCache):
    '''indexer 组的 kv_cache（全量、永不卸载），按槽拆 K/scale'''


class AscendSFAIndexerBackend(nn.Module, AttentionBackend):
    '''对全量 k cache 打分、选 top-k——HiSparse decode 读路径第一棒'''

    def forward(self, q_li, weights, indexer_metadata, q_li_scale=None):
        ''':1107 topk_selector 钩子：注入了就走注入的（融合 LIM 的挂点），
        否则默认走 indexer_select_post_process：
        打分（query × 全量 k）→ 选 top-k → 输出逻辑行号
        （请求内 token 序号，0..seq_len-1；无效位 -1）'''
        topk_selector = getattr(indexer_metadata, "topk_selector", None)
        if topk_selector is not None:
            return topk_selector(q_li, weights, self, indexer_metadata, q_li_scale)
        return DeviceOperator.indexer_select_post_process(...)
